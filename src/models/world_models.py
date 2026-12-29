"""Shared encoder, action-conditioned latent predictor, and five training losses."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

MODES = ("obs_pred", "jepa_sigreg", "jepa_epidm", "jepa_discount", "jepa_sg")


@dataclass
class ModelConfig:
    mode: str = "jepa_sigreg"
    dim: int = 192
    horizon: int = 4
    predictor: str = "linear"        # linear | mlp
    reg_type: str = "sigreg"         # sigreg | cov_whiten | vicreg
    reg_weight: float = 1.0
    sigreg_scope: str = "first_frame"  # first_frame | per_step | pooled (applies to every reg_type)
    n_slices: int = 256
    n_knots: int = 17
    omega_max: float = 5.0
    idm_weight: float = 1.0
    gamma: float = 0.55


def make_obs(prev: torch.Tensor, cur: torch.Tensor) -> torch.Tensor:
    """uint8 frames (..., 3, H, W) -> float observation (..., 9, H, W)."""
    p, c = prev.float() / 255, cur.float() / 255
    return torch.cat([p, c, c - p], dim=-3)


class Encoder(nn.Module):
    def __init__(self, dim, ch=(32, 64, 128, 256)):
        super().__init__()
        layers, c = [], 9
        for o in ch:
            layers += [nn.Conv2d(c, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU()]
            c = o
        self.conv, self.head = nn.Sequential(*layers), nn.Linear(c * 16, dim)

    def forward(self, o):
        return self.head(self.conv(o).flatten(1))


class Decoder(nn.Module):
    """Mirror of the encoder; predicts the full 9-channel observation."""

    def __init__(self, dim, ch=(256, 128, 64, 32)):
        super().__init__()
        self.c0, self.inp = ch[0], nn.Linear(dim, ch[0] * 16)
        layers = []
        for a, b in zip(ch[:-1], ch[1:]):
            layers += [nn.ConvTranspose2d(a, b, 4, 2, 1), nn.GroupNorm(8, b), nn.SiLU()]
        self.net = nn.Sequential(*layers, nn.ConvTranspose2d(ch[-1], 9, 4, 2, 1))

    def forward(self, z):
        return self.net(self.inp(z).view(-1, self.c0, 4, 4))


class LinearPredictor(nn.Module):
    """z' = A z + B a + c"""

    def __init__(self, dim, act_dim=1):
        super().__init__()
        self.A = nn.Parameter(0.9 * torch.eye(dim))
        self.B = nn.Parameter(torch.randn(dim, act_dim) * 0.01)
        self.c = nn.Parameter(torch.zeros(dim))

    def forward(self, z, a):
        return z @ self.A.T + a @ self.B.T + self.c


class MLPPredictor(nn.Module):
    """z' = z + f(z, a) with a two-layer f."""

    def __init__(self, dim, act_dim=1, width=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim + act_dim, width), nn.SiLU(), nn.Linear(width, dim))

    def forward(self, z, a):
        return z + self.net(torch.cat([z, a], -1))


def sigreg(z: torch.Tensor, n_slices=256, n_knots=17, omega_max=5.0) -> torch.Tensor:
    """Sliced Epps-Pulley distance to N(0, I), in the normalised form of
    Toso & LeCun, App. A.3.4 (after Balestriero & LeCun). There is no factor of
    the sample size, so weights are not comparable with LeJEPA's.
    z is (..., N, d); leading dimensions are separate batches and are averaged."""
    z = z.float()
    w = F.normalize(torch.randn(z.shape[-1], n_slices, device=z.device), dim=0)
    om = torch.linspace(-omega_max, omega_max, n_knots, device=z.device)
    g = torch.exp(-om ** 2 / 2)
    t = (z @ w)[..., None] * om
    err = (t.cos().mean(-3) - g) ** 2 + t.sin().mean(-3) ** 2
    return ((err * g).sum(-1) / g.sum()).mean()


def _cov(z):
    m = z.mean(-2, keepdim=True)
    return (z - m).transpose(-1, -2) @ (z - m) / (z.shape[-2] - 1), m.squeeze(-2)


def cov_whiten(z: torch.Tensor) -> torch.Tensor:
    """||Cov(z) - I||_F^2 / d + ||mean(z)||^2 / d for z of shape (..., N, d).

    The batch covariance is noisy, so the penalty's minimum is not at Cov = I but
    near variance 1 / (1 + (d + 1) / N): about 0.5 at N = d and 0.8 at N = 4 d.
    """
    C, m = _cov(z.float())
    d = z.shape[-1]
    eye = torch.eye(d, device=z.device)
    return (((C - eye) ** 2).sum((-1, -2)) / d + (m ** 2).sum(-1) / d).mean()


def vicreg(z: torch.Tensor) -> torch.Tensor:
    """Unit-variance and decorrelation penalties (ablation regulariser)."""
    C, _ = _cov(z.float())
    v = C.diagonal(dim1=-2, dim2=-1)
    off = (C ** 2).sum((-1, -2)) - (v ** 2).sum(-1)
    return (F.relu(1 - torch.sqrt(v + 1e-4)).mean(-1) + off / z.shape[-1]).mean()


REG_TYPES = ("sigreg", "cov_whiten", "vicreg")
SCOPES = ("first_frame", "per_step", "pooled")


def scoped(z: torch.Tensor, scope: str) -> torch.Tensor:
    """Arrange latents (B, H + 1, d) into the batches that must each be white.

    first_frame (default): the window anchor only, the condition of Theorem 1.
    per_step: one batch per step h = 0..H, penalties averaged. pooled: all frames together,
    as in Toso & LeCun. The three agree when the marginal does not change with h.
    """
    if scope == "per_step":
        return z.transpose(0, 1)
    if scope == "first_frame":
        return z[:, 0]
    if scope == "pooled":
        return z.flatten(0, 1)
    raise ValueError(f"sigreg_scope must be one of {SCOPES}")


class WorldModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if cfg.reg_type not in REG_TYPES or cfg.sigreg_scope not in SCOPES:
            raise ValueError(f"reg_type must be in {REG_TYPES} and sigreg_scope in {SCOPES}")
        self.cfg = cfg
        self.encoder = Encoder(cfg.dim)
        self.predictor = {"linear": LinearPredictor, "mlp": MLPPredictor}[cfg.predictor](cfg.dim)
        self.decoder = Decoder(cfg.dim) if cfg.mode == "obs_pred" else None
        self.idm = None
        if cfg.mode == "jepa_epidm":
            self.idm = nn.Sequential(nn.Linear(2 * cfg.dim, 256), nn.ReLU(), nn.Linear(256, 256),
                                     nn.ReLU(), nn.Linear(256, cfg.horizon))

    def horizon_weights(self, device=None):
        c = self.cfg
        g = c.gamma if c.mode == "jepa_discount" else 1.0
        w = g ** torch.arange(c.horizon, dtype=torch.float32, device=device)
        return w / w.sum()

    def rollout(self, z, a):
        """z (B, d), a (B, H) -> list of H predicted latents."""
        out = []
        for h in range(a.shape[1]):
            z = self.predictor(z, a[:, h:h + 1])
            out.append(z)
        return out

    def loss(self, frames, actions):
        """frames: uint8 (B, H + 2, 3, 64, 64) for t-1 .. t+H; actions: (B, H).

        Returns a dict with 'total', the unweighted per-step prediction errors
        'pred_h' (H,), and the auxiliary terms.
        """
        c = self.cfg
        B, H = actions.shape
        if H != c.horizon:
            raise ValueError(f"expected {c.horizon} actions, got {H}")
        obs = make_obs(frames[:, :-1], frames[:, 1:])                    # (B, H + 1, 9, 64, 64)
        w = self.horizon_weights(actions.device)
        if c.mode == "obs_pred":
            zhat = torch.stack(self.rollout(self.encoder(obs[:, 0]), actions), 1)
            rec = self.decoder(zhat.flatten(0, 1)).view_as(obs[:, 1:])
            pred_h = ((rec.float() - obs[:, 1:]) ** 2).mean((0, 2, 3, 4))
            total = (w * pred_h).sum()
            return dict(total=total, pred=total, pred_h=pred_h)
        z = self.encoder(obs.flatten(0, 1)).view(B, H + 1, -1)
        if c.mode == "jepa_sg":
            # full encoder gradient at h = 1; anchor and targets detached for h > 1
            first = self.predictor(z[:, 0], actions[:, :1])
            rest = self.rollout(z[:, 0].detach(), actions)[1:]
            zhat = torch.stack([first] + rest, 1)
            target = torch.cat([z[:, 1:2], z[:, 2:].detach()], 1)
        else:
            zhat, target = torch.stack(self.rollout(z[:, 0], actions), 1), z[:, 1:]
        pred_h = ((zhat.float() - target.float()) ** 2).mean((0, 2))
        pred = (w * pred_h).sum()
        with torch.autocast(z.device.type, enabled=False):
            zs = scoped(z, c.sigreg_scope).float()
            reg = {"sigreg": lambda: sigreg(zs, c.n_slices, c.n_knots, c.omega_max),
                   "cov_whiten": lambda: cov_whiten(zs), "vicreg": lambda: vicreg(zs)}[c.reg_type]()
        out = dict(pred=pred, pred_h=pred_h, reg=reg)
        total = pred + c.reg_weight * reg
        if self.idm is not None:
            ahat = self.idm(torch.cat([z[:, 0], z[:, -1]], -1))
            out["idm"] = ((ahat.float() - actions) ** 2).mean()
            total = total + c.idm_weight * out["idm"]
        out["total"] = total
        return out

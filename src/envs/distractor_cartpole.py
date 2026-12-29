"""Vectorised continuous-action CartPole with a pure-NumPy 64x64 RGB renderer and
AR(1)-driven moving distractors. No MuJoCo, no OpenGL.

State s = (x, xdot, theta, thetadot), theta = 0 upright. Actions lie in [-1, 1]
and scale to a horizontal force of force_mag newtons.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.signal import place_poles

SIZE = 64
CANVAS = 0.45
# Pixel amplitudes at contrast 1. At the default contrast of 0.35 the cart and pole
# cause about a quarter of the frame-to-frame pixel energy (scripts/visual_check.py).
# Distractors live in green and blue only and the cart and pole are red. The state is
# then easy to read out, so losing it reflects the training loss, not visibility.
FIELD_STD, BLOB_RANGE = 0.75, (0.65, 1.5)
G, M_CART, M_POLE, HALF_LEN = 9.8, 1.0, 0.1, 0.5
THETA_LIMIT, X_LIMIT = 0.45, 2.4


@dataclass
class EnvConfig:
    distractor_mode: str = "high"      # none | low | high
    dt: float = 0.02
    frame_skip: int = 3                # physics steps per model step (lam_u = 1.269)
    integrator: str = "rk4"            # rk4 | euler
    force_mag: float = 10.0
    process_noise: float = 0.10        # std of an unmeasured disturbance, in action units
    lam_s: float = 0.94                # AR(1) pole of every distractor latent, per model step
    distractor_contrast: float = 0.35  # scales every distractor's pixel amplitude, not its rank


# ------------------------------------------------------------------ physics
def _deriv(s, force):
    x, xd, th, thd = s.T
    c, si = np.cos(th), np.sin(th)
    mt = M_CART + M_POLE
    tmp = (force + M_POLE * HALF_LEN * thd ** 2 * si) / mt
    thdd = (G * si - c * tmp) / (HALF_LEN * (4.0 / 3.0 - M_POLE * c ** 2 / mt))
    return np.stack([xd, tmp - M_POLE * HALF_LEN * thdd * c / mt, thd, thdd], 1)


def physics_step(s, action, cfg: EnvConfig, disturbance=0.0):
    f, dt = cfg.force_mag * (action + disturbance), cfg.dt
    for _ in range(cfg.frame_skip):
        k1 = _deriv(s, f)
        if cfg.integrator == "euler":
            s = s + dt * k1
        elif cfg.integrator == "rk4":
            k2 = _deriv(s + dt / 2 * k1, f)
            k3 = _deriv(s + dt / 2 * k2, f)
            s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + _deriv(s + dt * k3, f))
        else:
            raise ValueError(cfg.integrator)
    return s


def linearize(cfg: EnvConfig):
    """Discrete-time (A, B) at the upright equilibrium by central differences."""
    e = 1e-5
    S = np.vstack([np.eye(4), -np.eye(4), np.zeros((2, 4))]) * e
    a = np.r_[np.zeros(8), e, -e]
    y = physics_step(S, a, cfg)
    return ((y[:4] - y[4:8]) / (2 * e)).T, ((y[8] - y[9]) / (2 * e))[:, None]


def true_unstable_pole(cfg: EnvConfig) -> float:
    return float(np.abs(np.linalg.eigvals(linearize(cfg)[0])).max())


def controller_gain(cfg: EnvConfig, lam_cl: float) -> np.ndarray:
    """K with a = K s that moves the unstable pole to lam_cl. The stable pole is
    kept and the cart's two integrators go to slow stable poles."""
    A, B = linearize(cfg)
    stable = float(np.abs(np.linalg.eigvals(A)).min())
    return -place_poles(A, B, [lam_cl, stable, 0.985, 0.975]).gain_matrix


# ----------------------------------------------------------------- renderer
class DistractorField:
    """Background image as a function of independent unit-variance AR(1) latents.

    none: M = 0. low: 4 blobs, each on a fixed axis, M = 4.
    high: 25 blobs moving in x and y (50 latents) plus 72 spatial frequencies with
    sine and cosine coefficients in green and in blue (288 latents), M = 338.
    The layout is fixed by layout_seed; only the latents evolve.
    """

    def __init__(self, mode: str, contrast: float = 0.35, layout_seed: int = 0):
        rng = np.random.default_rng(layout_seed)
        self.mode = mode
        self.n_blobs = {"none": 0, "low": 4, "high": 25}[mode]
        self.xy = 2 if mode == "high" else 1
        K = self.n_blobs
        self.centers = rng.uniform(8, SIZE - 8, (K, 2)).astype(np.float32)
        self.radii = rng.uniform(3.0, 6.0, K).astype(np.float32)
        self.axis = rng.integers(0, 2, K)
        self.colors = (contrast * rng.choice([-1, 1], (K, 2)) * rng.uniform(*BLOB_RANGE, (K, 2))).astype(np.float32)
        self.freqs = 0
        if mode == "high":
            f = sorted(((kx, ky) for kx in range(-6, 7) for ky in range(0, 7) if ky > 0 or kx > 0),
                       key=lambda k: (k[0] ** 2 + k[1] ** 2, k))[:72]
            self.freqs = len(f)
            g = (np.arange(SIZE) + 0.5) / SIZE * 2 * np.pi
            yy, xx = np.meshgrid(g, g, indexing="ij")
            ph = np.array([kx * xx + ky * yy for kx, ky in f]).reshape(len(f), -1)
            amp = contrast * FIELD_STD / np.sqrt(len(f))
            self.basis = (amp * np.concatenate([np.cos(ph), np.sin(ph)])).astype(np.float32)
        self.dim = K * self.xy + 4 * self.freqs

    def render(self, z: np.ndarray) -> np.ndarray:
        """Latents (B, M) -> float background (B, 3, 64, 64) around CANVAS."""
        B, K = len(z), self.n_blobs
        img = np.full((B, 3, SIZE, SIZE), CANVAS, np.float32)
        z = z.astype(np.float32)
        if K:
            pos = np.broadcast_to(self.centers, (B, K, 2)).copy()
            if self.xy == 2:
                pos += 5.0 * z[:, :2 * K].reshape(B, K, 2)
            else:
                pos[:, np.arange(K), self.axis] += 8.0 * z[:, :K]
            g = np.arange(SIZE, dtype=np.float32) + 0.5
            e = np.exp(-((g - pos[..., None]) ** 2) / (2 * self.radii[:, None, None] ** 2))
            ex, ey = e[:, :, 0], e[:, :, 1]                                # (B, K, 64)
            for c in range(2):
                img[:, c + 1] += np.matmul((ey * self.colors[:, c, None]).transpose(0, 2, 1), ex)
        if self.freqs:
            coef = z[:, K * self.xy:].reshape(B * 2, -1)       # 2-D so that BLAS is used
            img[:, 1:] += (coef @ self.basis).reshape(B, 2, SIZE, SIZE)
        return img


_gx = np.arange(SIZE, dtype=np.float32) + 0.5
_YY, _XX = np.meshgrid(_gx, _gx, indexing="ij")
PX_PER_M, CART_Y, POLE_PX = SIZE / 5.6, 50.0, 36.0
CART_HALF, POLE_HALF = (8.0, 4.0), 3.0
CART_RGB = np.array([1.00, 0.45, 0.45], np.float32)[None, :, None, None]
POLE_RGB = np.array([1.00, 0.45, 0.45], np.float32)[None, :, None, None]


def render(state: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """Draw an anti-aliased cart and pole on bg. Returns uint8 (B, 3, 64, 64).

    The pole is drawn 36 px long (not to scale) so that small angle changes move
    the tip by a visible fraction of a pixel.
    """
    x = (SIZE / 2 + np.clip(state[:, 0], -10, 10) * PX_PER_M).astype(np.float32)[:, None, None]
    th = state[:, 2].astype(np.float32)[:, None, None]
    dx, dy = _XX[None] - x, _YY[None] - CART_Y
    q = np.maximum(np.abs(dx) - CART_HALF[0], np.abs(dy) - CART_HALF[1])
    cart = np.clip(0.5 - q, 0, 1)[:, None]
    ux, uy = np.sin(th), -np.cos(th)
    t = np.clip(dx * ux + dy * uy, 0, POLE_PX)
    dist = np.sqrt((dx - t * ux) ** 2 + (dy - t * uy) ** 2)
    pole = np.clip(0.5 - (dist - POLE_HALF), 0, 1)[:, None]
    img = bg * (1 - cart) + cart * CART_RGB
    img = img * (1 - pole) + pole * POLE_RGB
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


# -------------------------------------------------------------- environment
class VecCartPole:
    """n independent environments with their own distractor latents."""

    def __init__(self, n: int, cfg: EnvConfig, seed: int):
        self.n, self.cfg = n, cfg
        self.rng = np.random.default_rng(seed)
        self.field = DistractorField(cfg.distractor_mode, cfg.distractor_contrast)
        self.state = np.zeros((n, 4))
        self.z = np.zeros((n, self.field.dim))

    def reset(self, state: np.ndarray, idx=slice(None)):
        self.state[idx] = state
        self.z[idx] = self.rng.standard_normal(self.z[idx].shape)       # stationary draw

    def step(self, action: np.ndarray) -> np.ndarray:
        """Apply actions of shape (n,), clipped to [-1, 1]. Returns the applied action."""
        a = np.clip(action, -1, 1)
        w = self.cfg.process_noise * self.rng.standard_normal(self.n)
        self.state = np.clip(physics_step(self.state, a, self.cfg, w), -1e3, 1e3)
        l = self.cfg.lam_s
        self.z = l * self.z + np.sqrt(1 - l * l) * self.rng.standard_normal(self.z.shape)
        return a

    def frame(self) -> np.ndarray:
        return render(self.state, self.field.render(self.z))


# --------------------------------------------------------------------- data
START_SCALE = {"exploratory": np.array([1.0, 0.5, 0.2, 0.5]),
               "controller": np.array([0.3, 0.2, 0.1, 0.2])}


@dataclass
class Dataset:
    """Flat arrays in time order. actions[i] takes states[i] to states[i + 1] when
    both belong to the same episode."""
    frames: np.ndarray      # (T, 3, 64, 64) uint8
    states: np.ndarray      # (T, 4) float32
    actions: np.ndarray     # (T,) float32
    latents: np.ndarray     # (T, M) float32
    episode: np.ndarray     # (T,) int32
    info: dict

    @property
    def dones(self) -> np.ndarray:
        """True on the last stored row of each episode."""
        return np.r_[self.episode[1:] != self.episode[:-1], True]

    def windows(self, H: int) -> np.ndarray:
        """Anchors t such that frames t-1 .. t+H lie in one episode."""
        t = np.arange(1, max(1, len(self.states) - H))
        return t[self.episode[t - 1] == self.episode[t + H]]

    def save(self, path, compress=True) -> int:
        """Write an .npz and return its size in bytes."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")         # never leave a half-written cache
        (np.savez_compressed if compress else np.savez)(
            tmp, frames=self.frames, states=self.states, actions=self.actions, latents=self.latents,
            dones=self.dones, episode_ids=self.episode, metadata=np.array(json.dumps(self.info)))
        tmp.replace(path)
        return path.stat().st_size

    @staticmethod
    def load(path) -> "Dataset":
        with np.load(path, allow_pickle=False) as z:
            d = Dataset(z["frames"], z["states"], z["actions"], z["latents"], z["episode_ids"],
                        json.loads(str(z["metadata"])))
            if not np.array_equal(d.dones, z["dones"]):
                raise ValueError(f"{path}: dones and episode_ids disagree")
        return d


def simulate(cfg: EnvConfig, seed: int, policy="exploratory", n_transitions=None, min_windows=None,
             window_horizon=8, lam_cl=0.95, action_noise=0.2, max_len=100, n_envs=64):
    """States, actions and distractor latents without rendering.

    Give exactly one of n_transitions (stop at that many rows, all episodes kept)
    or min_windows (stop once at least that many windows of window_horizon steps
    exist; episodes too short to hold one are dropped).
    """
    if (n_transitions is None) == (min_windows is None):
        raise ValueError("give exactly one of n_transitions and min_windows")
    rng = np.random.default_rng(seed + 10_000)
    env = VecCartPole(n_envs, cfg, seed)
    K = controller_gain(cfg, lam_cl)[0] if policy == "controller" else None
    start = lambda n: rng.uniform(-1, 1, (n, 4)) * START_SCALE[policy]
    env.reset(start(n_envs))
    need = 1 if min_windows is None else window_horizon + 2      # frames t-1 .. t+H
    S, A, Z, t0 = [], [], [], np.zeros(n_envs, int)
    kept, n_all, len_all, have, clipped, t = [], 0, 0, 0, 0, 0
    goal = n_transitions if min_windows is None else min_windows
    while have < goal:
        s = env.state.copy()
        S.append(s.astype(np.float32)); Z.append(env.z.astype(np.float32))
        raw = rng.uniform(-1, 1, n_envs) if K is None else s @ K + action_noise * rng.standard_normal(n_envs)
        A.append(env.step(raw).astype(np.float32))
        clipped += int((np.abs(raw) > 1).sum()); t += 1
        out = (np.abs(env.state[:, 2]) > THETA_LIMIT) | (np.abs(env.state[:, 0]) > X_LIMIT) | (t - t0 >= max_len)
        idx = np.flatnonzero(out)
        for i in idx:
            n = t - t0[i]
            n_all += 1; len_all += n
            if n >= need and have < goal:
                take = n if min_windows is not None else min(n, goal - have)
                kept.append((i, t0[i], t0[i] + take))
                have += take if min_windows is None else n - need + 1
            t0[i] = t
        if len(idx):
            env.reset(start(len(idx)), idx)
    S, A, Z = np.stack(S), np.stack(A), np.stack(Z)
    cat = lambda X: np.concatenate([X[a:b, i] for i, a, b in kept])
    ep = np.concatenate([np.full(b - a, k, np.int32) for k, (_, a, b) in enumerate(kept)])
    info = dict(policy=policy, seed=seed, env=asdict(cfg), n_rows=len(ep), n_episodes=len(kept),
                min_windows=min_windows, window_horizon=window_horizon if min_windows else None,
                simulated_transitions=int(t * n_envs), simulated_episodes=n_all,
                mean_episode_length=float(len_all / n_all), clipped_action_fraction=clipped / (t * n_envs))
    return cat(S), cat(A), cat(Z), ep, info


def collect(cfg: EnvConfig, n_transitions: int | None = None, seed: int = 0, policy: str = "exploratory",
            chunk=512, **kw) -> Dataset:
    """Simulate episodes, then render only the rows that are kept.

    exploratory: uniform random actions. controller: a = K s + eta, with K placing
    the unstable closed-loop pole at lam_cl and eta ~ N(0, action_noise^2).
    Episodes end at |theta| > 0.45, |x| > 2.4 or max_len steps.
    """
    s, a, z, ep, info = simulate(cfg, seed, policy, n_transitions, **kw)
    field = DistractorField(cfg.distractor_mode, cfg.distractor_contrast)
    frames = np.empty((len(s), 3, SIZE, SIZE), np.uint8)
    for i in range(0, len(s), chunk):
        frames[i:i + chunk] = render(s[i:i + chunk], field.render(z[i:i + chunk]))
    d = Dataset(frames, s, a, z, ep, info)
    info["n_windows"] = {str(H): int(len(d.windows(H))) for H in (1, 8, 12)}
    return d

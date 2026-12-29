"""Frozen-encoder probes, open-loop pole recovery, and latent LQR control."""
from __future__ import annotations

import numpy as np
import torch
from scipy.linalg import solve_discrete_are

from src.envs.distractor_cartpole import (Dataset, EnvConfig, VecCartPole, linearize, true_unstable_pole)
from src.models.world_models import WorldModel, make_obs

STATE_NAMES = ("x", "xdot", "theta", "thetadot")
SUCCESS_NORM = 0.7


@torch.no_grad()
def encode(model: WorldModel, prev: np.ndarray, cur: np.ndarray, batch=512) -> np.ndarray:
    dev = next(model.parameters()).device
    return np.concatenate([
        model.encoder(make_obs(torch.from_numpy(prev[i:i + batch]).to(dev),
                               torch.from_numpy(cur[i:i + batch]).to(dev))).float().cpu().numpy()
        for i in range(0, len(prev), batch)]).astype(np.float64)


# ------------------------------------------------------------- Metric 1
ALPHAS = np.logspace(-3, 6, 19)


def _ridge_path(X, Y):
    """Ridge weights for every alpha, shape (alphas, features, targets)."""
    ev, Q = np.linalg.eigh(X.T @ X)
    QY = Q.T @ (X.T @ Y)
    return np.stack([Q @ (QY / (ev[:, None] + al)) for al in ALPHAS])


def ridge_probe(Xtr, Ytr, Xte, Yte, groups=None, folds=5, standardize=True):
    """Cross-validated ridge probe. Returns (held-out R^2 per target, predictions).

    The penalty is chosen per target with whole episodes held out (groups).
    Frames in an episode are strongly correlated, so the leave-one-frame-out rule
    in sklearn's RidgeCV picks too small a penalty and can give negative R^2.
    """
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    if not standardize:
        sd = 1.0
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    Ytr, Yte = Ytr.reshape(len(Ytr), -1), Yte.reshape(len(Yte), -1)
    groups = np.arange(len(Xtr)) if groups is None else np.unique(groups, return_inverse=True)[1]
    err = 0.0
    for f in range(folds):
        va = groups % folds == f
        m = Ytr[~va].mean(0)
        W = _ridge_path(Xtr[~va], Ytr[~va] - m)
        err = err + np.stack([((Ytr[va] - m - Xtr[va] @ w) ** 2).sum(0) for w in W])
    best = np.argmin(err, axis=0)
    W = _ridge_path(Xtr, Ytr - Ytr.mean(0))[best, :, np.arange(Ytr.shape[1])].T
    pred = Ytr.mean(0) + Xte @ W
    return 1 - ((Yte - pred) ** 2).sum(0) / np.maximum(((Yte - Yte.mean(0)) ** 2).sum(0), 1e-12), pred


def probe_r2(Xtr, Ytr, Xte, Yte, groups=None, folds=5) -> np.ndarray:
    return ridge_probe(Xtr, Ytr, Xte, Yte, groups, folds)[0]


def whitening(Z) -> dict:
    """How close Cov(z) is to the identity. cov_frob_err is 0 for white latents and
    about 1 for collapsed ones; cov_eff_rank is the participation ratio."""
    C = np.cov(Z.T)
    ev = np.clip(np.linalg.eigvalsh(C), 0, None)
    return dict(cov_frob_err=float(np.linalg.norm(C - np.eye(len(C))) / np.sqrt(len(C))),
                cov_eig_min=float(ev[0]), cov_eig_median=float(np.median(ev)), cov_eig_max=float(ev[-1]),
                cov_eff_rank=float(ev.sum() ** 2 / max((ev ** 2).sum(), 1e-300)))


def retention(Z, S, L, train, episode) -> dict:
    te = ~train
    r = probe_r2(Z[train], S[train], Z[te], S[te], episode[train])
    out = {f"r2_{n}": float(v) for n, v in zip(STATE_NAMES, r)}
    out["r2_unstable"] = float(r[2:].mean())
    out["r2_distractor"] = float(probe_r2(Z[train], L[train], Z[te], L[te], episode[train]).mean()) if L.shape[1] else None
    return out


# ------------------------------------------------------------- Metric 2
def predictor_jacobian(model: WorldModel, z_eq: np.ndarray):
    """(A, B) of the learned predictor at (z_eq, a = 0)."""
    dev = next(model.parameters()).device
    z = torch.tensor(z_eq, dtype=torch.float32, device=dev)
    f = lambda z_, a_: model.predictor(z_[None], a_[None])[0]
    A, B = torch.autograd.functional.jacobian(f, (z, torch.zeros(1, device=dev)))
    return A.double().cpu().numpy(), B.double().cpu().numpy()


def whitener(Z, tol=1e-10):
    """T, Tinv with Cov(Z @ T.T) = I on directions above tol times the largest variance."""
    ev, V = np.linalg.eigh(np.atleast_2d(np.cov(Z.T.astype(np.float64))))
    k = ev > tol * ev[-1]
    return V[:, k].T / np.sqrt(ev[k])[:, None], V[:, k] * np.sqrt(ev[k])


def refit_dynamics(Z0, a, Z1, ridge=1e-4):
    """z' = A z + B a + c on frozen latents, fitted by ridge regression.

    The penalty acts in whitened coordinates, relative to unit variance. In raw
    coordinates it would erase the state whenever the encoder keeps it in
    low-variance directions. The intercept is not penalised.
    """
    T, _ = whitener(Z0)
    sa = a.std() + 1e-12
    X = np.column_stack([(Z0 - Z0.mean(0)) @ T.T, (a - a.mean()) / sa]).astype(np.float64)
    W = np.linalg.solve(X.T @ X + ridge * len(X) * np.eye(X.shape[1]), X.T @ (Z1 - Z1.mean(0)))
    return W[:-1].T @ T, W[-1:].T / sa, len(T) == Z0.shape[1]


def pole_error(A, lam_true) -> dict:
    m = float(np.abs(np.linalg.eigvals(A)).max())
    return dict(pole=m, pole_error=abs(m - lam_true))


# ------------------------------------------------------------- Metric 3
def lqr_gain(A, B, Q=None, R=1.0, iters=2000):
    """K with u = -K z. Falls back to a finite-horizon Riccati recursion when the
    DARE has no stabilising solution, e.g. an uncontrollable eigenvalue >= 1."""
    d = A.shape[0]
    Q, R = np.eye(d) if Q is None else Q, np.atleast_2d(R).astype(float)
    gain = lambda P: np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    try:
        K = gain(solve_discrete_are(A, B, Q, R))
        if np.isfinite(K).all():
            return K, "dare"
    except (np.linalg.LinAlgError, ValueError):
        pass
    P, K = Q.copy(), np.zeros((B.shape[1], d))
    for _ in range(iters):
        Kn = gain(P)
        Pn = Q + A.T @ P @ (A - B @ Kn)
        if not np.isfinite(Pn).all() or np.abs(Pn).max() > 1e12:
            break
        done = np.abs(Kn - K).max() < 1e-9
        P, K = (Pn + Pn.T) / 2, Kn
        if done:
            break
    return K, "finite_horizon"


def latent_lqr_gain(A, B, Z, R=1.0):
    """LQR gain in z with Q_z = Cov(z)^{-1}, i.e. Q = I in whitened coordinates.

    With Q = I in raw coordinates, a state that sits in low-variance latent
    directions gets almost no weight and the pole is lost. This choice does not
    depend on latent scale, so models with different scales are comparable.
    There is no
    projection onto a controllable subspace: truncating the Gramian removes weakly
    reachable directions the controller needs (cart position) and loses the pole.
    """
    T, Tinv = whitener(Z)
    K, how = lqr_gain(T @ A @ Tinv, T @ B, R=R)
    return K @ T, how


def run_rollouts(policy, cfg: EnvConfig, n=100, steps=300, seed=0, perturb=0.05, needs_frames=True) -> dict:
    """Closed-loop trials from s0 ~ U(-perturb, perturb)^4.

    policy(prev_frame, frame, state) -> actions (n,). One zero-action step fills
    the frame history.

    lqr_success_rate: ||s|| <= 0.7 after the last step (the Toso & LeCun rule).
    lqr_held_rate: the same, and the pole never fell past horizontal. The plant has
    no friction, so an uncontrolled pole can fall, swing round, and happen to be
    near upright at the last step. The end-state rule counts that as a success.
    """
    rng = np.random.default_rng(seed + 77)
    env = VecCartPole(n, cfg, seed)
    env.reset(rng.uniform(-perturb, perturb, (n, 4)))
    prev = env.frame() if needs_frames else None
    env.step(np.zeros(n))
    inside, fell, clipped = np.zeros(n), np.zeros(n, bool), 0.0
    for _ in range(steps):
        cur = env.frame() if needs_frames else None
        a = np.nan_to_num(policy(prev, cur, env.state), nan=0.0, posinf=1.0, neginf=-1.0)
        clipped += float((np.abs(a) > 1).mean()) / steps
        env.step(a)
        prev = cur
        ok = np.linalg.norm(env.state, axis=1) <= SUCCESS_NORM
        inside += ok
        fell |= np.abs(env.state[:, 2]) > np.pi / 2
    return dict(lqr_success_rate=float(ok.mean()), lqr_held_rate=float((ok & ~fell).mean()), lqr_mfs=float((inside / steps).mean()), clipped_fraction=clipped)


def latent_policy(model, K, z_eq):
    return lambda prev, cur, s: -((encode(model, prev, cur) - z_eq) @ K.T)[:, 0]


def reference_controllers(cfg: EnvConfig, n=100, steps=300, seed=0) -> dict:
    """True-state LQR (ceiling) and zero action (floor) under the same protocol."""
    A, B = linearize(cfg)
    K, _ = lqr_gain(A, B)
    return dict(true_state_lqr=run_rollouts(lambda p, c, s: -(s @ K.T)[:, 0], cfg, n, steps, seed, needs_frames=False),
                zero_action=run_rollouts(lambda p, c, s: np.zeros(len(s)), cfg, n, steps, seed, needs_frames=False))


def equilibrium_latent(model, cfg: EnvConfig, seed=0, n=512) -> np.ndarray:
    """Mean latent of a motionless upright pole over random backgrounds."""
    env = VecCartPole(n, cfg, seed + 555)
    env.reset(np.zeros((n, 4)))
    f0 = env.frame()
    env.step(np.zeros(n))
    env.state[:] = 0
    return encode(model, f0, env.frame()).mean(0)


def evaluate(model: WorldModel, data: Dataset, cfg: EnvConfig, seed=0, n_rollouts=100, steps=300,
             anchor_horizon=8) -> dict:
    """All three metrics. data must be exploratory and unseen during training.

    Whitening is measured on held-out window anchors chosen as in training."""
    lam = true_unstable_pole(cfg)
    t = data.windows(1)
    Z0 = encode(model, data.frames[t - 1], data.frames[t])
    Z1 = encode(model, data.frames[t], data.frames[t + 1])
    ep = data.episode[t]
    train = ep < np.quantile(ep, 0.8)                               # split by episode
    m1 = retention(Z0, data.states[t], data.latents[t], train, ep)
    z_eq = equilibrium_latent(model, cfg, seed)
    A_p, B_p = predictor_jacobian(model, z_eq)
    A_r, B_r, full_rank = refit_dynamics(Z0, data.actions[t], Z1)
    m2 = dict(lam_u_true=lam, learned_predictor=pole_error(A_p, lam),
              refit=dict(pole_error(A_r, lam), full_rank=full_rank, n_samples=len(t)))
    m3 = {}
    for name, A, B in (("learned_predictor", A_p, B_p), ("refit", A_r, B_r)):
        K, solver = latent_lqr_gain(A, B, Z0)
        m3[name] = dict(run_rollouts(latent_policy(model, K, z_eq), cfg, n_rollouts, steps, seed), solver=solver)
    m3["references"] = reference_controllers(cfg, n_rollouts, steps, seed)
    white = whitening(Z0[np.isin(t, data.windows(anchor_horizon))])
    return dict(whitening=white, encoder_retention=m1, pole_recovery=m2, latent_lqr=m3)

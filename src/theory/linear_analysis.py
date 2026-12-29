"""Exact linear-Gaussian analysis for horizon-dependent mode selection.

Setting
-------
Independent scalar modes x_{t+1} = lam x_t + b a_t + eps_t, observed as
o_t = x_t + v_t. The mode's variance at the window anchor is P, so the anchor
observation has variance P + so2. Actions are inputs to every predictor.

Definitions (per mode, average over rollout steps h = 1..H)
  Gain_obs(H): drop in observation-space prediction error from encoding the mode
               = mean_h lam^{2h} P^2 / (P + so2).
  Cost_lat(H): latent prediction error of a coordinate that carries the mode and
               is scaled to unit variance *at the anchor*, using the best linear
               predictor of z_{t+h} given (z_t, actions)
               = mean_h Var(o_{t+h} | o_t, actions) / (P + so2).

Why comparing modes one at a time is enough. Let P_ be a rank-d projector in
anchor-whitened coordinates, V_h the whitened covariance of the target given the
actions and A_h the whitened cross-covariance, both diagonal here. The loss is
  sum_h tr(P_ V_h) - ||P_ A_h P_||_F^2  >=  sum_h tr(P_ (V_h - A_h^2)),
because ||P_ A P_||_F <= ||A P_||_F. The right side is minimised by the d
cheapest modes, and those modes attain equality. Observation-space prediction
is reduced-rank regression, whose optimum is the d modes of largest gain.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq, minimize_scalar


@dataclass(frozen=True)
class Mode:
    lam: float
    sig2: float          # process-noise variance
    P: float             # state variance at the window anchor
    so2: float           # observation-noise variance
    b: float = 0.0
    va: float = 0.0      # exploratory action variance

    @staticmethod
    def stationary(lam, P, so2):
        return Mode(lam, P * (1 - lam ** 2), P, so2)


def geom(lam, h):
    """sum_{j<h} lam^{2j}, vectorised in h."""
    h = np.asarray(h, float)
    r = lam ** 2
    return h if abs(r - 1) < 1e-14 else (r ** h - 1) / (r - 1)


def _hs(H):
    return np.arange(1, H + 1)


# --------------------------------------------------------------- Theorem 1
def gain_obs(m: Mode, H: int) -> float:
    return float(np.mean(m.lam ** (2.0 * _hs(H))) * m.P ** 2 / (m.P + m.so2))


def cost_lat_steps(m: Mode, H: int) -> np.ndarray:
    h = _hs(H)
    S = m.P + m.so2
    post = m.P * m.so2 / S
    return (m.lam ** (2.0 * h) * post + m.sig2 * geom(m.lam, h) + m.so2) / S


def cost_lat(m: Mode, H: int, gamma: float | None = None) -> float:
    w = np.ones(H) if gamma is None else gamma ** (_hs(H) - 1.0)
    return float(np.sum(w * cost_lat_steps(m, H)) / w.sum())


def cost_lat_pooled(m: Mode, H: int) -> float:
    """Same error, but unit variance is enforced on the pool of all H+1 frames."""
    h = np.arange(0, H + 1)
    V = m.lam ** (2.0 * h) * m.P + (m.sig2 + m.b ** 2 * m.va) * geom(m.lam, h) + m.so2
    return cost_lat(m, H) * (m.P + m.so2) / float(V.mean())


def cost_lat_per_step(m: Mode, H: int) -> float:
    """Same error, with unit variance enforced separately at every step h.

    In this unbounded model it behaves like the pooled version, not like
    Theorem 1. The three scopes agree when the marginal variance does not change
    with h (bounded or stationary data)."""
    h = _hs(H)
    V = m.lam ** (2.0 * h) * m.P + (m.sig2 + m.b ** 2 * m.va) * geom(m.lam, h) + m.so2
    return float(np.mean(cost_lat_steps(m, H) * (m.P + m.so2) / V))


def pooled_cost_limit(m: Mode) -> float:
    """H -> infinity limit of cost_lat_pooled for |lam| > 1."""
    r = m.lam ** 2 - 1
    err = m.P * m.so2 / (m.P + m.so2) + m.sig2 / r
    return err / (m.P + (m.sig2 + m.b ** 2 * m.va) / r)


def first_crossover(f_u, f_s, H_max=60):
    """Smallest integer H with f_u(H) > f_s(H); None if there is none <= H_max."""
    for H in range(1, H_max + 1):
        if f_u(H) > f_s(H):
            return H
    return None


# ---------------------------------------------------- EP-IDM and discounting
def _endpoint_action_stats(m: Mode, H: int):
    """Cov of (o_t, o_{t+H}) and its cross-covariance with a_t..a_{t+H-1}."""
    lH = m.lam ** H
    S = float(geom(m.lam, H))
    C = np.array([[m.P + m.so2, lH * m.P],
                  [lH * m.P, lH ** 2 * m.P + (m.sig2 + m.b ** 2 * m.va) * S + m.so2]])
    X = np.zeros((2, H))
    X[1] = m.b * m.va * m.lam ** (H - 1.0 - np.arange(H))
    return C, X


def idm_gain(m: Mode, H: int) -> float:
    """Drop in (1/H) sum_j (a_j - ahat_j)^2 from endpoints (z_t, z_{t+H})."""
    C, X = _endpoint_action_stats(m, H)
    return float(np.sum(X * np.linalg.solve(C, X)) / H)


def lambda_idm_star(u: Mode, s: Mode, H: int) -> float:
    """EP-IDM weight at which a dedicated coordinate for u ties with one for s."""
    return max(0.0, cost_lat(u, H) - cost_lat(s, H)) / idm_gain(u, H)


def mixture_objective(u: Mode, s: Mode, H: int, lam_idm: float, c2) -> np.ndarray:
    """Cost of one unit-variance coordinate sqrt(c2) u~ + sqrt(1-c2) s~."""
    c2 = np.atleast_1d(np.asarray(c2, float))
    h = _hs(H)
    Su, Ss = u.P + u.so2, s.P + s.so2
    Au, As = u.lam ** (1.0 * h) * u.P / Su, s.lam ** (1.0 * h) * s.P / Ss
    Vu = cost_lat_steps(u, H) + Au ** 2
    Vs = cost_lat_steps(s, H) + As ** 2
    c = c2[:, None]
    pred = (c * Vu + (1 - c) * Vs - (c * Au + (1 - c) * As) ** 2).mean(1)
    Cu, Xu = _endpoint_action_stats(u, H)
    Cs, _ = _endpoint_action_stats(s, H)
    C = c2[:, None, None] * Cu / Su + (1 - c2)[:, None, None] * Cs / Ss
    X = np.sqrt(c2)[:, None, None] * Xu / np.sqrt(Su)
    return pred - lam_idm * np.sum(X * np.linalg.solve(C, X), axis=(1, 2)) / H


def optimal_mixture(u, s, H, lam_idm) -> float:
    """Squared weight on u of the best single coordinate (dense log+linear grid)."""
    g = np.unique(np.concatenate([[0.0], np.logspace(-10, 0, 4001), np.linspace(0, 1, 4001)]))
    return float(g[np.argmin(mixture_objective(u, s, H, lam_idm, g))])


def discounted_limits(u: Mode, s: Mode, gamma: float):
    """H -> infinity limits of Cost_lat,gamma. inf for u when gamma lam_u^2 >= 1."""
    def lim(m):
        S, r = m.P + m.so2, gamma * m.lam ** 2
        if r >= 1:
            return float("inf")
        post = m.P * m.so2 / S
        return ((1 - gamma) * m.lam ** 2 / (1 - r) * post + m.sig2 / (1 - r) + m.so2) / S
    return lim(u), lim(s)


def discount_threshold(u: Mode, s: Mode) -> float:
    """gamma* such that Cost_gamma(u;H) < Cost_gamma(s;H) for every H iff
    gamma <= gamma*, given Cost(u;1) < Cost(s;1). Always gamma* < lam_u^-2.

    Proof. Let d_h = c_u(h) - c_s(h). c_u is convex and c_s concave in h, so d is
    convex; d_1 < 0 and d_h -> inf, so d changes sign once, from - to +. Hence
    D_H = sum_{h<=H} gamma^{h-1} d_h falls and then rises towards D_inf, and
    D_H < 0 for every H iff D_inf <= 0. As a power series in gamma, D_inf has
    coefficients with one sign change, so it has one positive root (Descartes).
    D_inf -> +inf as gamma -> lam_u^-2, so the root is below lam_u^-2.
    """
    if cost_lat(u, 1) >= cost_lat(s, 1):
        return 0.0
    f = lambda g: np.subtract(*discounted_limits(u, s, g))
    return float(brentq(f, 0.0, u.lam ** -2 * (1 - 1e-9), xtol=1e-14))


def discount_threshold_noiseless(u: Mode, s: Mode) -> float:
    """Closed form of discount_threshold for zero observation noise."""
    r, q = u.sig2 / u.P, 1 - s.lam ** 2
    return (q - r) / (q * u.lam ** 2 - r * s.lam ** 2)


# --------------------------------------------------------------- Theorem 2
def closed_loop_maps(lam, b, K, P0, sig2, veta, so2, H):
    """Rows: o_0..o_H and a_0..a_{H-1} as linear maps of unit-variance sources
    (x_0, eta_0.., eps_0.., v_0..v_H)."""
    n = 1 + 2 * H + H + 1
    x = np.zeros((H + 1, n)); a = np.zeros((H, n))
    x[0, 0] = np.sqrt(P0)
    for t in range(H):
        a[t] = K * x[t]; a[t, 1 + t] += np.sqrt(veta)
        x[t + 1] = lam * x[t] + b * a[t]; x[t + 1, 1 + H + t] += np.sqrt(sig2)
    o = x.copy()
    o[np.arange(H + 1), 1 + 2 * H + np.arange(H + 1)] += np.sqrt(so2)
    return o, a


def rollout_nmse(o, a, az, bz=None):
    """Normalised MSE of zhat_{h} = az zhat_{h-1} + bz a_{h-1}, zhat_0 = o_0.

    o and a are coefficient maps (exact) or the factor from mc_closed_loop. bz=None uses the least-squares bz. Returns (nmse, bz).
    """
    H = len(a)
    base, act = o[0].copy(), np.zeros_like(o[0])
    R, F = [], []
    for h in range(H):
        base, act = az * base, az * act + a[h]
        R.append(o[h + 1] - base); F.append(act)
    R, F = np.array(R), np.array(F)
    if bz is None:
        bz = float((R * F).sum() / (F * F).sum())
    return float(((R - bz * F) ** 2).sum() / H / (o[0] ** 2).sum()), bz


def best_rollout_pole(o, a, lo=-1.0, hi=1.6):
    """Global minimiser over (az, bz): dense grid on az, then bounded refinement."""
    grid = np.linspace(lo, hi, 261)
    v = [rollout_nmse(o, a, g)[0] for g in grid]
    g, st = grid[int(np.argmin(v))], grid[1] - grid[0]
    r = minimize_scalar(lambda q: rollout_nmse(o, a, q)[0], bounds=(g - st, g + st),
                        method="bounded", options={"xatol": 1e-10})
    nmse, bz = rollout_nmse(o, a, r.x)
    return float(r.x), bz, nmse


def direct_multistep_nmse(o, a):
    """Best separate linear regression of each o_h on (o_0, a_0..a_{h-1})."""
    tot = 0.0
    for h in range(1, len(a) + 1):
        Z = np.vstack([o[:1], a[:h]])
        coef = np.linalg.lstsq(Z.T, o[h], rcond=None)[0]
        tot += ((o[h] - coef @ Z) ** 2).sum()
    return float(tot / len(a) / (o[0] ** 2).sum())


def theorem2_row(lam_cl, lam_u, b, sig2, so2, veta, H, lam_s, Ps):
    K = (lam_cl - lam_u) / b
    P = (b ** 2 * veta + sig2) / (1 - lam_cl ** 2)
    o, a = closed_loop_maps(lam_u, b, K, P, sig2, veta, so2, H)
    az, bz, nm = best_rollout_pole(o, a)
    return dict(lam_cl=lam_cl, K=K, P_u=P,
                nmse_faithful=rollout_nmse(o, a, lam_u, b)[0],
                nmse_learned=nm, pole_learned=az, b_learned=bz,
                nmse_direct_multistep=direct_multistep_nmse(o, a),
                nmse_stable_distractor=cost_lat(Mode.stationary(lam_s, Ps, so2), H))


# ------------------------------------------------------ encoder decoupling
def encoder_descent(u: Mode, s: Mode, H: int, runs, steps=800, lr=0.03):
    """Gradient descent on (phi, az, bz) for a one-coordinate whitened encoder
    z = sin(phi) u~ + cos(phi) s~ and a rolled-out predictor, population loss.

    runs is a list of (decouple, phi0); all runs are optimised in one batch.
    decouple=True stops encoder gradients for every h > 1 (anchor and target);
    the predictor still trains on all h. Returns [(sin^2 phi, az), ...].
    """
    import torch
    T = lambda v: torch.tensor(np.asarray(v), dtype=torch.float64)
    ou, au = closed_loop_maps(u.lam, u.b, 0.0, u.P, u.sig2, u.va, u.so2, H)
    os_, _ = closed_loop_maps(s.lam, 0.0, 0.0, s.P, s.sig2, 0.0, s.so2, H)
    U = T(np.hstack([ou, 0 * os_]) / np.sqrt(u.P + u.so2))
    X = T(np.hstack([0 * ou, os_]) / np.sqrt(s.P + s.so2))
    A = T(np.hstack([au, 0 * au]))
    dec = torch.tensor([bool(r[0]) for r in runs])[:, None]
    phi = T([[float(r[1])] for r in runs]).requires_grad_()
    # neutral start for the predictor: the stable mode's pole, no action effect
    az = torch.full_like(phi, s.lam).requires_grad_()
    bz = torch.zeros_like(phi).requires_grad_()
    params = [phi, az, bz]
    # closed form of the rollout: zhat_h = az^h z_0 + bz sum_{j<h} az^{h-1-j} a_j
    hs = torch.arange(1, H + 1, dtype=torch.float64)[:, None]
    lag = hs - 1 - torch.arange(H, dtype=torch.float64)
    tri = (lag >= 0).double(); lag = lag.clamp_min(0)
    opt = torch.optim.Adam(params, lr=lr)
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)            # tiny tensors: threading only adds overhead
    try:
        for i in range(steps):
            opt.param_groups[0]["lr"] = lr * (1 - i / steps) + 1e-4
            fr = torch.where(dec, phi.detach(), phi)     # encoder used for h > 1
            enc = lambda p: torch.sin(p)[..., None] * U + torch.cos(p)[..., None] * X
            full, rest = enc(phi), enc(fr)               # (runs, H + 1, sources)
            k = az[..., None]
            act = bz[..., None] * ((k ** lag * tri) @ A)
            err = rest[:, 1:] - k ** hs * rest[:, :1] - act
            err1 = full[:, 1] - az * full[:, 0] - act[:, 0]
            loss = (err[:, 1:] ** 2).sum((1, 2)) + (err1 ** 2).sum(1)
            opt.zero_grad(); (loss / H).sum().backward()
            with torch.no_grad():       # per-run gradient clipping
                n = torch.sqrt(sum(q.grad ** 2 for q in params)).clamp_min(1.0)
                for q in params:
                    q.grad /= n
            opt.step()
    finally:
        torch.set_num_threads(n_threads)
    w = torch.sin(phi.detach()) ** 2
    return list(zip(w[:, 0].tolist(), az.detach()[:, 0].tolist()))


# ------------------------------------------------------------- Monte Carlo
def mc_mode_selection(u: Mode, s: Mode, M: int, d: int, H: int, N: int, seed: int,
                      n_noise: int = 0, chunk=10000):
    """Simulate the full system and re-estimate everything from samples.

    Coordinate 0 is the unstable mode, 1..M are distractors, then n_noise
    channels of pure observation noise. Nothing about independence or axis
    alignment is given to the selection step: it uses full sample covariances.
    Returns per-H gains, costs and the retained fraction of the unstable axis.
    """
    rng = np.random.default_rng(seed)
    p = 1 + M + n_noise
    lam = np.r_[u.lam, np.full(M, s.lam), np.zeros(n_noise)]
    sp = np.sqrt(np.r_[u.sig2, np.full(M, s.sig2), np.zeros(n_noise)])
    P0 = np.sqrt(np.r_[u.P, np.full(M, s.P), np.zeros(n_noise)])
    so = np.sqrt(np.r_[u.so2, np.full(M, s.so2), np.full(n_noise, u.so2)])
    G = np.zeros((p + H, p + H)); C = np.zeros((H, p + H, p)); V = np.zeros((H, p, p))
    done = 0
    while done < N:
        n = min(chunk, N - done)
        a = rng.standard_normal((n, H)) * np.sqrt(u.va)
        x = rng.standard_normal((n, p)) * P0
        Z = np.hstack([x + rng.standard_normal((n, p)) * so, a])
        G += Z.T @ Z
        for h in range(H):
            x = lam * x + rng.standard_normal((n, p)) * sp
            x[:, 0] += u.b * a[:, h]
            o = x + rng.standard_normal((n, p)) * so
            C[h] += Z.T @ o; V[h] += o.T @ o
        done += n
    G, C, V = G / N, C / N, V / N
    # partial out the actions (inputs known to the predictor)
    Gaa, Goa = G[p:, p:], G[:p, p:]
    J = np.linalg.solve(Gaa, np.eye(H))
    S0 = G[:p, :p]
    ev, Q = np.linalg.eigh(S0)
    W = (Q / np.sqrt(ev)) @ Q.T
    cost_axis, gain_axis = np.zeros((H, p)), np.zeros((H, p))
    cumC, cumG = np.zeros((p, p)), np.zeros((p, p))
    out = []
    dg = np.diag(S0)
    for h in range(H):
        Ca = C[h][p:]
        X = C[h][:p] - Goa @ J @ Ca            # cov(o_0, o_h | actions)
        Vh = V[h] - Ca.T @ J @ Ca
        gain_axis[h] = np.diag(X) ** 2 / dg
        cost_axis[h] = (np.diag(Vh) - np.diag(X) ** 2 / dg) / dg
        Aw = W @ X @ W
        cumC += W @ Vh @ W - Aw.T @ Aw
        # Aw maps target to anchor in rows: explained variance uses unwhitened targets
        XW = W @ X
        cumG += XW @ XW.T
        k = min(d, p)
        low = np.linalg.eigh(cumC)[1][:, :k]
        top = np.linalg.eigh(cumG)[1][:, -k:]
        Hh = h + 1
        rec = dict(H=Hh, gain_u=gain_axis[:Hh, 0].mean(), cost_u=cost_axis[:Hh, 0].mean(),
                   retained_u_latent=float((low[0] ** 2).sum()),
                   retained_u_obs=float((top[0] ** 2).sum()))
        if M:
            rec["gain_s"] = gain_axis[:Hh, 1:1 + M].mean()
            rec["cost_s"] = cost_axis[:Hh, 1:1 + M].mean()
        out.append({k_: float(v) for k_, v in rec.items()})
    return out


def mc_idm_gain(m: Mode, H: int, N: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((N, H)) * np.sqrt(m.va)
    x = rng.standard_normal(N) * np.sqrt(m.P)
    o0 = x + rng.standard_normal(N) * np.sqrt(m.so2)
    for h in range(H):
        x = m.lam * x + m.b * a[:, h] + rng.standard_normal(N) * np.sqrt(m.sig2)
    Z = np.stack([o0, x + rng.standard_normal(N) * np.sqrt(m.so2)], 1)
    res = a - Z @ np.linalg.lstsq(Z, a, rcond=None)[0]
    return float(((a ** 2).sum() - (res ** 2).sum()) / N / H)


def mc_closed_loop(lam, b, K, P0, sig2, veta, so2, H, N, seed):
    """Simulate N trajectories and return (o, a) as the Cholesky factor of their
    sample second-moment matrix. Every least-squares quantity computed from the
    factor equals the one computed from the raw samples."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(N) * np.sqrt(P0)
    O = [x + rng.standard_normal(N) * np.sqrt(so2)]; A = []
    for _ in range(H):
        A.append(K * x + rng.standard_normal(N) * np.sqrt(veta))
        x = lam * x + b * A[-1] + rng.standard_normal(N) * np.sqrt(sig2)
        O.append(x + rng.standard_normal(N) * np.sqrt(so2))
    S = np.array(O + A)
    L = np.linalg.cholesky(S @ S.T / N)
    return L[:H + 1], L[H + 1:]


def mc_cost_steps(m: Mode, H: int, N: int, seed: int) -> np.ndarray:
    """Per-step normalised prediction error, re-estimated by regression."""
    o, a = mc_closed_loop(m.lam, m.b, 0.0, m.P, m.sig2, m.va or 1.0, m.so2, H, N, seed)
    out = []
    for h in range(1, H + 1):
        Z = np.vstack([o[:1], a[:h]])
        r = o[h] - np.linalg.lstsq(Z.T, o[h], rcond=None)[0] @ Z
        out.append((r ** 2).sum() / (o[0] ** 2).sum())
    return np.array(out)


def mc_bounded_buffer(m: Mode, s: Mode, H: int, N: int, seed: int, T=70) -> dict:
    """Theorem 1 costs when data come from a bounded buffer with resets.

    x restarts uniformly on [-B, B] whenever |x| > B, with B = sqrt(3 P). Only
    windows of H steps inside one episode are kept, as in the CartPole buffer.
    Reports the crossover against the exact distractor cost for two predictors
    (one rolled-out (az, bz), or a separate regression per step) and for the
    three whitening scopes.
    """
    rng = np.random.default_rng(seed)
    B = np.sqrt(3 * m.P)
    x, ep = rng.uniform(-B, B, N), np.zeros(N, np.int32)
    X, A, E = [], [], []
    for _ in range(T):
        a = np.sqrt(m.va) * rng.standard_normal(N)
        X.append(x); A.append(a); E.append(ep)
        x = m.lam * x + m.b * a + np.sqrt(m.sig2) * rng.standard_normal(N)
        out = np.abs(x) > B
        x, ep = np.where(out, rng.uniform(-B, B, N), x), ep + out
    X, A, E = np.array(X), np.array(A), np.array(E)
    O = X + np.sqrt(m.so2) * rng.standard_normal(X.shape)
    rows = []
    for t in range(20, T - H, 2):
        k = E[t] == E[t + H]
        rows.append(np.vstack([O[t:t + H + 1, k], A[t:t + H, k]]))
    W = np.hstack(rows)
    n = W.shape[1]
    W = W - W.mean(1, keepdims=True)
    F = np.linalg.cholesky(W @ W.T / n)
    o, a = F[:H + 1], F[H + 1:]
    V = (o ** 2).sum(1)
    cs = [cost_lat(s, h) for h in range(1, H + 1)]
    out = dict(n_windows=n, bound=float(B), start_variance=float(V[0]), end_variance=float(V[-1]))
    for name in ("rolled_out", "separate_per_step"):
        costs = {k: [] for k in ("first_frame", "per_step", "pooled")}
        for h_ in range(1, H + 1):
            if name == "rolled_out":
                az, bz, _ = best_rollout_pole(o[:h_ + 1], a[:h_])
                z, e = o[0], []
                for j in range(h_):
                    z = az * z + bz * a[j]
                    e.append(((o[j + 1] - z) ** 2).sum())
            else:
                e = []
                for j in range(1, h_ + 1):
                    Z = np.vstack([o[:1], a[:j]])
                    e.append(((o[j] - np.linalg.lstsq(Z.T, o[j], rcond=None)[0] @ Z) ** 2).sum())
            e = np.array(e)
            costs["first_frame"].append(float(e.mean() / V[0]))
            costs["per_step"].append(float((e / V[1:h_ + 1]).mean()))
            costs["pooled"].append(float(e.mean() / V[:h_ + 1].mean()))
        out[name] = {k: dict(crossover=next((i + 1 for i in range(H) if c[i] > cs[i]), None),
                             cost_H1=c[0], cost_Hmax=c[-1]) for k, c in costs.items()}
    return out


def pole_bias_sweep(lam_cls, lam_u=1.25, b=1.0, sig2=.01, so2=.0025, veta=.25, H=12):
    """Learned pole against closed-loop pole, and the closed-loop pole at which it crosses 1."""
    def pole(lc):
        o, a = closed_loop_maps(lam_u, b, (lc - lam_u) / b, (b * b * veta + sig2) / (1 - lc ** 2), sig2, veta, so2, H)
        return best_rollout_pole(o, a)[0]
    return [pole(c) for c in lam_cls], float(brentq(lambda c: pole(c) - 1, 0.5, 0.95, xtol=1e-6))


def default_modes(P_u=0.1225, P_s=1.0, b_u=1.0, var_a=0.25,
                  lam_u=1.25, sigma_u=0.08, lam_s=0.85, sigma_obs=0.02):
    """lam, sigma_u and sigma_obs come from the brief. P_u, P_s, b_u and var_a were
    not specified there; these defaults are choices, swept in verify_theory.py."""
    return (Mode(lam_u, sigma_u ** 2, P_u, sigma_obs ** 2, b_u, var_a),
            Mode.stationary(lam_s, P_s, sigma_obs ** 2))

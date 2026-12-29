"""Does Theorem 1 predict a crossover in the CartPole buffer itself? No training.

Uses exact state coordinates from the exploratory buffer: the unstable eigen-mode
of the linearised cart-pole, and theta alone. For each horizon H it fits one scalar
predictor z' = a z + b u, rolled out over the window as in the model, and scales the
mean error over h = 1..H by the variance each whitening scope fixes to one. The
distractor's cost is 1 - lam_s^(2h), averaged. An encoder adds its own error on top.

gain_u is the variance of the coordinate at steps 1..H explained by its value at the
anchor, relative to the anchor variance. gain_s is the same for a distractor. In
obs_pred, u beats s once gain_u / gain_s exceeds the ratio of their pixel energies.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.envs.distractor_cartpole import EnvConfig, linearize, simulate, true_unstable_pole
from src.theory.linear_analysis import best_rollout_pole, rollout_nmse

HS = (1, 2, 4, 6, 8, 10, 12)
SCOPES = ("first_frame", "per_step", "pooled")


def factor(q, a, ep, H):
    """Cholesky factor of the second moments of (q_t..q_{t+H}, a_t..a_{t+H-1})."""
    t = np.arange(1, len(q) - H)
    t = t[ep[t - 1] == ep[t + H]]
    W = np.stack([q[t + h] for h in range(H + 1)] + [a[t + h] for h in range(H)]).astype(np.float64)
    W -= W.mean(1, keepdims=True)
    F = np.linalg.cholesky(W @ W.T / len(t) + 1e-14 * np.eye(len(W)))
    return F[:H + 1], F[H + 1:], len(t)


def costs(o, a, H):
    az, bz, _ = best_rollout_pole(o[:H + 1], a[:H], -0.5, 1.8)
    z, err = o[0], []
    for h in range(H):
        z = az * z + bz * a[h]
        err.append(((o[h + 1] - z) ** 2).sum())
    err, V = np.array(err), (o[:H + 1] ** 2).sum(1)
    gain = []
    for h in range(1, H + 1):                       # partial out the actions
        Q = np.linalg.qr(a[:h].T)[0]
        r = lambda v: v - Q @ (Q.T @ v)
        x, y = r(o[0]), r(o[h])
        gain.append((x @ y) ** 2 / (x @ x))
    return dict(first_frame=err.mean() / V[0], per_step=(err / V[1:]).mean(), pooled=err.mean() / V.mean(),
                pole=az, gain_u=np.mean(gain) / V[0])


def one(args):
    noise, skip, room, seed, n = args
    cfg = EnvConfig(distractor_mode="none", process_noise=noise, frame_skip=skip)
    s, a, _, ep, info = simulate(cfg, seed, min_windows=n, window_horizon=room, n_envs=256)
    w, V = np.linalg.eig(linearize(cfg)[0].T)
    coords = dict(unstable_mode=s @ V[:, np.argmax(np.abs(w))].real, theta=s[:, 2])
    l2 = cfg.lam_s ** 2
    out = dict(process_noise=noise, frame_skip=skip, window_room=room, seed=seed, lam_u=true_unstable_pole(cfg), coords={})
    for name, q in coords.items():
        o, act, out["n_windows"] = factor(q, a, ep, room)
        rows = []
        for H in range(1, room + 1):
            g = float(np.mean(l2 ** np.arange(1, H + 1)))
            rows.append(dict(H=H, cost_s=1 - g, gain_s=g, **{k: float(v) for k, v in costs(o, act, H).items()}))
        cross = {k: next((r["H"] for r in rows if r[k] > r["cost_s"]), None) for k in SCOPES}
        out["coords"][name] = dict(rows=rows, crossover=cross)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--process-noise", type=float, nargs="+", default=[0.10])
    p.add_argument("--frame-skip", type=int, nargs="+", default=[3])
    p.add_argument("--windows", type=int, default=15000)
    p.add_argument("--out", default=str(ROOT / "results/predictability_summary.json"))
    a = p.parse_args()
    jobs = [(n, k, room, seed, a.windows) for k in a.frame_skip for n in a.process_noise for room in (12, 8) for seed in (0, 1)]
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(one, jobs))
    Path(a.out).write_text(json.dumps(res, indent=1))
    for r in res:
        print("\nnoise %.2f  frame_skip %d  lam_u %.3f  windows with room for %d steps: %d  seed %d" % (
            r["process_noise"], r["frame_skip"], r["lam_u"], r["window_room"], r["n_windows"], r["seed"]))
        for name, c in r["coords"].items():
            print(f"  {name}: crossover {c['crossover']}")
            if r["seed"] == 0:
                print("    " + "".join(f"{k:>12}" for k in ("H", "cost_s", *SCOPES, "pole", "gain_u", "gain_s")))
                for q in c["rows"]:
                    if q["H"] in HS:
                        print("    " + "".join(f"{q[k]:>12.4g}" for k in ("H", "cost_s", *SCOPES, "pole", "gain_u", "gain_s")))

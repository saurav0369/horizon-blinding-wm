"""Is the CartPole visible, and is the background still high rank? No training.

(a) share of frame-to-frame pixel energy caused by the cart and pole: energy with
    only the state advanced, divided by that plus energy with only the background
    advanced.
(b) held-out R^2, over all windows and over those with |x| <= 1.5 m, of a ridge probe from raw 9-channel pixels to the state.
(c) how many distractor latents a linear probe on raw pixels recovers, and the
    lag-1 correlation of the decoded values (0.94 in the simulator).
Writes results/visual_check.json.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

from src.envs.distractor_cartpole import DistractorField, EnvConfig, collect, render
from src.eval.probes_and_lqr import ridge_probe


def motion_share(d, cfg, n=1000):
    t = d.windows(1)[:n]
    F = DistractorField(cfg.distractor_mode, cfg.distractor_contrast)
    b0, b1, s0, s1 = F.render(d.latents[t]), F.render(d.latents[t + 1]), d.states[t], d.states[t + 1]
    f = lambda s, b: render(s, b).astype(np.float32)
    base = f(s0, b0)
    fg, bg = ((f(s1, b0) - base) ** 2).mean(), ((f(s0, b1) - base) ** 2).mean()
    return float(fg / (fg + bg))


def _pool(x, k=4):
    n, c = x.shape[:2]
    return x.reshape(n, c, 64 // k, k, 64 // k, k).mean((3, 5), dtype=np.float32).reshape(n, -1)


def linear_pixels(f):
    return _pool(f.astype(np.float32) / 255)


def pixel_probe(d, target, n_max=12000, x_max=np.inf):
    """Ridge from 4x4-averaged raw pixels of frames t-1 and t. The difference channel is a linear
    combination of the two. Returns R^2 per target and the decoded lag-1 correlation."""
    t = d.windows(1)[:n_max]
    t = t[np.abs(d.states[t, 0]) <= x_max]
    ep, Y = d.episode[t], target[t]
    part = lambda i: np.concatenate([linear_pixels(d.frames[j]) for j in np.array_split(i, 12)])
    X = np.hstack([part(t - 1), part(t)]).astype(np.float64)
    tr = ep < np.quantile(ep, 0.8)
    r, P = ridge_probe(X[tr], Y[tr], X[~tr], Y[~tr], groups=ep[tr], folds=2, standardize=False)
    te, e = t[~tr], ep[~tr]
    j = np.flatnonzero((np.diff(te) == 1) & (e[1:] == e[:-1]))
    P = P - P.mean(0)
    return r, (P[j] * P[j + 1]).sum(0) / (P[j] ** 2).sum(0)


# Under 1% of windows have the cart further out. A linear probe extrapolates there, and
# one such episode in the held-out set can carry half of the squared error.
X_CENTRAL = 1.5


def check(args, n=15600):
    cfg, seed = args
    d = collect(cfg, n, seed)
    named = lambda m: dict(zip(("x", "xdot", "theta", "thetadot"), map(float, pixel_probe(d, d.states, x_max=m)[0])))
    out = dict(seed=seed, distractor_mode=cfg.distractor_mode, contrast=cfg.distractor_contrast, frame_skip=cfg.frame_skip,
               foreground_motion_share=motion_share(d, cfg) if d.latents.shape[1] else 1.0,
               saturated_pixel_fraction=float((d.frames[:500] == 0).mean()),
               fraction_beyond_x_central=float((np.abs(d.states[d.windows(1), 0]) > X_CENTRAL).mean()),
               r2_central=named(X_CENTRAL), r2_all=named(np.inf))
    if d.latents.shape[1]:
        r, rho = pixel_probe(d, d.latents)
        ok = r > 0.5
        out.update(n_latents=len(r), n_latents_r2_above_0_5=int(ok.sum()), n_latents_r2_above_0_9=int((r > 0.9).sum()),
                   decoded_lag1_correlation=float(np.median(rho[ok])))
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--distractor-contrast", type=float, nargs="+", default=[0.35])
    a.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = a.parse_args()
    cfgs = [(EnvConfig(distractor_mode="high", distractor_contrast=c), s) for c in a.distractor_contrast for s in a.seeds]
    cfgs += [(EnvConfig(distractor_mode=m), 0) for m in ("low", "none")]
    with ProcessPoolExecutor(4) as ex:
        rows = list(ex.map(check, cfgs))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/visual_check.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print({k: ({n: round(x, 3) for n, x in v.items()} if isinstance(v, dict) else round(v, 3) if isinstance(v, float) else v)
               for k, v in r.items()})

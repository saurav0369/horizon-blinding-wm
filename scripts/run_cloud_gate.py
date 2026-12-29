"""Resumable runner for the calibration and the Wave 1 gate.

Each run is its own process and writes one JSON when it finishes, so a session that
dies loses at most the run in progress. Runs whose JSON exists are skipped.

  calib: seed 0, H = 1 and 12. obs_pred, and jepa_sigreg at each candidate weight.
  gate:  H = 1 and 12, every seed at the chosen weight, plus a one-seed d = 192 check.
         --include-mid-horizon adds H = 8.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WHITE = 0.35


def cost(mode, H, dim=64):
    """Relative cost per training step. Linear in H through the Wave 0.5 laptop runs at H = 1 and 8."""
    lo, hi = (35, 134) if mode == "obs_pred" else (30, 54)
    return (lo + (hi - lo) * (H - 1) / 7) * (1.1 if dim > 64 else 1.0)


def job(mode, H, seed, weight=None, dim=64):
    name = f"{mode}_H{H}_d{dim}_s{seed}" + ("" if weight is None else f"_w{weight:g}")
    return dict(name=name, mode=mode, H=H, seed=seed, weight=weight, dim=dim, cost=cost(mode, H, dim))


def jobs_for(stage, horizons, seeds, weights):
    if stage == "calib":
        return [job("obs_pred", H, 0) for H in horizons] + [job("jepa_sigreg", H, 0, w) for w in weights for H in horizons]
    w = weights[0]
    pair = lambda s, d: [j for H in horizons for j in (job("obs_pred", H, s, dim=d), job("jepa_sigreg", H, s, w, d))]
    return [j for s in seeds for j in pair(s, 64)] + pair(0, 192)


def shard(jobs, k, n):
    """Split by estimated cost, largest first. Every shard computes the same split."""
    load, mine = [0.0] * n, []
    for i in sorted(range(len(jobs)), key=lambda i: (-jobs[i]["cost"], i)):
        j = min(range(n), key=lambda q: (load[q], q))
        load[j] += jobs[i]["cost"]
        if j == k:
            mine.append(i)
    return [jobs[i] for i in sorted(mine)]


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def table(out_dir):
    rows = [r for r in (read(p) for p in sorted(out_dir.glob("*_H*_d*_s*.json"))) if r]
    if not rows:
        return "no finished runs"
    head = ("mode", "H", "dim", "seed", "weight", "cov_frob_err", "r2_unstable", "lqr_held_rate", "oracle_lqr_held_rate", "train_s")
    lines = ["  ".join(f"{h:>12}" for h in head)]
    for r in rows:
        a, m = r["args"], r["metrics"]
        l = m["latent_lqr"]
        v = (a["mode"], a["horizon"], a["dim"], a["seed"], a["reg_weight"] if a["mode"] != "obs_pred" else "-",
             m["whitening"]["cov_frob_err"], m["encoder_retention"]["r2_unstable"], l["learned_predictor"]["lqr_held_rate"],
             l["refit"]["lqr_held_rate"], r["wall_seconds"]["train"])
        lines.append("  ".join(f"{x:>12.3f}" if isinstance(x, float) else f"{x!s:>12}" for x in v))
    return "\n".join(lines)


def pick_weight(calib_dir):
    """Among weights with cov_frob_err <= 0.35 at every horizon, the one that keeps
    the most of the unstable mode at the shortest horizon. None if no weight whitens."""
    by = {}
    for p in Path(calib_dir).glob("jepa_sigreg_H*_w*.json"):
        r = read(p)
        if r:
            by.setdefault(r["args"]["reg_weight"], []).append(
                (r["args"]["horizon"], r["metrics"]["whitening"]["cov_frob_err"], r["metrics"]["encoder_retention"]["r2_unstable"]))
    ok = {w: min(v)[2] for w, v in by.items() if len(v) > 1 and max(x[1] for x in v) <= WHITE}
    return (max(ok, key=ok.get) if ok else None), by


def command(j, a):
    c = [sys.executable, str(ROOT / "scripts/pilot_t4_smoke.py"), "--mode", j["mode"], "--horizon", j["H"], "--seed", j["seed"],
         "--dim", j["dim"], "--epochs", a.epochs, "--frame-skip", 3, "--process-noise", 0.10, "--distractor-contrast", 0.35,
         "--distractor-mode", "high", "--min-windows", a.min_windows, "--window-horizon", a.window_horizon,
         "--sigreg-scope", a.sigreg_scope, "--device", a.device, "--out", Path(a.out_dir) / f"{j['name']}.json"]
    if j["weight"] is not None:
        c += ["--reg-weight", j["weight"]]
    if a.data_cache:
        train = Path(a.data_cache) / f"cartpole_high_seed{j['seed']}_train.npz"
        ev = Path(a.data_cache) / "cartpole_high_eval.npz"
        for f in (train, ev):
            if not f.exists():
                sys.exit(f"missing {f}")
        info = json.loads((Path(a.data_cache) / "manifest.json").read_text())["args"]
        if info["window_horizon"] != a.window_horizon:
            sys.exit(f"the data cache has window horizon {info['window_horizon']}, not {a.window_horizon}")
        c += ["--load-dataset", train, "--load-eval-dataset", ev]
    return [str(x) for x in c + a.extra]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("calib", "gate"), required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--data-cache", default=None)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--shard", default="0/1", help="k/n")
    p.add_argument("--horizons", type=int, nargs="+", default=[1, 12])
    p.add_argument("--include-mid-horizon", action="store_true", help="gate only: also run H = 8")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--reg-weight", type=float, nargs="+", default=None, help="calib: candidates (5 20). gate: the chosen weight")
    p.add_argument("--calib-dir", default=None, help="gate: choose the weight from these calibration results")
    p.add_argument("--sigreg-scope", default="first_frame")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--min-windows", type=int, default=15000)
    p.add_argument("--window-horizon", type=int, default=12)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="passed on to every run; must come last")
    a = p.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.include_mid_horizon:
        if a.stage != "gate":
            sys.exit("--include-mid-horizon applies to the gate only")
        a.horizons = sorted({*a.horizons, 8})
    if max(a.horizons) > a.window_horizon:
        sys.exit("--window-horizon must cover the largest horizon, here and in the data cache")
    weights = a.reg_weight or [5.0, 20.0]
    if a.stage == "gate" and not a.reg_weight:
        if not a.calib_dir:
            sys.exit("gate needs --reg-weight or --calib-dir")
        w, seen = pick_weight(a.calib_dir)
        if w is None:
            sys.exit(f"no calibrated weight reached cov_frob_err <= {WHITE} at every horizon; pass --reg-weight to override.\n"
                     f"weight: [(H, cov_frob_err, r2_unstable)] = {seen}")
        print("weight chosen from calibration:", w)
        weights = [w]
    k, n = map(int, a.shard.split("/"))
    if not 0 <= k < n:
        sys.exit("--shard is k/n with 0 <= k < n")
    todo = shard(jobs_for(a.stage, a.horizons, a.seeds, weights), k, n)
    failed = []
    for i, j in enumerate(todo):
        path = out / f"{j['name']}.json"
        old = read(path) if a.resume else None
        if old and (old["args"]["epochs"], old["args"]["window_horizon"]) == (a.epochs, a.window_horizon):
            print(f"[{i + 1}/{len(todo)}] skip {j['name']}: already done", flush=True)
            continue
        cmd = command(j, a)
        if a.dry_run:
            print(" ".join(cmd))
            continue
        t0 = time.time()
        print(f"[{i + 1}/{len(todo)}] start {j['name']}", flush=True)
        with open(out / f"{j['name']}.log", "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT).returncode
        result = "done" if rc == 0 else f"FAILED (exit {rc}), see the .log file"
        print(f"    {result} in {time.time() - t0:.0f}s", flush=True)
        if rc:
            failed.append(j["name"])
    print("\n" + table(out))
    if a.stage == "calib" and not a.dry_run:
        w, _ = pick_weight(out)
        print("\nweight that whitens at every horizon:", w if w is not None else f"none reached {WHITE}")
    if failed:
        sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    main()

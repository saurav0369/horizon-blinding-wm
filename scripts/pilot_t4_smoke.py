"""One-seed train + evaluate run with timing. Prints and saves JSON."""
import argparse
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from src.envs.distractor_cartpole import Dataset, EnvConfig, collect
from src.eval.probes_and_lqr import evaluate
from src.models.world_models import MODES, REG_TYPES, SCOPES, ModelConfig
from src.seeding import seed_everything
from src.train import TrainConfig, train


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=MODES, default="jepa_sigreg")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--min-windows", type=int, default=15000, help="collect until this many valid windows exist")
    p.add_argument("--n-transitions", type=int, default=None, help="stop at a row count instead of --min-windows")
    p.add_argument("--window-horizon", type=int, default=12,
                   help="H that every counted window and training anchor must fit; keep it fixed across a horizon sweep")
    p.add_argument("--save-dataset", default=None, help="write the training data to this .npz")
    p.add_argument("--load-dataset", default=None, help="read the training data from this .npz")
    p.add_argument("--load-eval-dataset", default=None, help="read the held-out data from this .npz")
    p.add_argument("--horizon", type=int, default=4)
    p.add_argument("--dim", type=int, default=192)
    p.add_argument("--distractor-mode", choices=("none", "low", "high"), default="high")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--predictor", choices=("linear", "mlp"), default="linear")
    p.add_argument("--reg-type", choices=REG_TYPES, default="sigreg")
    p.add_argument("--reg-weight", type=float, default=1.0)
    p.add_argument("--sigreg-scope", choices=SCOPES, default="first_frame")
    p.add_argument("--frame-skip", type=int, default=3)
    p.add_argument("--process-noise", type=float, default=0.10)
    p.add_argument("--distractor-contrast", type=float, default=0.35)
    p.add_argument("--policy", choices=("exploratory", "controller"), default="exploratory")
    p.add_argument("--lam-cl", type=float, default=0.95)
    p.add_argument("--eval-windows", type=int, default=15000, help="held-out windows of --window-horizon steps")
    p.add_argument("--n-eval", type=int, default=None, help="held-out row count instead of --eval-windows")
    p.add_argument("--rollouts", type=int, default=100)
    p.add_argument("--rollout-steps", type=int, default=300)
    p.add_argument("--out", default=None)
    return p.parse_args()


EVAL_SEED = 1_000_003


def load_checked(path, env):
    d = Dataset.load(path)
    if d.info["env"] != asdict(env):
        sys.exit(f"{path} was made with {d.info['env']}, but this run asks for {asdict(env)}")
    return d


def git_state():
    run = lambda *c: subprocess.run(["git", *c], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    try:
        return dict(commit=run("rev-parse", "HEAD"), source_modified=bool(run("status", "--porcelain", "src", "scripts")))
    except OSError:
        return None


def summary(out):
    m, l = out["metrics"], out["metrics"]["latent_lqr"]
    w, e, p = m["whitening"], m["encoder_retention"], m["pole_recovery"]
    n = lambda v: "n/a" if v is None else f"{v:.3f}"
    lines = [f"{'controller':<28}{'success':>9}{'HELD':>9}{'MFS':>9}"]
    for name, r in (("latent LQR, predictor", l["learned_predictor"]), ("latent LQR, refit (oracle)", l["refit"]),
                    ("true-state LQR", l["references"]["true_state_lqr"]), ("zero action", l["references"]["zero_action"])):
        lines.append(f"{name:<28}{r['lqr_success_rate']:>9.3f}{r['lqr_held_rate']:>9.3f}{r['lqr_mfs']:>9.3f}")
    lines += [f"whitening: cov_frob_err {n(w['cov_frob_err'])}  eig {n(w['cov_eig_min'])}..{n(w['cov_eig_max'])}  eff_rank {w['cov_eff_rank']:.1f}",
              f"probes: r2_unstable {n(e['r2_unstable'])}  r2_distractor {n(e['r2_distractor'])}",
              f"pole error: predictor {n(p['learned_predictor']['pole_error'])}  refit {n(p['refit']['pole_error'])}",
              f"wall {out['wall_seconds']['total']:.0f}s  peak VRAM {out['peak_cuda_vram_mib']} MiB"]
    return "\n".join(lines)


def main():
    a = parse()
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("CUDA was requested but is not available")
    seed_everything(a.seed)
    cuda = a.device.startswith("cuda")
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    env = EnvConfig(distractor_mode=a.distractor_mode, frame_skip=a.frame_skip, process_noise=a.process_noise,
                    distractor_contrast=a.distractor_contrast)
    if a.horizon > a.window_horizon:
        sys.exit("--window-horizon must be at least --horizon")
    t0 = time.time()
    if a.load_dataset:
        data = load_checked(a.load_dataset, env)
    elif a.n_transitions:
        data = collect(env, a.n_transitions, a.seed, a.policy, lam_cl=a.lam_cl)
    else:
        data = collect(env, seed=a.seed, policy=a.policy, lam_cl=a.lam_cl,
                       min_windows=a.min_windows, window_horizon=a.window_horizon)
    if a.save_dataset:
        print("saved dataset:", data.save(a.save_dataset) // 2 ** 20, "MiB")
    if a.load_eval_dataset:
        held_out = load_checked(a.load_eval_dataset, env)
    elif a.n_eval:
        held_out = collect(env, a.n_eval, EVAL_SEED)
    else:
        held_out = collect(env, seed=EVAL_SEED, min_windows=a.eval_windows, window_horizon=a.window_horizon)
    t1 = time.time()
    mcfg = ModelConfig(mode=a.mode, dim=a.dim, horizon=a.horizon, predictor=a.predictor,
                       reg_type=a.reg_type, reg_weight=a.reg_weight, sigreg_scope=a.sigreg_scope)
    tcfg = TrainConfig(epochs=a.epochs, batch_size=a.batch_size, seed=a.seed, device=a.device,
                       anchor_horizon=a.window_horizon)
    model, info = train(mcfg, tcfg, data)
    if cuda:
        torch.cuda.synchronize()
    t2 = time.time()
    train_vram = torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else None
    metrics = evaluate(model, held_out, env, a.seed, a.rollouts, a.rollout_steps, tcfg.anchor_horizon)
    t3 = time.time()
    out = dict(git=git_state(), args=vars(a), model=asdict(mcfg), env=asdict(env), data=data.info,
               n_parameters=dict(encoder=sum(p.numel() for p in model.encoder.parameters()),
                                 total=sum(p.numel() for p in model.parameters())),
               hardware=dict(device=torch.cuda.get_device_name() if cuda else platform.processor(),
                             torch=torch.__version__, amp="fp16" if cuda else "off"),
               wall_seconds=dict(data=t1 - t0, train=t2 - t1, evaluation=t3 - t2, total=t3 - t0,
                                 per_epoch=(t2 - t1) / max(1, a.epochs)),
               peak_cuda_vram_mib=train_vram, training=info, metrics=metrics)
    path = Path(a.out) if a.out else ROOT / "results" / f"pilot_{a.mode}_H{a.horizon}_{a.distractor_mode}_s{a.seed}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")            # an interrupted session never leaves a partial result
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(path)
    print(json.dumps({k: out[k] for k in ("wall_seconds", "peak_cuda_vram_mib", "metrics")}, indent=1))
    print(summary(out))
    print("saved", path)


if __name__ == "__main__":
    main()

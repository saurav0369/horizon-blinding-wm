# Wave 0 report

> **Updated in Wave 0.5.** This report describes Wave 0 as first run. Since then the regulariser defaults changed from pooled SIGReg at weight 50 to per-step SIGReg at weight 1 (`--sigreg-scope`, `--reg-type`, `--reg-weight`), and `latent_cov` in new result files is now `whitening`. The section 5 commands use the new defaults; add `--sigreg-scope pooled --reg-weight 50` for the Wave 0 setting. `results/theory_verification.json` now holds the Wave 0.5 results: 22 checks, including the bounded-buffer map and the exact discount threshold. The test counts below are from Wave 0.

All numbers come from code run on this machine (Windows 11, Python 3.13, torch 2.14.1, RTX 3050 Laptop 4 GB). Nothing has been run on a T4. The tables in section 3 are generated from `results/theory_verification.json` and the CPU smoke table from `results/smoke_*_cpu.json`. The other figures in section 4 (GPU memory and time, 6-epoch whitening, zero-action success, raw-pixel probe) and the planted-fault counts come from development runs whose output files were not kept.

## 1. Test counts

| Command | Passed | Skipped | Failed |
|---|---|---|---|
| `pytest -q` | 56 | 0 | 0 |
| `python scripts/verify_theory.py` | 17 checks | 0 | 0 |

Five of the 56 tests need CUDA and will skip on a CPU-only machine. I also planted 12 faults in a copy of the code, one at a time. The first pass caught 9. I added three tests and strengthened one, and all 12 are now caught.

## 2. What needs your attention before the horizon sweep

The formulas match simulation. These claims need tighter wording or a design decision.

1. **SIGReg's pooling can remove the Theorem 1 reversal.** The reversal needs unit variance enforced at the window's start frame. SIGReg in Toso & LeCun (App. A.3.4), and in this repo, pools all H+1 frames. Under pooled whitening the unstable mode's cost never exceeds 0.026, tends to 0.02036, and there is no crossover up to H=60.
2. **The simulated cart has no process noise by default.** Theorem 1's growing cost comes from process noise. With exact deterministic physics, long-horizon error on the unstable mode comes only from encoder error. Use `--process-noise` to match the theory.
3. **`gamma < lam_u^-2` is not sufficient.** It makes the discounted cost finite. The ordering also needs, without observation noise, (sigma_u^2/P_u)/(1-gamma lam_u^2) < (1-lam_s^2)/(1-gamma lam_s^2). With P_u = 0.0625 and gamma = 0.55 the ordering fails from H=8.
4. **The "no ejection when M < d - r_u" control needs a condition.** It holds if the observation has only M + r_u independent directions. With 150 extra noise-only channels, whitening fills spare dimensions with amplified noise and u is ejected (retained share at H=12: 0.00411; exact threshold H=8). Images can supply such directions.
5. **The EP-IDM weight is for dedicated coordinates.** lambda* is where a coordinate for u ties with one for a distractor. If one coordinate may mix both, the optimum just above lambda* is still almost all distractor (table 3.3).
6. **The learned pole does not look stable at lam_cl = 0.95.** It is 1.219, and the faithful predictor already costs less than the distractor there.

**The crossovers depend on values the brief did not give.** I chose P_u = 0.1225 (start-state variance), P_s = 1, b_u = 1 and Var(a) = 0.25, and I chose P_u knowing that the discount claim holds there. Table 3.2 shows how the results move with P_u.

## 3. Theory results

Exact formulas, with Monte Carlo (MC) re-estimates. M = 250, d = 192.

### 3.1 Theorem 1: H_obs* = 5, H_lat* = 7 (MC gives 5 and 7)

"Kept" is the share of the unstable axis inside the best 192-dimensional subspace, computed from full sample covariances of the simulated 251-dimensional system.

| H | Gain_obs u | Gain_obs s | Cost_lat u | Cost_lat s | MC Cost_lat u | MC Cost_lat s | kept, obs | kept, latent | Cost_lat u, pooled |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.1908 | 0.7222 | 0.0604 | 0.2781 | 0.05954 | 0.2781 | 0.003288 | 0.9991 | 0.026 |
| 2 | 0.2444 | 0.622 | 0.1025 | 0.3782 | 0.1012 | 0.3783 | 0.006865 | 0.9988 | 0.02474 |
| 3 | 0.3182 | 0.5403 | 0.1604 | 0.4599 | 0.1585 | 0.4598 | 0.02029 | 0.9983 | 0.02405 |
| 4 | 0.4206 | 0.4733 | 0.2408 | 0.5268 | 0.2375 | 0.5267 | 0.3111 | 0.9972 | 0.0236 |
| 6 | 0.7661 | 0.3721 | 0.5119 | 0.6281 | 0.5049 | 0.628 | 0.9974 | 0.9803 | 0.02298 |
| 8 | 1.464 | 0.3012 | 1.059 | 0.699 | 1.045 | 0.699 | 0.9991 | 0.02579 | 0.02256 |
| 10 | 2.908 | 0.2502 | 2.193 | 0.7499 | 2.161 | 0.7498 | 0.9993 | 0.003159 | 0.02224 |
| 12 | 5.957 | 0.2125 | 4.585 | 0.7876 | 4.518 | 0.7874 | 0.9994 | 0.001005 | 0.02199 |

Controls: with lam_u = 0.95 there is no latent crossover. With M = 100 and no spare channels, u is kept at every H.

### 3.2 Sensitivity to the start-state variance

| P_u | H_obs* | H_lat* | discount claim holds, H=1..20 | discounted limit u | discounted limit s |
|---|---|---|---|---|---|
| 0.03 | 8 | 2 | no | 1.575 | 0.4609 |
| 0.0625 | 6 | 5 | no | 0.7615 | 0.4609 |
| 0.09 | 6 | 6 | no | 0.5299 | 0.4609 |
| 0.1225 | 5 | 7 | yes | 0.3898 | 0.4609 |
| 0.25 | 3 | 9 | yes | 0.1913 | 0.4609 |
| 0.5 | 1 | 11 | yes | 0.09574 | 0.4609 |
| 1 | 1 | 13 | yes | 0.04789 | 0.4609 |

### 3.3 EP-IDM corollary

| H | Cost_lat u - s | IDM gain | lambda_IDM* |
|---|---|---|---|
| 1 | -0.2177 | 0.2428 | 0 |
| 2 | -0.2757 | 0.1216 | 0 |
| 3 | -0.2995 | 0.08113 | 0 |
| 4 | -0.2861 | 0.06087 | 0 |
| 6 | -0.1162 | 0.04059 | 0 |
| 8 | 0.3605 | 0.03044 | 11.84 |
| 10 | 1.443 | 0.02435 | 59.24 |
| 12 | 3.798 | 0.0203 | 187.1 |
| 16 | 20.05 | 0.01522 | 1317 |
| 20 | 99.15 | 0.01218 | 8142 |

Growth: ratio at H=40->41 1.5625 vs lam_u^2=1.5625; log-slope over H=14..20 0.4605 vs 0.4463.

Share of u in the best single coordinate when mixing is allowed:

| H | lambda_IDM* | at weight 8 | at 1.05 lambda* | at 3 lambda* |
|---|---|---|---|---|
| 8 | 11.84 | 0.004955 | 0.007674 | 1 |
| 12 | 187.1 | 0.0006166 | 0.007079 | 0.01288 |
| 20 | 8142 | 1.549e-05 | 0.001413 | 0.002455 |

### 3.4 Theorem 3: discounting with gamma = 0.55

| H | cost u | cost s | MC u | MC s |
|---|---|---|---|---|
| 1 | 0.0604 | 0.2781 | 0.06033 | 0.278 |
| 2 | 0.09028 | 0.3492 | 0.0903 | 0.3488 |
| 3 | 0.1206 | 0.3939 | 0.1207 | 0.3936 |
| 4 | 0.1504 | 0.4214 | 0.1506 | 0.4213 |
| 6 | 0.2049 | 0.4478 | 0.2052 | 0.4478 |
| 8 | 0.2501 | 0.4567 | 0.2504 | 0.4567 |
| 10 | 0.2855 | 0.4596 | 0.2858 | 0.4596 |
| 12 | 0.3124 | 0.4605 | 0.3127 | 0.4605 |
| 16 | 0.3474 | 0.4609 | 0.3478 | 0.4609 |
| 20 | 0.3667 | 0.4609 | 0.3671 | 0.4609 |

The ordering holds for all H = 1..20. With gamma = 0.9 it breaks (first H=8).

### 3.5 Theorem 3: encoder decoupling at H = 12

Gradient descent on a one-coordinate whitened encoder and a rolled-out predictor, from four starting angles.

| stop-grad | start angle | final weight on u | learned pole |
|---|---|---|---|
| no | 0.2 | 9.818e-42 | 0.8499 |
| no | 0.4 | 2.7e-40 | 0.8499 |
| no | 0.785 | 5.889e-39 | 0.8499 |
| no | 1.2 | 3.635e-37 | 0.8499 |
| yes | 0.2 | 1 | 1.25 |
| yes | 0.4 | 1 | 1.25 |
| yes | 0.785 | 1 | 1.25 |
| yes | 1.2 | 1 | 1.25 |

### 3.6 Theorem 2: closed loop, H = 12

| lam_cl | (a) faithful NMSE | (b) learned NMSE | learned pole | MC pole | separate fit per step | (c) distractor |
|---|---|---|---|---|---|---|
| 0.95 | 0.3649 | 0.3041 | 1.219 | 1.219 | 0.1663 | 0.7885 |
| 0.7 | 1.901 | 0.769 | 0.9538 | 0.9529 | 0.4585 | 0.7885 |
| 0.3 | 3.379 | 0.5443 | 0.872 | 0.8717 | 0.4199 | 0.7885 |
| 0 | 3.711 | 0.393 | 0.8184 | 0.8184 | 0.3293 | 0.7885 |

Control: with no feedback and no observation noise, the fitted pole is 1.25000.

## 4. Pixel harness

CPU smoke: 2 epochs, 1,500 transitions, H = 3, d = 32, `high` distractors, 20 rollouts of 100 steps. This shows that the code runs. It is far too short to compare methods.

| mode | train s | eval s | total s | r2_unstable | pole error, predictor | pole error, refit | LQR success, predictor | MFS, predictor | LQR success, refit | MFS, refit | MFS, zero action |
|---|---|---|---|---|---|---|---|---|---|---|---|
| obs_pred | 24.33 | 12.48 | 40.11 | -0.01931 | 0.1693 | 0.1449 | 0 | 0.3015 | 0 | 0.3045 | 0.303 |
| jepa_sigreg | 21.09 | 13.34 | 37.73 | 0.006892 | 0.1516 | 0.1332 | 0 | 0.248 | 0 | 0.124 | 0.303 |

One-epoch FP16 run on the RTX 3050 at d = 192, H = 12, batch 64, `high`: peak memory 1197 MiB for `obs_pred` and 868 MiB for `jepa_sigreg`; 7.0 s and 6.2 s for 49 training steps, start-up included.

Things to know:

- **SIGReg did not whiten the latents in short runs.** After 6 epochs at d = 64 the participation ratio was about 20 of 64 at weight 300. VICReg reached about 41. Every result file logs `latent_cov`. Check it before crediting a result to whitening. The default weight of 50 is a starting guess, not a tuned value.
- **The end-state success rule can be fooled.** With zero action, 58% of 50 trials end with norm at most 0.7 at step 300, because the frictionless pole falls and swings back round. `lqr_success_rate` keeps the rule you specified. I added `lqr_held_rate`, which also requires that the pole never fell; it is 0 for zero action.
- **The unstable pole is mild.** At dt = 0.02 it is 1.0827 per step, against 1.25 in the theory. `--frame-skip 3` gives 1.269 and `--frame-skip 5` (the paper's setting) gives 1.488.
- **All runs use the same window starts.** Only starts with room for 12 steps are used, so a horizon sweep does not change which states are sampled.
- **The state is visible in the pixels.** Without distractors, a ridge probe on raw pixels gets R2 of 0.868, 0.921, 0.954 and 0.915 for x, xdot, theta and thetadot.
- `gymnasium` is in `requirements.txt` as you asked, but no code imports it and it is not installed here.

### Differences from Toso & LeCun

I read excerpts of arXiv 2610.07540, not the full text. The brief describes several choices as matching that paper. These do not:

| Item | Paper | This repo |
|---|---|---|
| Encoder input | two frames, their difference, **and the current proprioceptive state** (Eq. 4) | frames only |
| CartPole images, frame skip | 128 x 128, 5 | 64 x 64, 1 |
| Encoder, predictor | ViT-Tiny, causal transformer | Conv2d, linear or MLP |
| Training data | 75% passive or random, 25% LQR-based and reference sweeps | random only, or controller only |
| Evaluation | 10 trials | 100 trials |

The missing state input matters most. In a frozen-iBOT ablation (Table 13) the paper reports 0% success for every planner without it. Matching items: the frame stack, H+1-frame SIGReg pooling, endpoint IDM head, Q = I and R = 1, 300 steps, and the 0.7 threshold.

## 5. Tonight's T4 pilot

Copy this folder to Kaggle or Colab, select a T4, and run from the repository root:

```bash
python scripts/pilot_t4_smoke.py --mode jepa_sigreg --epochs 50 --n-transitions 20000 --horizon 4 --dim 192 --distractor-mode high --device cuda
```

```bash
python scripts/pilot_t4_smoke.py --mode obs_pred --epochs 50 --n-transitions 20000 --horizon 4 --dim 192 --distractor-mode high --device cuda
```

CUDA runs always use FP16 autocast with GradScaler. Each run prints wall time, peak memory and all three metrics, and saves `results/pilot_<mode>_H4_high_s0.json`. For the slowest case, repeat with `--horizon 12`. I have no T4 timing yet; `wall_seconds.per_epoch` in the output is the number to plan from.

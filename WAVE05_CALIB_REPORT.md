# Wave 0.5 calibration report

| Check | Passed | Skipped | Failed |
|---|---|---|---|
| `pytest -q` | 73 | 0 | 0 |
| `python scripts/verify_theory.py` | 22 | 0 | 0 |

Code commit for every run: `051dee3`

## Calibration runs

RTX 3050 Laptop, seed 0, 50 epochs, 20,000 transitions, d = 64, `high` distractors, process noise 0.03, FP16.

| mode | reg_type | reg_weight | scope | batch | H | wall_time_s | peak_vram_mib | cov_frob_err | cov_eff_rank | r2_unstable | r2_distractor | lqr_held_rate | lqr_mfs | oracle_lqr_held_rate | pole_err |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| obs_pred | none | n/a | n/a | 64 | 1 | 364 | 455 | 0.764 | 31.525 | 0.158 | 0.049 | 0.000 | 0.089 | 0.000 | 0.119 |
| obs_pred | none | n/a | n/a | 64 | 8 | 1216 | 1020 | 0.751 | 28.312 | 0.201 | 0.029 | 0.000 | 0.081 | 0.000 | 0.139 |
| jepa_sigreg | sigreg | 1 | per_step | 64 | 1 | 329 | 425 | 1.341 | 19.289 | 0.743 | -0.007 | 0.000 | 0.005 | 0.000 | 0.057 |
| jepa_sigreg | sigreg | 1 | per_step | 64 | 8 | 532 | 806 | 2.343 | 8.121 | 0.859 | -0.007 | 0.000 | 0.019 | 0.160 | 0.063 |
| jepa_sigreg | sigreg | 10 | per_step | 64 | 1 | 282 | 425 | 0.636 | 42.188 | 0.614 | 0.010 | 0.000 | 0.030 | 0.000 | 0.065 |
| jepa_sigreg | sigreg | 100 | per_step | 64 | 1 | 281 | 425 | 0.361 | 55.795 | -0.006 | 0.073 | 0.000 | 0.033 | 0.000 | 0.097 |
| jepa_sigreg | cov_whiten | 5 | per_step | 64 | 1 | 274 | 423 | 0.586 | 58.388 | -0.001 | 0.088 | 0.000 | 0.048 | 0.000 | 0.102 |
| jepa_sigreg | cov_whiten | 5 | per_step | 256 | 1 | 160 | 745 | 0.402 | 57.874 | -0.005 | 0.075 | 0.000 | 0.035 | 0.000 | 0.100 |

`oracle_lqr_held_rate` uses dynamics refitted on the frozen encoder. Reference controllers: true-state LQR holds 1.00 of trials or more; zero action has `lqr_mfs` 0.153.

## Why this calibration was stopped

- **No crossover was possible at `frame_skip=1`.** `predictability.json` puts the unstable mode's mean cost at H=12 at 0.002, against 0.511 for a distractor. Theorem 1 therefore predicts no reversal, and no H=1 to H=8 reversal appeared: `jepa_sigreg` at weight 1 has `r2_unstable` 0.743 at H=1 and 0.859 at H=8.
- **Whitening is not locked.** No run reached `cov_frob_err` 0.35. The closest was SIGReg at weight 100 (0.361), and it had lost the unstable mode at H=1 (`r2_unstable` -0.006). The theory does not predict that loss here; the likely cause is that training settles on the background, which is untested.
- **Stopped early.** The H=8 runs at weights 10, 100 and 300 and the weight-300 run at H=1 were killed and have no results. There is no T4 timing and no Wave 1 projection. Wall times here come from a laptop GPU that was throttling.

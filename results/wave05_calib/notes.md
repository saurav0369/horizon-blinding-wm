## Why this calibration was stopped

- **No crossover was possible at `frame_skip=1`.** `predictability.json` puts the unstable mode's mean cost at H=12 at 0.002, against 0.511 for a distractor. Theorem 1 therefore predicts no reversal, and no H=1 to H=8 reversal appeared: `jepa_sigreg` at weight 1 has `r2_unstable` 0.743 at H=1 and 0.859 at H=8.
- **Whitening is not locked.** No run reached `cov_frob_err` 0.35. The closest was SIGReg at weight 100 (0.361), and it had lost the unstable mode at H=1 (`r2_unstable` -0.006). The theory does not predict that loss here; the likely cause is that training settles on the background, which is untested.
- **Stopped early.** The H=8 runs at weights 10, 100 and 300 and the weight-300 run at H=1 were killed and have no results. There is no T4 timing and no Wave 1 projection. Wall times here come from a laptop GPU that was throttling.

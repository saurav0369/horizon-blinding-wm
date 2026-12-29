# Cloud runbook

GPU training runs on Colab Free (one T4) and Kaggle (T4 x2). The laptop is for CPU tests and code only.

Settings shared by every run: `frame_skip=3`, `process_noise=0.10`, `distractor_contrast=0.35`,
`sigreg_scope=first_frame`, 50 epochs, and at least 15,000 windows that each fit 12 steps, both for training
and for the held-out set. One cache serves H = 1, 4, 8 and 12, and every horizon trains on the same windows.

## Access to the repository

Push this repository to GitHub, then replace `YOUR_GITHUB_USER` in each cell.

- **Public:** nothing else to do.
- **Private:** the clone address is `https://<PAT>@github.com/YOUR_GITHUB_USER/horizon-blinding-wm.git`. The cells
  build it from a variable called `GH_PAT`, so the token is never written into a saved notebook. Create a
  fine-grained token with read-only **Contents** access to this one repository, store it as a secret named
  `GH_PAT`, and run the matching cell first:

```python
# Kaggle: Add-ons > Secrets
import os
from kaggle_secrets import UserSecretsClient
os.environ["GH_PAT"] = UserSecretsClient().get_secret("GH_PAT")
```

```python
# Colab: the key icon in the left sidebar
import os
from google.colab import userdata
os.environ["GH_PAT"] = userdata.get("GH_PAT")
```

ICWM 2027 reviews single-blind and asks for author names in the manuscript, so a public repository does not
break its rules. The paper deadline is 8 January 2027 (AoE), submitted as an arXiv link. Both are from the
[call for papers](https://icwm.cc/call-for-papers/), read on 29 December 2026.

## Time

A T4 has not been timed. The H=1 rows use measured laptop (RTX 3050) times per step. The H=12 rows extend the
measured H=1 and H=8 times in a straight line. Each run has 234 steps x 50 epochs = 11,700 steps.

| Run (d=64) | ms per step on the RTX 3050 | Training time |
|---|---|---|
| `obs_pred` H=1 | 35 (measured) | 7 min |
| `obs_pred` H=12 | 191 (extrapolated) | 37 min |
| `jepa_sigreg` H=1 | 30 (measured) | 6 min |
| `jepa_sigreg` H=12 | 68 (extrapolated) | 13 min |

- `calib` (6 runs): about 82 minutes of training at laptop speed. `obs_pred` H=12 is nearly half of it.
- `gate` (24 runs): about 6.4 hours at laptop speed, or 3.2 hours on two GPUs.
- `gate --include-mid-horizon` (36 runs): about 10 hours at laptop speed, or 5 hours on two GPUs.

Evaluation is extra. It took about a minute per run on 20,000 held-out rows, and the held-out set now has
about 57,000. The first run's `train_s` and `.log` give the real T4 figures.

Every finished run is one JSON. If a session dies, run the same cell again and finished runs are skipped.

## Stage 0: data, Kaggle CPU

New notebook. **Accelerator: None. Internet: On.** Paste, then **Save Version > Save & Run All (Commit)**.

```bash
%%bash
set -e
export GIT_TERMINAL_PROMPT=0
URL=https://${GH_PAT:+$GH_PAT@}github.com/YOUR_GITHUB_USER/horizon-blinding-wm.git
git clone -q --depth 1 "$URL" /tmp/repo
cd /tmp/repo
pip install -q -r requirements.txt
python scripts/prepare_cloud_data.py --out-dir /kaggle/working/data_cache --check-mit-pushing
ls -lh /kaggle/working/data_cache
cat /kaggle/working/data_cache/mit_pushing_check.json | head -c 3000
```

Expected: five training files and one evaluation file, each about 470 MiB (estimated from an earlier full-size file), 3 GB in total. That is well under the 20 GB limit.
Add `--all-modes` for `low` and `none` as well.

The held-out set is as large as a training set on purpose. `cov_frob_err` is measured on held-out windows, and
sampling noise alone gives a perfectly white encoder 0.15 at d=64 and 0.26 at d=192 with 15,000 windows. The
earlier 20,000-row set holds only 1,281 windows of 12 steps, which would give 0.52, above the 0.35 limit.

The MIT check never fails the job. The dataset page now links to Dropbox folders, and Dropbox sends a folder
as one large zip and ignores range requests. The script reads that stream only up to the first `.h5` file.

To reuse the output, open Stage 2 and choose **Add Input > Notebook Output**. For Colab, copy `data_cache` to
`MyDrive/horizon_wm/data_cache`. This step is optional.

## Stage 1: calibration, Colab Free T4

**Runtime > Change runtime type > T4 GPU.** First cell:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Second cell:

```bash
%%bash
set -e
export GIT_TERMINAL_PROMPT=0
URL=https://${GH_PAT:+$GH_PAT@}github.com/YOUR_GITHUB_USER/horizon-blinding-wm.git
if [ -d /content/repo ]; then git -C /content/repo pull -q; else
  git clone -q --depth 1 "$URL" /content/repo; fi
cd /content/repo
pip install -q -r requirements.txt
nvidia-smi --query-gpu=name,memory.total --format=csv
OUT=/content/drive/MyDrive/horizon_wm/calib
CACHE=/content/data_cache
DRIVE_CACHE=/content/drive/MyDrive/horizon_wm/data_cache
mkdir -p "$OUT" "$CACHE"
if [ -f "$DRIVE_CACHE/manifest.json" ]; then
  cp -u "$DRIVE_CACHE"/manifest.json "$DRIVE_CACHE"/cartpole_high_seed0_train.npz "$DRIVE_CACHE"/cartpole_high_eval.npz "$CACHE"/
fi
[ -f "$CACHE/manifest.json" ] || python scripts/prepare_cloud_data.py --out-dir "$CACHE" --seeds 0 --no-compress
python -u scripts/run_cloud_gate.py --stage calib --out-dir "$OUT" --data-cache "$CACHE"
```

This runs seed 0 at H=1 and H=12: `obs_pred`, and `jepa_sigreg` at `reg_weight` 5 and 20. The table at the
end shows, for each run:

- `lqr_held_rate`: the controller uses the learned predictor.
- `oracle_lqr_held_rate`: the controller uses dynamics refitted on the same frozen latents.

Both use the LQR design in whitened latent coordinates, so held rates are not comparable with those in
`WAVE05_CALIB_REPORT.md`. The renderer and physics settings also changed.

The last line names the weight to use. It requires `cov_frob_err <= 0.35` at both horizons, then picks the
weight that keeps the most of the unstable mode at H=1. Here both horizons means H=1 and H=12. **If it says none, stop.** Try larger weights with
`--reg-weight 50 100` before spending time on the gate.

## Stage 2: gate, Kaggle T4 x2

Five seeds at H=1 and H=12, plus one seed at d=192.

New notebook. **Accelerator: GPU T4 x2. Internet: On. Add Input: the Stage 0 notebook output.** Set
`REG_WEIGHT` to the Stage 1 value, then **Save & Run All (Commit)** and leave it overnight.

```bash
%%bash
REG_WEIGHT=
: "${REG_WEIGHT:?set this to the weight chosen in Stage 1}"
set -e
export GIT_TERMINAL_PROMPT=0
URL=https://${GH_PAT:+$GH_PAT@}github.com/YOUR_GITHUB_USER/horizon-blinding-wm.git
git clone -q --depth 1 "$URL" /tmp/repo
cd /tmp/repo
pip install -q -r requirements.txt
nvidia-smi --query-gpu=index,name --format=csv
CACHE=$(dirname "$(find /kaggle/input -name manifest.json -path '*data_cache*' | head -1)")
OUT=/kaggle/working/gate
mkdir -p "$OUT"
# resume: copy results from an earlier version of this notebook, if it was added as an input
find /kaggle/input -path '*/gate/*.json' -exec cp -u {} "$OUT"/ \;
export OMP_NUM_THREADS=2
run() { CUDA_VISIBLE_DEVICES=$1 python -u scripts/run_cloud_gate.py --stage gate --reg-weight "$REG_WEIGHT" \
          --shard "$1/2" --data-cache "$CACHE" --out-dir "$OUT" > "$OUT/shard$1.log" 2>&1; }
set +e
run 0 & A=$!
run 1 & B=$!
wait $A; RA=$?
wait $B; RB=$?
tail -n 40 "$OUT"/shard0.log "$OUT"/shard1.log
echo "exit codes: $RA $RB (0 0 means every run finished)"
```

To add H=8, put `--include-mid-horizon` after `--stage gate`. It can also be run later as Wave 2: the finished
H=1 and H=12 runs are skipped.

The cell does not raise an error when a run fails, so that Kaggle still saves the finished results. Check the
exit codes and the `FAILED` lines.

## Why H=1 and H=12

`scripts/predictability_check.py` predicts the crossover in this buffer from exact states, with no encoder. For
the unstable mode with 12-step windows and first-frame whitening (seed 0):

| H | cost of the unstable mode | cost of the distractor | ratio |
|---|---|---|---|
| 1 | 0.021 | 0.116 | 0.18 |
| 8 | 0.360 | 0.404 | 0.89 |
| 12 | 1.370 | 0.511 | 2.68 |

The predicted crossover is H=9, so H=8 is just before it and H=12 is clearly past it. For the pole angle alone
the crossover is H=3. These are predictions for the data, not results from a trained model.

Do not mix these results with runs made on 8-step windows, because the window length changes which states are
sampled. The scripts refuse a cache with another window length and do not resume from such runs.

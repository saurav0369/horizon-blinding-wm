# Cloud runbook

GPU training runs on Colab Free (one T4) and Kaggle (T4 x2). The laptop is for CPU tests and code only.

Before Stage 0, push this repository to GitHub. Then replace `YOUR_GITHUB_USER` in each cell. The cells
clone over HTTPS without a login, so the repository must be public. For a private one, store a read-only
token in Kaggle or Colab Secrets and never paste it into a saved cell.

Settings shared by every run: `frame_skip=3`, `process_noise=0.10`, `distractor_contrast=0.35`,
`sigreg_scope=first_frame`, at least 15,000 windows that fit H=8, and 50 epochs.

## Time

A T4 has not been timed. The figures below are measured laptop (RTX 3050) times per training step,
multiplied by the new step count (234 steps x 50 epochs = 11,700).

| Run (d=64) | ms per step on the RTX 3050 | Training time |
|---|---|---|
| `obs_pred` H=1 | 34.7 | 7 min |
| `obs_pred` H=8 | 133.8 | 26 min |
| `jepa_sigreg` H=1 | 29.8 | 6 min |
| `jepa_sigreg` H=8 | 54.2 | 11 min |

- `calib` (6 runs) is about 66 minutes of training at laptop speed, plus about a minute of evaluation per
  run. **Do not plan on 10-15 minutes.** The first run's `train_s` gives the real T4 rate.
- `gate` (24 runs) is about 5 hours at laptop speed, or 2.5 hours on two GPUs, plus evaluation.

Every finished run is one JSON. If a session dies, run the same cell again and finished runs are skipped.

## Stage 0: data, Kaggle CPU

New notebook. **Accelerator: None. Internet: On.** Paste, then **Save Version > Save & Run All (Commit)**.

```bash
%%bash
set -e
cd /kaggle/working
git clone --depth 1 https://github.com/YOUR_GITHUB_USER/horizon-blinding-wm.git /tmp/repo
cd /tmp/repo
pip install -q -r requirements.txt
python scripts/prepare_cloud_data.py --out-dir /kaggle/working/data_cache --check-mit-pushing
ls -lh /kaggle/working/data_cache
cat /kaggle/working/data_cache/mit_pushing_check.json | head -c 3000
```

Expected: five training files of about 370 MiB, one evaluation file of about 165 MiB, 2.1 GB in total. That
is well under the 20 GB limit. Locally each training file took about a minute. Add `--all-modes` for `low`
and `none` as well.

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
if [ -d /content/repo ]; then git -C /content/repo pull -q; else
  git clone -q --depth 1 https://github.com/YOUR_GITHUB_USER/horizon-blinding-wm.git /content/repo; fi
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

The table at the end shows, for each run:

- `lqr_held_rate`: the controller uses the learned predictor.
- `oracle_lqr_held_rate`: the controller uses dynamics refitted on the same frozen latents.

Both use the LQR design in whitened latent coordinates, so held rates are not comparable with those in
`WAVE05_CALIB_REPORT.md`. The renderer and physics settings also changed.

The last line names the weight to use. It requires `cov_frob_err <= 0.35` at both horizons, then picks the
weight that keeps the most of the unstable mode at H=1. **If it says none, stop.** Try larger weights with
`--reg-weight 50 100` before spending time on the gate.

## Stage 2: gate, Kaggle T4 x2

New notebook. **Accelerator: GPU T4 x2. Internet: On. Add Input: the Stage 0 notebook output.** Set
`REG_WEIGHT` to the Stage 1 value, then **Save & Run All (Commit)** and leave it overnight.

```bash
%%bash
REG_WEIGHT=
: "${REG_WEIGHT:?set this to the weight chosen in Stage 1}"
set -e
git clone -q --depth 1 https://github.com/YOUR_GITHUB_USER/horizon-blinding-wm.git /tmp/repo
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

The cell does not raise an error when a run fails, so that Kaggle still saves the finished results. Check the
exit codes and the `FAILED` lines.

## Which horizons to run

`scripts/predictability_check.py` predicts where the first-frame crossover falls in this buffer, using exact
states and no encoder:

- Unstable mode: H = 8 when windows need room for 8 steps, and H = 9 when they need room for 12.
- Pole angle alone: H = 3.

So H=8 sits on the predicted boundary for the unstable mode, not clearly past it. To test beyond it, rebuild
the cache with `--window-horizon 12`, and pass `--horizons 1 8 12 --window-horizon 12` to both stages. Do not
mix results from the two caches, because the window length changes which states are sampled.

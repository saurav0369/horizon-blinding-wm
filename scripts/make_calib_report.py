"""Build WAVE05_CALIB_REPORT.md from saved JSON files only.

Reads results/pytest_summary.json, results/theory_verification.json and
results/wave05_calib/*.json. The diagnostic text comes from
results/wave05_calib/notes.md if present, with {fields} filled from the data.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAL = ROOT / "results" / "wave05_calib"


def row(path):
    r = json.loads(path.read_text())
    m, a = r["metrics"], r["args"]
    l, w = m["latent_lqr"], m["whitening"]
    jepa = a["mode"] != "obs_pred"
    return dict(mode=a["mode"], reg_type=a["reg_type"] if jepa else "none", reg_weight=a["reg_weight"] if jepa else None,
                scope=a["sigreg_scope"] if jepa else "n/a", batch=a["batch_size"], H=a["horizon"],
                wall_time_s=r["wall_seconds"]["total"], train_s=r["wall_seconds"]["train"],
                peak_vram_mib=r["peak_cuda_vram_mib"], cov_frob_err=w["cov_frob_err"], cov_eff_rank=w["cov_eff_rank"],
                r2_unstable=m["encoder_retention"]["r2_unstable"], r2_distractor=m["encoder_retention"]["r2_distractor"],
                lqr_success_rate=l["learned_predictor"]["lqr_success_rate"], lqr_held_rate=l["learned_predictor"]["lqr_held_rate"],
                lqr_mfs=l["learned_predictor"]["lqr_mfs"], oracle_lqr_held_rate=l["refit"]["lqr_held_rate"],
                pole_err=m["pole_recovery"]["learned_predictor"]["pole_error"],
                zero_action_mfs=l["references"]["zero_action"]["lqr_mfs"],
                true_state_held=l["references"]["true_state_lqr"]["lqr_held_rate"],
                commit=r["git"]["commit"][:7], file=path.name)


COLS = ["mode", "reg_type", "reg_weight", "scope", "batch", "H", "wall_time_s", "peak_vram_mib", "cov_frob_err", "cov_eff_rank",
        "r2_unstable", "r2_distractor", "lqr_held_rate", "lqr_mfs", "oracle_lqr_held_rate", "pole_err"]


def fmt(v, c):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.0f}" if c in ("wall_time_s", "peak_vram_mib") else f"{v:g}" if c == "reg_weight" else f"{v:.3f}"
    return str(v)


def table(rows, cols):
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(fmt(r[c], c) for c in cols) + " |" for r in rows])


def load():
    rows = [row(p) for p in sorted(CAL.glob("*_H*.json"))]
    return sorted(rows, key=lambda r: (r["mode"] != "obs_pred", r["reg_type"] != "sigreg", r["reg_weight"] or 0, r["batch"], r["H"]))


if __name__ == "__main__":
    rows = load()
    t = json.loads((ROOT / "results/pytest_summary.json").read_text())
    v = json.loads((ROOT / "results/theory_verification.json").read_text())
    notes = CAL / "notes.md"
    body = notes.read_text(encoding="utf8") if notes.exists() else ""
    out = f"""# Wave 0.5 calibration report

| Check | Passed | Skipped | Failed |
|---|---|---|---|
| `{t['command']}` | {t['passed']} | {t['skipped']} | {t['failed']} |
| `python scripts/verify_theory.py` | {v['n_passed']} | 0 | {v['n_failed']} |

Code commit for every run: {", ".join(f"`{c}`" for c in sorted({r['commit'] for r in rows}))}

## Calibration runs

RTX 3050 Laptop, seed 0, 50 epochs, 20,000 transitions, d = 64, `high` distractors, process noise 0.03, FP16.

{table(rows, COLS)}

`oracle_lqr_held_rate` uses dynamics refitted on the frozen encoder. Reference controllers: true-state LQR holds {min(r['true_state_held'] for r in rows):.2f} of trials or more; zero action has `lqr_mfs` {rows[0]['zero_action_mfs']:.3f}.

{body}"""
    (ROOT / "WAVE05_CALIB_REPORT.md").write_text(out, encoding="utf8", newline="\n")
    print(table(rows, COLS))

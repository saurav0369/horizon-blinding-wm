"""Render the CartPole datasets once, on CPU, so that GPU sessions only load them.

Writes <out-dir>/cartpole_<mode>_seed<k>_train.npz for each seed, one shared
cartpole_<mode>_eval.npz, and manifest.json. Existing files are kept.

--check-mit-pushing fetches one sample .h5 from the MIT push dataset and records
its layout in mit_pushing_check.json. It never fails the job.
"""
import argparse
import io
import json
import re
import shutil
import struct
import sys
import time
import traceback
import urllib.request
import zlib
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.envs.distractor_cartpole import SIZE, Dataset, EnvConfig, collect, simulate

EVAL_SEED = 1_000_003
MIT_PAGE = "https://mcube.mit.edu/push-dataset/"


def make(path, env, compress, **kw):
    t0 = time.time()
    if path.exists():
        d = Dataset.load(path)
        if d.info["env"] != asdict(env):
            sys.exit(f"{path} exists with other settings: {d.info['env']}")
        if (d.info["min_windows"], d.info["window_horizon"]) != (kw["min_windows"], kw["window_horizon"]):
            sys.exit(f"{path} exists with {d.info['min_windows']} windows of {d.info['window_horizon']} steps; use a new --out-dir")
        status = "kept"
    else:
        d = collect(env, **kw)
        d.save(path, compress)
        status = "written"
    r = dict(file=path.name, bytes=path.stat().st_size, rows=len(d.states), n_windows=d.info["n_windows"],
             seed=d.info["seed"], status=status, seconds=round(time.time() - t0, 1))
    print(f"{status:8}{path.name}  {r['bytes'] / 2 ** 20:.0f} MiB  {r['rows']} rows  windows {r['n_windows']}  {r['seconds']}s", flush=True)
    return r


# ------------------------------------------------------------ MIT push check
def first_h5(stream, limit=64 * 2 ** 20, chunk=2 ** 16):
    """First complete .h5 member of a zip stream, also inside nested zips.

    Dropbox serves a whole folder as one zip of zips and ignores range requests.
    This reads only as far as the first .h5 entry. Returns (name, data, bytes_read).
    """
    buf, pos = b"", 0
    while len(buf) < limit:
        more = stream.read(chunk)
        if not more:
            break
        buf += more
        while True:
            i = buf.find(b"PK\x03\x04", pos)
            if i < 0:
                pos = max(0, len(buf) - 3)
                break
            if len(buf) < i + 30:
                pos = i
                break
            flags, method = struct.unpack("<HH", buf[i + 6:i + 10])
            size, _, n, x = struct.unpack("<IIHH", buf[i + 18:i + 30])
            start = i + 30 + n + x
            if len(buf) < start:
                pos = i
                break
            name = buf[i + 30:i + 30 + n].decode("utf8", "replace")
            if not name.endswith(".h5"):
                pos = i + 4
                continue
            if method == 8:                       # deflate marks its own end
                z = zlib.decompressobj(-15)
                data = z.decompress(buf[start:])
                if z.eof:
                    return name, data, len(buf)
            elif method == 0 and size and not flags & 8 and len(buf) >= start + size:
                return name, buf[start:start + size], len(buf)
            pos = i
            break
    raise RuntimeError(f"no complete .h5 member in the first {len(buf)} bytes")


def describe_h5(path):
    import h5py

    out = {}
    with h5py.File(path, "r") as f:
        f.visititems(lambda k, v: out.__setitem__(k, dict(shape=list(v.shape), dtype=str(v.dtype), bytes=int(v.nbytes)))
                     if isinstance(v, h5py.Dataset) else None)
    return out


def check_mit(out_dir, timeout=60, folder="repeated_trajectory"):
    r = dict(page=MIT_PAGE, ok=False, stage="open page")
    t0 = time.time()
    try:
        ask = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=timeout)
        with ask(MIT_PAGE) as h:
            page = h.read().decode("utf8", "replace")
        links = [u.replace("&amp;", "&") for u in re.findall(r'href="(https://www\.dropbox\.com/[^"]+)"', page)]
        r["links"] = links
        r["stage"] = "find folder link"
        url = next(u for u in links if f"/{folder}?" in u).replace("dl=0", "dl=1")
        r["stage"] = "stream first .h5"
        with ask(url) as h:
            r["folder_bytes"] = int(h.headers.get("Content-Length") or 0)
            name, data, used = first_h5(h)
        p = out_dir / "mit_sample.h5"
        p.write_bytes(data)
        r.update(sample=name, sample_bytes=len(data), downloaded_bytes=used, stage="read HDF5")
        r["datasets"] = describe_h5(p)
        r.update(ok=True, stage="done")
    except Exception as e:
        r.update(error=f"{type(e).__name__}: {e}", trace=traceback.format_exc(limit=2))
    r["seconds"] = round(time.time() - t0, 1)
    (out_dir / "mit_pushing_check.json").write_text(json.dumps(r, indent=1))
    print("MIT pushing check:", "ok" if r["ok"] else f"FAILED at '{r['stage']}': {r['error']}", flush=True)
    for k, v in r.get("datasets", {}).items():
        print("   ", k, v)
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--all-modes", action="store_true", help="also write low and none")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--min-windows", type=int, default=15000)
    p.add_argument("--window-horizon", type=int, default=12,
                   help="steps every counted window must fit; 12 serves any training horizon up to 12")
    p.add_argument("--eval-windows", type=int, default=15000,
                   help="held-out windows; with few of them cov_frob_err is high even for a white encoder")
    p.add_argument("--frame-skip", type=int, default=3)
    p.add_argument("--process-noise", type=float, default=0.10)
    p.add_argument("--distractor-contrast", type=float, default=0.35)
    p.add_argument("--max-gb", type=float, default=18.0)
    p.add_argument("--no-compress", action="store_true")
    p.add_argument("--check-mit-pushing", action="store_true")
    a = p.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = lambda m: EnvConfig(distractor_mode=m, frame_skip=a.frame_skip, process_noise=a.process_noise,
                              distractor_contrast=a.distractor_contrast)
    modes = ["high", "low", "none"] if a.all_modes else ["high"]
    win = dict(min_windows=a.min_windows, window_horizon=a.window_horizon)
    held = dict(win, min_windows=a.eval_windows)
    rows, eval_rows = (simulate(env("none"), s, **w)[4]["n_rows"] for s, w in ((a.seeds[0], win), (EVAL_SEED, held)))
    need = len(modes) * (rows * len(a.seeds) + eval_rows) * 3 * SIZE ** 2 / 1e9
    free = shutil.disk_usage(out).free / 1e9
    print(f"upper bound {need:.2f} GB uncompressed; limit {a.max_gb} GB; free disk {free:.0f} GB", flush=True)
    if need > min(a.max_gb, free):
        sys.exit("too large: use fewer seeds or windows")
    files = []
    for m in modes:
        for s in a.seeds:
            files.append(make(out / f"cartpole_{m}_seed{s}_train.npz", env(m), not a.no_compress, seed=s, **win))
        files.append(make(out / f"cartpole_{m}_eval.npz", env(m), not a.no_compress, seed=EVAL_SEED, **held))
    total = sum(f["bytes"] for f in files)
    (out / "manifest.json").write_text(json.dumps(dict(args=vars(a), total_bytes=total, files=files), indent=1))
    print(f"total {total / 1e9:.2f} GB in {len(files)} files")
    if a.check_mit_pushing:
        check_mit(out)


if __name__ == "__main__":
    main()

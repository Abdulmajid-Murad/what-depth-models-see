"""FLSea-VI (Randall and Treibitz, arXiv 2302.12772): real forward-looking underwater video, 968x608 at
10 fps, with metric depth (SeaErra, scaled by objects of known size). Read from the Hub mirror
`bhowmikabhimanyu/flsea-vi` (card: CC BY-NC-SA 4.0, as on the paper), which keeps
the original file names: capture timestamps in units of 100 ns. Rows are sorted by time within each
split; each shard is a contiguous stretch of one recording (checked).

    python -m depthbench.datasets.flsea index                # file names of every shard, by range reads (mirror-index.json)
    python -m depthbench.datasets.flsea plan                 # recordings from time gaps (recordings.json)
    python -m depthbench.datasets.flsea choose               # which shards and frames make the subsets (subsets.json)
    python -m depthbench.datasets.flsea fetch                # the chosen shards
    python -m depthbench.datasets.flsea extract              # frames as PNG + depth as float32 .npy under data/flsea/frames/
    python -m depthbench.datasets.flsea clip                 # the clip `canyon` (below)

The clip `canyon` (DEPTH_CLIP=canyon; a clip with true depth): rows 50 to 109 of shard
train-00010-of-00109 (Canyons, Flatiron, from 2021-06-10 06:09:11 UTC), 0:05 to 0:11 at 10 fps, one piece
p1 under clips/canyon/: frames/000001.png ..., depth/000001.npy (meters, NaN where there is none) and
p1.mp4. Its frames and depth maps are under CC BY-NC-SA 4.0: credit Randall and Treibitz when showing them.

Subsets (chosen by `choose`, written to subsets.json):
  flsea-500       500 frames from shards spread over the recordings (sequences of consecutive frames)
  flsea-heldout   500 frames from other shards of other places, for the depth readout (depthbench.inside.readout)
The mirror has no intrinsics: metric rows use their own focal estimates here.
"""

from __future__ import annotations

import json
import sys
import time

from depthbench import common

import numpy as np

REPO = "bhowmikabhimanyu/flsea-vi"
REV = "ae526f0a1251f727fbd55651290952f317e823de"
ROOT = common.DATA / "flsea"
INDEX = ROOT / "mirror-index.json"
GAP = 5.0  # seconds without a frame that separate two recordings


def _fs():
    from huggingface_hub import HfFileSystem

    return HfFileSystem(token=common.hf_token())


def index():
    import pyarrow.parquet as pq

    fs = _fs()
    files = sorted(fs.glob(f"datasets/{REPO}@{REV}/data/*.parquet"))
    out = json.loads(INDEX.read_text()) if INDEX.exists() else {}
    for f in files:
        name = f.rsplit("/", 1)[1]
        if name in out:
            continue
        for attempt in range(10):
            try:
                with fs.open(f, "rb", block_size=1 << 20) as fh:
                    tab = pq.ParquetFile(fh).read(columns=["image.path", "depth.path"])
                break
            except Exception as error:
                print("retry", name, type(error).__name__, flush=True)
                time.sleep(10 * (attempt + 1))
        out[name] = {"image": [r["path"] for r in tab.column("image").to_pylist()],
                     "depth": [r["path"] for r in tab.column("depth").to_pylist()]}
        INDEX.write_text(json.dumps(out))
        print(common.stamp(), len(out), "of", len(files), flush=True)


def stamps(name):
    return np.array([int(p.split(".")[0].split("_")[0]) for p in name]) / 1e7


def plan():
    idx = json.loads(INDEX.read_text())
    rows = []
    for shard, v in idx.items():
        for i, p in enumerate(v["image"]):
            rows.append((int(p.split(".")[0]) / 1e7, shard, i))
    rows.sort()
    t = np.array([r[0] for r in rows])
    cut = np.flatnonzero(np.diff(t) > GAP) + 1
    bounds = np.r_[0, cut, len(t)]
    recs = []
    import datetime

    for k in range(len(bounds) - 1):
        a, b = bounds[k], bounds[k + 1]
        shards = sorted({rows[i][1] for i in range(a, b)})
        recs.append({"recording": k, "start": datetime.datetime.fromtimestamp(t[a], datetime.UTC).isoformat(),
                     "frames": int(b - a), "seconds": round(float(t[b - 1] - t[a]), 1), "shards": shards})
    for r in recs:
        print(r["recording"], r["start"], r["frames"], "frames", r["seconds"], "s", len(r["shards"]), "shards")
    (ROOT / "recordings.json").write_text(json.dumps(recs, indent=1))


NAMES = ["U Canyon", "Flatiron", "Horse Canyon", "Tiny Canyon", "Tiny Canyon", "Northeast Path", "Landward Path",
         "Dice Path", "Pier Path", "Coral Table Loop", "Cross Pyramid Loop", "Big Dice Loop", "Sub Pier"]
RUN, OFFSETS = 14, (10, 75, 140)


def choose():
    """Per recording (Tiny Canyon's second stretch of 176 frames is skipped): its frames grouped by shard;
    the shard whose frames lie nearest 1/3 of the recording's duration gives flsea-500, a different
    shard nearest 2/3 gives flsea-heldout. From each, three runs of RUN consecutive frames (0.1 s apart,
    no gap) spread over the shard. Recordings follow the paper's Table 3 in order and frame counts."""
    idx = json.loads(INDEX.read_text())
    recs = json.loads((ROOT / "recordings.json").read_text())
    frames = sorted((int(p.split(".")[0]), s) for s, v in idx.items() for p in v["image"])
    out = {"flsea-500": {}, "flsea-heldout": {}}
    shards_needed = set()
    start = 0
    for r in recs:
        mine = frames[start : start + r["frames"]]
        start += r["frames"]
        if r["frames"] < 300:
            continue
        t0, t1 = mine[0][0], mine[-1][0]
        by_shard = {}
        for stamp, s in mine:
            by_shard.setdefault(s, []).append(stamp)
        usable = {s: v for s, v in by_shard.items() if len(v) >= 3 * RUN + 20}
        used = set()
        for name, frac in (("flsea-500", 1 / 3), ("flsea-heldout", 2 / 3)):
            target = t0 + frac * (t1 - t0)
            s = min((x for x in usable if x not in used), key=lambda x: abs(np.median(usable[x]) - target))
            used.add(s)
            stamps = np.array(sorted(usable[s]))
            # starts of runs that stay inside one contiguous stretch (gaps under 0.35 s: at most a
            # dropped frame or two at 10 fps; the mirror's train/validation split leaves longer gaps)
            breaks = np.diff(stamps) / 1e7 > 0.35
            ok = [i for i in range(len(stamps) - RUN + 1) if not breaks[i : i + RUN - 1].any()]
            picks = [ok[int(round(q))] for q in np.linspace(0, len(ok) - 1, 3)]
            if len(set(picks)) < 3 or min(np.diff(picks)) < RUN:
                raise SystemExit(f"{s}: not enough room for three runs")
            for k, off in enumerate(picks):
                out[name][f"r{r['recording']:02d}{'abc'[k]}"] = [str(x) for x in stamps[off : off + RUN]]
            shards_needed.add(s)
    a_, b_ = ({x for v in out[k].values() for x in v} for k in ("flsea-500", "flsea-heldout"))
    assert not a_ & b_
    out["shards"] = sorted(shards_needed)
    out["names"] = {f"r{i:02d}": n for i, n in enumerate(NAMES)}
    (ROOT / "subsets.json").write_text(json.dumps(out, indent=1))
    print({k: sum(len(v) for v in out[k].values()) for k in ("flsea-500", "flsea-heldout")}, len(out["shards"]), "shards")


def fetch(shards):
    from huggingface_hub import hf_hub_download

    for s in shards:
        split = "train" if s.startswith("train") else "validation"
        print(hf_hub_download(REPO, f"data/{s}", repo_type="dataset", revision=REV, local_dir=ROOT / "mirror"), flush=True)


def extract(shards):
    """Write the frames of flsea-500 and flsea-heldout (PNG and depth .npy) from the shards, reading each
    shard in batches of 8 rows (a whole shard at once takes about 3 GB of memory)."""
    import io

    import pyarrow.parquet as pq
    from PIL import Image

    sub = subsets()
    wanted = {stem for name in ("flsea-500", "flsea-heldout") for stems in sub[name].values() for stem in stems}
    for s in shards:
        f = pq.ParquetFile(ROOT / "mirror" / "data" / s)
        written = 0
        for batch in f.iter_batches(batch_size=8, columns=["image", "depth"]):
            for img, dep in zip(batch.column("image").to_pylist(), batch.column("depth").to_pylist()):
                stem = img["path"].split(".")[0]
                if stem not in wanted:
                    continue
                png = ROOT / "frames" / f"{stem}.png"
                npy = ROOT / "frames" / f"{stem}.depth.npy"
                if png.exists() and npy.exists():
                    continue
                png.parent.mkdir(parents=True, exist_ok=True)
                Image.open(io.BytesIO(img["bytes"])).convert("RGB").save(png)
                np.save(npy, np.asarray(Image.open(io.BytesIO(dep["bytes"])), np.float32))
                written += 1
        print(common.stamp(), "extracted", s, written, "frames", flush=True)
    missing = [s for s in wanted if not (ROOT / "frames" / f"{s}.png").exists()]
    print(common.stamp(), f"{len(wanted) - len(missing)} of {len(wanted)} wanted frames present", flush=True)


# --- sets ---------------------------------------------------------------------------------------

CLIP_SHARD = "train-00010-of-00109.parquet"
CLIP_ROWS = (50, 110)  # first row, one past the last, in file order (= time order)


def clip():
    """Cut the clip `canyon` from its shard: PNG frames, depth as float32 .npy, and an mp4 for adapters that
    read video files. Checks that the rows are consecutive frames (0.1 s apart, no gap over 0.15 s)."""
    import io
    import subprocess

    import pyarrow.parquet as pq
    from PIL import Image

    out = common.CLIPS / "canyon" / "p1"
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "depth").mkdir(parents=True, exist_ok=True)
    f = pq.ParquetFile(ROOT / "mirror" / "data" / CLIP_SHARD)
    row, stems = 0, []
    a, b = CLIP_ROWS
    for batch in f.iter_batches(batch_size=8, columns=["image", "depth"]):
        for img, dep in zip(batch.column("image").to_pylist(), batch.column("depth").to_pylist()):
            if a <= row < b:
                n = row - a + 1
                stems.append(int(img["path"].split(".")[0]))
                Image.open(io.BytesIO(img["bytes"])).convert("RGB").save(out / "frames" / f"{n:06d}.png")
                d = np.array(Image.open(io.BytesIO(dep["bytes"])), np.float32)
                d[~(np.isfinite(d) & (d > 0))] = np.nan
                np.save(out / "depth" / f"{n:06d}.npy", d)
            row += 1
        if row >= b:
            break
    gaps = np.diff(np.array(stems) / 1e7)
    assert len(stems) == b - a and gaps.max() < 0.15 and gaps.min() > 0.05, (len(stems), gaps.min(), gaps.max())
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "10", "-i", str(out / "frames" / "%06d.png"),
                    "-c:v", "libx264", "-preset", "slow", "-crf", "12", "-pix_fmt", "yuv420p", str(out / "p1.mp4")],
                   check=True)
    first = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(stems[0] / 1e7))
    common.write_json(out.parent / "clip.json", {"shard": CLIP_SHARD, "rows": list(CLIP_ROWS), "first_frame_utc": first,
                                                "stems": stems, "fps": 10, "license": "CC BY-NC-SA 4.0",
                                                "credit": "FLSea-VI, Y. Randall and T. Treibitz (arXiv 2302.12772)"})
    print(common.stamp(), f"clip canyon: {len(stems)} frames from {first} UTC, gaps {gaps.min():.3f}-{gaps.max():.3f} s")


def subsets() -> dict:
    return json.loads((ROOT / "subsets.json").read_text())


def sequences(name):
    from depthbench import data

    out = []
    for seq_name, stems in sorted(subsets()[name].items()):
        paths = [ROOT / "frames" / f"{s}.png" for s in stems]
        out.append(data.Sequence(name, seq_name, paths, None))
    return out


def gt_sequence(name, seq):
    d = np.stack([np.load(p.with_suffix("").with_suffix(".depth.npy")) for p in seq.paths]).astype(np.float32)
    d[~(np.isfinite(d) & (d > 0))] = np.nan
    return {"depth": d, "masks": {"sky": np.zeros(d.shape, bool)}, "first": None}


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "index":
        index()
    elif what == "plan":
        plan()
    elif what == "choose":
        choose()
    elif what == "fetch":
        fetch(sys.argv[2:] or subsets()["shards"])
    elif what == "clip":
        clip()
    elif what == "extract":
        extract(sys.argv[2:] or subsets()["shards"])

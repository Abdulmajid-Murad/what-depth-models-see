"""Lotus-2's outputs (infer.py --task_name depth: depth_npy/<frame>.npy, disparity in [0, 1], larger = nearer)
as a depthbench prediction of one sequence: raw = that map, depth = 1 / raw (inf where raw is 0), kind
affine-disparity, and p1.json beside it for write_meta.py. Needs only NumPy.

    python to_pred_lotus2.py NPY_DIR OUT_FOLDER

Seconds per frame come from the times the maps were written (the official script does not report them);
the peak GPU memory from run.json beside NPY_DIR (lotus2_clip.py), if it is there.
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

files = sorted(glob.glob(sys.argv[1] + "/*.npy"))
out = Path(sys.argv[2])
raw = np.stack([np.load(f) for f in files]).astype(np.float32)
out.mkdir(parents=True, exist_ok=True)
with np.errstate(divide="ignore"):
    depth = np.where(raw > 0, 1.0 / raw, np.inf).astype(np.float32)
times = sorted(os.path.getmtime(f) for f in files)
run = Path(sys.argv[1]).parent / "run.json"
peak = json.loads(run.read_text()).get("peak_gpu_gb") if run.exists() else None
(out / "p1.json").write_text(json.dumps({"frames": len(raw), "output_size": list(raw.shape[1:]), "raw_min": float(raw.min()),
                                         "raw_max": float(raw.max()), "steps": 10, "seed": 0, "script": "infer.py --task_name depth",
                                         "seconds_per_frame": round((times[-1] - times[0]) / max(1, len(times) - 1), 3),
                                         "peak_gpu_gb": peak}, indent=1))
np.savez(out / "p1.tmp.npz", raw=raw.astype(np.float16), depth=depth, kind=np.array("affine-disparity"))
(out / "p1.tmp.npz").replace(out / "p1.npz")
print("lotus-2", raw.shape, float(raw.min()), float(raw.max()))

"""Iris-Z small (weights speridlabs/iris-z, SDK speridlabs/iris-z-sdk) on one folder of frames, as
`python -m iris_z.sample depth --model small` runs it: text encoder not loaded, resolution chosen by the SDK
(1024 for frames of 0.5 MP or more), 4 steps. SEEDS = 1 is the command line's default (seed 0) and the
setting of the post; SEEDS = 10 is the setting of the paper's benchmarks (seeds 0..9, the SDK's own median
ensemble).

    <iris-z-sdk env python> iris_z_clip.py FRAMES_DIR OUT_NPZ SEEDS

Writes raw (T, h, w) float16 = the relative log depth at the frames' size (the model predicts distance along
the ray), depth = exp(raw), kind affine-log, the sky mask the model gives, and a small JSON beside it (read
by write_meta.py).
"""
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from iris_z import IrisZPipeline

frames_dir, out, seeds = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
paths = sorted(glob.glob(frames_dir + "/*.png"))
t0 = time.time()
pipeline = IrisZPipeline.from_pretrained("speridlabs/iris-z", variant="small", load_text_encoder=False)
load = time.time() - t0
torch.cuda.reset_peak_memory_stats()
logs, skies = [], []
t0 = time.time()
for k, path in enumerate(paths):
    output = pipeline.image_to_depth(Image.open(path), resolution=None, steps=4, seeds=tuple(range(seeds)))
    logs.append(output.log_depth)
    skies.append(output.sky_mask)
    if k in (0, 1, 9) or k % 20 == 19:
        print(f"{k + 1}/{len(paths)} frames, {(time.time() - t0) / (k + 1):.2f} s/frame, internal {output.log_depth_internal.shape}, "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
seconds = time.time() - t0
raw = np.stack(logs).astype(np.float32)
out.parent.mkdir(parents=True, exist_ok=True)
np.savez(out, raw=raw.astype(np.float16), depth=np.exp(raw).astype(np.float32), kind=np.array("affine-log"), sky=np.stack(skies))
info = {"frames": len(paths), "frame_size": list(raw.shape[1:]), "model_size": list(output.log_depth_internal.shape), "seeds": seeds, "steps": 4,
        "seconds_per_frame": round(seconds / len(paths), 3), "load_seconds": round(load, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "sky_share": float(np.mean(skies)),
        "raw_min": float(raw.min()), "raw_max": float(raw.max())}
out.with_suffix(".json").write_text(json.dumps(info, indent=1))
print(info, flush=True)

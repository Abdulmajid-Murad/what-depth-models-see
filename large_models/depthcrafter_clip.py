"""DepthCrafter (Tencent/DepthCrafter v1.0.1) on one sequence of frames, as its run.py runs a video: frames
resized to multiples of 64 (longest side at most 1024), 5 steps, guidance 1.0, windows of 110 frames
overlapping by 25, seed 42, model CPU offload, output averaged over channels and normalized to [0, 1] over
the sequence (disparity: larger = nearer). The only change: the frames are read from the clip's PNG files
instead of a video file (so no second lossy encoding), resized with OpenCV.

    <DepthCrafter env python> depthcrafter_clip.py FRAMES_DIR OUT_NPZ

DEPTHCRAFTER_REPO is the checkout of Tencent/DepthCrafter (default $DEPTH_LAB/repos/DepthCrafter).
Writes raw (T, h, w) float16 = the normalized disparity resized back to the frames' size (bilinear),
depth = 1 / raw (inf where raw is 0), kind affine-disparity, and a small JSON beside it (read by
write_meta.py).
"""
import glob
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(os.environ.get("DEPTHCRAFTER_REPO", Path(os.environ.get("DEPTH_LAB", "lab")) / "repos" / "DepthCrafter"))
sys.path.insert(0, str(REPO))
from diffusers.training_utils import set_seed  # noqa: E402

from depthcrafter.inference import DepthCrafterInference  # noqa: E402

frames_dir, out = sys.argv[1], Path(sys.argv[2])
paths = sorted(glob.glob(frames_dir + "/*.png"))
images = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in paths]
H0, W0 = images[0].shape[:2]
max_res = 1024
h, w = round(H0 / 64) * 64, round(W0 / 64) * 64
if max(h, w) > max_res:
    scale = max_res / max(H0, W0)
    h, w = round(H0 * scale / 64) * 64, round(W0 * scale / 64) * 64
frames = np.stack([cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA if w < W0 else cv2.INTER_LINEAR) for im in images]).astype("float32") / 255.0
print(len(frames), "frames", (H0, W0), "->", (h, w), flush=True)

t0 = time.time()
inference = DepthCrafterInference("tencent/DepthCrafter", "stabilityai/stable-video-diffusion-img2vid-xt", cpu_offload="model")
load = time.time() - t0
set_seed(42)
torch.cuda.reset_peak_memory_stats()
t0 = time.time()
with torch.inference_mode():
    res = inference.pipe(frames, height=h, width=w, output_type="np", guidance_scale=1.0, num_inference_steps=5,
                         window_size=110, overlap=25, track_time=False).frames[0]
seconds = time.time() - t0
res = res.sum(-1) / res.shape[-1]
res = (res - res.min()) / (res.max() - res.min())
raw = np.stack([cv2.resize(m.astype(np.float32), (W0, H0), interpolation=cv2.INTER_LINEAR) for m in res])
with np.errstate(divide="ignore"):
    depth = np.where(raw > 0, 1.0 / raw, np.inf).astype(np.float32)
out.parent.mkdir(parents=True, exist_ok=True)
np.savez(out, raw=raw.astype(np.float16), depth=depth, kind=np.array("affine-disparity"))
info = {"frames": len(frames), "frame_size": [H0, W0], "model_size": [h, w], "seconds_per_frame": round(seconds / len(frames), 3),
        "load_seconds": round(load, 1), "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "steps": 5, "window": 110, "overlap": 25, "seed": 42, "cpu_offload": "model"}
out.with_suffix(".json").write_text(json.dumps(info, indent=1))
print(info, flush=True)

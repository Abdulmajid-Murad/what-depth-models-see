"""π⁴ (yyfz/Pi4, weights yyfz233/Pi4) on one folder of frames, as its example.py runs an image folder:
`load_images` (longest side 512, sides rounded to multiples of 16, Lanczos), every frame in one forward
pass, geometry only (no query frame). Needs a GPU with native bfloat16.

    PYTHONPATH=<Pi4 checkout> <Pi4 env python> pi4_clip.py FRAMES_DIR OUT_NPZ

Writes raw (T, h, w) float16 = z of the local point maps, depth = z times the model's metric scale,
kind metric (an approximate metric scale, as for π³X), the confidence, the camera poses, and a small JSON
beside it (read by write_meta.py).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from pi4 import Pi4
from pi4.io import load_images

frames_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
frames, metadata = load_images(frames_dir, stride=1, max_frames=None, max_size=512)
print(f"{len(frames)} frames at {frames.shape[2]}x{frames.shape[1]}", flush=True)
images = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float().div_(255).unsqueeze(0).cuda()
t0 = time.time()
model = Pi4.from_pretrained("yyfz233/Pi4").cuda()
load = time.time() - t0
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
t0 = time.time()
with torch.inference_mode():
    prediction = model(images, query_frame=None)
torch.cuda.synchronize()
seconds = time.time() - t0
print({k: tuple(v.shape) for k, v in prediction.items() if hasattr(v, "shape")}, flush=True)
points = prediction["local_points"][0].float().cpu().numpy()
scale = float(prediction["metric_scale"].float().reshape(-1)[0])
raw = points[..., 2].astype(np.float32)
out.parent.mkdir(parents=True, exist_ok=True)
np.savez(out, raw=raw.astype(np.float16), depth=(raw * scale).astype(np.float32), kind=np.array("metric"),
         confidence=prediction["confidence"][0].float().cpu().numpy().astype(np.float16),
         extrinsics=prediction["camera_poses"][0].float().cpu().numpy().astype(np.float32))
info = {"frames": len(frames), "model_size": [int(frames.shape[1]), int(frames.shape[2])], "metric_scale": scale,
        "seconds_per_frame": round(seconds / len(frames), 4), "load_seconds": round(load, 1),
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "pass": "all frames in one forward pass"}
out.with_suffix(".json").write_text(json.dumps(info, indent=1))
print(info, flush=True)

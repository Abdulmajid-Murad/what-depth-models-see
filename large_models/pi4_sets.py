"""π⁴ on every sequence of a depthbench set, written as predictions the scorer reads
(pred/<SET>/pi4/<MODE>/<sequence>.npz + meta.json). The inference path of pi4_clip.py and the official
example.py: frames resized as pi4.io.load_images resizes them (longest side 512, sides rounded to multiples
of 16, Lanczos), geometry only (no query frame).

    PYTHONPATH=<checkout>/src <Pi4 env python> pi4_sets.py SET [video|image]

video: all frames of a sequence in one forward pass; image: each frame alone (one metric scale per frame).
DEPTH_LAB points at the lab folder; DEPTH_MACHINE names the machine in meta.json.
"""
import os
import subprocess
import sys
import time

from depthbench import common

import numpy as np
import torch
from PIL import Image, ImageOps

from depthbench import data
from pi4 import Pi4

set_name = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "video"  # video: one pass per sequence; image: each frame alone
out = common.PRED / set_name / "pi4" / mode
out.mkdir(parents=True, exist_ok=True)
meta_path = out / "meta.json"
meta = common.read_json(meta_path) if meta_path.exists() else {"sequences": {}}
commit = subprocess.run(["git", "-C", str(common.REPOS / "Pi4"), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
meta.update(key="pi4", family="E", repo="Pi4", repo_commit=commit, weights="yyfz233/Pi4", precision="bf16", setting=mode,
            set=set_name, folder=mode, known_k=False, options={"max_size": 512, "pass": "all frames of a sequence in one forward pass" if mode == "video" else "each frame alone"},
            machine=os.environ.get("DEPTH_MACHINE", "rented RTX A6000 48 GB"), started=common.stamp())
model = Pi4.from_pretrained("yyfz233/Pi4").cuda()
for seq in data.sequences(set_name):
    if (out / f"{seq.name}.npz").exists():
        continue
    images = []
    for p in seq.paths:
        with Image.open(p) as im:
            images.append(ImageOps.exif_transpose(im).convert("RGB"))
    width, height = images[0].size
    scale = 512 / max(height, width)
    target = (max(16, round(width * scale / 16) * 16), max(16, round(height * scale / 16) * 16))
    frames = np.stack([np.asarray(im.resize(target, Image.Resampling.LANCZOS)) for im in images])
    x = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float().div_(255).unsqueeze(0).cuda()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        if mode == "video":
            prediction = model(x, query_frame=None)
            parts = [prediction]
        else:
            parts = [model(x[:, t : t + 1], query_frame=None) for t in range(x.shape[1])]
            prediction = {k: torch.cat([p[k] for p in parts], dim=1) for k in ("local_points", "confidence", "camera_poses")}
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    scales = [float(p["metric_scale"].float().reshape(-1)[0]) for p in parts]
    metric = scales[0]
    points = prediction["local_points"][0].float().cpu().numpy()
    raw = points[..., 2].astype(np.float32)
    per_frame = np.asarray(scales if mode == "image" else [metric] * len(raw), np.float32)[:, None, None]
    tmp = out / f"{seq.name}.tmp.npz"
    np.savez(tmp, raw=raw.astype(np.float16), depth=(raw * per_frame).astype(np.float32), kind=np.array("metric"),
             confidence=prediction["confidence"][0].float().cpu().numpy().astype(np.float16),
             extrinsics=prediction["camera_poses"][0].float().cpu().numpy().astype(np.float32))
    tmp.replace(out / f"{seq.name}.npz")
    peak = torch.cuda.max_memory_allocated() / 2**30
    meta["sequences"][seq.name] = {"frames": len(frames), "frame_size": [height, width], "output_size": list(raw.shape[1:]),
                                   "seconds_per_frame": round(seconds / len(frames), 4), "peak_gpu_gb": round(peak, 3), "metric_scale": scales if mode == "image" else metric}
    meta["finished"] = common.stamp()
    common.write_json(meta_path, meta)
    print(f"{common.stamp()} pi4 {mode} {set_name}/{seq.name}: {len(frames)} frames, {seconds / len(frames):.3f} s/frame, peak {peak:.2f} GB, out {raw.shape}", flush=True)
    del prediction, x
print("PI4_SET_DONE", set_name, flush=True)

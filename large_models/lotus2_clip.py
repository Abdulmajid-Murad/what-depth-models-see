"""Lotus-2 (EnVision-Research/Lotus-2; LoRA weights jingheya/Lotus-2 on black-forest-labs/FLUX.1-dev) on one
folder of frames: the repository's infer.py with its defaults for depth (core predictor, local continuity
module, then 10 detail-sharpening steps; seed 0; bfloat16). It downloads the LoRA weights itself and writes
OUTPUT_DIR/depth_npy/<frame>.npy: affine-invariant disparity in [0, 1], larger = nearer.

    <Lotus-2 env python> lotus2_clip.py LOTUS2_REPO FRAMES_DIR OUTPUT_DIR

One change to how the weights load: FLUX.1-dev's transformer is stored in bfloat16 and infer.py casts it to
bfloat16 after loading; here it is loaded in bfloat16 directly (the same values), so that the float32 copy
(about 48 GB of host memory) is never made. The peak GPU memory goes to OUTPUT_DIR/run.json.
"""
import json
import os
import sys

import torch
import diffusers

repo, frames_dir, output_dir = (os.path.abspath(p) for p in sys.argv[1:4])

_orig = diffusers.FluxTransformer2DModel.from_pretrained.__func__


def _bf16(cls, *a, **k):
    k.setdefault("torch_dtype", torch.bfloat16)
    return _orig(cls, *a, **k)


diffusers.FluxTransformer2DModel.from_pretrained = classmethod(_bf16)

os.chdir(repo)
sys.path.insert(0, repo)
import infer  # noqa: E402  (the repository's infer.py)

infer.main(infer.parse_args(["--input_dir", frames_dir, "--output_dir", output_dir, "--seed", "0", "--task_name", "depth"]))
peak = round(torch.cuda.max_memory_allocated() / 2**30, 2)
print("peak GPU GB", peak)
with open(os.path.join(output_dir, "run.json"), "w") as f:
    json.dump({"peak_gpu_gb": peak}, f)

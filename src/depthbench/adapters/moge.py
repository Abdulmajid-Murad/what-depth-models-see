"""MoGe-2 (Wang et al., arXiv 2507.02546) and MoGe-3 (Aug 2026), official code `microsoft/MoGe`.

Official inference: `MoGeModel.infer(image)` with its defaults: resolution_level 9 (the most tokens),
float32, force_projection and apply_mask on; MoGe-3 also applies three sparse volumetric refinement
steps (`refine_steps=3`). Outputs come at the input's resolution: metric depth (z), a point map,
normalized intrinsics and a validity mask (invalid pixels are set to infinity). With a known focal
length the horizontal field of view is passed as `fov_x`.

Options: steps=N (MoGe-3 refinement steps), per_step=1 (store the depth after every step, for the chart
of refinement steps).
MoGe-3's refiner runs on FlexGEMM (Triton kernels), installed without its optional CUDA build.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from .base import Adapter, Output, to_numpy

MODELS = {
    "moge2-l": ("v2", "Ruicheng/moge-2-vitl-normal", "cb0e8bbd6b"),
    "moge3-l": ("v3", "Ruicheng/moge-3-vitl", "184008f877"),
    "moge3-g": ("v3", "Ruicheng/moge-3-vitg", None),
}


class MoGeAdapter(Adapter):
    family = "B"
    settings = ("image",)
    repo = "MoGe"
    precision = "fp32"  # the official default (use_fp16=False)

    def load(self):
        self.add_repo_to_path()
        version, repo, revision = MODELS[self.key]
        module = __import__(f"moge.model.{version}", fromlist=["MoGeModel"])
        weights = hf_hub_download(repo, "model.pt", revision=revision)
        self.model = module.MoGeModel.from_pretrained(weights).to(self.device).eval()
        self.version = version
        self.weight_files = [Path(weights)]

    @torch.no_grad()
    def predict(self, frames, setting, K=None):
        steps = int(self.options.get("steps", 3))
        per_step = bool(self.options.get("per_step", 0))
        depths, intr, valid, step_depths = [], [], [], []
        for t, rgb in enumerate(frames):
            h, w = rgb.shape[:2]
            image = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float() / 255
            kwargs = {"use_fp16": self.precision == "fp16"}
            if K is not None:
                kwargs["fov_x"] = math.degrees(2 * math.atan(w / (2 * float(K[t][0, 0]))))
            if self.version == "v3":
                kwargs.update(refine_steps=steps, return_per_step=per_step)
            out = self.model.infer(image, **kwargs)
            depths.append(to_numpy(out["depth"]))
            k = to_numpy(out["intrinsics"]).astype(np.float64)
            k[0] *= w
            k[1] *= h
            intr.append(k)
            if out.get("mask") is not None:
                valid.append(to_numpy(out["mask"]).astype(bool))
            if per_step:
                step_depths.append(np.stack([to_numpy(d) for d in out["depth_per_step"]]))
        depth = np.stack(depths).astype(np.float32)
        extras = {"intrinsics": np.stack(intr).astype(np.float32)}
        if valid:
            extras["valid"] = np.stack(valid)
        if per_step:
            extras["depth_per_step"] = np.stack(step_depths).astype(np.float16)  # (T, steps + 1, H, W)
        info = {"resolution_level": 9, "refine_steps": steps if self.version == "v3" else None, "focal_given": K is not None}
        return Output(raw=depth.copy(), depth=depth, kind="metric", extras=extras, info=info)


def make(key: str):
    return type(f"MoGe_{key}", (MoGeAdapter,), {})

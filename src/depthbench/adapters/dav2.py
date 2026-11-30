"""Depth Anything V2 (Yang et al., NeurIPS 2024), official code `DepthAnything/Depth-Anything-V2`.

Official inference: `DepthAnythingV2.infer_image(bgr, input_size=518)`: shorter side resized to 518
(multiple of 14, aspect kept, bicubic), ImageNet normalization, float32; the output is affine-invariant
disparity, bilinearly upsampled (align_corners) to the input size. `depth` is 1 / disparity (inf where
the disparity is not positive); it is only defined up to an affine map in inverse depth.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download

from .base import Adapter, Output

CONFIGS = {
    "s": dict(encoder="vits", features=64, out_channels=[48, 96, 192, 384], repo="depth-anything/Depth-Anything-V2-Small"),
    "b": dict(encoder="vitb", features=128, out_channels=[96, 192, 384, 768], repo="depth-anything/Depth-Anything-V2-Base"),
    "l": dict(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024], repo="depth-anything/Depth-Anything-V2-Large"),
}
# The weights the post used (depthbench.fetch); Base was not run.
REVISIONS = {"depth-anything/Depth-Anything-V2-Small": "03876f8651", "depth-anything/Depth-Anything-V2-Large": "cbbb86a30c"}


class DAv2Adapter(Adapter):
    family = "A"
    settings = ("image",)
    repo = "Depth-Anything-V2"
    precision = "fp32"  # the official default
    size = "l"
    input_size = 518

    def load(self):
        self.add_repo_to_path()
        from depth_anything_v2.dpt import DepthAnythingV2

        cfg = dict(CONFIGS[self.size])
        repo = cfg.pop("repo")
        weights = hf_hub_download(repo, f"depth_anything_v2_{cfg['encoder']}.pth", revision=REVISIONS.get(repo))
        model = DepthAnythingV2(**cfg)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        self.model = model.to(self.device).eval()
        self.weight_files = [Path(weights)]

    @torch.no_grad()
    def predict(self, frames, setting, K=None):
        out = []
        for rgb in frames:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            with self.autocast():
                disparity = self.model.infer_image(bgr, self.input_size)  # (H, W) numpy, float32
            out.append(disparity.astype(np.float32))
        raw = np.stack(out)
        with np.errstate(divide="ignore"):
            depth = np.where(raw > 0, 1.0 / raw, np.inf).astype(np.float32)
        return Output(raw=raw, depth=depth, kind="affine-disparity", info={"input_size": self.input_size})


def sized(size: str):
    return type(f"DAv2{size.upper()}", (DAv2Adapter,), {"size": size})

"""Pixel-Perfect Depth (Xu et al., NeurIPS 2025; `gangweix/Pixel-Perfect-Depth`, code repos/ppd), the
Hub checkpoint `ppd.pth` with Depth Anything V2 Large semantics, as `depthbench.run` runs it: seed 666, 4 sampling
steps, `infer_image` (resize to the training area 1024x768 keeping the aspect ratio), output bilinearly
resized to the image. Its autocast picks bf16 whenever torch reports support, emulation included; the
adapter runs fp16, the code's own fallback. Checkpoints are loaded with strict=False as the official script does (and
weights_only=True). Output: affine-invariant log depth ("latent + 0.5"); depth = exp(output).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from .base import Adapter, Output


class PPDAdapter(Adapter):
    key = "ppd"
    family = "C"
    settings = ("image",)
    repo = "ppd"
    precision = "fp16"

    def load(self):
        self.add_repo_to_path()
        if self.precision != "bf16":
            torch.cuda.is_bf16_supported = lambda *a, **k: False
        _load = torch.load
        torch.load = lambda f, map_location=None, **kw: _load(f, map_location=map_location, weights_only=True)
        try:
            from ppd.models.ppd import PixelPerfectDepth

            semantics = hf_hub_download("depth-anything/Depth-Anything-V2-Large", "depth_anything_v2_vitl.pth", revision="cbbb86a30c")
            weights = hf_hub_download("gangweix/Pixel-Perfect-Depth", "ppd.pth", revision="be33763bc1")
            model = PixelPerfectDepth(semantics_model="DA2", semantics_pth=semantics, sampling_steps=int(self.options.get("steps", 4)))
            missing, unexpected = model.load_state_dict(torch.load(weights, map_location="cpu"), strict=False)
        finally:
            torch.load = _load
        self.load_report = {"missing": len(missing), "unexpected": len(unexpected), "missing_examples": list(missing)[:5]}
        self.model = model.to(self.device).eval()
        self.weight_files = [Path(weights), Path(semantics)]

    @torch.no_grad()
    def predict(self, frames, setting, K=None):
        torch.manual_seed(666)
        np.random.seed(666)
        out = []
        for rgb in frames:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            H, W = rgb.shape[:2]
            depth, _ = self.model.infer_image(bgr)
            depth = F.interpolate(depth.float(), size=(H, W), mode="bilinear", align_corners=False)[0, 0]
            out.append(depth.cpu().numpy())
        raw = np.stack(out).astype(np.float32)
        return Output(raw=raw, depth=np.exp(raw).astype(np.float32), kind="affine-log",
                      info={"sampling_steps": int(self.options.get("steps", 4)), "seed": 666, "load": self.load_report})

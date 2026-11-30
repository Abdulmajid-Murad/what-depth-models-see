"""Models run through their Hugging Face transformers checkpoints, as their model cards show:
processor -> model -> predicted_depth, interpolated to the image size (bicubic, as the cards do).

- dpt-large: Intel/dpt-large (DPT, Ranftl et al., ICCV 2021). The Hub processor resizes every image to
  384x384 without keeping the aspect ratio (keep_aspect_ratio false); that is the Hub's inference path and
  is used as is. Output: relative inverse depth.
- distill-any-depth-l: xingyang1/Distill-Any-Depth-Large-hf (Depth Anything V2 architecture, other
  training). Its processor keeps the aspect ratio at 518. Output: relative inverse depth.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .base import Adapter, Output

MODELS = {
    "dpt-large": ("Intel/dpt-large", "bc15f29aa3a80d532f2ed650b5e16ac48d8958f9", "DPTForDepthEstimation"),
    "distill-any-depth-l": ("xingyang1/Distill-Any-Depth-Large-hf", "22c685bb9cd0d99520f2438644d2a9ad2cea41dc", "AutoModelForDepthEstimation"),
}


class HFDepthAdapter(Adapter):
    family = "A"
    settings = ("image",)
    precision = "fp32"

    def load(self):
        import transformers

        repo, revision, cls = MODELS[self.key]
        self.processor = transformers.AutoImageProcessor.from_pretrained(repo, revision=revision)
        self.model = getattr(transformers, cls).from_pretrained(repo, revision=revision).to(self.device).eval()
        from huggingface_hub import hf_hub_download

        self.weight_files = [Path(hf_hub_download(repo, "model.safetensors", revision=revision))]

    @torch.no_grad()
    def predict(self, frames, setting, K=None):
        out = []
        for rgb in frames:
            inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
            with self.autocast():
                pred = self.model(**inputs).predicted_depth
            pred = F.interpolate(pred[:, None].float(), size=rgb.shape[:2], mode="bicubic", align_corners=False)[0, 0]
            out.append(pred.cpu().numpy())
        raw = np.stack(out).astype(np.float32)
        with np.errstate(divide="ignore"):
            depth = np.where(raw > 0, 1.0 / raw, np.inf).astype(np.float32)
        return Output(raw=raw, depth=depth, kind="affine-disparity",
                      info={"processor": {k: v for k, v in self.processor.to_dict().items() if k in ("size", "keep_aspect_ratio", "ensure_multiple_of")}})


def make(key):
    return type(f"HF_{key}", (HFDepthAdapter,), {})

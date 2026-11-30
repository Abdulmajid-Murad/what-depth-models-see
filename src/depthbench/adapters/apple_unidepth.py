"""Depth Pro (Bochkovskii et al., ICLR 2025; `apple/ml-depth-pro`) and UniDepth V2 (Piccinelli et al.;
`lpiccinelli-eth/UniDepth`).

Depth Pro, official inference: `create_model_and_transforms(precision=torch.half)` as in its CLI
(`cli/run.py`), then `model.infer(image, f_px)`: the image is resized to 1536x1536, the network predicts
canonical inverse depth and a field of view; inverse depth = canonical * W / f_px, bilinearly resized
to the input, depth = 1 / clamp(inverse depth, 1e-4, 1e4). `raw` is the canonical inverse depth at
the input size, i.e. inverse depth * f_px / W (the same normalization as Depth Pro 2).

UniDepth V2, official inference: `UniDepthV2.from_pretrained(repo)`, `model.infer(rgb[, camera])`:
padding to its ratio bounds, resize into its pixel bounds (resolution_level left unset, as in the
README examples: the full training range), bilinear post-processing to the input size. Outputs: metric
z (`depth`), points, intrinsics, confidence. `wandb` (a training import) is replaced by an empty module.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from .base import Adapter, Output, to_numpy


class DepthProAdapter(Adapter):
    key = "depthpro"
    family = "B"
    settings = ("image",)
    repo = "ml-depth-pro"
    precision = "fp16"  # the official CLI runs model.half()

    def load(self):
        self.add_repo_to_path("src")
        from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT, create_model_and_transforms
        from dataclasses import replace

        weights = hf_hub_download("apple/DepthPro", "depth_pro.pt", revision="ccd1350a77")
        config = replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=None)
        model, self.transform = create_model_and_transforms(config=config, device=self.device, precision=self.dtype)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing = [k for k in missing if "fc_norm" not in k]  # the official loader allows exactly these
        if missing or unexpected:
            raise RuntimeError(f"Depth Pro weights: missing {missing[:5]}, unexpected {unexpected[:5]}")
        self.model = model.eval()
        self.weight_files = [Path(weights)]

    @torch.no_grad()
    def predict(self, frames, setting, K=None):
        raws, depths, focals = [], [], []
        for t, rgb in enumerate(frames):
            W = rgb.shape[1]
            f_px = None if K is None else torch.tensor(float(K[t][0, 0]), device=self.device)
            p = self.model.infer(self.transform(rgb), f_px=f_px)
            depth = to_numpy(p["depth"])
            f = float(p["focallength_px"])
            depths.append(depth)
            raws.append(f / (W * depth))
            focals.append(f)
        depth = np.stack(depths).astype(np.float32)
        T, h, w = depth.shape
        intr = np.zeros((T, 3, 3), np.float32)
        intr[:, 0, 0] = intr[:, 1, 1] = focals
        intr[:, 0, 2], intr[:, 1, 2], intr[:, 2, 2] = w / 2, h / 2, 1
        return Output(raw=np.stack(raws).astype(np.float32), depth=depth, kind="metric", extras={"intrinsics": intr},
                      info={"focal_given": K is not None, "focal_px": [round(f, 2) for f in focals]})


class UniDepthAdapter(Adapter):
    key = "unidepth-v2-l"
    family = "B"
    settings = ("image",)
    repo = "UniDepth"
    precision = "fp32"

    def load(self):
        self.add_repo_to_path()
        sys.modules.setdefault("wandb", types.ModuleType("wandb"))
        from unidepth.models import UniDepthV2

        repo, revision = "lpiccinelli/unidepth-v2-vitl14", "52b349b514"
        weights = hf_hub_download(repo, "model.safetensors", revision=revision)
        hf_hub_download(repo, "config.json", revision=revision)
        model = UniDepthV2.from_pretrained(str(Path(weights).parent), strict=True)
        self.model = model.to(self.device).eval()
        self.weight_files = [Path(weights)]

    @torch.no_grad()
    def predict(self, frames, setting, K=None):
        depths, intr, conf = [], [], []
        for t, rgb in enumerate(frames):
            image = torch.from_numpy(rgb).permute(2, 0, 1)
            camera = None if K is None else torch.as_tensor(np.asarray(K[t], np.float32))
            with self.autocast():
                p = self.model.infer(image, camera)
            depths.append(to_numpy(p["depth"])[0, 0])
            intr.append(to_numpy(p["intrinsics"])[0])
            conf.append(to_numpy(p["confidence"])[0, 0])
        depth = np.stack(depths).astype(np.float32)
        return Output(raw=depth.copy(), depth=depth, kind="metric",
                      extras={"intrinsics": np.stack(intr).astype(np.float32), "confidence": np.stack(conf).astype(np.float16)},
                      info={"focal_given": K is not None, "resolution_level": getattr(self.model, "resolution_level", None)})

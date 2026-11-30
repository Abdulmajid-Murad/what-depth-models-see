"""Depth Anything 3 (Lin et al., arXiv 2511.10647), official code `ByteDance-Seed/depth-anything-3`.

Official inference: `DepthAnything3.inference(images, process_res=504,
process_res_method="upper_bound_resize")`: longest side 504, each side rounded to a multiple of 14,
ImageNet normalization, autocast (bf16 if torch reports support, emulation included, else fp16; the
adapter answers that check "no" unless precision is "bf16", so the code's own fallback, fp16, is used).
Outputs come at the processed resolution.

Models and settings:
- da3-mono-l (DA3Mono-Large): relative depth from one image (image setting only).
- da3-metric-l (DA3Metric-Large): metric depth = focal * output / 300, focal in pixels of the processed
  image (README; `utils/alignment.apply_metric_scaling`). Without a known focal length the output is
  depth up to an unknown scale (kind "scale").
- da3-l, da3-g (DA3-Large-1.1, DA3-Giant-1.1, any-view): image = each frame alone; video = all frames of
  a sequence in one pass (pieces of the clip have 33 to 35 frames, Spring sequences 48 to 50);
  frames-N = windows of N frames overlapping by N // 4 stitched by one scale per window ("our
  windowing"). Depth is up to one scale per pass; the model also returns cameras and a confidence.

The package's export module (trimesh, open3d, moviepy) and its pose-alignment dependency (evo) are not
needed for inference and are replaced by empty modules.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from .base import Adapter, Output, stitch_scale, windows

MODELS = {
    "da3-mono-l": ("depth-anything/DA3MONO-LARGE", "f465978e61", "da3mono-large"),
    "da3-metric-l": ("depth-anything/DA3METRIC-LARGE", "4010e39f36", "da3metric-large"),
    "da3-l": ("depth-anything/DA3-LARGE-1.1", "0e109ae307", "da3-large"),
    "da3-g": ("depth-anything/DA3-GIANT-1.1", "72ee9f89ce", "da3-giant"),
}


def _stub_unused_modules():
    export = types.ModuleType("depth_anything_3.utils.export")
    export.export = None
    sys.modules.setdefault("depth_anything_3.utils.export", export)
    for name in ("evo", "evo.core", "evo.core.trajectory"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["evo.core.trajectory"].PosePath3D = None


class DA3Adapter(Adapter):
    family = "E"
    repo = "depth-anything-3"
    process_res = 504

    def load(self):
        self.add_repo_to_path("src")
        _stub_unused_modules()
        if self.precision != "bf16":  # the code picks bf16 whenever torch reports support, emulation included
            torch.cuda.is_bf16_supported = lambda *a, **k: False
        from depth_anything_3.api import DepthAnything3

        repo, revision, preset = MODELS[self.key]
        cfg = hf_hub_download(repo, "config.json", revision=revision)
        weights = hf_hub_download(repo, "model.safetensors", revision=revision)
        from safetensors.torch import load_file

        model = DepthAnything3(model_name=preset)
        state = load_file(weights)
        missing, unexpected = model.load_state_dict(state, strict=False)
        # DA3-*-1.1 checkpoints lack the last convolution of the ray head's auxiliary levels
        # (output_conv2_aux.{1,2,3}.2); rays are only used with use_ray_pose=True, which we never set.
        missing = [k for k in missing if ".output_conv2_aux." not in k]
        if missing or unexpected:
            raise RuntimeError(f"weights do not match: missing {missing[:5]} unexpected {unexpected[:5]}")
        self.info_load = {"missing_ok": "ray-head output_conv2_aux.{1,2,3}.2 (unused)"}
        if self.precision == "fp32":  # CUDA refuses autocast to float32: run the network without autocast

            def forward(image, extrinsics=None, intrinsics=None, export_feat_layers=None, infer_gs=False,
                        use_ray_pose=False, ref_view_strategy="saddle_balanced"):
                with torch.inference_mode():
                    return model.model(image, extrinsics, intrinsics, export_feat_layers, infer_gs, use_ray_pose, ref_view_strategy)

            model.forward = forward
        # the DPT head decodes 8 frames at a time (its chunk_size); DA3 Giant on an 8-frame clip window runs out
        # of 8 GB there. The same call with fewer frames per chunk (head_chunk, default 4); each frame is
        # decoded alone, so the output is the same.
        head = model.model.head
        head_forward, chunk = head.forward, int(self.options.get("head_chunk", 4))
        head.forward = lambda feats, H, W, patch_start_idx, chunk_size=chunk: head_forward(
            feats, H, W, patch_start_idx, chunk_size=chunk)
        self.model = model.to(self.device).eval()
        self.weight_files = [Path(weights)]
        del cfg

    def _infer(self, frames):
        p = self.model.inference(list(frames), process_res=self.process_res, process_res_method="upper_bound_resize")
        return p

    @torch.no_grad()
    def predict(self, frames, setting, K=None):
        h0, w0 = frames[0].shape[:2]
        info = {"process_res": self.process_res}
        extras = {}
        if self.key in ("da3-mono-l", "da3-metric-l") or setting == "image":
            preds = [self._infer([f]) for f in frames]
            raw = np.concatenate([p.depth for p in preds]).astype(np.float32)
            confs = [p.conf for p in preds if p.conf is not None]
            if confs:
                extras["confidence"] = np.concatenate(confs).astype(np.float16)
            skies = [p.sky for p in preds if getattr(p, "sky", None) is not None]
            if skies:
                extras["sky"] = np.concatenate(skies).astype(np.float16)
            intr = [p.intrinsics for p in preds if p.intrinsics is not None]
            if intr:
                extras["intrinsics"] = np.concatenate(intr).astype(np.float32)
        elif setting == "video":
            p = self._infer(frames)
            raw = p.depth.astype(np.float32)
            if p.conf is not None:
                extras["confidence"] = p.conf.astype(np.float16)
            if p.intrinsics is not None:
                extras["intrinsics"] = p.intrinsics.astype(np.float32)
            if p.extrinsics is not None:
                extras["extrinsics"] = p.extrinsics.astype(np.float32)
        elif setting.startswith("frames-"):
            n = int(setting.split("-")[1])
            spans = windows(len(frames), n, n // 4)
            chunks = []
            for a, b in spans:
                chunks.append((a, b, self._infer(frames[a:b]).depth))
            raw, scales = stitch_scale(chunks, len(frames))
            info.update(windows=spans, window_scales=scales, windowing="ours")
        else:
            raise ValueError(setting)
        h, w = raw.shape[1:]
        info["output_size"] = [h, w]
        if self.key == "da3-metric-l":
            if K is not None:
                Kp = np.asarray(K, np.float64)
                focal = (Kp[:, 0, 0] * (w / w0) + Kp[:, 1, 1] * (h / h0)) / 2  # pixels of the processed image
                depth = raw * (focal[:, None, None] / 300.0)
                kind = "metric"
                info["focal_processed_px"] = focal.round(2).tolist()
            else:
                depth, kind = raw.copy(), "scale"
        elif self.key == "da3-mono-l":
            depth, kind = raw.copy(), "affine-depth"
        else:
            depth, kind = raw.copy(), "scale"
        if "intrinsics" in extras:  # processed pixels -> pixels of the output maps (the same here)
            pass
        return Output(raw=raw, depth=depth.astype(np.float32), kind=kind, extras=extras, info=info)


def make(key: str):
    settings = ("image",) if key in ("da3-mono-l", "da3-metric-l") else ("image", "video") + tuple(f"frames-{n}" for n in (1, 2, 4, 8, 16, 32))
    family = {"da3-mono-l": "A", "da3-metric-l": "B"}.get(key, "E")
    return type(f"DA3_{key}", (DA3Adapter,), {"settings": settings, "family": family})

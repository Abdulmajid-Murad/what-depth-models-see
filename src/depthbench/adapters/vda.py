"""Video Depth Anything (Chen et al., CVPR 2025), official code `DepthAnything/Video-Depth-Anything`.

Official inference: `VideoDepthAnything.infer_video_depth(frames, fps, input_size=518, fp32=False)`:
shorter side 518 (multiple of 14, bicubic), windows of 32 frames advancing by 22 with 10 frames of
overlap (two of them keyframes from earlier windows), fp16 autocast, outputs bilinearly upsampled to
the frame size, then consecutive windows aligned by a least-squares scale and shift on the overlap and
cross-faded over 8 frames. The output is affine-invariant disparity (the metric variant: depth).
The CLI first shrinks frames to at most 1280 px for memory; we pass the frames at their own size to
the same function (the network input is 518 px either way), so outputs come at the frame size.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from .base import Adapter, Output

CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}
MODELS = {
    "vda-l": ("depth-anything/Video-Depth-Anything-Large", "video_depth_anything_vitl.pth", "vitl", False),
    "vda-s": ("depth-anything/Video-Depth-Anything-Small", "video_depth_anything_vits.pth", "vits", False),
    "vda-metric-l": ("depth-anything/Metric-Video-Depth-Anything-Large", "metric_video_depth_anything_vitl.pth", "vitl", True),
}
REVISIONS = {"vda-l": "7aafbcb5c6"}  # the weights the post used (depthbench.fetch); the others were not run


class VDAAdapter(Adapter):
    family = "D"
    settings = ("video",)
    repo = "Video-Depth-Anything"
    precision = "fp16"  # the official default (autocast unless --fp32)

    def load(self):
        self.add_repo_to_path()
        from video_depth_anything.video_depth import VideoDepthAnything

        repo, filename, encoder, metric = MODELS[self.key]
        weights = hf_hub_download(repo, filename, revision=REVISIONS.get(self.key))
        model = VideoDepthAnything(**CONFIGS[encoder], metric=metric)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        self.model = model.to(self.device).eval()
        if self.options.get("sdpa", 1):  # no xFormers here: fused attention instead of the q @ k^T fallback
            from .lowmem import patch_dinov2_attention

            self.patched = patch_dinov2_attention(self.model.pretrained)
        if self.options.get("chunked", 1):  # the temporal feed-forward layers act per token: run them in pieces
            from .lowmem import chunk_temporal_transformer, chunk_tokenwise

            self.chunked = chunk_tokenwise(self.model.head, chunk=8192) + chunk_temporal_transformer(self.model.head)
            import types

            from .lowmem import lean_vda_head_forward

            self.model.head.forward = types.MethodType(lean_vda_head_forward, self.model.head)
        self.metric = metric
        self.weight_files = [Path(weights)]

    @torch.no_grad()
    def predict(self, frames, setting, K=None):
        video = np.stack(frames)  # (T, H, W, 3) RGB uint8, as read_video_frames returns
        depths, _ = self.model.infer_video_depth(video, 30, input_size=518, device=self.device.type, fp32=self.precision == "fp32")
        raw = np.asarray(depths, np.float32)
        if self.metric:
            return Output(raw=raw, depth=raw.copy(), kind="metric", info={"window": 32, "overlap": 10})
        with np.errstate(divide="ignore"):
            depth = np.where(raw > 0, 1.0 / raw, np.inf).astype(np.float32)
        return Output(raw=raw, depth=depth, kind="affine-disparity", info={"window": 32, "overlap": 10})


def make(key: str):
    return type(f"VDA_{key}", (VDAAdapter,), {})

"""VGGT-1B (Wang et al., CVPR 2025; `facebookresearch/vggt`) and VGGT-Ω (arXiv 2605.15195;
`facebookresearch/vggt-omega`).

VGGT, official inference (README): `load_and_preprocess_images(paths)` in its default "crop" mode
(width 518, height scaled and rounded to a multiple of 14; landscape frames are not cropped), the
aggregator under fp16 autocast (the README picks bf16 only on compute capability 8 and up), then the
camera head and the depth head in float32, as in the README's per-head example (the point and track
heads are not run). Depth is up to one scale per pass, with the first frame as reference.

VGGT-Ω, official inference (README): `load_and_preprocess_images(paths, image_resolution=512)` in its
default "balanced" mode (about 1,024 tokens per frame, patch 16), `VGGTOmega()` with its own autocast,
which picks bf16 whenever torch reports support, emulation included; the adapter answers that check "no"
(unless precision is "bf16") and the code's fp16 branch runs. Checkpoints: `vggt_omega_1b_512.pt` (option
ckpt=512, the default, recommended for in-the-wild use) and `vggt_omega_1b_416_reproduce.pt`
(ckpt=416, image_resolution 416, "the reference for future comparisons on the reported benchmarks").

Settings: image = each frame alone; video = all frames of a sequence in one pass (33 to 50 frames);
frames-N = windows of N frames overlapping by N // 4, stitched by one scale per window ("our
windowing"). Frames are written to a temporary folder as PNG so the official loaders run unchanged.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from .base import Adapter, Output, stitch_scale, to_numpy, windows

SETTINGS = ("image", "video") + tuple(f"frames-{n}" for n in (1, 2, 4, 8, 16, 32))


class _MultiView(Adapter):
    family = "E"
    settings = SETTINGS
    precision = "fp16"

    def _paths(self, frames, folder):
        paths = []
        for i, f in enumerate(frames):
            p = Path(folder) / f"{i:06d}.png"
            Image.fromarray(f).save(p, compress_level=1)
            paths.append(str(p))
        return paths

    def _pass(self, frames):
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, frames, setting, K=None):
        info = {}
        extras = {}
        if setting == "image":
            outs = [self._pass([f]) for f in frames]
            raw = np.concatenate([o["depth"] for o in outs])
            extras["confidence"] = np.concatenate([o["conf"] for o in outs]).astype(np.float16)
            extras["intrinsics"] = np.concatenate([o["intrinsics"] for o in outs]).astype(np.float32)
        elif setting == "video":
            o = self._pass(frames)
            raw = o["depth"]
            extras.update(confidence=o["conf"].astype(np.float16), intrinsics=o["intrinsics"].astype(np.float32),
                          extrinsics=o["extrinsics"].astype(np.float32))
        elif setting.startswith("frames-"):
            n = int(setting.split("-")[1])
            spans = windows(len(frames), n, n // 4)
            chunks = [(a, b, self._pass(frames[a:b])["depth"]) for a, b in spans]
            raw, scales = stitch_scale(chunks, len(frames))
            info.update(windows=spans, window_scales=scales, windowing="ours")
        else:
            raise ValueError(setting)
        raw = raw.astype(np.float32)
        info["input_size"] = list(raw.shape[1:])
        return Output(raw=raw, depth=raw.copy(), kind="scale", extras=extras, info=info)


class VGGTAdapter(_MultiView):
    repo = "vggt"

    def load(self):
        self.add_repo_to_path()
        from vggt.models.vggt import VGGT

        weights = hf_hub_download("facebook/VGGT-1B", "model.safetensors", revision="860abec793")
        hf_hub_download("facebook/VGGT-1B", "config.json", revision="860abec793")
        model = VGGT.from_pretrained(str(Path(weights).parent), strict=True)
        model.point_head = model.track_head = None  # not run (README per-head example); frees memory
        if self.precision == "fp16" and self.options.get("half_weights", 1):
            # The aggregator runs under fp16 autocast, which casts every matmul weight to fp16 anyway;
            # keeping its weights in fp16 frees 2.4 GB (norm weights are rounded to fp16: checked).
            model.aggregator.half()
        self.model = model.to(self.device).eval()
        self.weight_files = [Path(weights)]

    def _pass(self, frames):
        from vggt.utils.load_fn import load_and_preprocess_images
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        with tempfile.TemporaryDirectory() as folder:
            images = load_and_preprocess_images(self._paths(frames, folder)).to(self.device)
        images = images[None]
        with self.autocast():
            tokens, ps_idx = self.model.aggregator(images)
        with torch.autocast("cuda", enabled=False):
            pose_enc = self.model.camera_head(tokens)[-1]
            extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
            depth, conf = self.model.depth_head(tokens, images, ps_idx)
        del tokens
        return {"depth": to_numpy(depth)[0, ..., 0], "conf": to_numpy(conf)[0], "intrinsics": to_numpy(intrinsic)[0],
                "extrinsics": to_numpy(extrinsic)[0]}


def _pad_to_aspect(frames, low=0.5, high=2.0):
    """Pad frames (black, centered) so that height / width lies in [low, high]; returns the frames and the
    padding (top, bottom, left, right) in pixels."""
    H, W = frames[0].shape[:2]
    top = bottom = left = right = 0
    if H / W < low:
        extra = int(np.ceil(W * low)) + 2 - H
        top, bottom = extra // 2, extra - extra // 2
    elif H / W > high:
        extra = int(np.ceil(H / high)) + 2 - W
        left, right = extra // 2, extra - extra // 2
    if not (top or bottom or left or right):
        return frames, (0, 0, 0, 0)
    return [np.pad(f, ((top, bottom), (left, right), (0, 0))) for f in frames], (top, bottom, left, right)


class VGGTOmegaAdapter(_MultiView):
    repo = "vggt-omega"

    def load(self):
        self.add_repo_to_path()
        if self.precision != "bf16":
            torch.cuda.is_bf16_supported = lambda *a, **k: False
        from vggt_omega.models import VGGTOmega

        ckpt = str(self.options.get("ckpt", 512))
        self.resolution = int(ckpt)
        filename = {"512": "vggt_omega_1b_512.pt", "416": "vggt_omega_1b_416_reproduce.pt"}[ckpt]
        weights = hf_hub_download("facebook/VGGT-Omega", filename, revision="1041e80fc0")
        model = VGGTOmega(autocast=self.precision != "fp32")
        state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
        if isinstance(state, dict) and "model" in state and not any(k.startswith("aggregator") for k in state):
            state = state["model"]
        model.load_state_dict(state, strict=True)
        if self.precision == "fp16" and self.options.get("half_linear", 1):  # checks/suspects2.py: identical, 5.2 GB for 35 frames
            # The aggregator runs under fp16 autocast, which casts every Linear weight to fp16 for its matmul:
            # storing those weights in fp16 gives the same result and saves about 2 GB. (The whole aggregator
            # in fp16, norms included, gives NaN: checks/suspects.py.)
            for m in model.aggregator.modules():
                if isinstance(m, torch.nn.Linear):
                    m.half()
        if self.precision == "fp16" and self.options.get("half_weights", 0):
            model.aggregator.half()  # NaN on VGGT-Ω: never used, kept for the record of the check
        if self.options.get("lean_rope", 1):  # exact, and what lets 60 frames of the 1280x720 clip fit in 8 GB
            import vggt_omega.models.layers.attention as attention

            from .lowmem import lean_rope_apply

            attention.rope_apply = lean_rope_apply
        self.model = model.to(self.device).eval()
        self.weight_files = [Path(weights)]

    def _pass(self, frames):
        from vggt_omega.utils.load_fn import load_and_preprocess_images
        from vggt_omega.utils.pose_enc import encoding_to_camera

        # The loader center-crops frames whose height / width is outside [0.5, 2] (Sintel 0.43, KITTI 0.29).
        # As Depth Pro 2's protocol does (App. F.3), the frame is first padded with black to the limit, so
        # the crop removes only padding, and the padding is cut from the prediction: the model sees and
        # predicts the whole frame. Frames inside the range (Spring, the clip, FLSea, NYU, DIODE, ETH3D) are
        # untouched.
        frames, pad = _pad_to_aspect(frames)
        with tempfile.TemporaryDirectory() as folder:
            images = load_and_preprocess_images(self._paths(frames, folder), image_resolution=self.resolution).to(self.device)
        p = self.model(images)
        extrinsics, intrinsics = encoding_to_camera(p["pose_enc"], p["images"].shape[-2:])
        depth = to_numpy(p["depth"])[0]
        if depth.ndim == 4:
            depth = depth[..., 0]
        conf, intr = to_numpy(p["depth_conf"])[0], to_numpy(intrinsics)[0].copy()
        if any(pad):
            H, W = frames[0].shape[:2]
            h, w = depth.shape[1:]
            top, bottom, left, right = pad
            r0, r1 = int(round(top / H * h)), h - int(round(bottom / H * h))
            c0, c1 = int(round(left / W * w)), w - int(round(right / W * w))
            depth, conf = depth[:, r0:r1, c0:c1], conf[:, r0:r1, c0:c1]
            intr[:, 0, 2] -= c0
            intr[:, 1, 2] -= r0
        return {"depth": depth, "conf": conf, "intrinsics": intr, "extrinsics": to_numpy(extrinsics)[0], "pad": pad}


class VGGTOmega416Adapter(VGGTOmegaAdapter):
    """VGGT-Ω with the 416-reproduce checkpoint at image_resolution 416: the authors' reference for
    benchmark comparisons. Every number of VGGT-Ω comes from this key; the clip uses the 512 one."""

    def __init__(self, precision=None, device="cuda", **options):
        options.setdefault("ckpt", 416)
        super().__init__(precision, device, **options)

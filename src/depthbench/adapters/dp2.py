"""Depth Pro 2 (Apple, arXiv 2611.26603), official code `apple-aiml-research/ml-depth-pro-2`.

Settings, all with the same weights:
- image: each frame alone, at its native resolution (padded to a multiple of 32 by the model), with
  its own focal-length estimate, as the CLI does for photos;
- video: the official buffered mode, clips of N = 16 frames overlapping by K = 4, cross-faded, one
  focal length per video (median over the first window), as `infer_video` does;
- stream: the official unbuffered mode, each frame with the 15 before it through the key-value cache;
- frames-N: buffered clips of N frames overlapping by N // 4 (for the frames sweep).

`raw` is the network's inverse depth normalized by focal length, f / (W * z); `depth` is z in meters
from the focal length the model estimated (or was given). Weights come from the Hub repositories
apple/DepthPro2-{S,B,L,H} and apple/DepthPro2-focal (safetensors); the official default downloads the
same networks from Apple's CDN as pickles.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from .base import Adapter, Output, to_numpy

REVISIONS = {"S": "903a1c1ade", "B": "85e67fdfb7", "L": "849dc54612", "H": "68426c789f"}
FOCAL_REVISION = "622659d44a"


class DepthPro2Adapter(Adapter):
    family = "B,D"
    settings = ("image", "video", "stream") + tuple(f"frames-{n}" for n in (1, 2, 4, 8, 16, 32))
    repo = "ml-depth-pro-2"
    size = "L"

    def load(self):
        self.add_repo_to_path("src")
        from depth_pro_2.model import DepthPro2

        repo = f"apple/DepthPro2-{self.size}"
        cfg_path = hf_hub_download(repo, "config.json", revision=REVISIONS[self.size])
        weights = hf_hub_download(repo, "model.safetensors", revision=REVISIONS[self.size])
        focal = hf_hub_download("apple/DepthPro2-focal", "model.safetensors", revision=FOCAL_REVISION)
        cfg = json.loads(open(cfg_path).read())
        cfg["fov"] = True
        with torch.device(self.device):
            model = DepthPro2(precision=self.dtype, **cfg)
        state = load_file(weights)
        state.update({f"fov.{k}": v for k, v in load_file(focal).items()})
        model.load_state_dict(state, strict=True)
        self.model = model.to(self.device).eval()
        self.weight_files = [Path(weights), Path(focal)]
        from depth_pro_2.model import to_normalized_tensor

        self.transform = lambda image: to_normalized_tensor(image, self.device)
        self.config = cfg
        if self.options.get("chunked", 1):
            from .lowmem import chunk_eva_blocks

            enc = self.model.encoder
            within = {i for i in range(len(enc.blocks)) if i not in enc.cross_frame_blocks}
            # mlp_chunk: tokens per MLP pass (--opt mlp_chunk=4096 for H+ on 16 frames at 1080p, which runs out of
            # 8 GB at the default); the same operations
            chunk_eva_blocks(enc.blocks, per_frame=within, chunk=int(self.options.get("mlp_chunk", 16384)))
        if self.options.get("offload_taps", 1):
            offload_taps(self.model, move_stream_cache=bool(self.options.get("offload_cache", 1)))
        self.loaded = True

    @torch.no_grad()
    def predict(self, frames, setting, K=None):
        f_px = None if K is None else float(K[0, 0, 0] if np.ndim(K) == 3 else K[0, 0])
        width = frames[0].shape[1]
        raws, depths, focals = [], [], []
        info = {}
        if setting == "image":
            for image in frames:
                p = self.model.infer(self.transform(image), f_px=f_px)
                raws.append(to_numpy(p["inverse_depth"]))
                depths.append(to_numpy(p["depth"]))
                focals.append(float(p["focallength_px"]))
        else:
            if setting == "video":
                window, overlap, mode = 16, 4, "buffered"
            elif setting == "stream":
                window, overlap, mode = 16, 0, "unbuffered"
            elif setting.startswith("frames-"):
                window = int(setting.split("-")[1])
                overlap, mode = window // 4, "buffered"
            else:
                raise ValueError(setting)
            info.update(window=window, overlap=overlap, mode=mode)
            stream = (self.transform(image) for image in frames)
            for p in self.model.infer_video(stream, window=window, overlap=overlap, f_px=f_px, mode=mode):
                raws.append(to_numpy(p["inverse_depth"]))
                depths.append(to_numpy(p["depth"]))
                focals.append(float(p["focallength_px"]))
        raw = np.stack(raws)
        depth = np.stack(depths)
        T, h, w = raw.shape
        intr = np.zeros((T, 3, 3), np.float32)
        intr[:, 0, 0] = intr[:, 1, 1] = focals
        intr[:, 0, 2], intr[:, 1, 2], intr[:, 2, 2] = w / 2, h / 2, 1
        info.update(focal_given=f_px is not None, focal_px=[round(f, 2) for f in focals], width=width)
        return Output(raw=raw, depth=depth, kind="metric", extras={"intrinsics": intr}, info=info)


def sized(size: str):
    return type(f"DepthPro2{size}", (DepthPro2Adapter,), {"size": size, "key": f"dp2-{size.lower()}"})


def offload_taps(model, move_stream_cache=True):
    """Keep the four tapped layers in main memory instead of on the GPU (2 GB for a 16-frame window at
    1920x1080, where the token stream is float32): each tap is moved to the CPU when its layer has run,
    and each frame's slices come back to the GPU for decoding. In stream mode the key-value cache of the
    past frames also waits in main memory during decoding. The same tensors, the same operations."""
    import types

    import torch

    enc = model.encoder

    def encode(self, x, cache=None):
        grid_size = (x.shape[-2] // self.patch_size, x.shape[-1] // self.patch_size)
        rope = self.rope.get_embed(shape=grid_size)
        tokens = self.embed(x)
        features = []
        for idx, block in enumerate(self.blocks):
            if idx not in self.cross_frame_blocks:
                tokens = block(tokens, rope=rope)
            elif cache is None:
                # MultiViewEncoder.cross_frame_attention inline, with the frame-wise tokens released before
                # the block runs (the official method keeps them beside the joined sequence: 1.07 GB each
                # for 32 frames at 1920x1080). The same operations. _drop_frames: the window length, for
                # depthbench.inside.drop.
                num_frames, _, dim = tokens.shape
                npt = self.num_prefix_tokens
                prefix = tokens[:, :npt].clone()
                joined = torch.cat([prefix.mean(dim=0, keepdim=True), tokens[:, npt:].reshape(1, -1, dim)], dim=1)
                del tokens
                block._drop_frames = num_frames
                joined = block(joined, rope=rope.repeat(num_frames, *(1,) * (rope.ndim - 1)))
                tokens = torch.cat([prefix, joined[:, npt:].reshape(num_frames, -1, dim)], dim=1)
                del joined, prefix
            else:
                tokens = self.cached_cross_frame_attention(idx, tokens, rope, cache)
            if idx in self.reassembled_blocks:
                features.append(tokens[:, self.num_prefix_tokens :].to("cpu"))
        return features, grid_size

    def move_cache(cache, device):
        # stream mode: the key-value cache of the past frames (about 4.3 GB for 15 frames at 1920x1080)
        # waits in main memory while a frame is decoded, so that the decoder has room; the same tensors.
        # Only a cache over 2 GB moves (it makes a frame about 2.7x slower; Sintel's is under 1 GB).
        size = sum(x.numel() * x.element_size() for store in (cache.kv, cache.prefix) for x in store.values())
        if size < 2 * 2**30:
            return
        for store in (cache.kv, cache.prefix):
            for idx in list(store):
                store[idx] = store[idx].to(device, non_blocking=False)

    def forward(self, x, cache=None):
        from depth_pro_2.network.encoder import autocast_for

        if cache is not None and move_stream_cache:
            move_cache(cache, x.device)
        with autocast_for(x.device, self.precision)():
            features, grid_size = self.encoder.encode(x, cache)
        if cache is not None and move_stream_cache:
            move_cache(cache, "cpu")
        out = []
        for frame in range(x.shape[0]):
            tokens = [f[frame : frame + 1].to(x.device) for f in features]
            out.append(self.decode_frame(tokens, grid_size))
        return torch.cat(out)

    enc.encode = types.MethodType(encode, enc)
    model.forward = types.MethodType(forward, model)

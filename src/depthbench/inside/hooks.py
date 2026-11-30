"""Hooks into the networks for the experiments of depthbench.inside, written against the adapters without
changing their defaults: with no consumer attached the outputs are identical (`check_idle`).

    layer_tokens(adapter, frames, setting, consumer) -> Output
        runs the adapter's own inference and calls consumer(layer, tokens, info) after every
        transformer layer of the encoder, with tokens (T, gh, gw, C) on the GPU (patch tokens only,
        prefix tokens dropped, padding rows and columns cropped) and info {"grid", "layers"}.

Supported: dp2-* (all settings; layers of the multi-view encoder), dav2-* (image; the DINOv2 blocks),
vggt (image/video; the 24 layers of the DINOv2 L it uses as its patch embedding, then the 24 aggregator
layers, frame and global halves concatenated as the heads read them; 48 in all), da3-l (image/video; the backbone's 24 blocks through DA3's own export_feat_layers).
"""

from __future__ import annotations

import contextlib
import types

from depthbench import common  # noqa: F401

import numpy as np
import torch

from depthbench.adapters.base import Output


@contextlib.contextmanager
def _dp2_tap(adapter, consumer):
    enc = adapter.model.encoder
    original = enc.encode
    ps, npt = enc.patch_size, enc.num_prefix_tokens

    def encode(self, x, cache=None):
        grid_size = (x.shape[-2] // ps, x.shape[-1] // ps)
        rope = self.rope.get_embed(shape=grid_size)
        tokens = self.embed(x)
        features = []
        valid = getattr(adapter, "_valid_hw", None)
        for idx, block in enumerate(self.blocks):
            if idx not in self.cross_frame_blocks:
                tokens = block(tokens, rope=rope)
            elif cache is None:
                tokens = self.cross_frame_attention(block, tokens, rope)
            else:
                tokens = self.cached_cross_frame_attention(idx, tokens, rope, cache)
            t = tokens[:, npt:].reshape(tokens.shape[0], grid_size[0], grid_size[1], -1)
            if valid is not None:
                t = t[:, : -(-valid[0] // ps), : -(-valid[1] // ps)]
            consumer(idx, t, {"grid": tuple(t.shape[1:3]), "layers": len(self.blocks)})
            if idx in self.reassembled_blocks:
                features.append(tokens[:, npt:])
        return features, grid_size

    enc.encode = types.MethodType(encode, enc)
    try:
        yield
    finally:
        enc.encode = original


@contextlib.contextmanager
def _dav2_tap(adapter, consumer):
    blocks = adapter.model.pretrained.blocks
    state = {}

    def hook(i):
        def fn(module, inputs, output):
            gh, gw = state["grid"]
            t = output[:, 1:].reshape(output.shape[0], gh, gw, -1)
            consumer(i, t, {"grid": (gh, gw), "layers": len(blocks)})
        return fn

    # DAv2 calls its backbone through get_intermediate_layers (not forward): the grid comes from the image
    # entering the patch embedding
    pre = adapter.model.pretrained.patch_embed.register_forward_pre_hook(
        lambda m, args: state.__setitem__("grid", (args[0].shape[-2] // 14, args[0].shape[-1] // 14)))
    handles = [pre] + [b.register_forward_hook(hook(i)) for i, b in enumerate(blocks)]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def layer_tokens(adapter, frames, setting, consumer, K=None) -> Output:
    key = adapter.key
    if key.startswith("dp2"):
        adapter._valid_hw = frames[0].shape[:2]
        with _dp2_tap(adapter, consumer):
            return adapter.predict(frames, setting, K)
    if key.startswith("dav2"):
        with _dav2_tap(adapter, consumer):
            return adapter.predict(frames, setting, K)
    if key == "vggt":
        return _vggt_layers(adapter, frames, setting, consumer)
    if key.startswith("da3"):
        return _da3_layers(adapter, frames, setting, consumer)
    raise NotImplementedError(key)


def _vggt_layers(adapter, frames, setting, consumer):
    import tempfile

    from vggt.utils.load_fn import load_and_preprocess_images

    groups = [[f] for f in frames] if setting == "image" else [frames]
    depths = []
    for group in groups:
        with tempfile.TemporaryDirectory() as folder:
            images = load_and_preprocess_images(adapter._paths(group, folder)).to(adapter.device)[None]
        agg = adapter.model.aggregator
        gh, gw = images.shape[-2] // 14, images.shape[-1] // 14
        # VGGT's "patch embedding" is a whole DINOv2 L with registers (aggregator.patch_embed, 24 layers, one
        # frame at a time); its layers come first (0-23), then the 24 aggregator layers (24-47)
        dino = list(getattr(agg.patch_embed, "blocks", []))
        prefix = 1 + getattr(agg.patch_embed, "num_register_tokens", 0)
        total = len(dino) + agg.aa_block_num

        def dino_hook(i):
            def fn(module, inputs, output):
                t = output[:, prefix:]
                consumer(i, t.reshape(t.shape[0], gh, gw, -1), {"grid": (gh, gw), "layers": total})
            return fn

        handles = [b.register_forward_hook(dino_hook(i)) for i, b in enumerate(dino)]
        cached = getattr(agg, "cached_layer_indices", None)
        if cached is not None:  # keep every layer's output (the heads' own layers are among them)
            agg.cached_layer_indices = set(range(agg.aa_block_num))
        try:
            with torch.no_grad(), adapter.autocast():
                tokens, ps_idx = agg(images)
        finally:
            for h in handles:
                h.remove()
            if cached is not None:
                agg.cached_layer_indices = cached
        for i, t in enumerate(tokens):
            consumer(len(dino) + i, t[0, :, ps_idx:].reshape(t.shape[1], gh, gw, -1), {"grid": (gh, gw), "layers": total})
        # the head reads only its own layers (intermediate_layer_idx): drop the others first, and run it in
        # chunks of 4 frames (frames are independent in the head), or 16-frame windows run out of memory
        head_layers = set(adapter.model.depth_head.intermediate_layer_idx)
        tokens = [t if i in head_layers else None for i, t in enumerate(tokens)]
        torch.cuda.empty_cache()
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            d, _ = adapter.model.depth_head(tokens, images, ps_idx, frames_chunk_size=4)
        depths.append(d[0, ..., 0].float().cpu().numpy())
        del tokens
    raw = np.concatenate(depths)
    return Output(raw=raw, depth=raw.copy(), kind="scale")


def _da3_layers(adapter, frames, setting, consumer):
    layers = list(range(24))
    groups = [[f] for f in frames] if setting == "image" else [frames]
    depths = []
    for group in groups:
        p = adapter.model.inference(list(group), process_res=adapter.process_res, process_res_method="upper_bound_resize",
                                    export_feat_layers=layers)
        for i in layers:
            feat = p.aux[f"feat_layer_{i}"]
            t = torch.from_numpy(np.asarray(feat)).to(adapter.device)
            if t.ndim == 3:
                t = t[None]
            consumer(i, t, {"grid": tuple(t.shape[1:3]), "layers": len(layers)})
        depths.append(p.depth.astype(np.float32))
    raw = np.concatenate(depths)
    return Output(raw=raw, depth=raw.copy(), kind="scale")


def check_idle(key: str, setting: str = "image"):
    """Outputs with a do-nothing consumer attached equal the adapter's plain outputs."""
    from depthbench import data
    from depthbench.adapters import adapter_class

    a = adapter_class(key)()
    a.load()
    frames = data.sequences("wreck")[0].frames(0, 2)
    plain = a.predict(frames, setting).depth
    seen = []
    hooked = layer_tokens(a, frames, setting, lambda i, t, info: seen.append((i, tuple(t.shape)))).depth
    diff = float(np.nanmax(np.abs(plain - hooked) / np.abs(plain).clip(1e-6)))
    print(f"{key} {setting}: max relative difference with hooks {diff:.2e}; {len(seen)} layer calls, first {seen[0]}, last {seen[-1]}")
    return diff


if __name__ == "__main__":
    import sys

    check_idle(sys.argv[1], *(sys.argv[2:3] or ["image"]))

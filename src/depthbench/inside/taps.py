"""What the decoder reads. Replace one of the four layers a DPT-style head reads by its
spatial mean (per frame, over patch tokens; class/camera tokens untouched) at inference, and see what
changes. Applied by depthbench.run when --opt drop_tap=K is given (K = 0..3, the head's taps in order); the
results go to a folder tagged by the caller (--tag tapK).

Taps (1-based layers, from each model's code): Depth Anything V2 L 5, 12, 18, 24; Depth Pro 2 L
6, 12, 18, 24; VGGT 5, 12, 18, 24 (of the 24 aggregator layers); DA3-L 12, 16, 20, 24.
"""

from __future__ import annotations

import types

import torch


def _mean_like(t: torch.Tensor) -> torch.Tensor:
    """(B, N, C) -> each frame's mean token, repeated over N."""
    return t.mean(dim=1, keepdim=True).expand_as(t).contiguous()


def apply(adapter, k: int) -> str:
    key = adapter.key
    if key.startswith("dav2") or key.startswith("vda"):
        head = adapter.model.depth_head if hasattr(adapter.model, "depth_head") else adapter.model.head
        original = head.forward

        def forward(self, out_features, *args, **kwargs):
            feats = list(out_features)
            tokens, cls = feats[k]
            feats[k] = (_mean_like(tokens), cls)
            return original(feats, *args, **kwargs)

        head.forward = types.MethodType(forward, head)
        return f"{key}: tap {k} of {adapter.model.intermediate_layer_idx[adapter.model.encoder]} replaced by its mean"
    if key.startswith("dp2"):
        enc = adapter.model.encoder
        original = enc.reassemble_tokens

        def reassemble(self, features, grid_size):
            feats = list(features)
            feats[k] = _mean_like(feats[k])
            return original(feats, grid_size)

        enc.reassemble_tokens = types.MethodType(reassemble, enc)
        return f"{key}: tap {k} of {enc.reassembled_blocks} replaced by its mean"
    if key == "vggt":
        head = adapter.model.depth_head
        original = head.forward
        layer = head.intermediate_layer_idx[k]

        def forward(self, aggregated_tokens_list, images, patch_start_idx, *args, **kwargs):
            tokens = list(aggregated_tokens_list)
            t = tokens[layer]
            B, S, P, C = t.shape
            patches = t[:, :, patch_start_idx:].reshape(B * S, P - patch_start_idx, C)
            t = torch.cat([t[:, :, :patch_start_idx], _mean_like(patches).reshape(B, S, -1, C)], dim=2)
            tokens[layer] = t
            return original(tokens, images, patch_start_idx, *args, **kwargs)

        head.forward = types.MethodType(forward, head)
        return f"vggt: depth-head tap {k} (aggregator layer {layer}) replaced by its mean"
    if key.startswith("da3"):
        head = adapter.model.model.head
        original = head.forward

        def forward(self, feats, H, W, patch_start_idx, *args, **kwargs):
            # DualDPT: feats[i] = (tokens (B, S, N, C) with N including the non-patch tokens, ...)
            feats = list(feats)
            item = list(feats[k]) if isinstance(feats[k], (tuple, list)) else [feats[k]]
            t = item[0]
            B, S, N, C = t.shape
            patches = t[:, :, patch_start_idx:].reshape(B * S, N - patch_start_idx, C)
            item[0] = torch.cat([t[:, :, :patch_start_idx], _mean_like(patches).reshape(B, S, -1, C)], dim=2)
            feats[k] = tuple(item) if isinstance(feats[k], (tuple, list)) else item[0]
            return original(feats, H, W, patch_start_idx, *args, **kwargs)

        head.forward = types.MethodType(forward, head)
        return f"{key}: head input {k} replaced by its mean"
    raise NotImplementedError(key)

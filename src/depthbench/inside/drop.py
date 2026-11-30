"""Cut a share of the connections between frames in the cross-frame layers and measure what
the output loses (accuracy, boundary F1, jitter: the usual scoring of the run).

    python -m depthbench.run dp2-l frames-8 spring-sweep --opt drop_cross=0.4 drop_seed=1 --tag drop40s1

Within one window of T frames, each unordered pair of frames (i, j), i != j, is disconnected with
probability p: patch tokens of frame i no longer attend to those of frame j, nor j to i. A frame always
sees itself, and the prefix tokens (Depth Pro 2: the five pooled class and register tokens, shared by all
frames) still see and are seen by every frame. The same pattern in every cross-frame layer; the pattern
depends only on (p, seed, T), so windows of the same length share it. p = 0 is the plain model; p = 1
leaves only the shared prefix tokens between frames.

The cut is exact: for each query frame the scaled-dot-product attention runs over the keys of the prefix,
its own frame and the frames it keeps (the same as a boolean mask on the full attention, without the
N x N mask in memory).
"""

from __future__ import annotations

import numpy as np
import torch


def pattern(p: float, seed: int, T: int) -> np.ndarray:
    """(T, T) bool, True where frame i attends to frame j; symmetric, diagonal True."""
    rng = np.random.default_rng([int(round(p * 1000)), seed, T])
    keep = rng.random((T, T)) >= p
    keep = np.triu(keep, 1)
    keep = keep | keep.T
    np.fill_diagonal(keep, True)
    return keep


def _dp2_masked_attention(p, seed, npt):
    import torch.nn.functional as F

    from depthbench.adapters.lowmem import _eva_project_chunked, _eva_qkv_chunked

    def attention(block, x, rope, chunk):
        B, L, _ = x.shape
        T = block._drop_frames
        n = (L - npt) // T
        assert npt + T * n == L, (L, npt, T)
        keep = pattern(p, seed, T)
        q, k, v = _eva_qkv_chunked(block, x, rope, chunk)
        out = torch.empty_like(q)
        out[:, :, :npt] = F.scaled_dot_product_attention(q[:, :, :npt], k, v)
        for i in range(T):
            cols = [slice(0, npt)] + [slice(npt + j * n, npt + (j + 1) * n) for j in range(T) if keep[i, j]]
            ks = torch.cat([k[:, :, c] for c in cols], dim=2)
            vs = torch.cat([v[:, :, c] for c in cols], dim=2)
            rows = slice(npt + i * n, npt + (i + 1) * n)
            out[:, :, rows] = F.scaled_dot_product_attention(q[:, :, rows], ks, vs)
            del ks, vs
        del q, k, v
        return _eva_project_chunked(block, out, x, chunk)

    return attention


def _vggt_masked_forward(p, seed, state):
    """VGGT's Attention.forward (qkv, q/k norm, 2D rotary embedding, SDPA, projection) with the cut: every
    frame's P tokens (camera and register tokens included) attend to their own frame and the frames kept."""
    import torch.nn.functional as F

    def forward(self, x, pos=None):
        B, N, C = x.shape
        S = state["S"]
        P = N // S
        assert P * S == N, (N, S)
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.rope is not None:
            q = self.rope(q, pos)
            k = self.rope(k, pos)
        keep = pattern(p, seed, S)
        out = torch.empty_like(q)
        for i in range(S):
            cols = [slice(j * P, (j + 1) * P) for j in range(S) if keep[i, j]]
            ks = torch.cat([k[:, :, c] for c in cols], dim=2)
            vs = torch.cat([v[:, :, c] for c in cols], dim=2)
            out[:, :, i * P : (i + 1) * P] = F.scaled_dot_product_attention(q[:, :, i * P : (i + 1) * P], ks, vs)
        x = out.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))

    return forward


def apply(adapter, p: float, seed: int = 0) -> str:
    key = adapter.key
    if key == "vggt":  # VGGT-Ω's attention takes a rope tensor instead (not done)
        import types

        agg = adapter.model.aggregator
        state = {}
        agg.register_forward_pre_hook(lambda module, args: state.update(S=args[0].shape[1]))
        forward = _vggt_masked_forward(float(p), int(seed), state)
        for block in agg.global_blocks:
            assert type(block.attn).__name__ in ("Attention", "MemEffAttention"), type(block.attn).__name__
            block.attn.forward = types.MethodType(forward, block.attn)
        return f"I5b: cross-frame pairs cut with p = {p}, seed {seed}, in {len(agg.global_blocks)} global layers"
    if key.startswith("dp2"):
        import types

        enc = adapter.model.encoder
        npt = enc.num_prefix_tokens
        assert adapter.options.get("chunked", 1), "the cut runs on the chunked layers (adapters/lowmem.py)"
        attention = _dp2_masked_attention(float(p), int(seed), npt)
        original = enc.cross_frame_attention

        def cross_frame_attention(self, block, tokens, rope):
            block._drop_frames = tokens.shape[0]
            return original(block, tokens, rope)

        enc.cross_frame_attention = types.MethodType(cross_frame_attention, enc)
        for i in sorted(enc.cross_frame_blocks):
            enc.blocks[i]._attention_override = attention
        return f"I5b: cross-frame pairs cut with p = {p}, seed {seed}, in layers {sorted(i + 1 for i in enc.cross_frame_blocks)}"
    raise KeyError(f"I5b not implemented for {key}")


def check(T: int = 4, key: str = "dp2-l"):
    """p = 0 equals the plain run exactly; the cut changes the output for p > 0; with p = 1 a frame's
    output does not depend on the other frames' pixels (beyond the shared prefix tokens)."""
    from depthbench import data
    from depthbench.adapters import adapter_class

    frames = data.sequences("wreck")[1].frames(0, T)
    out = {}
    for name, opts in (("plain", {}), ("p0", {"drop_cross": 0.0}), ("p50", {"drop_cross": 0.5}), ("p100", {"drop_cross": 1.0})):
        a = adapter_class(key)(**opts)
        a.load()
        if "drop_cross" in opts:
            print(apply(a, opts["drop_cross"], 0))
        out[name] = a.predict(frames, f"frames-{T}").raw.astype(np.float64)
        if name in ("plain", "p100"):  # change frame 2's pixels: with p = 1 frame 0 moves only through the prefix
            other = list(frames)
            other[2] = np.ascontiguousarray(other[2][::-1])
            out[f"{name}-other"] = a.predict(other, f"frames-{T}").raw.astype(np.float64)
        del a
        torch.cuda.empty_cache()

    def rel(a, b):
        return float(np.mean(np.abs(a - b) / np.abs(b).clip(1e-6)))

    print("pattern p=0.5 seed 0 T=4:\n", pattern(0.5, 0, T).astype(int))
    print(f"p=0 vs plain: {rel(out['p0'], out['plain']):.2e} (expect ~0: the same attention, one query frame at a time)")
    print(f"p=0.5 vs plain: {rel(out['p50'], out['plain']):.2e}")
    print(f"p=1 vs plain: {rel(out['p100'], out['plain']):.2e}")
    print(f"frame 0 when frame 2 is flipped upside down: plain {rel(out['plain-other'][0], out['plain'][0]):.2e}, "
          f"p=1 {rel(out['p100-other'][0], out['p100'][0]):.2e}")


if __name__ == "__main__":
    import sys

    check(int(sys.argv[1]) if len(sys.argv) > 1 else 4, sys.argv[2] if len(sys.argv) > 2 else "dp2-l")

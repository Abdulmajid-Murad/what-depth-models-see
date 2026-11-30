"""Run transformer blocks in pieces where the math allows it, to fit long windows in 8 GB.

Two exact rewrites of a pre-norm block's forward (results equal up to floating-point summation order):
- the MLP and its norm act on each token alone, so they run over chunks of tokens;
- a block whose attention stays within a frame runs on one frame at a time.
Attention across frames is left as it is (scaled-dot-product attention, memory-efficient kernel).
The adapters that use this say so in meta.json ("chunked": true); checks/dp2_equal.py and
checks/vda_equal.py compare them with the unchunked run on a short window.
"""

from __future__ import annotations

import types

import torch


def _eva_qkv_chunked(block, x, rope, chunk):
    """q, k, v of timm EvaAttention(norm1(x)) for one long sequence (B = 1), with norm1, the qkv
    projection, q/k norms and the rotary embedding computed over chunks of tokens: (B, heads, N, d) each.
    The same operations as EvaAttention.forward (no mask, no gate, eval mode)."""
    import torch.nn.functional as F
    from timm.layers.pos_embed_sincos import apply_rot_embed_cat

    attn = block.attn
    assert getattr(attn, "gate", None) is None and attn.qkv is not None and attn.fused_attn
    B, N, C = x.shape
    npt = attn.num_prefix_tokens
    half = getattr(attn, "rotate_half", False)
    q_all = k_all = v_all = None
    for s in range(0, N, chunk):
        y = block.norm1(x[:, s : s + chunk])
        if attn.q_bias is None:
            qkv = attn.qkv(y)
        else:
            bias = torch.cat((attn.q_bias, attn.k_bias, attn.v_bias))
            qkv = attn.qkv(y) + bias if attn.qkv_bias_separate else F.linear(y, weight=attn.qkv.weight, bias=bias)
        n = y.shape[1]
        q, k, v = qkv.reshape(B, n, 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = attn.q_norm(q), attn.k_norm(k)
        if rope is not None:
            lo, hi = s, s + n  # token positions of this chunk; rope rows start after the prefix tokens
            p0 = max(0, npt - lo)  # prefix tokens inside this chunk
            if p0 < n:
                r = rope[lo + p0 - npt : hi - npt]
                q = torch.cat([q[:, :, :p0], apply_rot_embed_cat(q[:, :, p0:], r, half=half)], dim=2).type_as(v)
                k = torch.cat([k[:, :, :p0], apply_rot_embed_cat(k[:, :, p0:], r, half=half)], dim=2).type_as(v)
        if q_all is None:  # filled chunk by chunk (a list and a concatenation would need twice the memory)
            q_all = q.new_empty((B, q.shape[1], N, q.shape[3]))
            k_all = k.new_empty((B, k.shape[1], N, k.shape[3]))
            v_all = v.new_empty((B, v.shape[1], N, v.shape[3]))
        q_all[:, :, s : s + n], k_all[:, :, s : s + n], v_all[:, :, s : s + n] = q, k, v
        del qkv, y, q, k, v
    return q_all, k_all, v_all


def _eva_project_chunked(block, out, like, chunk):
    """EvaAttention's output projection over chunks of tokens; out (B, heads, N, d) -> (B, N, C)."""
    attn = block.attn
    B, _, N, _ = out.shape
    out = out.transpose(1, 2).reshape(B, N, -1)
    res = torch.empty_like(like)
    for s in range(0, N, chunk):
        res[:, s : s + chunk] = attn.proj_drop(attn.proj(attn.norm(out[:, s : s + chunk]))).to(res.dtype)
    return res


def _eva_attention_chunked(block, x, rope, chunk):
    """timm EvaAttention(norm1(x)) for one long sequence (B = 1), everything but the scaled-dot-product
    attention over chunks of tokens; the attention sees all tokens at once."""
    import torch.nn.functional as F

    q_all, k_all, v_all = _eva_qkv_chunked(block, x, rope, chunk)
    out = F.scaled_dot_product_attention(q_all, k_all, v_all)
    del q_all, k_all, v_all
    return _eva_project_chunked(block, out, x, chunk)


def _chunked_forward(self, x, rope=None, attn_mask=None, is_causal=False, _chunk=16384):
    if x.shape[0] > 1 and getattr(self, "_per_frame", False):
        # one frame at a time, each result written into one output tensor (a list and a concatenation
        # would hold the whole stream twice besides the input)
        out = None
        for i in range(x.shape[0]):
            y = _chunked_forward(self, x[i : i + 1], rope, attn_mask, is_causal, _chunk)
            if out is None:
                out = y.new_empty((x.shape[0], *y.shape[1:]))
            out[i : i + 1] = y
            del y
        return out
    kwargs = {"rope": rope}
    if attn_mask is not None:
        kwargs["attn_mask"] = attn_mask
    if is_causal:
        kwargs["is_causal"] = is_causal
    if getattr(self, "_attention_override", None) is not None:  # depthbench.inside.drop; unset otherwise
        x_attn = self._attention_override(self, x, rope, _chunk)
    elif x.shape[0] == 1 and x.shape[1] > _chunk and attn_mask is None and not is_causal:
        x_attn = _eva_attention_chunked(self, x, rope, _chunk)
    else:
        x_attn = self.attn(self.norm1(x), **kwargs)
    if getattr(self, "gamma_1", None) is not None:
        x_attn = self.gamma_1 * x_attn
    x = x + x_attn
    del x_attn
    B, L, C = x.shape
    flat = x.reshape(B * L, C)
    out = torch.empty_like(flat)
    for i in range(0, B * L, _chunk):
        piece = flat[i : i + _chunk]
        y = self.mlp(self.norm2(piece))
        if getattr(self, "gamma_2", None) is not None:
            y = self.gamma_2 * y
        out[i : i + _chunk] = piece + y
    return out.reshape(B, L, C)


def chunk_eva_blocks(blocks, per_frame: set[int] | None = None, chunk: int = 16384) -> None:
    """Patch timm EvaBlocks in place: chunked MLP everywhere, per-frame attention in `per_frame`."""
    for index, block in enumerate(blocks):
        assert type(block).__name__ == "EvaBlock", type(block).__name__
        block._per_frame = per_frame is not None and index in per_frame
        block.forward = types.MethodType(lambda self, x, rope=None, attn_mask=None, is_causal=False: _chunked_forward(
            self, x, rope, attn_mask, is_causal, chunk), block)


def sdpa_attention_forward(self, x, attn_bias=None):
    """DINOv2's Attention.forward (the reference q @ k^T path, used when xFormers is missing) computed
    with torch's scaled_dot_product_attention: the same math without the (N x N) score matrix in
    memory. The official code would use xFormers' memory-efficient kernel here."""
    import torch.nn.functional as F

    assert attn_bias is None
    B, N, C = x.shape
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
    return self.proj_drop(self.proj(out.transpose(1, 2).reshape(B, N, C)))


def patch_dinov2_attention(module) -> int:
    """Replace forward of every DINOv2 Attention/MemEffAttention inside `module`; returns the count."""
    n = 0
    for m in module.modules():
        if type(m).__name__ in ("Attention", "MemEffAttention") and hasattr(m, "qkv") and hasattr(m, "num_heads"):
            m.forward = types.MethodType(sdpa_attention_forward, m)
            n += 1
    return n


def chunk_tokenwise(module, chunk: int = 4096, names=("FeedForward",)) -> int:
    """Run every submodule whose class name is in `names` on chunks of its rows (all axes but the last).
    Only for modules that act on each row alone (feed-forward layers), where this changes nothing but
    the peak memory."""
    import torch

    def forward(self, x, _orig=None, **kw):
        lead = x.shape[:-1]
        flat = x.reshape(-1, x.shape[-1])
        if flat.shape[0] <= chunk:
            return _orig(x, **kw)
        out = torch.cat([_orig(flat[i : i + chunk], **kw) for i in range(0, flat.shape[0], chunk)])
        return out.reshape(*lead, out.shape[-1])

    n = 0
    for m in module.modules():
        if type(m).__name__ in names:
            orig = m.forward
            m.forward = types.MethodType(lambda self, x, _o=orig, **kw: forward(self, x, _orig=_o, **kw), m)
            n += 1
    return n


def chunk_temporal_transformer(module, chunk: int = 2048) -> int:
    """Video Depth Anything's TemporalTransformer3DModel attends over frames at each spatial position
    separately (its GroupNorm is per frame), so the positions can be processed in groups. Batch mode
    only (no cached hidden states); the per-block hidden states it would return for streaming are not
    kept. Same math, less memory."""
    import torch
    from einops import rearrange

    def forward(self, hidden_states, encoder_hidden_states=None, attention_mask=None, cached_hidden_state_list=None):
        assert cached_hidden_state_list is None and encoder_hidden_states is None and attention_mask is None
        video_length = hidden_states.shape[2]
        x = rearrange(hidden_states, "b c f h w -> (b f) c h w")
        batch, channel, height, width = x.shape
        normed = torch.cat([self.norm(x[i : i + 1]) for i in range(batch)])
        tokens = normed.permute(0, 2, 3, 1).reshape(batch, height * width, channel)
        del normed
        out = x.permute(0, 2, 3, 1).reshape(batch, height * width, channel).clone()
        for s in range(0, height * width, chunk):
            h = self.proj_in(tokens[:, s : s + chunk])
            for block in self.transformer_blocks:
                h, _ = block(h, video_length=video_length)
            out[:, s : s + chunk] += self.proj_out(h).to(out.dtype)
        out = out.reshape(batch, height, width, channel).permute(0, 3, 1, 2)
        return rearrange(out, "(b f) c h w -> b c f h w", f=video_length), []

    n = 0
    for m in module.modules():
        if type(m).__name__ == "TemporalTransformer3DModel":
            m.forward = types.MethodType(forward, m)
            n += 1
    return n


def lean_vda_head_forward(self, out_features, patch_h, patch_w, frame_length, micro_batch_size=4, cached_hidden_state_list=None):
    """DPTHeadTemporal.forward of Video Depth Anything (dpt_temporal.py, batch mode), reordered so that
    the two high-resolution branches (layers 1 and 2: projection, resize, layer*_rn), which act on each
    frame alone, are computed one frame at a time inside the final per-frame loop instead of for all
    frames up front. Same operations on the same inputs; checked equal to the original
    (checks/vda_equal.py). The temporal modules still see all frames of the window together."""
    import torch
    import torch.nn.functional as F

    assert cached_hidden_state_list is None

    def branch(i, x, frames=None):
        if self.use_clstoken:
            x, cls_token = x[0], x[1]
            if frames is not None:
                x, cls_token = x[frames], cls_token[frames]
            readout = cls_token.unsqueeze(1).expand_as(x)
            x = self.readout_projects[i](torch.cat((x, readout), -1))
        else:
            x = x[0] if frames is None else x[0][frames]
        x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w)).contiguous()
        return self.resize_layers[i](self.projects[i](x))

    layer_3 = branch(2, out_features[2])
    layer_4 = branch(3, out_features[3])
    B, T = layer_3.shape[0] // frame_length, frame_length
    layer_3, _ = self.motion_modules[0](layer_3.unflatten(0, (B, T)).permute(0, 2, 1, 3, 4), None, None, None)
    layer_3 = layer_3.permute(0, 2, 1, 3, 4).flatten(0, 1)
    layer_4, _ = self.motion_modules[1](layer_4.unflatten(0, (B, T)).permute(0, 2, 1, 3, 4), None, None, None)
    layer_4 = layer_4.permute(0, 2, 1, 3, 4).flatten(0, 1)
    layer_3_rn = self.scratch.layer3_rn(layer_3)
    layer_4_rn = self.scratch.layer4_rn(layer_4)
    del layer_3, layer_4
    # sizes of the layer-1 and layer-2 maps, from one frame
    l2_size = branch(1, out_features[1], slice(0, 1)).shape[2:]
    l1_size = branch(0, out_features[0], slice(0, 1)).shape[2:]
    path_4 = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
    path_4, _ = self.motion_modules[2](path_4.unflatten(0, (B, T)).permute(0, 2, 1, 3, 4), None, None, None)
    path_4 = path_4.permute(0, 2, 1, 3, 4).flatten(0, 1)
    path_3 = self.scratch.refinenet3(path_4, layer_3_rn, size=l2_size)
    del path_4, layer_3_rn, layer_4_rn
    path_3, _ = self.motion_modules[3](path_3.unflatten(0, (B, T)).permute(0, 2, 1, 3, 4), None, None, None)
    path_3 = path_3.permute(0, 2, 1, 3, 4).flatten(0, 1)
    ret = []
    for i in range(path_3.shape[0]):
        frames = slice(i, i + 1)
        layer_2_rn = self.scratch.layer2_rn(branch(1, out_features[1], frames))
        layer_1_rn = self.scratch.layer1_rn(branch(0, out_features[0], frames))
        path_2 = self.scratch.refinenet2(path_3[frames], layer_2_rn, size=l1_size)
        path_1 = self.scratch.refinenet1(path_2, layer_1_rn)
        out = self.scratch.output_conv1(path_1)
        out = F.interpolate(out, (int(patch_h * 14), int(patch_w * 14)), mode="bilinear", align_corners=True)
        ori_type = out.dtype
        with torch.autocast(device_type="cuda", enabled=False):
            out = self.scratch.output_conv2(out.float())
        ret.append(out.to(ori_type))
    return torch.cat(ret, dim=0), []


def lean_rope_apply(x, sin, cos):
    """vggt_omega.models.layers.attention.rope_apply, (x * cos) + (rotate_half(x) * sin), with one full and
    one half-size temporary where the original holds three full ones (242 MB each for 60 frames of 384x688).
    The same products and the same sums on the same numbers: negating a factor negates the product exactly,
    and adding the negative is subtracting, so the result is bit for bit the same. Checked on six frames of
    the clip."""
    out = x * cos
    h = x.shape[-1] // 2
    out[..., :h] -= x[..., h:] * sin[..., :h]
    out[..., h:] += x[..., :h] * sin[..., h:]
    return out

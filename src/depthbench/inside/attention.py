"""Where cross-frame attention looks. For query points on ground-truth tracks of Spring
(spring-sweep scenes), the attention of the query's patch token in frame 1 of a window over the patch
tokens of the other frames, at every cross-frame layer, averaged over heads. Per layer and frame offset:
the distance (in patches) from the attention's peak in that frame to the true correspondence, and the
share of that frame's attention mass within 2 patches of it. Writes results/inside/attention/<key>.json.

    python -m depthbench.inside.attention dp2-l|vggt|vggt-omega-416 [--window 8] [--queries 200]

Depth Pro 2: in its cross-frame layers the patches of all frames form one sequence (plus the mean of
the frames' class/register tokens); queries and keys are recomputed from the layer's input with the
model's own `eva_qkv_rope`, so they are exactly what the layer attends with.
"""

from __future__ import annotations

import argparse

from depthbench import common

import numpy as np
import torch

from depthbench import data
from depthbench.datasets import spring
from depthbench.adapters import adapter_class

OUT = common.RESULTS / "inside" / "attention"


def query_points(scene, window, n, seed=0):
    """Tracks starting in frame 1 that stay visible for the whole window: positions (window, n, 2)."""
    tracks = spring.cached_tracks(scene, 1, 48)
    start, xs, ys = next(t for t in tracks if t[0] == 1)
    ok = np.isfinite(xs[:window]).all(0) & np.isfinite(ys[:window]).all(0)
    idx = np.flatnonzero(ok)
    idx = np.random.default_rng(seed).choice(idx, min(n, len(idx)), replace=False)
    return np.stack([xs[:window, idx], ys[:window, idx]], -1)


def frame_stats(probs, tx_all, ty_all):
    """probs (nq, T, gh, gw) attention of the queries (frame 0) over each frame's patches; tx_all, ty_all
    (T, nq) the true positions in patch units (centers at integer + 0.5 -> coordinates - 0.5)."""
    nq, T, gh, gw = probs.shape
    yy, xx = torch.meshgrid(torch.arange(gh, device=probs.device), torch.arange(gw, device=probs.device), indexing="ij")
    stats = []
    for f in range(1, T):
        p = probs[:, f]
        peak = p.reshape(nq, -1).argmax(1)
        py, px = (peak // gw).cpu().numpy(), (peak % gw).cpu().numpy()
        tx, ty = tx_all[f], ty_all[f]
        dist = np.hypot(px - tx, py - ty)
        near = ((xx[None] - torch.from_numpy(tx).to(p.device)[:, None, None].float()) ** 2
                + (yy[None] - torch.from_numpy(ty).to(p.device)[:, None, None].float()) ** 2) <= 4.0
        mass = ((p * near).sum((1, 2)) / p.sum((1, 2)).clamp_min(1e-12)).cpu().numpy()
        stats.append({"offset": f, "median_distance": float(np.median(dist)), "mean_distance": float(np.mean(dist)),
                      "within2_share": float(np.mean(dist <= 2)), "mass_within2": float(np.mean(mass)),
                      "frame_mass": float(p.sum((1, 2)).mean())})
    return stats


def vggt(adapter, frames, points):
    """VGGT's global layers: tokens of all frames in one sequence (camera and register tokens first in
    each frame); queries and keys recomputed from the layer input as its Attention does (qkv, q/k norm,
    2D rotary embedding with the positions the aggregator passes)."""
    import tempfile

    from vggt.utils.load_fn import load_and_preprocess_images

    agg = adapter.model.aggregator
    with tempfile.TemporaryDirectory() as folder:
        images = load_and_preprocess_images(adapter._paths(frames, folder)).to(adapter.device)[None]
    H, W = images.shape[-2:]
    H0, W0 = frames[0].shape[:2]
    ps = 14
    gh, gw = H // ps, W // ps
    T = len(frames)
    start = agg.patch_start_idx
    P = start + gh * gw
    sx, sy = W / W0, H / H0
    tx_all, ty_all = points[..., 0] * sx / ps - 0.5, points[..., 1] * sy / ps - 0.5
    qcell = (np.floor(points[0, :, 1] * sy / ps) * gw + np.floor(points[0, :, 0] * sx / ps)).astype(int)
    nq = len(qcell)
    results = {}

    def hook(idx):
        def fn(module, args, kwargs):
            x = args[0]
            pos = kwargs.get("pos")
            attn = module.attn
            with torch.no_grad():
                y = module.norm1(x)
                B, N, C = y.shape
                qkv = attn.qkv(y).reshape(B, N, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
                q, k, _ = qkv.unbind(0)
                q, k = attn.q_norm(q), attn.k_norm(k)
                if attn.rope is not None:
                    q, k = attn.rope(q, pos), attn.rope(k, pos)
                qq = q[:, :, start + qcell]
                probs = 0
                for h in range(q.shape[1]):
                    probs = probs + torch.softmax((qq[0, h].float() @ k[0, h].float().T) * attn.scale, dim=-1)
                probs = (probs / q.shape[1]).reshape(nq, T, P)[:, :, start:].reshape(nq, T, gh, gw)
            results[idx] = frame_stats(probs, tx_all, ty_all)
        return fn

    handles = [b.register_forward_pre_hook(hook(i), with_kwargs=True) for i, b in enumerate(agg.global_blocks)]
    try:
        with torch.no_grad(), adapter.autocast():
            agg(images)
    finally:
        for h in handles:
            h.remove()
    return results, {"grid": [gh, gw], "patch": ps}


def vggt_omega(adapter, frames, points):
    """VGGT-Ω's global inter-frame blocks (19 of 24; in the other five only camera and register tokens
    attend across frames): the tokens of all frames in one sequence, without rotary embedding; queries and
    keys recomputed from the block input as its SelfAttention does (norm1, qkv, q/k LayerNorm). Frames
    prepared by the adapter's own loader call (padding included, none for Spring)."""
    import tempfile

    from depthbench.adapters.vggt import _pad_to_aspect
    from vggt_omega.utils.load_fn import load_and_preprocess_images

    agg = adapter.model.aggregator
    frames, pad = _pad_to_aspect(frames)
    assert not any(pad), "Spring frames need no padding"
    with tempfile.TemporaryDirectory() as folder:
        images = load_and_preprocess_images(adapter._paths(frames, folder), image_resolution=adapter.resolution).to(adapter.device)[None]
    H, W = images.shape[-2:]
    H0, W0 = frames[0].shape[:2]
    ps = agg.patch_size
    gh, gw = H // ps, W // ps
    T = len(frames)
    start = agg.patch_token_start
    P = start + gh * gw
    sx, sy = W / W0, H / H0
    tx_all, ty_all = points[..., 0] * sx / ps - 0.5, points[..., 1] * sy / ps - 0.5
    qcell = (np.floor(points[0, :, 1] * sy / ps) * gw + np.floor(points[0, :, 0] * sx / ps)).astype(int)
    nq = len(qcell)
    results = {}

    def hook(idx):
        def fn(module, args):
            x = args[0]
            attn = module.attn
            with torch.no_grad():
                y = module.norm1(x)
                B, N, _ = y.shape
                C = attn.qkv.in_features
                qkv = attn.qkv(y).reshape(B, N, 3, attn.num_heads, C // attn.num_heads)
                q, k, _ = torch.unbind(qkv, 2)
                q, k = q.transpose(1, 2), k.transpose(1, 2)
                if attn.use_qk_norm:
                    q, k = attn.q_norm(q), attn.k_norm(k)
                qq = q[:, :, start + qcell]
                probs = 0
                for h in range(q.shape[1]):
                    probs = probs + torch.softmax((qq[0, h].float() @ k[0, h].float().T) * attn.scale, dim=-1)
                probs = (probs / q.shape[1]).reshape(nq, T, P)[:, :, start:].reshape(nq, T, gh, gw)
            results[idx] = frame_stats(probs, tx_all, ty_all)
        return fn

    glob = [i for i, t in enumerate(agg.inter_frame_attention_types) if t == "global"]
    handles = [agg.inter_frame_blocks[i].register_forward_pre_hook(hook(i)) for i in glob]
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            agg(images)
    finally:
        for h in handles:
            h.remove()
    return results, {"grid": [gh, gw], "patch": ps, "global_blocks": [i + 1 for i in glob]}


def dp2(adapter, frames, points, ps=16):
    from depth_pro_2.network.encoder import eva_qkv_rope

    enc = adapter.model.encoder
    npt = enc.num_prefix_tokens
    H0, W0 = frames[0].shape[:2]
    Hp, Wp = -(-H0 // 32) * 32, -(-W0 // 32) * 32
    gh, gw = Hp // ps, Wp // ps
    T = len(frames)
    nq = points.shape[1]
    qcell = (np.floor(points[0, :, 1] / ps) * gw + np.floor(points[0, :, 0] / ps)).astype(int)
    results = {}

    def hook(idx):
        def fn(module, args, kwargs):
            x = args[0]
            rope = kwargs.get("rope")
            with torch.no_grad():
                q, k, _ = eva_qkv_rope(module, x, rope, npt)  # (1, h, L, d), L = npt + T * gh * gw
                scale = q.shape[-1] ** -0.5
                qq = q[:, :, npt + qcell]  # queries: frame 0 patches
                probs = 0
                for h in range(q.shape[1]):
                    logits = (qq[0, h].float() @ k[0, h].float().T) * scale  # (nq, L)
                    probs = probs + torch.softmax(logits, dim=-1)
                probs = (probs / q.shape[1])[:, npt:].reshape(nq, T, gh, gw)
            stats = frame_stats(probs, points[..., 0] / ps - 0.5, points[..., 1] / ps - 0.5)
            results[idx] = stats
        return fn

    handles = [enc.blocks[i].register_forward_pre_hook(hook(i), with_kwargs=True) for i in sorted(enc.cross_frame_blocks)]
    try:
        adapter.predict(frames, f"frames-{T}")
    finally:
        for h in handles:
            h.remove()
    return results, {"grid": [gh, gw], "patch": ps}


# per clip: the piece and the query points (px of its first frame)
CLIPS_QUERIES = {
    "wreck": ("p2", {"railing post": (1200, 120), "rim of the round fitting": (700, 340), "bulwark edge": (300, 230)}),
    "canyon": ("p1", {"top of the rock": (450, 105), "edge of the rock": (565, 260), "stone on the sand": (352, 425)}),
    "winch": ("p1", {"winch post": (222, 78), "beam joint": (462, 380), "hatch corner": (800, 540)}),
}
CLIP_PIECE, CLIP_QUERIES = CLIPS_QUERIES[common.CLIP]


def clip_maps(key, piece=CLIP_PIECE, window=8):
    """For the attention video (depthbench.inside.figures attention): for the three query points in the
    first frame of a window of the clip, every cross-frame layer's attention (averaged over heads) over the
    patches of all frames of the window. Saved to renders/<clip>/attention/<key>.npz as maps (layers,
    queries, frames, gh, gw)."""
    adapter = adapter_class(key)()
    adapter.load()
    seq = {s.name: s for s in data.sequences(common.CLIP)}[piece]
    frames = seq.frames(0, window)
    pts = np.array([[list(v) for v in CLIP_QUERIES.values()]] * window, np.float64)  # only frame 0 is used for queries
    store = {}
    if key.startswith("dp2"):
        from depth_pro_2.network.encoder import eva_qkv_rope

        enc = adapter.model.encoder
        npt, ps = enc.num_prefix_tokens, 16
        H0, W0 = frames[0].shape[:2]
        gh, gw = -(-H0 // 32) * 32 // ps, -(-W0 // 32) * 32 // ps
        qcell = (np.floor(pts[0, :, 1] / ps) * gw + np.floor(pts[0, :, 0] / ps)).astype(int)

        def hook(idx):
            def fn(module, args, kwargs):
                with torch.no_grad():
                    q, k, _ = eva_qkv_rope(module, args[0], kwargs.get("rope"), npt)
                    qq = q[:, :, npt + qcell]
                    probs = sum(torch.softmax((qq[0, h].float() @ k[0, h].float().T) * q.shape[-1] ** -0.5, -1) for h in range(q.shape[1]))
                    store[idx] = (probs / q.shape[1])[:, npt:].reshape(len(qcell), window, gh, gw).cpu().numpy()
            return fn

        handles = [enc.blocks[i].register_forward_pre_hook(hook(i), with_kwargs=True) for i in sorted(enc.cross_frame_blocks)]
        try:
            adapter.predict(frames, f"frames-{window}")
        finally:
            for h in handles:
                h.remove()
    else:
        raise NotImplementedError(key)
    layers = sorted(store)
    out = common.RENDERS / common.CLIP / "attention"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{key}.npz", maps=np.stack([store[l] for l in layers]).astype(np.float16), layers=np.array(layers),
             queries=np.array(list(CLIP_QUERIES)), points=pts[0], piece=piece, window=window)
    print("wrote", out / f"{key}.npz", np.stack([store[l] for l in layers]).shape)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("key")
    p.add_argument("--window", type=int, default=8)
    p.add_argument("--queries", type=int, default=200)
    p.add_argument("--clip", action="store_true", help="the clip maps for the attention video instead of the Spring scores")
    a = p.parse_args()
    if a.clip:
        return clip_maps(a.key, window=a.window)
    adapter = adapter_class(a.key)()
    adapter.load()
    out = {"key": a.key, "window": a.window, "scenes": {}}
    for seq in data.sequences("spring-sweep"):
        frames = seq.frames(0, a.window)
        pts = query_points(seq.name, a.window, a.queries)
        if a.key.startswith("dp2"):
            res, info = dp2(adapter, frames, pts)
        elif a.key == "vggt":
            res, info = vggt(adapter, frames, pts)
        elif a.key.startswith("vggt-omega"):
            res, info = vggt_omega(adapter, frames, pts)
        else:
            raise NotImplementedError(a.key)
        out["scenes"][seq.name] = {"layers": {int(k): v for k, v in res.items()}, **info, "queries": int(pts.shape[1])}
        print(seq.name, {k: round(np.mean([s["median_distance"] for s in v]), 2) for k, v in res.items()}, flush=True)
    layers = sorted(next(iter(out["scenes"].values()))["layers"])
    out["summary"] = {l: {m: float(np.mean([s[m] for sc in out["scenes"].values() for s in sc["layers"][l]]))
                          for m in ("median_distance", "within2_share", "mass_within2", "frame_mass")} for l in layers}
    OUT.mkdir(parents=True, exist_ok=True)
    common.write_json(OUT / f"{a.key}.json", out)
    for l, s in out["summary"].items():
        print(f"layer {l + 1}: median distance {s['median_distance']:.2f} patches, peak within 2: {s['within2_share']:.2f}, "
              f"mass within 2: {s['mass_within2']:.3f}")


if __name__ == "__main__":
    main()

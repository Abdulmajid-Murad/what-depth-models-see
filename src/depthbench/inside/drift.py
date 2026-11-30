"""What depth training did to each model's DINO encoder, from the weights alone (CPU).

    python -m depthbench.inside.drift            # every depth encoder against every base: identify, then drift
    python -m depthbench.inside.drift pairs      # depth encoders against each other

For every transformer block the four matrices (fused query-key-value, attention output, the two MLP
matrices) are compared with the same matrix of a base checkpoint: cosine similarity of the flattened
matrices and the relative change |A - B| / |B|. `identify` takes the base with the highest mean cosine
(the start established by the weights, not by the paper alone); a frozen encoder gives cosine 1.
Writes results/inside/drift/<key>.json and a summary results/inside/drift/summary.json.
"""

from __future__ import annotations

import glob
import re

from depthbench import common

import numpy as np
import torch
from safetensors import safe_open

from huggingface_hub.constants import HF_HUB_CACHE  # noqa: E402

HUB = common.Path(HF_HUB_CACHE)
OUT = common.RESULTS / "inside" / "drift"


def _hub_file(repo: str, pattern: str) -> str:
    folder = "models--" + repo.replace("/", "--")
    hits = sorted(glob.glob(str(HUB / folder / "snapshots" / "*" / pattern)))
    if not hits:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo, pattern)
    return hits[0]


def _load(path: str) -> dict:
    if path.endswith(".safetensors"):
        out = {}
        with safe_open(path, "pt") as s:
            for k in s.keys():
                out[k] = s.get_tensor(k)
        return out
    sd = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    for wrap in ("model", "state_dict"):
        if isinstance(sd, dict) and wrap in sd and isinstance(sd[wrap], dict):
            sd = sd[wrap]
    return sd


def tower_timm(sd: dict, prefix: str) -> dict[int, dict[str, torch.Tensor]]:
    """DINOv2-style (original or timm) naming: <prefix>blocks.N.attn.qkv / attn.proj / mlp.fc1 / mlp.fc2."""
    out = {}
    for k, v in sd.items():
        m = re.fullmatch(re.escape(prefix) + r"blocks\.(\d+)\.(attn\.qkv|attn\.proj|mlp\.fc1|mlp\.fc2|mlp\.w12|mlp\.w3)\.weight", k)
        if m:
            name = {"attn.qkv": "qkv", "attn.proj": "proj", "mlp.fc1": "fc1", "mlp.fc2": "fc2", "mlp.w12": "fc1", "mlp.w3": "fc2"}[m.group(2)]
            out.setdefault(int(m.group(1)), {})[name] = v.float()
    return out


def tower_hf_dinov2(sd: dict) -> dict:
    out = {}
    n = 1 + max(int(m.group(1)) for k in sd if (m := re.match(r"encoder\.layer\.(\d+)\.", k)))
    for i in range(n):
        p = f"encoder.layer.{i}."
        out[i] = {"qkv": torch.cat([sd[p + f"attention.attention.{x}.weight"] for x in ("query", "key", "value")]).float(),
                  "proj": sd[p + "attention.output.dense.weight"].float(),
                  "fc1": sd[p + "mlp.fc1.weight"].float(), "fc2": sd[p + "mlp.fc2.weight"].float()}
    return out


def tower_hf_dinov3(sd: dict) -> dict:
    out = {}
    n = 1 + max(int(m.group(1)) for k in sd if (m := re.match(r"layer\.(\d+)\.", k)))
    for i in range(n):
        p = f"layer.{i}."
        up = sd.get(p + "mlp.up_proj.weight")
        out[i] = {"qkv": torch.cat([sd[p + f"attention.{x}_proj.weight"] for x in ("q", "k", "v")]).float(),
                  "proj": sd[p + "attention.o_proj.weight"].float(),
                  "fc1": up.float(), "fc2": sd[p + "mlp.down_proj.weight"].float()}
    return out


BASES = {
    "dinov2-l": lambda: tower_hf_dinov2(_load(_hub_file("facebook/dinov2-large", "model.safetensors"))),
    "dinov2reg-l": lambda: tower_hf_dinov2(_load(_hub_file("facebook/dinov2-with-registers-large", "model.safetensors"))),
    "dinov3-l": lambda: tower_hf_dinov3(_load(_hub_file("facebook/dinov3-vitl16-pretrain-lvd1689m", "model.safetensors"))),
}

# key -> (repo, file, prefix inside the checkpoint)
ENCODERS = {
    "dav2-l": ("depth-anything/Depth-Anything-V2-Large", "depth_anything_v2_vitl.pth", "pretrained."),
    "vda-l": ("depth-anything/Video-Depth-Anything-Large", "video_depth_anything_vitl.pth", "pretrained."),
    "da3-mono-l": ("depth-anything/DA3MONO-LARGE", "model.safetensors", "model.backbone.pretrained."),
    "da3-metric-l": ("depth-anything/DA3METRIC-LARGE", "model.safetensors", "model.backbone.pretrained."),
    "da3-l": ("depth-anything/DA3-LARGE-1.1", "model.safetensors", "model.backbone.pretrained."),
    "depthpro/patch": ("apple/DepthPro", "depth_pro.pt", "encoder.patch_encoder."),
    "depthpro/image": ("apple/DepthPro", "depth_pro.pt", "encoder.image_encoder."),
    "depthpro/fov": ("apple/DepthPro", "depth_pro.pt", "fov.encoder.0."),
    "unidepth-v2-l": ("lpiccinelli/unidepth-v2-vitl14", "model.safetensors", "pixel_encoder."),
    "moge2-l": ("Ruicheng/moge-2-vitl-normal", "model.pt", "encoder.backbone."),
    "moge3-l": ("Ruicheng/moge-3-vitl", "model.pt", "encoder.backbone."),
    "dp2-l": ("apple/DepthPro2-L", "model.safetensors", "encoder."),
    "vggt": ("facebook/VGGT-1B", "model.safetensors", "aggregator.patch_embed."),
}


def compare(a: dict, b: dict) -> list[dict]:
    rows = []
    for i in sorted(a):
        if i not in b:
            continue
        r = {"block": i}
        for m in ("qkv", "proj", "fc1", "fc2"):
            if m in a[i] and m in b[i] and a[i][m].shape == b[i][m].shape:
                x, y = a[i][m].flatten(), b[i][m].flatten()
                r[f"{m}_cos"] = float(torch.nn.functional.cosine_similarity(x, y, dim=0))
                r[f"{m}_rel"] = float((x - y).norm() / y.norm())
        rows.append(r)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bases = {k: f() for k, f in BASES.items()}
    summary = {}
    cache = {}
    for key, (repo, fname, prefix) in ENCODERS.items():
        path = _hub_file(repo, fname)
        if path not in cache:
            cache.clear()
            cache[path] = _load(path)
        tower = tower_timm(cache[path], prefix)
        if not tower:
            print(key, "no blocks found under", prefix)
            continue
        scores = {}
        for name, base in bases.items():
            rows = compare(tower, base)
            c = [r[f"{m}_cos"] for r in rows for m in ("qkv", "proj", "fc1", "fc2") if f"{m}_cos" in r]
            scores[name] = float(np.mean(c)) if c else float("nan")
        start = max(scores, key=lambda k: scores[k] if np.isfinite(scores[k]) else -1)
        rows = compare(tower, bases[start])
        result = {"key": key, "blocks": len(tower), "identify": scores, "start": start, "per_block": rows,
                  "mean_cos": float(np.mean([np.mean([r[f"{m}_cos"] for m in ("qkv", "proj", "fc1", "fc2") if f"{m}_cos" in r]) for r in rows])),
                  "mean_rel": float(np.mean([np.mean([r[f"{m}_rel"] for m in ("qkv", "proj", "fc1", "fc2") if f"{m}_rel" in r]) for r in rows]))}
        common.write_json(OUT / f"{key.replace('/', '_')}.json", result)
        summary[key] = {k: result[k] for k in ("blocks", "identify", "start", "mean_cos", "mean_rel")}
        first, last = rows[0], rows[-1]
        print(f"{key:16s} start {start:12s} identify {', '.join(f'{k} {v:.3f}' for k, v in scores.items())}; "
              f"rel change layer 1 {np.mean([first[f'{m}_rel'] for m in ('qkv', 'fc1')]):.3f}, last {np.mean([last[f'{m}_rel'] for m in ('qkv', 'fc1')]):.3f}", flush=True)
    common.write_json(OUT / "summary.json", summary)




PAIRS = [("vda-l", "dav2-l"), ("da3-mono-l", "dav2-l"), ("da3-metric-l", "dav2-l"), ("da3-metric-l", "da3-mono-l"),
         ("da3-l", "da3-mono-l"), ("moge3-l", "moge2-l"), ("moge2-l", "dav2-l"), ("unidepth-v2-l", "dav2-l"),
         ("depthpro/image", "depthpro/patch")]


def pairs():
    """Depth encoders against each other: which ones continue another depth model's encoder."""
    towers = {}
    for key, (repo, fname, prefix) in ENCODERS.items():
        towers[key] = tower_timm(_load(_hub_file(repo, fname)), prefix)
    out = {}
    for a, b in PAIRS:
        rows = compare(towers[a], towers[b])
        cos = float(np.mean([r[f"{m}_cos"] for r in rows for m in ("qkv", "proj", "fc1", "fc2")]))
        rel = float(np.mean([r[f"{m}_rel"] for r in rows for m in ("qkv", "proj", "fc1", "fc2")]))
        exact = all(torch.equal(towers[a][i][m], towers[b][i][m]) for i in towers[a] for m in towers[a][i])
        out[f"{a}|{b}"] = {"mean_cos": cos, "mean_rel": rel, "identical": exact}
        print(f"{a:16s} vs {b:16s} cos {cos:.4f} rel {rel:.4f} identical {exact}", flush=True)
    common.write_json(OUT / "pairs.json", out)


def identify_all():
    """Every encoder against every DINO base and every other depth encoder: per-layer relative change;
    the nearest candidate (smallest mean relative change) is the start the weights point to."""
    towers = {k: f() for k, f in BASES.items()}
    for key, (repo, fname, prefix) in ENCODERS.items():
        towers[key] = tower_timm(_load(_hub_file(repo, fname)), prefix)
    out = {}
    for key in ENCODERS:
        cand = {}
        for other, tw in towers.items():
            if other == key or other.split("/")[0] == key.split("/")[0]:
                continue
            rows = compare(towers[key], tw)
            if not rows or "qkv_rel" not in rows[0]:
                continue
            per_layer = [float(np.mean([r[f"{m}_rel"] for m in ("qkv", "proj", "fc1", "fc2")])) for r in rows]
            cand[other] = {"mean_rel": float(np.mean(per_layer)), "per_layer_rel": per_layer}
        ranked = sorted(cand, key=lambda k: cand[k]["mean_rel"])
        out[key] = {"nearest": ranked[:3], "candidates": cand}
        print(f"{key:16s} nearest: " + ", ".join(f"{k} {cand[k]['mean_rel']:.3f}" for k in ranked[:4]), flush=True)
    common.write_json(OUT / "identify_all.json", out)


if __name__ == "__main__":
    import sys

    {"pairs": pairs, "all": identify_all}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()

"""Reach: replace one 64x64 patch of the first frame by the frame's mean color and measure how
far the change of the output spreads: over the same frame, as a function of the distance from the patch,
and, for rows that see several frames, into the other frames (which were not touched).

    python -m depthbench.inside.reach KEY SETTING        # SETTING: image, or frames-8 for multi-frame rows
    python -m depthbench.inside.reach summary

Data: spring-sweep, the first 8 frames of each of the 6 scenes (1920x1080); five patch positions per scene
(centers of the four quadrants and of the frame). Change: |log d' - log d| per pixel, where d' (patched
input) is first brought onto d by one scale-and-shift fit in inverse depth over the pixels outside the patch
(so a global change of scale does not count as reach). Reported per row: the median change in rings of
64 px around the patch (0-1, 1-2, 2-4, 4-8, 8-16, >16 patch widths from its edge), and the median change
over each other frame. Writes results/inside/reach/<key>__<setting>.json.
"""

from __future__ import annotations

import json
import sys

from depthbench import common

import numpy as np

PATCH = 64
POSITIONS = [(0.25, 0.25), (0.75, 0.25), (0.5, 0.5), (0.25, 0.75), (0.75, 0.75)]
RINGS = [(0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 1000)]  # in patch widths from the patch's edge
OUT = common.RESULTS / "inside" / "reach"


def _patched(frame, cx, cy):
    out = frame.copy()
    H, W = frame.shape[:2]
    x0, y0 = int(cx * W) - PATCH // 2, int(cy * H) - PATCH // 2
    out[y0 : y0 + PATCH, x0 : x0 + PATCH] = frame.reshape(-1, 3).mean(0).round().astype(frame.dtype)
    return out, (x0, y0)


def _inverse(depth):
    d = np.asarray(depth, np.float64)
    return np.where(np.isfinite(d) & (d > 0), 1.0 / d, np.nan)


def _change(base, new, mask_out):
    """|log depth difference| after fitting new onto base in inverse depth over mask_out."""
    from depthbench.metrics.align import trimmed_fit

    b, n = _inverse(base), _inverse(new)
    ok = mask_out & np.isfinite(b) & np.isfinite(n) & (b > 0) & (n > 0)
    idx = np.flatnonzero(ok.ravel())
    if len(idx) > 200_000:
        idx = np.random.default_rng(0).choice(idx, 200_000, replace=False)
    a, c = trimmed_fit(n.ravel()[idx], b.ravel()[idx])
    na = a * n + c
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(np.log(na) - np.log(b))  # log of inverse depth: the same magnitude as log depth


def _ring_distance(shape, x0, y0):
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W]
    dx = np.maximum(np.maximum(x0 - xx, xx - (x0 + PATCH - 1)), 0)
    dy = np.maximum(np.maximum(y0 - yy, yy - (y0 + PATCH - 1)), 0)
    return np.maximum(dx, dy) / PATCH  # Chebyshev distance from the patch's edge, in patch widths


def run(key, setting):
    import torch

    from depthbench import data
    from depthbench.adapters import adapter_class

    a = adapter_class(key)()
    a.load()
    seqs = data.sequences("spring-sweep")
    n_frames = 1 if setting == "image" else int(setting.split("-")[1])
    rings = {f"{lo}-{hi}": [] for lo, hi in RINGS}
    others = []
    inside = []
    for seq in seqs:
        frames = seq.frames(0, n_frames)
        base = a.predict(frames, setting).depth
        for cx, cy in POSITIONS:
            f0, (x0, y0) = _patched(frames[0], cx, cy)
            new = a.predict([f0] + list(frames[1:]), setting).depth
            H, W = frames[0].shape[:2]
            b0 = _resize(base[0], (H, W))
            n0 = _resize(new[0], (H, W))
            dist = _ring_distance((H, W), x0, y0)
            out_mask = dist > 0
            ch = _change(b0, n0, out_mask)
            inside.append(float(np.nanmedian(ch[~out_mask])))
            for lo, hi in RINGS:
                sel = (dist > lo) & (dist <= hi)
                rings[f"{lo}-{hi}"].append(float(np.nanmedian(ch[sel])) if sel.any() else np.nan)
            for t in range(1, n_frames):
                bt, nt = _resize(base[t], (H, W)), _resize(new[t], (H, W))
                others.append(float(np.nanmedian(_change(bt, nt, np.ones((H, W), bool)))))
        torch.cuda.empty_cache()
        print(seq.name, "done", flush=True)
    out = {"key": key, "setting": setting, "patch": PATCH, "positions": POSITIONS, "sequences": [s.name for s in seqs],
           "inside": float(np.nanmedian(inside)),
           "rings": {k: float(np.nanmedian(v)) for k, v in rings.items()},
           "rings_all": rings, "other_frames": float(np.nanmedian(others)) if others else None,
           "other_frames_all": others, "stamp": common.stamp()}
    OUT.mkdir(parents=True, exist_ok=True)
    common.write_json(OUT / f"{key}__{setting}.json", out)
    print(json.dumps({k: out[k] for k in ("key", "setting", "inside", "rings", "other_frames")}))


def _resize(x, hw):
    import cv2

    x = np.asarray(x, np.float32)
    if x.shape == hw:
        return x
    return cv2.resize(x, (hw[1], hw[0]), interpolation=cv2.INTER_NEAREST)


def summary():
    for path in sorted(OUT.glob("*.json")):
        r = json.loads(path.read_text())
        rings = "  ".join(f"{k}:{v:.4f}" for k, v in r["rings"].items())
        other = "" if r["other_frames"] is None else f"  other frames {r['other_frames']:.4f}"
        print(f"{r['key']:16s} {r['setting']:9s} inside {r['inside']:.3f}  {rings}{other}")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        run(sys.argv[1], sys.argv[2])

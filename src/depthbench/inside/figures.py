"""Videos of the post's section "Inside the networks", drawn on the clip. The clip is for looking only;
the numbers behind them come from FLSea and Spring (depthbench.inside.readout, depthbench.inside.attention).

    python -m depthbench.inside.figures readout [--narrow]     # a linear depth readout from each layer in turn
    python -m depthbench.inside.figures attention [--narrow]   # where cross-frame layers look for three points
"""

from __future__ import annotations

import argparse

from depthbench import common

import cv2
import numpy as np

from depthbench import data
from depthbench.report.figures import CLIP, CLIPS, PIECES, SIZE, colorize

READOUT_ROWS = [("dp2-l", "image", "Depth Pro 2 · one frame"), ("dp2-l", "video", "Depth Pro 2 · video"),
                ("dav2-l", "image", "Depth Anything V2"), ("vggt", "video", "VGGT"), ("da3-l", "video", "DA3")]


def readout(narrow: bool, seconds_per_layer: float = 0.4, fps: int = 30):
    """Each tile shows one model's readout of log depth from its tokens, layer by layer, while the clip
    plays; the label names the layer. Colors: inverse depth through Turbo (red near), one range per piece, model and
    layer (2nd to 98th percentile over the piece's frames): the readout is fitted on FLSea and has no metric
    meaning here, and on the clip the early layers spread far wider than the last, so a range from the last
    layer turned them black and white."""
    from vfm.layers import render as lr
    seqs = {s.name: s for s in data.sequences(CLIP)}
    frames_all = [f for p in PIECES for f in seqs[p].frames()]
    T = len(frames_all)
    rows = []
    for key, setting, label in READOUT_ROWS:
        path = common.RENDERS / CLIP / "readout" / f"{key}__{setting}.npz"
        if path.exists():
            rows.append((label, np.load(path)))
    if not rows:
        raise SystemExit("no readouts yet (depthbench.inside.readout clip KEY SETTING)")
    L = min(next(iter(z.values())).shape[1] for _, z in rows)
    per_layer = int(seconds_per_layer * fps)
    n_out = L * per_layer
    tiles = [lr.Tile("Input clip", [frames_all[i % T] for i in range(n_out)])]
    for label, z in rows:
        maps = np.concatenate([z[p] for p in PIECES]).astype(np.float32)  # (T, layers, gh, gw) log depth
        inv = np.exp(-maps)
        piece_of, spans, start = [], [], 0
        for k, p in enumerate(PIECES):
            n = z[p].shape[0]
            piece_of += [k] * n
            spans.append((start, start + n))
            start += n
        bounds = {}
        layers = np.linspace(0, maps.shape[1] - 1, L).round().astype(int)
        out, labels = [], []
        for i in range(n_out):
            t, l = i % T, layers[i // per_layer]
            k = piece_of[t]
            if (k, l) not in bounds:
                a, b = spans[k]
                bounds[k, l] = np.percentile(inv[a:b, l], [2, 98])
            lo, hi = bounds[k, l]
            out.append(cv2.resize(colorize(inv[t, l], lo, hi), SIZE[::-1], interpolation=cv2.INTER_NEAREST))
            labels.append(f"{label} · layer {l + 1} of {maps.shape[1]}")  # VGGT: 24 DINOv2 + 24 aggregator layers
        tiles.append(lr.Tile(labels, out))
    cols = 2 if narrow else 3
    while len(tiles) % cols:
        tiles.append(None)
    dest = common.PUBLIC / f"{CLIP}-layers{'-narrow' if narrow else ''}.mp4"
    return lr.compose(tiles, cols, dest, 256, n_out, fps, 372 if narrow else 1160, poster_frame=n_out - 10, crf=24,
                      tile_height=CLIPS["tile_h"])


def attention(narrow: bool, key: str = "dp2-l", fps: int = 10):
    """For each query point (a ring on the first frame), one row: the window's frames with that cross-frame
    layer's attention as a heat overlay, one layer after the other."""
    from vfm.layers import render as lr
    z = np.load(common.RENDERS / CLIP / "attention" / f"{key}.npz")
    maps, layers, queries, pts = z["maps"].astype(np.float32), z["layers"], z["queries"], z["points"]
    piece, window = str(z["piece"]), int(z["window"])
    frames = {s.name: s for s in data.sequences(CLIP)}[piece].frames(0, window)
    H0, W0 = frames[0].shape[:2]
    from matplotlib import colormaps

    hot = colormaps["inferno"]
    hold = 8  # output frames per layer
    short = {"railing post": "post", "rim of the round fitting": "rim", "bulwark edge": "bulwark",
             "top of the rock": "rock top", "edge of the rock": "rock edge", "stone on the sand": "stone"}
    tiles = []
    show = [f for f in (0, 2, 4, window - 1) if f < window]  # frames 1, 3, 5 and the last: bigger tiles
    for qi, name in enumerate(queries):
        name = short.get(str(name), str(name))
        for f in show:
            seq_frames, labels = [], []
            for li, layer in enumerate(layers):
                m = maps[li, qi, f]
                w, h = W0 // 2, H0 // 2
                heat = cv2.resize(m, (w, h), interpolation=cv2.INTER_CUBIC)
                heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=w / m.shape[1])  # about one attention cell
                heat = np.clip(heat / max(heat.max(), 1e-12), 0, 1)
                base = cv2.resize(frames[f], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) * 0.4
                over = (hot(heat)[..., :3] * 255).astype(np.float32)
                img = np.clip(base * (1 - heat[..., None] ** 0.7) + over * heat[..., None] ** 0.7, 0, 255).astype(np.uint8)
                if f == 0:
                    x, y = int(pts[qi, 0] / 2), int(pts[qi, 1] / 2)
                    cv2.circle(img, (x, y), 14, (147, 230, 198), 3)
                for _ in range(hold):
                    seq_frames.append(img)
                    labels.append(f"{name} · frame 1" if f == 0 else f"frame {f + 1} · layer {layer + 1}")
            tiles.append(lr.Tile(labels, seq_frames))
    cols = len(show) if not narrow else 2
    n = len(layers) * hold
    dest = common.PUBLIC / f"{CLIP}-attention{'-narrow' if narrow else ''}.mp4"
    # poster: the first cross-frame layer, where the attention finds the point (88% on Spring,
    # depthbench.inside.attention); the video then walks up the layers to the last, where it spreads out
    return lr.compose(tiles, cols, dest, 256, n, fps, 372 if narrow else 1160, poster_frame=hold // 2, crf=24,
                      tile_height=CLIPS["tile_h"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["readout", "attention"])
    p.add_argument("--narrow", action="store_true")
    a = p.parse_args()
    {"readout": readout, "attention": attention}[a.what](a.narrow)

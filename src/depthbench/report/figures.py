"""Videos of the depth post drawn on the clip. The clip is for looking only.

    python -m depthbench.report.figures prepare            # per row: inverse depth at 512x288 per piece (renders/<clip>/inv/)
    python -m depthbench.report.figures consensus          # per piece: the consensus and each row's display alignment
    python -m depthbench.report.figures wall [--narrow]    # input, consensus and every row, with the rows of LARGE_ROWS
    python -m depthbench.report.figures family F [--narrow]  # input and the rows of family F (A..E)
    python -m depthbench.report.figures diff [--narrow]    # each row's signed log difference from the consensus

Color rule (one for every depth tile): after the display alignment (one affine fit in inverse depth per
row and piece onto the consensus; depth-affine rows are fitted in depth), inverse depth through Turbo
(red near, blue far, as in Depth Pro's figures) with one range per piece, the 2nd to 98th percentile of
that piece's consensus. Equal colors mean equal depth across tiles. Open water is shown as predicted. The three pieces play back to back.
The consensus is the per-pixel median over one setting per model (depthbench.metrics.agreement); it is not
ground truth.
Set DEPTH_CLIP to draw another clip; the clip name is the only input that changes (its settings: CLIPS).
A clip with true depth (canyon, 60 FLSea frames) is shown against the truth instead: every row is fitted
to the true inverse depth, the color range is the truth's, and the difference video shows the error. The
consensus is still computed there for the agreement analysis (depthbench.report.agree reads `aligned`/`fit`, which stay
fitted to the consensus; the truth fits are `taligned`/`tfit`/`trange`).
"""

from __future__ import annotations

import argparse

from depthbench import common

import cv2
import numpy as np
from matplotlib import colormaps

from depthbench import data
from depthbench.metrics.agreement import fit_to, consensus as make_consensus

CLIP = common.CLIP
OUT = common.RENDERS / CLIP
# per clip: pieces, (h, w) of the stored inverse depth for figures, frame rate, the poster frame, the tile
# height of the videos (None: 16:9), the columns of the wall's wide layout, the still of the cloud and the
# slices, the edge crops and the water band (x, y, w, h in pixels of the clip)
CLIPS = {
    "wreck": {"pieces": ("p1", "p2", "p3"), "size": (288, 512), "fps": 30000 / 1001, "poster": 48, "tile_h": None,
              "wall_cols": 6, "still": ("p2", 17),
              "crops": {"railing": {"p1": (930, 0, 416, 234), "p2": (1080, 0, 416, 234), "p3": (1150, 60, 416, 234)},
                        "rim": {"p1": (520, 300, 416, 234), "p2": (600, 280, 416, 234), "p3": (620, 280, 416, 234)}},
              "water": {"p1": (0, 0, 1664, 312), "p2": (0, 0, 1664, 312), "p3": (0, 0, 1664, 312)}},  # above the bulwark
    "canyon": {"pieces": ("p1",), "size": (304, 484), "fps": 10, "poster": 30, "tile_h": 160,
               "wall_cols": 7, "still": ("p1", 30),  # 25 tiles with LARGE_ROWS: four rows of seven
               # the big rock's right edge against the sand, and the pillars against open water (in every frame)
               "crops": {"rock": {"p1": (400, 180, 304, 192)}, "pillars": {"p1": (250, 0, 304, 192)}},
               "water": {"p1": (0, 0, 968, 120)}},  # the open water at the top of the frame
    # the post's clip: the bow of the Madeirense wreck (depthbench.datasets.winch), 60 frames at 1280x720
    "winch": {"pieces": ("p1",), "size": (288, 512), "fps": 30000 / 1001 / 2, "poster": 30, "tile_h": None,
              "wall_cols": 7, "still": ("p1", 30), "affine_depth": "inverse",  # see align_to
              # the thin tripod frame above the winch against open water, and the beams that cross over the
              # dark hold (both in the window in every frame: the camera drifts by about 200 pixels)
              "crops": {"tripod": {"p1": (120, 0, 416, 234)}, "beams": {"p1": (300, 330, 416, 234)}},
              "water": {"p1": (0, 0, 1280, 240)}},  # the top third: the drum at the left, open water to the right
}[CLIP]
SIZE = CLIPS["size"]
PIECES = CLIPS["pieces"]
TRUTH = (common.CLIPS / CLIP / PIECES[0] / "depth").exists()
A, FIT, RANGE = ("taligned", "tfit", "trange") if TRUTH else ("aligned", "fit", "range")
REF_LABEL = "True depth" if TRUTH else "Consensus"


def compose(lr, tiles, cols, out, frames, narrow, poster=None, crf=24, fps=None, **kw):
    """lr.compose with the clip's frame rate, poster frame and tile height."""
    kw.setdefault("tile_height", CLIPS["tile_h"])
    return lr.compose(tiles, cols, out, 256, frames, fps or CLIPS["fps"], 372 if narrow else 1160,
                      poster_frame=min(frames - 1, CLIPS["poster"] if poster is None else poster), crf=crf, **kw)

# (key, setting, label, family, in the consensus)
ROWS = [
    ("dav2-l", "image", "Depth Anything V2", "A", True),
    ("da3-mono-l", "image", "DA3 Mono", "A", True),
    ("depthpro", "image", "Depth Pro", "B", True),
    ("unidepth-v2-l", "image", "UniDepth V2", "B", True),
    ("moge2-l", "image", "MoGe-2", "B", True),
    ("moge3-l", "image", "MoGe-3", "B", True),
    ("da3-metric-l", "image", "DA3 Metric", "B", True),
    ("dp2-l", "image", "Depth Pro 2 · image", "B", False),
    ("marigold", "image", "Marigold", "C", True),
    ("vda-l", "video", "Video Depth Anything", "D", True),
    ("dp2-l", "video", "Depth Pro 2 · video", "D", True),
    ("dp2-l", "stream", "Depth Pro 2 · stream", "D", False),
    ("vggt", "image", "VGGT · 1 frame", "E", False),
    ("vggt", "video", "VGGT", "E", True),
    ("vggt-omega", "image", "VGGT-Omega · 1 frame", "E", False),
    ("vggt-omega", "video", "VGGT-Omega", "E", True),
    ("da3-l", "image", "DA3 · 1 frame", "E", False),
    ("da3-l", "video", "DA3", "E", True),
]
# extra rows on the clip: in the agreement matrix (depthbench.report.agree clip), not in the videos or the
# consensus. Pi3X: 16-frame windows (one pass over a piece runs out of 8 GB); DP2 H+: single frames only (its
# video mode does not fit at 1080p)
EXTRA_ROWS = [
    ("dav2-s", "image", "Depth Anything V2 S", "A", False),
    ("distill-any-depth-l", "image", "Distill Any Depth", "A", False),
    ("dpt-large", "image", "DPT-Large", "A", False),
    ("dp2-s", "image", "Depth Pro 2 S · image", "B", False),
    ("dp2-b", "image", "Depth Pro 2 B · image", "B", False),
    ("dp2-h", "image", "Depth Pro 2 H+ · image", "B", False),
    ("lotus", "image", "Lotus", "C", False),
    ("ppd", "image", "Pixel-Perfect Depth", "C", False),
    ("dp2-s", "video", "Depth Pro 2 S · video", "D", False),
    ("dp2-b", "video", "Depth Pro 2 B · video", "D", False),
    ("da3-g", "image", "DA3 G · 1 frame", "E", False),
    ("da3-g", "frames-8", "DA3 G · 8 frames", "E", False),
    ("pi3x", "image", "Pi3X · 1 frame", "E", False),
    ("pi3x", "frames-16", "Pi3X · 16 frames", "E", False),
]
FAMILIES = {"A": "Single image, relative", "B": "Single image, metric", "C": "Generative", "D": "Video",
            "E": "Multi-view"}
# five models too large for an 8 GB GPU (they ran on a 48 GB one): on the wall only, each after the row named
# last. They are read from pred/ and fitted to the figures' reference when
# the wall is drawn; they are not in inv/ or consensus.npz, so no other figure and no agreement number changes.
# (key, setting, label, family, the row it follows)
LARGE_ROWS = [
    ("marigold-v2", "image", "Marigold V2", "C", "marigold__image"),
    ("lotus-2", "image", "Lotus-2", "C", "marigold-v2__image"),
    ("iris-z-small", "image", "Iris-Z small", "C", "lotus-2__image"),
    ("depthcrafter", "video", "DepthCrafter", "D", "vda-l__video"),
    ("pi4", "video", "Pi4", "E", "da3-l__video"),
]


def row_id(key, setting):
    return f"{key}__{setting}"


def available_rows(extra=False):
    return [r for r in ROWS + (EXTRA_ROWS if extra else []) if all((common.PRED / CLIP / r[0] / r[1] / f"{p}.npz").exists() for p in PIECES)]


def to_inverse(depth: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(np.isfinite(depth) & (depth > 0), 1.0 / depth, 0.0)
    return inv.astype(np.float32)


def prepare(force=False):
    (OUT / "inv").mkdir(parents=True, exist_ok=True)
    for key, setting, *_ in available_rows(extra=True):
        path = OUT / "inv" / f"{row_id(key, setting)}.npz"
        if path.exists() and not force:
            continue
        arrays = {}
        for piece in PIECES:
            z = np.load(common.PRED / CLIP / key / setting / f"{piece}.npz")
            d = z["depth"]
            kind = str(z["kind"])
            maps = []
            for t in range(len(d)):
                src = d[t] if kind == "affine-depth" else to_inverse(d[t])
                src = np.nan_to_num(src, nan=0.0, posinf=0.0)
                maps.append(cv2.resize(src, SIZE[::-1], interpolation=cv2.INTER_AREA))
            arrays[piece] = np.stack(maps).astype(np.float32)
            arrays["kind"] = np.array(kind)
        np.savez(path, **arrays)
        print("prepared", path.name, flush=True)


def load_rows(extra=False):
    rows = []
    for key, setting, label, family, in_consensus in available_rows(extra):
        z = np.load(OUT / "inv" / f"{row_id(key, setting)}.npz")
        rows.append({"key": key, "setting": setting, "label": label, "family": family, "consensus": in_consensus,
                     "kind": str(z["kind"]), **{p: z[p] for p in PIECES}})
    return rows


def fit_depth_for_inverse(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """The scale and shift of a depth x after which its inverse is nearest to the inverse depth y: least
    squares on the inverse, with a loss that grows only linearly for large misses (soft L1 at a tenth of y's
    2 to 98% range), on up to 200,000 pixels where y is positive. It starts from least squares in depth with
    every pixel weighted by y squared (a change dz of depth changes the inverse by dz times y squared)."""
    from scipy.optimize import least_squares

    ok = np.flatnonzero((np.isfinite(x) & np.isfinite(y) & (y > 0)).ravel())
    pick = np.random.default_rng(0).choice(ok, min(len(ok), 200_000), replace=False)
    xs, ys = x.ravel()[pick].astype(np.float64), y.ravel()[pick].astype(np.float64)
    unit = float(np.median(ys))  # y in units of its median: the consensus has the units of whichever row seeded it
    ys = ys / unit
    w = ys * ys
    start = np.linalg.lstsq(np.stack([xs * w, w], 1), ys, rcond=None)[0]
    spread = float(np.subtract(*np.percentile(ys, [98, 2])))
    a, b = least_squares(lambda q: 1.0 / np.maximum(q[0] * xs + q[1], 1e-3) - ys, start, loss="soft_l1", f_scale=0.1 * spread).x
    return float(a) / unit, float(b) / unit


def align_to(r: dict, x: np.ndarray, cons: np.ndarray, coefficients: bool = False):
    """A row's display alignment onto the consensus inverse depth: one affine fit per piece, in inverse
    depth; rows whose output is affine-invariant depth are fitted in depth and then inverted.

    For those rows the fit itself is made in depth (the reference inverted), except on a clip that says
    "affine_depth": "inverse" in CLIPS. `winch` does: a third of its picture is open water, where the
    reference's depth runs to infinity and past it, a fit in depth is decided by those pixels, and it put
    the wreck behind the camera for DA3 Mono and Marigold. There the fit is the one whose inverse is nearest
    to the reference (fit_depth_for_inverse): the same scale and shift of depth, judged where it is shown."""
    if r["kind"] == "affine-depth":
        if CLIPS.get("affine_depth") == "inverse":
            a, b = fit_depth_for_inverse(x, cons)
        else:
            with np.errstate(divide="ignore"):
                target = np.where(cons > 0, 1.0 / cons, np.nan)
            a, b = fit_to(x, target)
        out = to_inverse(a * x + b)
    else:
        a, b = fit_to(x, cons)
        out = (a * x + b).astype(np.float32)
    return (out, (a, b, r["kind"] == "affine-depth")) if coefficients else out


def apply_display_fit(depth_full: np.ndarray, fit) -> np.ndarray:
    """The display-aligned inverse depth of a full-resolution prediction (its `depth` field)."""
    a, b, in_depth = fit
    if in_depth:
        return to_inverse(a * depth_full + b)
    return (a * to_inverse(depth_full) + b).astype(np.float32)


def consensus():
    """Per piece (depthbench.metrics.agreement.consensus): seeded by the medoid procedure on the rows that
    output inverse depth, metric or scaled depth; then every member is fitted to it and the median taken,
    twice. Members: one setting per model (ROWS' last column). Also each row's display-aligned inverse depth."""
    rows = load_rows()
    out = {}
    for piece in PIECES:
        members = [r for r in rows if r["consensus"]]
        seed_rows = [r for r in members if r["kind"] != "affine-depth"]
        cons, medoid, D = make_consensus(np.stack([r[piece] for r in seed_rows]), return_fits=True)
        for _ in range(2):
            cons = np.nanmedian(np.stack([align_to(r, r[piece], cons) for r in members]), axis=0).astype(np.float32)
        out[f"{piece}/consensus"] = cons
        out[f"{piece}/members"] = np.array([row_id(r["key"], r["setting"]) for r in members])
        out[f"{piece}/medoid"] = np.array(row_id(seed_rows[medoid]["key"], seed_rows[medoid]["setting"]))
        out[f"{piece}/distance"] = D
        out[f"{piece}/distance_rows"] = np.array([row_id(r["key"], r["setting"]) for r in seed_rows])
        lo, hi = np.percentile(cons[cons > 0], [2, 98])
        out[f"{piece}/range"] = np.array([lo, hi])
        for r in rows:
            aligned, fit = align_to(r, r[piece], cons, coefficients=True)
            out[f"{piece}/aligned/{row_id(r['key'], r['setting'])}"] = aligned.astype(np.float16)
            out[f"{piece}/fit/{row_id(r['key'], r['setting'])}"] = np.array(fit, np.float64)
        if TRUTH:  # the true inverse depth at the figure size (nearest: no mixing across holes), NaN where none
            seq = {s.name: s for s in data.sequences(CLIP)}[piece]
            truth = np.stack([cv2.resize(to_inverse(np.load(p.parent.parent / "depth" / f"{p.stem}.npy")), SIZE[::-1],
                                         interpolation=cv2.INTER_NEAREST) for p in seq.paths])
            truth[truth <= 0] = np.nan
            out[f"{piece}/truth"] = truth.astype(np.float32)
            out[f"{piece}/trange"] = np.nanpercentile(truth, [2, 98])
            for r in rows:
                aligned, fit = align_to(r, r[piece], truth, coefficients=True)
                out[f"{piece}/taligned/{row_id(r['key'], r['setting'])}"] = aligned.astype(np.float16)
                out[f"{piece}/tfit/{row_id(r['key'], r['setting'])}"] = np.array(fit, np.float64)
        print(piece, "consensus of", len(members), "rows; medoid", out[f"{piece}/medoid"], flush=True)
    np.savez(OUT / "consensus.npz", **out)


DEPTH_CMAP = "turbo"  # every depth tile of the post: red near, blue far


def colorize(inv: np.ndarray, lo: float, hi: float, cmap: str = DEPTH_CMAP) -> np.ndarray:
    inv = inv.astype(np.float32)
    x = np.clip((np.nan_to_num(inv, nan=lo) - lo) / (hi - lo), 0, 1)
    img = (colormaps[cmap](x)[..., :3] * 255).astype(np.uint8)
    img[~np.isfinite(inv)] = (16, 23, 21)  # no truth here: the blog's background color
    return img


def diverging(err: np.ndarray, span: float = 0.3) -> np.ndarray:
    x = np.clip(np.nan_to_num(err) / span * 0.5 + 0.5, 0, 1)
    img = (colormaps["RdBu_r"](x)[..., :3] * 255).astype(np.uint8)
    img[~np.isfinite(err)] = (16, 23, 21)
    return img


def frames_of(piece_lists):
    """Concatenate per-piece frame lists in playback order."""
    return [f for piece in PIECES for f in piece_lists[piece]]


def input_frames():
    seqs = {s.name: s for s in data.sequences(CLIP)}
    return {p: [str(x) for x in seqs[p].paths] for p in PIECES}


def depth_tile_frames(C, rid):
    out = {}
    for piece in PIECES:
        lo, hi = C[f"{piece}/{RANGE}"]
        out[piece] = [colorize(m, lo, hi) for m in C[f"{piece}/{A}/{rid}"]]
    return out


def reference(C, piece):
    """The figures' reference: the true inverse depth where the clip has it, else the consensus."""
    return C[f"{piece}/truth"] if TRUTH else C[f"{piece}/consensus"]


def large_row_aligned(C, key, setting):
    """The display-aligned inverse depth, per piece, of a row that is not in consensus.npz (LARGE_ROWS, and
    rows of the share video): read from pred/, brought to the figure size and fitted with one fit per piece
    to the figures' reference, as every other tile. A row that predicts log depth is fitted in log depth,
    the space the post scores it in."""
    out = {}
    for piece in PIECES:
        z = np.load(common.PRED / CLIP / key / setting / f"{piece}.npz")
        d, kind = z["depth"], str(z["kind"])
        ref = reference(C, piece)
        small = lambda m, clean=True: cv2.resize(np.nan_to_num(m.astype(np.float32), nan=0.0, posinf=0.0) if clean else m.astype(np.float32),
                                                 SIZE[::-1], interpolation=cv2.INTER_AREA)
        if kind == "affine-log":  # log depth = a * output + b
            x = np.stack([small(m, clean=False) for m in z["raw"]])
            with np.errstate(divide="ignore", invalid="ignore"):
                target = np.where(ref > 0, -np.log(ref), np.nan)
            # fit_to takes only positive values, and a log is of either sign: both sides are moved above zero
            # for the fit and the shift is taken out of the result
            sx, sy = 1 - float(np.nanmin(x)), 1 - float(np.nanmin(target))
            a, b = fit_to(x + sx, target + sy)
            out[piece] = np.exp(-(a * x + b + a * sx - sy)).astype(np.float32)
        else:
            x = np.stack([small(m if kind == "affine-depth" else to_inverse(m)) for m in d])
            out[piece] = align_to({"kind": kind}, x, ref)
    return out


def large_row_frames(C, key, setting):
    return {p: [colorize(m, *C[f"{p}/{RANGE}"]) for m in maps] for p, maps in large_row_aligned(C, key, setting).items()}


def consensus_frames(C):
    return {p: [colorize(m, *C[f"{p}/{RANGE}"]) for m in reference(C, p)] for p in PIECES}


def figure(name: str, rows: list[dict], narrow: bool, with_consensus: bool = True, kind: str = "depth",
           large: bool = False, cols: int = 6):
    """`large` adds the rows of LARGE_ROWS that have predictions for this clip (depth tiles); `cols` is the
    number of columns of the wide layout."""
    from vfm.layers import render as lr
    C = dict(np.load(OUT / "consensus.npz"))
    Tile = lr.Tile
    head = Tile("Input clip", frames_of(input_frames()))
    tiles = [head]
    if with_consensus:
        tiles.append(Tile(REF_LABEL, frames_of(consensus_frames(C))))
    placed = []  # row ids in tile order, behind the input and the reference
    for r in rows:
        rid = row_id(r["key"], r["setting"])
        if kind == "depth":
            fr = frames_of(depth_tile_frames(C, rid))
        else:
            fr = []
            for piece in PIECES:
                cons = reference(C, piece).astype(np.float32)
                al = C[f"{piece}/{A}/{rid}"].astype(np.float32)
                with np.errstate(divide="ignore", invalid="ignore"):
                    err = np.log(np.maximum(cons, 1e-6)) - np.log(np.maximum(al, 1e-6))  # log depth(row) - log depth(reference)
                fr += [diverging(e) for e in err]
        tiles.append(Tile(r["label"], fr))
        placed.append(rid)
    if large and kind == "depth":
        anchor = {row_id(key, setting): after for key, setting, _, _, after in LARGE_ROWS}
        for key, setting, label, _, after in LARGE_ROWS:
            if all((common.PRED / CLIP / key / setting / f"{p}.npz").exists() for p in PIECES):
                while after not in placed:  # the row it follows has not run on this clip: the row that one follows
                    after = anchor[after]
                at = len(tiles) - len(placed) + placed.index(after) + 1
                tiles.insert(at, Tile(label, frames_of(large_row_frames(C, key, setting))))
                placed.insert(placed.index(after) + 1, row_id(key, setting))
    frames = len(tiles[0].frames)
    cols = 3 if narrow else cols
    if narrow:  # the input once, then the rest three to a row
        tiles = [tiles[0], None, None] + tiles[1:] if not with_consensus else [tiles[0], tiles[1], None] + tiles[2:]
    while len(tiles) % cols:
        tiles.append(None)
    out = common.PUBLIC / f"{CLIP}-{name}{'-narrow' if narrow else ''}.mp4"
    return compose(lr, tiles, cols, out, frames, narrow)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what")
    p.add_argument("arg", nargs="?")
    p.add_argument("--narrow", action="store_true")
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    if a.what == "prepare":
        prepare(a.force)
    elif a.what == "consensus":
        consensus()
    elif a.what == "wall":
        figure("all", load_rows(), a.narrow, large=True, cols=CLIPS["wall_cols"])
    elif a.what == "family":
        figure(f"family-{a.arg.lower()}", [r for r in load_rows() if r["family"] == a.arg], a.narrow, with_consensus=False)
    elif a.what == "water":
        water(a.narrow, a.arg or "wb")
    elif a.what == "slice":
        slices(a.narrow)
    elif a.what == "modes":
        modes(a.narrow)
    elif a.what == "edges":
        edges(a.narrow, a.arg or next(iter(CLIPS["crops"])))
    elif a.what == "cloud":
        cloud(a.narrow)
    elif a.what == "diff":
        figure("diff", [r for r in load_rows()], a.narrow, with_consensus=False, kind="diff")
    else:
        raise SystemExit(a.what)



# --- cloud: point clouds ----------------------------------------------------------------------------

CLOUD_FRAME = CLIPS["still"]  # piece and frame index of the still cloud
CLOUD_POINTS = 60_000  # about this many points per row, whatever the row's output resolution


def row_points(key, setting, piece, t, median_scale=None, focal_frac=None):
    """Points (N, 3), colors (N, 3) of one frame in the row's own geometry: its depth (nearest, on a grid
    of about CLOUD_POINTS pixels of its own output) and its focal length if it predicts one, else `focal_frac` x
    width. Rows without metric scale are scaled so their median depth equals `median_scale`."""
    z = np.load(common.PRED / CLIP / key / setting / f"{piece}.npz")
    d = z["depth"][t].astype(np.float32)
    kind = str(z["kind"])
    h, w = d.shape
    own_focal = "intrinsics" in z.files and kind in ("metric", "scale")
    if own_focal:
        K = z["intrinsics"][t].astype(np.float64)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    else:
        fx = fy = focal_frac * w
        cx, cy = w / 2, h / 2
    if kind in ("affine-disparity", "affine-depth"):
        # relative rows: their display alignment to the consensus gives depth up to one scale
        C = np.load(OUT / "consensus.npz")
        inv = C[f"{piece}/{A}/{row_id(key, setting)}"][t].astype(np.float32)
        d = cv2.resize(np.where(inv > 0, 1 / np.maximum(inv, 1e-6), np.inf), (w, h), interpolation=cv2.INTER_NEAREST)
    frame = data.sequences(CLIP)[PIECES.index(piece)].frames(t, t + 1)[0]
    rgb = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    step = max(1, int(round(np.sqrt(h * w / CLOUD_POINTS))))
    v, u = np.mgrid[0:h:step, 0:w:step]
    zz = d[v, u]
    ok = np.isfinite(zz) & (zz > 0)
    if kind not in ("metric",) and median_scale is not None:
        zz = zz * (median_scale / np.median(zz[ok]))
    X = np.stack([(u - cx) / fx * zz, (v - cy) / fy * zz, zz], -1)[ok]
    return X, rgb[v, u][ok], {"own_focal": bool(own_focal), "metric": kind == "metric", "fx_frac": fx / w}


def splat(X, colors, yaw, pitch, center, out_hw, focal_frac, distance_scale=1.0, size=1):
    """Render points from a camera rotated by yaw/pitch (degrees) about `center` (z-buffer, square splats)."""
    H, W = out_hw
    a, b = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    R = Rx @ Ry
    P = (X - center) @ R.T + np.array([0, 0, center[2] * distance_scale])
    keep = P[:, 2] > 0.05
    P, col = P[keep], colors[keep]
    f = focal_frac * W
    px = np.round(f * P[:, 0] / P[:, 2] + W / 2).astype(int)
    py = np.round(f * P[:, 1] / P[:, 2] + H / 2).astype(int)
    order = np.argsort(-P[:, 2])  # far first, near overwrite
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (16, 23, 21)
    for dy in range(size):
        for dx in range(size):
            x, y = px[order] + dx, py[order] + dy
            ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
            img[y[ok], x[ok]] = col[order][ok]
    return img


def cloud(narrow: bool):
    from vfm.layers import render as lr
    rows = [r for r in load_rows() if r["setting"] in ("image", "video") and not r["label"].endswith("1 frame")]
    piece, t = CLOUD_FRAME
    # focal of rows that predict one (as a fraction of width) and the median metric depth
    infos = {}
    pts = {}
    for r in rows:
        pts[row_id(r["key"], r["setting"])] = row_points(r["key"], r["setting"], piece, t, median_scale=None, focal_frac=1.0)
    fracs = [i["fx_frac"] for _, _, i in pts.values() if i["own_focal"]]
    focal_frac = float(np.median(fracs))
    metric_medians = [np.median(X[:, 2]) for X, _, i in pts.values() if i["metric"]]
    scale = float(np.median(metric_medians))
    for r in rows:
        rid = row_id(r["key"], r["setting"])
        pts[rid] = row_points(r["key"], r["setting"], piece, t, median_scale=scale, focal_frac=focal_frac)
    out_hw = SIZE
    tiles = []
    frames_still = 90
    for r in rows:
        X, col, info = pts[row_id(r["key"], r["setting"])]
        near = X[:, 2] < 4 * scale  # open water: points far behind the scene are left out of the orbit
        X, col_ = X[near], col[near]
        center = np.array([0, 0, scale])
        seq = []
        for k in range(frames_still):
            yaw = 25 * np.sin(2 * np.pi * k / frames_still)
            seq.append(splat(X, col_, yaw, 8, center, out_hw, focal_frac * 0.9, size=2))
        for k in range(30):  # from the side
            seq.append(splat(X, col_, 70, 10, center, out_hw, focal_frac * 0.9, size=2))
        # * : placed with the median focal length and/or the median metric scale of the other rows
        label = r["label"] + ("" if info["own_focal"] and info["metric"] else " *")
        tiles.append(lr.Tile(label, seq))
    head = lr.Tile("Input frame", [data.sequences(CLIP)[PIECES.index(piece)].frames(t, t + 1)[0]] * (frames_still + 30))
    tiles = [head] + tiles
    cols = 3 if narrow else 6
    if narrow:
        tiles = [tiles[0], None, None] + tiles[1:]
    while len(tiles) % cols:
        tiles.append(None)
    out = common.PUBLIC / f"{CLIP}-cloud{'-narrow' if narrow else ''}.mp4"
    return compose(lr, tiles, cols, out, frames_still + 30, narrow, poster=10, fps=30)


# --- edges: edges at full resolution ---------------------------------------------------------------

# crop windows (x, y, w, h) in pixels of the clip, in the clip's aspect, per piece (CLIPS)
CROPS = CLIPS["crops"]


def edges(narrow: bool, which: str = "railing"):
    """Each row's display-aligned inverse depth in a 4x crop, at the row's own output resolution
    (nearest-neighbor enlargement, so a coarse output looks coarse)."""
    from vfm.layers import render as lr
    C = dict(np.load(OUT / "consensus.npz"))
    rows = [r for r in load_rows() if not r["label"].endswith("1 frame")]
    seqs = {s.name: s for s in data.sequences(CLIP)}
    H0, W0 = seqs["p1"].size()
    head, tiles = [], {}
    for piece in PIECES:
        x, y, w, h = CROPS[which][piece]
        for f in seqs[piece].frames():
            head.append(f[y : y + h, x : x + w])
    for r in rows:
        rid = row_id(r["key"], r["setting"])
        frames = []
        for piece in PIECES:
            x, y, w, h = CROPS[which][piece]
            lo, hi = C[f"{piece}/{RANGE}"]
            fit = tuple(C[f"{piece}/{FIT}/{rid}"])
            d = np.load(common.PRED / CLIP / r["key"] / r["setting"] / f"{piece}.npz")["depth"]
            sh, sw = d.shape[1:]
            ys, xs = slice(round(y * sh / H0), round((y + h) * sh / H0)), slice(round(x * sw / W0), round((x + w) * sw / W0))
            for t in range(len(d)):
                inv = apply_display_fit(d[t][ys, xs].astype(np.float32), fit)
                tile = colorize(inv, lo, hi)
                frames.append(cv2.resize(tile, (w, h), interpolation=cv2.INTER_NEAREST))
        tiles[rid] = lr.Tile(r["label"], frames)
    items = [lr.Tile("Input (crop)", head)]
    if TRUTH:
        tr = []
        for piece in PIECES:
            x, y, w, h = CROPS[which][piece]
            lo, hi = C[f"{piece}/{RANGE}"]
            for p in seqs[piece].paths:
                d = np.load(p.parent.parent / "depth" / f"{p.stem}.npy")[y : y + h, x : x + w]
                inv = to_inverse(d)
                inv[inv <= 0] = np.nan
                tr.append(colorize(inv, lo, hi))
        items.append(lr.Tile(REF_LABEL, tr))
    items += list(tiles.values())
    cols = 3 if narrow else 6
    if narrow:
        items = [items[0], None, None] + items[1:]
    while len(items) % cols:
        items.append(None)
    out = common.PUBLIC / f"{CLIP}-edges-{which}{'-narrow' if narrow else ''}.mp4"
    return compose(lr, items, cols, out, len(head), narrow, crf=22)


# --- slice: x-t slices ---------------------------------------------------------------------------

def slices(narrow: bool, seconds: float = 6.0):
    """For each row, one image column over time: rows of the tile are image rows, columns are frames
    (the three pieces side by side, a gap between them). The column sweeps across the frame; the input
    tile marks it. A model that flickers shows streaks along the time axis."""
    from vfm.layers import render as lr
    C = dict(np.load(OUT / "consensus.npz"))
    rows = [r for r in load_rows()]
    fps = 30
    n = int(seconds * fps)
    cols_x = np.linspace(0.04, 0.96, n)  # fraction of the width
    H, W = SIZE
    gap = 4
    lengths = [C[f"{p}/consensus"].shape[0] for p in PIECES]
    stretch = 3  # each frame drawn 3 px wide
    tw = sum(lengths) * stretch + gap * (len(PIECES) - 1)

    def slice_frames(get):  # get(piece) -> (T, H, W) array of aligned inverse depth
        stacks = {p: get(p) for p in PIECES}
        out = []
        for fx in cols_x:
            x = int(round(fx * (W - 1)))
            canvas = np.full((H, tw, 3), (16, 23, 21), np.uint8)
            pos = 0
            for p in PIECES:
                lo, hi = C[f"{p}/{RANGE}"]
                col = stacks[p][:, :, x].T  # (H, T)
                img = colorize(col, lo, hi)
                img = np.repeat(img, stretch, axis=1)
                canvas[:, pos : pos + img.shape[1]] = img
                pos += img.shape[1] + gap
            out.append(canvas)
        return out

    seqs = {s.name: s for s in data.sequences(CLIP)}
    sp, st = CLIPS["still"]
    still = cv2.resize(seqs[sp].frames(st, st + 1)[0], (W, H), interpolation=cv2.INTER_AREA)
    head = []
    for fx in cols_x:
        f = still.copy()
        x = int(round(fx * (W - 1)))
        f[:, max(0, x - 1) : x + 2] = (147, 230, 198)
        head.append(f)
    tiles = [lr.Tile("Input · the column", head), lr.Tile(REF_LABEL, slice_frames(lambda p: reference(C, p)))]
    for r in rows:
        rid = row_id(r["key"], r["setting"])
        tiles.append(lr.Tile(r["label"], slice_frames(lambda p, rid=rid: C[f"{p}/{A}/{rid}"].astype(np.float32))))
    cols = 3 if narrow else 6
    if narrow:
        tiles = [tiles[0], tiles[1], None] + tiles[2:]
    while len(tiles) % cols:
        tiles.append(None)
    out = common.PUBLIC / f"{CLIP}-slice{'-narrow' if narrow else ''}.mp4"
    return compose(lr, tiles, cols, out, n, narrow, poster=n // 2, crf=22, fps=fps, tile_height=None)


# --- modes: image mode against video mode of the same weights --------------------------------------

MODE_PAIRS = [("dp2-l", "image", "video", "Depth Pro 2"), ("da3-l", "image", "video", "DA3"), ("vggt", "image", "video", "VGGT"),
              ("vggt-omega", "image", "video", "VGGT-Omega")]


def modes(narrow: bool):
    from vfm.layers import render as lr
    C = dict(np.load(OUT / "consensus.npz"))
    head = lr.Tile("Input clip", frames_of(input_frames()))
    tiles = []
    for key, a, b, name in MODE_PAIRS:
        ra, rb = row_id(key, a), row_id(key, b)
        if f"p1/{A}/{ra}" not in C or f"p1/{A}/{rb}" not in C:
            continue
        tiles += [lr.Tile(f"{name} · one frame at a time", frames_of(depth_tile_frames(C, ra))),
                  lr.Tile(f"{name} · frames together", frames_of(depth_tile_frames(C, rb)))]
        diff = []
        for p in PIECES:
            x, y = C[f"{p}/{A}/{ra}"].astype(np.float32), C[f"{p}/{A}/{rb}"].astype(np.float32)
            with np.errstate(divide="ignore", invalid="ignore"):
                diff += [diverging(np.log(np.maximum(y[t], 1e-6)) - np.log(np.maximum(x[t], 1e-6))) for t in range(len(x))]
        tiles.append(lr.Tile(f"{name} · difference", diff))
    rows = len(tiles) // 3
    items = []
    for i in range(rows):
        items += ([head] if not narrow else []) + tiles[3 * i : 3 * i + 3]
    if narrow:
        items = [head, None, None] + items
    cols = 3 if narrow else 4
    out = common.PUBLIC / f"{CLIP}-modes{'-narrow' if narrow else ''}.mp4"
    return compose(lr, items, cols, out, len(head.frames), narrow)


# --- water: the open water before and after color correction ----------------------------------------

WATER_CROP = CLIPS["water"]


def water(narrow: bool, correction: str = "wb"):
    """Each row's prediction of the top band of the frame (open water behind the railings), as predicted
    on the original frames and on color-corrected frames (depthbench.perturb: gray-world white balance, or the red
    channel stretched to the green one's range). The same display alignment (that of the original run) is
    applied to both, so a change of color is a change of predicted depth."""
    from vfm.layers import render as lr
    C = dict(np.load(OUT / "consensus.npz"))
    seqs = {s.name: s for s in data.sequences(CLIP)}
    rows = [r for r in load_rows() if (common.PRED / CLIP / r["key"] / f"{r['setting']}+p-{correction}").exists()]
    from depthbench import perturb

    tiles = []
    head_a, head_b = [], []
    for piece in PIECES:
        x, y, w, h = WATER_CROP[piece]
        fr = seqs[piece].frames()
        corrected, _, _ = perturb.apply(correction, fr)
        head_a += [f[y : y + h, x : x + w].copy() for f in fr]  # copies: views would keep every full frame
        head_b += [f[y : y + h, x : x + w].copy() for f in corrected]
        del fr, corrected
    tiles += [lr.Tile("Input", head_a), lr.Tile("Input, color corrected", head_b)]
    H0, W0 = seqs["p1"].size()
    for r in rows:
        for folder, label in ((r["setting"], r["label"]), (f"{r['setting']}+p-{correction}", r["label"] + " · corrected")):
            frames = []
            for piece in PIECES:
                x, y, w, h = WATER_CROP[piece]
                lo, hi = C[f"{piece}/{RANGE}"]
                fit = tuple(C[f"{piece}/{FIT}/{row_id(r['key'], r['setting'])}"])
                d = np.load(common.PRED / CLIP / r["key"] / folder / f"{piece}.npz")["depth"]
                sh, sw = d.shape[1:]
                ys, xs = slice(round(y * sh / H0), round((y + h) * sh / H0)), slice(round(x * sw / W0), round((x + w) * sw / W0))
                for t in range(len(d)):
                    tile = colorize(apply_display_fit(d[t][ys, xs].astype(np.float32), fit), lo, hi)
                    frames.append(cv2.resize(tile, (w // 4, h // 4), interpolation=cv2.INTER_AREA))
            tiles.append(lr.Tile(label, frames))
    cols = 2 if narrow else 4
    out = common.PUBLIC / f"{CLIP}-water{'-narrow' if narrow else ''}.mp4"
    return compose(lr, tiles, cols, out, len(head_a), narrow, tile_height=round(256 * WATER_CROP["p1"][3] / WATER_CROP["p1"][2] / 2) * 2)


if __name__ == "__main__":
    main()

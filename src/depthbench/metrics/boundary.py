"""Scale-invariant boundary F1 of Depth Pro (Bochkovskii et al., 2025).

A vectorized reimplementation of `SI_boundary_F1` in apple/ml-depth-pro
(src/depth_pro/eval/boundary_metrics.py, Apple sample-code license; tested equal in tests/test_metrics.py):
inverse depth of prediction and ground truth (depth clipped at 1e-6); for each of 10 thresholds t from
1.05 to 1.25, a pixel pair of neighbors (left, top, right, bottom) is an occluding contour where the
ratio of their inverse depths exceeds t; precision and recall are averaged over the four directions,
F1 per threshold, and the F1s are averaged with weights proportional to t.
"""

from __future__ import annotations

import numpy as np

THRESHOLDS = np.linspace(1.05, 1.25, 10)
WEIGHTS = THRESHOLDS / THRESHOLDS.sum()


def _ratios(inv: np.ndarray):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (
            inv[:, :-1] / inv[:, 1:],  # left is nearer than right  (left_is_big_enough)
            inv[:-1, :] / inv[1:, :],  # top
            inv[:, 1:] / inv[:, :-1],  # right
            inv[1:, :] / inv[:-1, :],  # bottom
        )


def si_boundary_f1(pred_depth: np.ndarray, gt_depth: np.ndarray, per_threshold: bool = False, parts: bool = False):
    inv_p = 1.0 / np.clip(pred_depth.astype(np.float64), 1e-6, None)
    inv_g = 1.0 / np.clip(gt_depth.astype(np.float64), 1e-6, None)
    rp, rg = _ratios(inv_p), _ratios(inv_g)
    f1s, ps, rs = [], [], []
    for t in THRESHOLDS:
        r = p = 0.0
        for a, b in zip(rp, rg):
            ap, ag = a > t, b > t
            both = np.count_nonzero(ap & ag)
            r += both / max(np.count_nonzero(ag), 1)
            p += both / max(np.count_nonzero(ap), 1)
        r, p = r / 4, p / 4
        f1s.append(0.0 if r + p == 0 else 2 * r * p / (r + p))
        ps.append(p)
        rs.append(r)
    score = float(np.sum(np.array(f1s) * WEIGHTS))
    if parts:
        return score, float(np.sum(np.array(ps) * WEIGHTS)), float(np.sum(np.array(rs) * WEIGHTS))
    if per_threshold:
        return score, f1s
    return score


def edge_mask(gt_depth: np.ndarray, ratio: float = 1.05, radius: int = 4) -> np.ndarray:
    """Pixels within `radius` px of a ground-truth occlusion edge: neighbors whose depth ratio exceeds
    `ratio`. Sky (inf) next to finite depth counts as an edge."""
    from scipy.ndimage import binary_dilation

    d = gt_depth.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.zeros(d.shape, bool)
        rh = np.maximum(d[:, 1:] / d[:, :-1], d[:, :-1] / d[:, 1:])
        rv = np.maximum(d[1:, :] / d[:-1, :], d[:-1, :] / d[1:, :])
    rh = np.nan_to_num(rh, nan=1.0, posinf=1e9)
    rv = np.nan_to_num(rv, nan=1.0, posinf=1e9)
    e[:, 1:] |= rh > ratio
    e[:, :-1] |= rh > ratio
    e[1:, :] |= rv > ratio
    e[:-1, :] |= rv > ratio
    return binary_dilation(e, iterations=radius) if radius else e


PROFILE_RADIUS = 8


def edge_profile(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, radius: int = PROFILE_RADIUS,
                 ratio: float = 1.25, flat: float = 0.05, max_edges: int = 2000, seed: int = 0):
    """The aligned prediction across clean ground-truth occlusion edges (the edge profile).

    An edge is a pair of horizontal or vertical neighbors whose true depths differ by more than `ratio`,
    with the true depth flat (within `flat` of the pixel next to the edge) for `radius` pixels on each side
    along that axis. Along the axis from the near side to the far side (2 * radius pixels: radius - 1 ..
    0 before the edge, then 0 .. radius - 1 after it), log depth is normalized as
    (log d - log near) / (log far - log near), near and far being the true depths next to the edge: the
    truth is about 0 then 1. Up to `max_edges` random edges per direction (four directions).
    Returns (sum of the normalized prediction profiles (2 * radius,), number of edges)."""
    R = radius
    H, W = gt.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        Lg = np.where(valid & np.isfinite(gt) & (gt > 0), np.log(gt), np.nan)
        Lp = np.where(np.isfinite(pred) & (pred > 0), np.log(pred), np.nan)
    lr, lf = np.log(ratio), np.log1p(flat)
    rng = np.random.default_rng(seed)
    total = np.zeros(2 * R)
    count = 0
    steps = np.arange(-R + 1, R + 1)  # offsets from the near pixel: near side -R+1..0, far side 1..R
    for axis in (1, 0):
        A, P = (Lg, Lp) if axis == 1 else (Lg.T, Lp.T)
        with np.errstate(invalid="ignore"):
            D = A[:, 1:] - A[:, :-1]  # between column x and x + 1
            for sign in (1, -1):  # far side after (x + 1) or before (x)
                ys, xs = np.nonzero(sign * D > lr)
                if not len(ys):
                    continue
                near = xs if sign == 1 else xs + 1
                cols = near[:, None] + sign * steps[None, :]
                ok = (cols.min(1) >= 0) & (cols.max(1) < A.shape[1])
                ys, cols = ys[ok], cols[ok]
                if len(ys) > max_edges:
                    pick = rng.choice(len(ys), max_edges, replace=False)
                    ys, cols = ys[pick], cols[pick]
                g = A[ys[:, None], cols]
                p = P[ys[:, None], cols]
                gn, gf = g[:, R - 1 : R], g[:, R : R + 1]
                keep = (np.isfinite(g).all(1) & np.isfinite(p).all(1)
                        & (np.abs(g[:, :R] - gn) < lf).all(1) & (np.abs(g[:, R:] - gf) < lf).all(1))
                if not keep.any():
                    continue
                prof = (p[keep] - gn[keep]) / (gf[keep] - gn[keep])
                total += np.clip(prof, -1.0, 2.0).sum(0)
                count += int(keep.sum())
    return total, count


def profile_width(mean: np.ndarray) -> dict:
    """From a mean profile (2 * radius,): its levels on the near and far ends (means of the two outermost
    pixels on each side) and the width in pixels between 10% and 90% of the way from one to the other
    (linear interpolation; None if the profile does not cross both)."""
    m = np.asarray(mean, float)
    lo, hi = float(m[:2].mean()), float(m[-2:].mean())
    out = {"near_level": lo, "far_level": hi, "width_10_90": None}
    if not np.isfinite([lo, hi]).all() or hi - lo < 1e-6:
        return out
    s = (m - lo) / (hi - lo)
    x = np.arange(len(m), dtype=float)

    def cross(level):
        for i in range(len(s) - 1):
            if (s[i] - level) * (s[i + 1] - level) <= 0 and s[i] != s[i + 1]:
                return x[i] + (level - s[i]) / (s[i + 1] - s[i])
        return None

    a, b = cross(0.1), cross(0.9)
    if a is not None and b is not None:
        out["width_10_90"] = float(b - a)
    return out

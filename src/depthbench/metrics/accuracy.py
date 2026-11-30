"""Per-frame depth accuracy over a mask: AbsRel, delta < 1.05 / 1.10 / 1.25, RMSE of log depth,
SILog.

Aligned predictions are clipped to the range of the frame's valid ground truth before scoring, as the
usual evaluation code does with the dataset's depth range (Marigold, Depth Anything): a prediction that
is not positive (an affine fit in depth can extrapolate below zero) counts as the nearest valid depth,
an infinite one (an inverse-depth fit at or below zero) as the farthest.
"""

from __future__ import annotations

import numpy as np

NAMES = ("absrel", "d105", "d110", "d125", "rmse_log", "silog", "n")


def accuracy(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    m = mask & np.isfinite(gt) & (gt > 0)
    n = int(m.sum())
    if n == 0:
        return {k: np.nan for k in NAMES} | {"n": 0}
    g = gt[m].astype(np.float64)
    p = pred[m].astype(np.float64)
    lo, hi = g.min(), g.max()
    p = np.where(np.isnan(p) | (p <= 0), lo, p)
    p = np.clip(p, lo, hi)
    ratio = np.maximum(p / g, g / p)
    lg = np.log(p) - np.log(g)
    return {
        "absrel": float(np.mean(np.abs(p - g) / g)),
        "d105": float(np.mean(ratio < 1.05)),
        "d110": float(np.mean(ratio < 1.10)),
        "d125": float(np.mean(ratio < 1.25)),
        "rmse_log": float(np.sqrt(np.mean(lg**2))),
        "silog": float(np.sqrt(max(np.mean(lg**2) - np.mean(lg) ** 2, 0.0)) * 100),
        "n": n,
    }

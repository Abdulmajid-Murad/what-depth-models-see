"""Alignment of a prediction to ground truth (following Depth Pro 2, Appendix F.3).

    fit(pred, gt, mask, method) -> Fit           one frame, or a stack (T, H, W) for a clip fit
    apply(fit, pred) -> aligned depth

Methods:
  raw          none (metric rows)
  scale        median of gt / pred
  affine-inv   scale and shift of 1 / pred against 1 / gt by trimmed least squares (the primary one)
  affine-depth scale and shift of pred against gt, trimmed
  affine-log   log gt = a * log pred + b, trimmed (for models that output log depth)

Trimmed least squares: an ordinary fit, then refits on the `keep` (80%) of the sampled pixels with the
smallest squared residuals, three times. Fits use at most `sample` random valid pixels (seeded).
After an inverse-depth fit, aligned inverse depth <= 0 becomes infinite depth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

METHODS = ("raw", "scale", "affine-inv", "affine-depth", "affine-log")


@dataclass
class Fit:
    method: str
    a: float = 1.0  # scale (or exponent for affine-log)
    b: float = 0.0  # shift (or log offset)


def _space(x: np.ndarray, method: str) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        if method == "affine-inv":
            return 1.0 / x
        if method == "affine-log":
            return np.log(x)
        return x


def _lstsq(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    A = np.stack([x, np.ones_like(x)], 1)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(sol[0]), float(sol[1])


def trimmed_fit(x: np.ndarray, y: np.ndarray, keep: float = 0.8, rounds: int = 3) -> tuple[float, float]:
    a, b = _lstsq(x, y)
    n = max(2, int(round(keep * len(x))))
    for _ in range(rounds):
        r = (a * x + b - y) ** 2
        idx = np.argpartition(r, n - 1)[:n]
        a, b = _lstsq(x[idx], y[idx])
    return a, b


def fit(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, method: str = "affine-inv", keep: float = 0.8,
        sample: int = 200_000, seed: int = 0) -> Fit:
    """Fit `pred` (depth, any shape) to `gt` (depth) over `mask` (finite positive gt and pred)."""
    if method == "raw":
        return Fit(method)
    ok = mask & np.isfinite(pred) & np.isfinite(gt) & (gt > 0) & (pred > 0)
    p = pred[ok].astype(np.float64)
    g = gt[ok].astype(np.float64)
    if len(p) < 10:
        return Fit(method, np.nan, np.nan)
    if len(p) > sample:
        idx = np.random.default_rng(seed).choice(len(p), sample, replace=False)
        p, g = p[idx], g[idx]
    if method == "scale":
        return Fit(method, float(np.median(g / p)), 0.0)
    x, y = _space(p, method), _space(g, method)
    a, b = trimmed_fit(x, y, keep)
    return Fit(method, a, b)


def apply(f: Fit, pred: np.ndarray) -> np.ndarray:
    """The aligned prediction as depth (inf where an inverse-depth fit gives <= 0)."""
    pred = pred.astype(np.float32, copy=False)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if f.method == "raw":
            return pred
        if f.method == "scale":
            return pred * np.float32(f.a)
        if f.method == "affine-depth":
            out = f.a * pred + f.b
            return np.where(out > 0, out, np.nan).astype(np.float32)
        if f.method == "affine-log":
            return np.exp(f.a * np.log(pred) + f.b).astype(np.float32)
        inv = f.a / pred + f.b  # affine-inv
        return np.where(inv > 0, 1.0 / inv, np.inf).astype(np.float32)

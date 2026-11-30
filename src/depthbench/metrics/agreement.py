"""Agreement between rows, and their consensus. Everything here works in inverse depth, with
one affine fit (trimmed least squares, 80%) over all frames of a piece.

    fit_to(x, y)        x brought onto y: (a, b) with a * x + b ~ y
    distance(x, y)      AbsRel of depth between x fitted to y and y (pixels finite in both)
    consensus(stack)    stack (R, T, H, W) of inverse depth of R rows -> (T, H, W): seeded by the medoid
                        row (rank_distance), then every row fitted to it and the per-pixel median taken, twice
    matrix(stack)       (R, R) symmetric AbsRel matrix
"""

from __future__ import annotations

import numpy as np

from .align import trimmed_fit


def _sample(mask: np.ndarray, n: int = 200_000, seed: int = 0) -> np.ndarray:
    idx = np.flatnonzero(mask.ravel())
    if len(idx) > n:
        idx = np.random.default_rng(seed).choice(idx, n, replace=False)
    return idx


def fit_to(x: np.ndarray, y: np.ndarray, seed: int = 0) -> tuple[float, float]:
    # zero or negative inverse depth marks pixels a model leaves out or puts at infinity (open water, a
    # predicted mask): they take no part in a fit
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    idx = _sample(ok, seed=seed)
    return trimmed_fit(x.ravel()[idx].astype(np.float64), y.ravel()[idx].astype(np.float64))


def distance(x: np.ndarray, y: np.ndarray, seed: int = 0) -> float:
    a, b = fit_to(x, y, seed)
    z = a * x + b
    ok = np.isfinite(z) & np.isfinite(y) & (x > 0) & (z > 1e-6) & (y > 1e-6)
    dz, dy = 1 / z[ok], 1 / y[ok]
    return float(np.mean(np.abs(dz - dy) / dy))


def matrix(stack: np.ndarray) -> np.ndarray:
    R = len(stack)
    M = np.zeros((R, R))
    for i in range(R):
        for j in range(R):
            if i != j:
                M[i, j] = distance(stack[i], stack[j], seed=i * R + j)
    return (M + M.T) / 2


def rank_distance(x: np.ndarray, y: np.ndarray, n: int = 100_000, seed: int = 0) -> float:
    """1 - Spearman correlation of two maps over pixels positive in both (a sample). Symmetric, free of any
    fit and of the output space, and not small for a flat map: used to pick the medoid. (The row with the
    smallest affine-fit distance to all others would be the flattest map: an affine fit onto a nearly
    constant target always looks close, and a flat medoid flattens the consensus.)"""
    from scipy.stats import spearmanr

    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    idx = _sample(ok, n, seed)
    if len(idx) < 100:
        return 1.0
    return float(1 - spearmanr(x.ravel()[idx], y.ravel()[idx]).correlation)


def consensus(stack: np.ndarray, return_fits: bool = False):
    stack = np.asarray(stack, np.float32)
    R = len(stack)
    # medoid: the row whose ordering of depths agrees best with all others
    D = np.zeros((R, R))
    for i in range(R):
        for j in range(i + 1, R):
            D[i, j] = D[j, i] = rank_distance(stack[i], stack[j], seed=i * R + j)
    medoid = int(np.argmin(D.sum(1)))
    ref = stack[medoid]
    for _ in range(2):
        aligned = []
        for r in range(R):
            a, b = fit_to(stack[r], ref, seed=r)
            aligned.append(a * stack[r] + b)
        ref = np.nanmedian(np.stack(aligned), axis=0)
    if return_fits:
        return ref, medoid, D
    return ref

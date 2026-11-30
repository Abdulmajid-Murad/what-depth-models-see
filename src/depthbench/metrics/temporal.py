"""Temporal consistency along ground-truth point tracks, after ONE alignment per clip.

Jitter (Depth Pro 2, Eq. F.1): for a track seen at pixel p_t in frame t, the residual between predicted
and true log depth, r_t = log d_pred(p_t) - log d_gt(p_t); its change between consecutive frames,
dr_t = r_{t+1} - r_t; jitter is the mean of |dr_t| pooled over all tracks and frame pairs (TEPE in log
space). Depth is read at the nearest pixel of the track's position.
"""

from __future__ import annotations

import numpy as np


def track_residuals(pred: np.ndarray, gt: np.ndarray, tracks, first_frame: int = 1):
    """pred, gt: (T, H, W) depth for frames first_frame..first_frame+T-1 (aligned prediction).
    tracks: list of (start, xs, ys) from spring.tracks. Returns a list of (start, r) with r (L, P)
    residual series (nan where a track is gone or a depth is not finite and positive)."""
    T, H, W = gt.shape
    out = []
    for start, xs, ys in tracks:
        L = min(len(xs), T - (start - first_frame))
        r = np.full((L, xs.shape[1]), np.nan)
        for i in range(L):
            t = start - first_frame + i
            ok = np.isfinite(xs[i])
            xi = np.clip(np.round(xs[i][ok]).astype(int), 0, W - 1)
            yi = np.clip(np.round(ys[i][ok]).astype(int), 0, H - 1)
            p = pred[t, yi, xi].astype(np.float64)
            g = gt[t, yi, xi].astype(np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                v = np.log(p) - np.log(g)
            v[~(np.isfinite(p) & np.isfinite(g) & (p > 0) & (g > 0))] = np.nan
            r[i, ok] = v
        out.append((start, r))
    return out


def jitter(residuals, static_at=None):
    """Pooled jitter, plus per frame-pair sums and counts (for seams) and a static/dynamic split.
    static_at(start, i) -> boolean (P,) array: whether each track point is static at its i-th frame."""
    total = count = 0.0
    pair_sum: dict[int, float] = {}
    pair_n: dict[int, int] = {}
    split = {"static": [0.0, 0], "dynamic": [0.0, 0]}
    track_sum, track_n = 0.0, 0  # mean over tracks of each track's mean |dr| (the other reading of "pooled")
    for start, r in residuals:
        d = np.abs(np.diff(r, axis=0))  # (L-1, P)
        per_track_n = np.isfinite(d).sum(0)
        has = per_track_n > 0
        track_sum += float((np.nansum(d, 0)[has] / per_track_n[has]).sum())
        track_n += int(has.sum())
        for i in range(d.shape[0]):
            v = d[i]
            ok = np.isfinite(v)
            pair = start + i  # frame pair (pair, pair + 1)
            pair_sum[pair] = pair_sum.get(pair, 0.0) + float(v[ok].sum())
            pair_n[pair] = pair_n.get(pair, 0) + int(ok.sum())
            if static_at is not None:
                st = static_at(start, i)
                for name, sel in (("static", ok & st), ("dynamic", ok & ~st)):
                    split[name][0] += float(v[sel].sum())
                    split[name][1] += int(sel.sum())
        total += float(np.nansum(d))
        count += int(np.isfinite(d).sum())
    return {
        "jitter": total / max(count, 1),
        "sum": total,
        "n": int(count),
        "pairs": {int(k): [pair_sum[k], pair_n[k]] for k in sorted(pair_sum)},
        "track_mean": [track_sum, track_n],
        "static": split["static"],
        "dynamic": split["dynamic"],
    }


def spectrum(residuals, min_len: int = 16):
    """Share of the residual's temporal variance in three bands of frequency (cycles per frame):
    drift < 1/16, mid 1/16 to 1/4, flicker > 1/4. Tracks alive for at least `min_len` frames, mean
    removed, first min_len... all of their frames; pooled power."""
    bands = np.zeros(3)
    for _, r in residuals:
        for j in range(r.shape[1]):
            v = r[:, j]
            ok = np.isfinite(v)
            if ok.sum() < min_len:
                continue
            # the longest run of consecutive finite values from the start
            end = np.argmin(ok) if not ok.all() else len(v)
            v = v[:end]
            if len(v) < min_len:
                continue
            v = v - v.mean()
            power = np.abs(np.fft.rfft(v)) ** 2
            f = np.fft.rfftfreq(len(v))
            bands += [power[(f > 0) & (f < 1 / 16)].sum(), power[(f >= 1 / 16) & (f <= 1 / 4)].sum(), power[f > 1 / 4].sum()]
    return (bands / bands.sum()).tolist() if bands.sum() > 0 else [np.nan] * 3

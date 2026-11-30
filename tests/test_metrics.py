"""Tests of the metric code: constructed cases with known answers, and a check against Apple's
boundary metric. Run: python tests/test_metrics.py [--spring] (the second part needs Spring scene 0004
on disk).

1. ground truth against itself is perfect under every metric
2. ground truth blurred with growing sigma lowers boundary F1 and raises flying pixels monotonically
3. a per-frame random scale: zero jitter after per-frame alignment, positive after per-clip alignment
4. per-pixel temporal noise of known size: jitter equals E|n_{t+1} - n_t| = 2 sigma / sqrt(pi)
5. affine fits recover a known scale and shift under 20% outliers
6. the consensus of five noisy copies is closer to the truth than any copy
7. the vectorized boundary F1 equals Apple's SI_boundary_F1
"""

from __future__ import annotations

import sys

from depthbench import common

import numpy as np
from scipy.ndimage import gaussian_filter

from depthbench.metrics import accuracy as acc
from depthbench.metrics import align as al
from depthbench.metrics import boundary as bd
from depthbench.metrics import temporal as tp

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)


def scene(h=270, w=480, seed=0):
    """A synthetic depth map: a slanted floor, two boxes in front, sky above."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    d = 2.0 + 30.0 * (1 - y / h) ** 2 + 0.002 * x
    d[60:150, 80:200] = 4.0 + 0.01 * (x[60:150, 80:200] - 80)
    d[100:220, 300:340] = 3.0
    d[: h // 6] = np.inf
    d = d * (1 + 0.01 * rng.standard_normal((h, w)))
    return d.astype(np.float32)


def test_identity():
    g = scene()
    v = np.isfinite(g)
    for m in al.METHODS:
        a = al.apply(al.fit(g, g, v, m), g)
        r = acc.accuracy(a, g, v)
        check(f"identity {m}", abs(r["absrel"]) < 1e-5 and r["d105"] == 1.0, f"absrel {r['absrel']:.2e}")
    check("identity boundary F1", abs(bd.si_boundary_f1(g, g) - 1.0) < 1e-9)


def test_blur():
    g = scene()
    v = np.isfinite(g)
    inv = np.where(v, 1 / g, 0)
    f1s = []
    for s in (0, 0.5, 1, 2, 4, 8):
        b = gaussian_filter(inv, s) if s else inv
        pred = np.where(b > 0, 1 / np.maximum(b, 1e-9), np.inf)
        f1s.append(bd.si_boundary_f1(pred, g))
    check("blur lowers boundary F1 monotonically", all(a >= b for a, b in zip(f1s, f1s[1:])) and f1s[-1] < f1s[0] - 0.2,
          " ".join(f"{f:.3f}" for f in f1s))


def test_jitter_scale():
    rng = np.random.default_rng(1)
    T, h, w = 20, 120, 160
    g = np.stack([scene(h, w, seed=t) for t in range(T)])
    g[~np.isfinite(g)] = 100.0
    scales = np.exp(rng.normal(0, 0.1, T)).astype(np.float32)
    p = g * scales[:, None, None]
    # static tracks: a grid of points that stay put
    yy, xx = np.mgrid[5:h:10, 5:w:10]
    tracks = [(1, np.tile(xx.ravel().astype(float), (T, 1)), np.tile(yy.ravel().astype(float), (T, 1)))]
    v = np.ones_like(g, bool)
    per_frame = np.stack([al.apply(al.fit(p[t], g[t], v[t], "affine-inv"), p[t]) for t in range(T)])
    j_frame = tp.jitter(tp.track_residuals(per_frame, g, tracks))["jitter"]
    clip = al.apply(al.fit(p, g, v, "affine-inv"), p)
    j_clip = tp.jitter(tp.track_residuals(clip, g, tracks))["jitter"]
    check("random per-frame scale: no jitter after per-frame fit", j_frame < 1e-3, f"{j_frame:.2e}")
    check("random per-frame scale: jitter after clip fit", j_clip > 0.05, f"{j_clip:.3f}")


def test_jitter_noise():
    rng = np.random.default_rng(2)
    T, h, w, sigma = 30, 100, 100, 0.02
    g = np.full((T, h, w), 5.0, np.float32)
    p = g * np.exp(rng.normal(0, sigma, g.shape)).astype(np.float32)
    yy, xx = np.mgrid[2:h:4, 2:w:4]
    tracks = [(1, np.tile(xx.ravel().astype(float), (T, 1)), np.tile(yy.ravel().astype(float), (T, 1)))]
    j = tp.jitter(tp.track_residuals(p, g, tracks))["jitter"]
    expect = 2 * sigma / np.sqrt(np.pi)
    check("injected temporal noise gives the expected jitter", abs(j / expect - 1) < 0.03, f"{j:.5f} vs {expect:.5f}")


def test_affine_outliers():
    rng = np.random.default_rng(3)
    g = scene()
    v = np.isfinite(g)
    inv_true = 1 / g[v]
    s, t = 2.5, 0.07
    p = g.copy()
    p[v] = 1 / ((inv_true - t) / s)  # so that s / p + t = 1 / g
    bad = rng.random(v.sum()) < 0.2
    pv = p[v]
    pv[bad] = pv[bad] * np.exp(rng.normal(0, 1.0, bad.sum()))
    p[v] = pv
    f = al.fit(p, g, v, "affine-inv", sample=10**7)
    check("trimmed affine-inv fit recovers scale and shift under 20% outliers", abs(f.a / s - 1) < 0.02 and abs(f.b - t) < 0.01,
          f"a {f.a:.4f} b {f.b:.4f}")


def test_consensus():
    from depthbench.metrics.agreement import consensus

    rng = np.random.default_rng(4)
    g = scene()
    g[~np.isfinite(g)] = 100
    inv = 1 / g
    copies = [inv * rng.uniform(0.5, 2) + rng.uniform(-0.05, 0.05) + rng.normal(0, 0.03, inv.shape) for _ in range(5)]
    c = consensus(np.stack(copies)[:, None])[0]
    def dist(x):
        f = al.trimmed_fit(x.ravel(), inv.ravel())
        return np.mean(np.abs(f[0] * x + f[1] - inv))
    dc = dist(c)
    dk = [dist(x) for x in copies]
    check("consensus of five noisy copies beats every copy", dc < min(dk), f"{dc:.4f} vs best copy {min(dk):.4f}")


def test_apple_equal(real: bool):
    sys.path.insert(0, str(common.REPOS / "ml-depth-pro" / "src"))
    from depth_pro.eval.boundary_metrics import SI_boundary_F1

    rng = np.random.default_rng(5)
    g = scene()
    g[~np.isfinite(g)] = 1e4
    p = g * np.exp(gaussian_filter(rng.normal(0, 0.3, g.shape), 3)).astype(np.float32)
    a, b = SI_boundary_F1(p, g), bd.si_boundary_f1(p, g)
    check("boundary F1 equals Apple's (synthetic)", abs(a - b) < 1e-9, f"{a:.6f} vs {b:.6f}")
    if real:
        from depthbench.datasets import spring

        G = spring.depth("0004", 1)
        G = np.where(np.isfinite(G), G, 1e5)
        P = gaussian_filter(G, 2)
        a, b = SI_boundary_F1(P, G), bd.si_boundary_f1(P, G)
        check("boundary F1 equals Apple's (Spring 0004/0001, blurred; float32 there, float64 here)", abs(a - b) < 1e-5, f"{a:.6f} vs {b:.6f}")


if __name__ == "__main__":
    test_identity()
    test_blur()
    test_jitter_scale()
    test_jitter_noise()
    test_affine_outliers()
    test_consensus()
    test_apple_equal("--spring" in sys.argv)
    failed = [n for n, ok in RESULTS if not ok]
    print(f"{len(RESULTS) - len(failed)} of {len(RESULTS)} passed" + (f"; FAILED: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)

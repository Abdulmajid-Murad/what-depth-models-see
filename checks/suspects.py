"""Two checks of unexpected results: (1) VGGT-Ω output with the aggregator weights in fp16 vs fp32 weights;
(2) DA3-Large-1.1 vs the original DA3-Large on spring-5 (affine-inv and affine-depth delta < 1.25)."""
from depthbench import common  # noqa
import numpy as np, torch
from depthbench import data
from depthbench.datasets import spring
from depthbench.adapters import adapter_class
from depthbench.metrics import accuracy as acc, align as al
from depthbench.evaluate import resize_nearest

clip = data.sequences("wreck")[1].frames(0, 2)
for hw in (1, 0):  # explicit option values
    a = adapter_class("vggt-omega")(half_weights=hw); a.load()
    d = a.predict(clip, "image").depth
    print(f"vggt-omega half_weights={hw}: finite share {np.isfinite(d).mean():.3f}, median {np.nanmedian(d):.3f}", flush=True)
    if hw:
        d16 = d
    else:
        ok = np.isfinite(d16) & np.isfinite(d) & (d > 0)
        print("  relative difference fp16 weights vs fp32 weights:", float(np.mean(np.abs(d16[ok] - d[ok]) / d[ok])) if ok.any() else "none finite")
    del a; torch.cuda.empty_cache()

from depthbench.adapters import da3 as da3mod
da3mod.MODELS["da3-l-orig"] = ("depth-anything/DA3-LARGE", None, "da3-large")
for key in ("da3-l", "da3-l-orig"):
    cls = da3mod.make("da3-l"); cls.key = key
    a = cls(); a.load()
    scores = {"affine-inv": [], "affine-depth": []}
    for seq in data.sequences("spring-5"):
        out = a.predict(seq.frames(), "image")
        for t, n in enumerate(int(p.stem.rsplit("_", 1)[1]) for p in seq.paths):
            g = spring.depth(seq.name, n)
            v = np.isfinite(g) & ~spring.maps(seq.name, n).get("sky", np.zeros_like(g, bool))
            p = resize_nearest(out.depth[t : t + 1], g.shape)[0]
            for m in scores:
                scores[m].append(acc.accuracy(al.apply(al.fit(p, g, v, m), p), g, v)["d125"])
    print(key, {m: round(float(np.mean(v)), 3) for m, v in scores.items()}, flush=True)
    del a; torch.cuda.empty_cache()

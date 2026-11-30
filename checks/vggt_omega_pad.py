"""VGGT-Ω on frames outside its loader's aspect range (Sintel, 1024x436): padded to the limit and unpadded
(what depthbench.adapters.vggt does) against the loader's own center crop stretched back over the frame.
delta < 1.25 after a per-frame affine fit in inverse depth, 4 frames of 2 scenes."""
from depthbench import common  # noqa
import cv2
import numpy as np
import torch
from depthbench import data
from depthbench.datasets import sintel
from depthbench.adapters import adapter_class
from depthbench.adapters import vggt as V
from depthbench.metrics import align as al, accuracy as acc

seqs = data.sequences("sintel")[:2]
a = adapter_class("vggt-omega-416")()
a.load()
for mode in ("pad", "crop"):
    if mode == "crop":
        V._pad_to_aspect = lambda frames, low=0.5, high=2.0: (frames, (0, 0, 0, 0))
    d1 = []
    for seq in seqs:
        frames = seq.frames(0, 4)
        out = a.predict(frames, "image").depth
        for t in range(len(frames)):
            g = sintel.depth(seq.name, t + 1)
            p = cv2.resize(out[t], (g.shape[1], g.shape[0]), interpolation=cv2.INTER_NEAREST)
            m = np.isfinite(g) & (g > 0) & (g < 1e3)
            f = al.fit(p, g, m, "affine-inv")
            d1.append(acc.accuracy(al.apply(f, p[m]), g[m], np.ones(m.sum(), bool))["d125"])
        torch.cuda.empty_cache()
    print(f"vggt-omega-416 on Sintel ({len(d1)} frames), {mode}: output {out.shape[1:]}, delta1 {np.mean(d1):.3f}", flush=True)

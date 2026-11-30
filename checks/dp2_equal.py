"""Depth Pro 2: the chunked execution (depthbench.adapters.lowmem) against the plain official forward, on a
4-frame window of the clip (24,960 tokens in the cross-frame layers, so the chunked attention path runs),
and the peak memory of a 16-frame window at 1920x1080 (Spring's size), from upscaled clip frames."""
from depthbench import common  # noqa
import cv2, numpy as np, torch
from depthbench import data
from depthbench.adapters import adapter_class

frames = data.sequences("wreck")[0].frames(0, 4)
out = {}
for chunked in (0, 1):
    a = adapter_class("dp2-l")(chunked=chunked); a.load()
    out[chunked] = a.predict(frames, "frames-4").raw.astype(np.float64)
    del a; torch.cuda.empty_cache()
r = np.abs(out[0] - out[1]) / np.abs(out[0])
print(f"dp2-l frames-4 chunked vs plain: mean rel {r.mean():.2e}, max {r.max():.2e}")
a = adapter_class("dp2-l")(); a.load()
big = [cv2.resize(f, (1920, 1080), interpolation=cv2.INTER_CUBIC) for f in data.sequences("wreck")[1].frames(0, 20)]
torch.cuda.reset_peak_memory_stats()
p = a.predict(big, "video")
print(f"dp2-l video, 20 frames at 1920x1080: peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, out {p.raw.shape}")

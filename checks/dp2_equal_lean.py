"""Depth Pro 2: the adapter's execution (chunked layers, offloaded taps, frame-wise tokens released before
each cross-frame layer) against the official forward (chunked=0, offload_taps=0) on a 4-frame window of the
clip; then the peak memory of a 32-frame window at 1920x1080."""
from depthbench import common  # noqa
import cv2, numpy as np, torch
from depthbench import data
from depthbench.adapters import adapter_class

frames = data.sequences("wreck")[0].frames(0, 4)
out = {}
for name, opts in (("official", {"chunked": 0, "offload_taps": 0}), ("adapter", {})):
    a = adapter_class("dp2-l")(**opts); a.load()
    out[name] = a.predict(frames, "frames-4").raw.astype(np.float64)
    del a; torch.cuda.empty_cache()
r = np.abs(out["official"] - out["adapter"]) / np.abs(out["official"])
print(f"dp2-l frames-4 adapter vs official forward: mean rel {r.mean():.2e}, max {r.max():.2e}")
a = adapter_class("dp2-l")(); a.load()
big = [cv2.resize(f, (1920, 1080), interpolation=cv2.INTER_CUBIC) for f in data.sequences("wreck")[1].frames(0, 32)]
torch.cuda.reset_peak_memory_stats()
p = a.predict(big, "frames-32")
print(f"dp2-l frames-32 at 1920x1080: peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, out {p.raw.shape}")

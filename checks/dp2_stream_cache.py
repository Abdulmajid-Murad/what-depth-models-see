"""Depth Pro 2 stream mode: the key-value cache kept in main memory between frames (offload_cache=1, the
default) against the cache left on the GPU (0), on 20 frames of the clip. Expect identical outputs."""
from depthbench import common  # noqa
import time
import numpy as np, torch
from depthbench import data
from depthbench.adapters import adapter_class

frames = data.sequences("wreck")[1].frames(0, 20)
out, secs = {}, {}
for flag in (0, 1):
    a = adapter_class("dp2-l")(offload_cache=flag); a.load()
    t0 = time.time()
    out[flag] = a.predict(frames, "stream").raw.astype(np.float64)
    secs[flag] = (time.time() - t0) / len(frames)
    del a; torch.cuda.empty_cache()
r = np.abs(out[0] - out[1]) / np.abs(out[0]).clip(1e-9)
print(f"dp2-l stream, cache in main memory vs on the GPU: mean rel {r.mean():.2e}, max {r.max():.2e}; "
      f"{secs[0]:.2f} vs {secs[1]:.2f} s/frame")

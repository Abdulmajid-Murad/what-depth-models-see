"""Depth Pro 2: chunked (depthbench.adapters.lowmem) against the plain official forward on a 4-frame window
of the clip; the first part of dp2_equal.py alone, to rerun after a change to depthbench.adapters.lowmem."""
from depthbench import common  # noqa
import numpy as np, torch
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

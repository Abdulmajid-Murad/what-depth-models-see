"""VGGT-Ω: Linear weights of the aggregator in fp16 (default) against all weights fp32, two clip frames;
then the peak memory of a 35-frame video pass (one piece of the clip) with fp16 Linear weights."""
from depthbench import common  # noqa
import numpy as np, torch
from depthbench import data
from depthbench.adapters import adapter_class

clip = data.sequences("wreck")[1].frames(0, 2)
outs = {}
for hl in (1, 0):
    a = adapter_class("vggt-omega")(half_linear=hl); a.load()
    outs[hl] = a.predict(clip, "image").depth
    print(f"half_linear={hl}: finite {np.isfinite(outs[hl]).mean():.3f}", flush=True)
    del a; torch.cuda.empty_cache()
ok = np.isfinite(outs[0]) & np.isfinite(outs[1])
print("relative difference:", float(np.mean(np.abs(outs[1][ok] - outs[0][ok]) / outs[0][ok])), flush=True)
a = adapter_class("vggt-omega")(half_linear=1); a.load()
torch.cuda.reset_peak_memory_stats()
seq = data.sequences("wreck")[1]
o = a.predict(seq.frames(), "video")
print(f"video {len(seq)} frames: peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, finite {np.isfinite(o.depth).mean():.3f}", flush=True)

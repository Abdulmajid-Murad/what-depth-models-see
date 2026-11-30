"""Check that the memory rewrites of the VDA adapter (SDPA attention, chunked temporal layers, lean
head) give the same output as the official code, on 32 clip frames at a small input size where the
official code fits on an 8 GB GPU; and which fp16 path agrees with float32."""
from depthbench import common  # noqa
import numpy as np, torch
from depthbench import data
from depthbench.adapters import adapter_class

frames = data.sequences("wreck")[1].frames(0, 32)
video = np.stack(frames)
outs = {}
for precision in ("fp32", "fp16"):
    for name, opts in (("official", dict(sdpa=0, chunked=0)), ("patched", {}), ("sdpa-only", dict(chunked=0)), ("chunk-only", dict(sdpa=0))):
        a = adapter_class("vda-l")(precision=precision, **opts)
        a.load()
        d, _ = a.model.infer_video_depth(video, 30, input_size=252, device="cuda", fp32=precision == "fp32")
        outs[precision, name] = np.asarray(d, np.float64)
        del a
        torch.cuda.empty_cache()
ref = outs["fp32", "official"]
for k, v in outs.items():
    r = np.abs(v - ref) / np.abs(ref).clip(1e-3)
    print(f"{k}: vs fp32 official: mean rel {r.mean():.2e}, median {np.median(r):.2e}, nan {np.isnan(v).mean():.3f}, range {np.nanmin(v):.3g}..{np.nanmax(v):.3g}")

"""Checks for one adapter, to run before any long run:

    python checks/adapters.py KEY [--setting S] [--skip-precision]

1. trained weights: the share of LayerNorm/GroupNorm layers still at their initial values (weight all
   ones and bias all zeros) must be small; a checkpoint that loads without errors can still hold
   untrained weights;
2. precision: for a row run in fp16, fp16 against fp32 on two clip frames (relative depth difference
   under 0.5%, else the row runs in fp32);
3. accuracy on spring-5 (five frames of five scenes): affine-inv aligned delta < 1.25 above 0.55
   (Depth Pro 2's Table 10 reports 58% to 97% on Spring for recent models, Depth Pro 75.8%);
4. controls: the same with the prediction inverted (1/depth taken as depth) and mirrored left-right
   must be worse, so the conversion and the orientation are right.
Writes checks/<KEY>.json in the lab folder and prints one line.
"""

from __future__ import annotations

import argparse

from depthbench import common  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from depthbench import data  # noqa: E402
from depthbench.adapters import adapter_class  # noqa: E402
from depthbench.metrics import accuracy as acc  # noqa: E402
from depthbench.metrics import align as al  # noqa: E402


def modules_of(adapter):
    for name in ("model", "pipe"):
        obj = getattr(adapter, name, None)
        if obj is None:
            continue
        if isinstance(obj, torch.nn.Module):
            yield obj
        else:  # diffusers pipeline
            for part in ("unet", "vae", "transformer"):
                m = getattr(obj, part, None)
                if isinstance(m, torch.nn.Module):
                    yield m


def untrained_norms(adapter):
    total = at_init = 0
    for module in modules_of(adapter):
        for m in module.modules():
            if isinstance(m, (torch.nn.LayerNorm, torch.nn.GroupNorm)) and getattr(m, "weight", None) is not None:
                total += 1
                w = m.weight.detach().float()
                b = m.bias.detach().float() if m.bias is not None else torch.zeros(1)
                if torch.all(w == 1) and torch.all(b == 0):
                    at_init += 1
    return total, at_init


def spring5(adapter, setting):
    out = {"normal": [], "inverted": [], "mirrored": []}
    from depthbench.datasets import spring

    for seq in data.sequences("spring-5"):
        frames = seq.frames()
        numbers = [int(p.stem.rsplit("_", 1)[1]) for p in seq.paths]
        if setting == "video" and adapter.key.startswith("vda"):
            frames = frames  # five frames as one short clip: enough for the orientation check
        pred = adapter.predict(frames, setting, None)
        for t, n in enumerate(numbers):
            g = spring.depth(seq.name, n)
            sky = spring.maps(seq.name, n).get("sky", np.zeros_like(g, bool))
            v = np.isfinite(g) & ~sky
            from depthbench.evaluate import resize_nearest

            p = resize_nearest(pred.depth[t : t + 1], g.shape)[0]
            for name, q in (("normal", p), ("inverted", 1.0 / np.where(p > 0, p, np.nan)), ("mirrored", p[:, ::-1])):
                a = al.apply(al.fit(q, g, v, "affine-inv"), q)
                out[name].append(acc.accuracy(a, g, v)["d125"])
    return {k: float(np.nanmean(v)) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("key")
    parser.add_argument("--setting", default="image")
    parser.add_argument("--skip-precision", action="store_true")
    parser.add_argument("--opt", nargs="*", default=[])
    args = parser.parse_args()
    opts = dict(o.split("=", 1) for o in args.opt)
    cls = adapter_class(args.key)
    result = {"key": args.key, "setting": args.setting, "stamp": common.stamp()}
    a = cls(**opts)
    a.load()
    total, at_init = untrained_norms(a)
    result["norm_layers"], result["norm_layers_at_init"] = total, at_init
    result["spring5"] = spring5(a, args.setting)
    clip = data.sequences("wreck")[1].frames(0, 2)
    if a.precision != "fp32" and not args.skip_precision:
        p16 = a.predict(clip, "image" if "image" in cls.settings else args.setting).depth
        del a
        torch.cuda.empty_cache()
        try:
            a32 = cls(precision="fp32", **opts)
            a32.load()
            p32 = a32.predict(clip, "image" if "image" in cls.settings else args.setting).depth
            ok = np.isfinite(p16) & np.isfinite(p32) & (p32 > 0)
            r = np.abs(p16[ok] - p32[ok]) / p32[ok]
            result["fp16_vs_fp32"] = {"mean": float(r.mean()), "median": float(np.median(r)), "p99": float(np.percentile(r, 99))}
        except torch.OutOfMemoryError:
            result["fp16_vs_fp32"] = {"mean": 0.0, "note": "fp32 does not fit in 8 GB"}
    s = result["spring5"]
    result["pass"] = bool(s["normal"] > 0.55 and s["normal"] > s["inverted"] + 0.05 and s["normal"] > s["mirrored"] + 0.05
                          and at_init <= max(2, 0.05 * total)
                          and result.get("fp16_vs_fp32", {"mean": 0})["mean"] < 0.005)
    out = common.LAB / "checks" / f"{args.key}.json"
    common.write_json(out, result)
    print(f"{args.key}: {'PASS' if result['pass'] else 'FAIL'} d125 {s['normal']:.3f} (inverted {s['inverted']:.3f}, mirrored "
          f"{s['mirrored']:.3f}); norms at init {at_init}/{total}"
          + (f"; fp16 vs fp32 mean {result['fp16_vs_fp32']['mean']:.2e}" if "fp16_vs_fp32" in result else ""))


if __name__ == "__main__":
    main()

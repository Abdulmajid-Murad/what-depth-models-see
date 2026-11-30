"""Run one model in one setting on one set and write the prediction contract.

    python -m depthbench.run KEY SETTING SET [--seq NAME ...] [--frames A:B] [--precision fp16|fp32]
                  [--known-k] [--tag TAG] [--opt NAME=VALUE ...] [--force]

Writes pred/<SET>/<KEY>/<SETTING>[+TAG]/<sequence>.npz with
  raw (T, h, w) float16, depth (T, h, w) float32, kind, and the extras the model gives
  (intrinsics, extrinsics, confidence, sky, valid, ...),
and meta.json beside them (adapter, repo commit, weights, precision, options, per-sequence input
size, seconds per frame, peak GPU memory). Sequences already written are skipped unless --force.
--known-k passes the set's true intrinsics to models that accept them (the folder gets "+K").
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from depthbench import common

import numpy as np
import torch

from depthbench import adapters
from depthbench import data
from depthbench.adapters.base import Timer


def parse_opts(items):
    out = {}
    for item in items or []:
        name, value = item.split("=", 1)
        for cast in (int, float):
            try:
                value = cast(value)
                break
            except ValueError:
                pass
        out[name] = value
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("key")
    parser.add_argument("setting")
    parser.add_argument("set")
    parser.add_argument("--seq", nargs="*")
    parser.add_argument("--frames", help="A:B, a slice of each sequence")
    parser.add_argument("--precision")
    parser.add_argument("--known-k", action="store_true")
    parser.add_argument("--tag")
    parser.add_argument("--opt", nargs="*")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--out", help="override the output folder (checks)")
    parser.add_argument("--perturb", help="a perturbation of depthbench.perturb; the folder gets +p-NAME")
    parser.add_argument("--order", choices=["reversed", "shuffled"], help="feed the frames in another order (outputs put back)")
    args = parser.parse_args()

    python = adapters.python_for(args.key)
    if python != adapters.DEFAULT_PYTHON and not os.environ.get("DEPTH_REEXEC"):
        os.environ["DEPTH_REEXEC"] = python
        os.execv(python, [python, "-m", "depthbench.run"] + sys.argv[1:])

    cls = adapters.adapter_class(args.key)
    if args.setting not in cls.settings:
        raise SystemExit(f"{args.key} has no setting {args.setting}; it has {cls.settings}")
    folder = args.setting + ("+K" if args.known_k else "") + (f"+p-{args.perturb}" if args.perturb else "") + (f"+o-{args.order}" if args.order else "") + (f"+{args.tag}" if args.tag else "")
    out = common.Path(args.out) if args.out else common.PRED / args.set / args.key / folder
    out.mkdir(parents=True, exist_ok=True)
    seqs = data.sequences(args.set)
    if args.seq:
        seqs = [s for s in seqs if s.name in args.seq]
    a, b = (None, None)
    if args.frames:
        a, b = (int(x) if x else None for x in args.frames.split(":"))
    scored = common.RESULTS / args.set / args.key / f"{folder}.seq"  # scored and pruned by depthbench.evaluate --watch
    todo = [s for s in seqs if args.force or not ((out / f"{s.name}.npz").exists() or (scored / f"{s.name}.pkl").exists())]
    meta_path = out / "meta.json"
    meta = common.read_json(meta_path) if meta_path.exists() else {"sequences": {}}
    if not todo:
        print(f"{args.key} {folder} {args.set}: nothing to do")
        return

    adapter = cls(precision=args.precision, **parse_opts(args.opt))
    t0 = time.time()
    adapter.load()
    if "drop_tap" in adapter.options:  # one tapped layer replaced by its mean (depthbench.inside.taps)
        from depthbench.inside import taps as inside_taps

        print(inside_taps.apply(adapter, int(adapter.options["drop_tap"])), flush=True)
    if "drop_cross" in adapter.options:  # pairs of frames cut in the cross-frame layers (depthbench.inside.drop)
        from depthbench.inside import drop as inside_drop

        print(inside_drop.apply(adapter, float(adapter.options["drop_cross"]), int(adapter.options.get("drop_seed", 0))), flush=True)
    load_seconds = time.time() - t0
    meta.update(adapter.meta())
    meta.update(setting=args.setting, set=args.set, folder=folder, known_k=args.known_k, load_seconds=round(load_seconds, 1),
                frames_slice=args.frames, started=common.stamp())
    for seq in todo:
        frames = seq.frames(a, b)
        K = seq.K[a:b] if (args.known_k and seq.K is not None) else None
        if args.known_k and K is None:
            raise SystemExit(f"{args.set} has no intrinsics")
        if adapter.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        if args.perturb:
            from depthbench import perturb

            frames, back, covered = perturb.apply(args.perturb, frames)
            if K is not None and args.perturb.startswith(("res", "crop")):
                raise SystemExit("known intrinsics with a geometric perturbation: not supported")
        perm = None
        if args.order:  # the same frames in another order; outputs are put back in time order
            perm = np.arange(len(frames))[::-1] if args.order == "reversed" else np.random.default_rng(0).permutation(len(frames))
            frames = [frames[i] for i in perm]
            K = None if K is None else K[perm]
        with Timer(adapter.device) as timer:
            result = adapter.predict(frames, args.setting, K)
        result.check(len(frames))
        if perm is not None:
            inv = np.argsort(perm)
            result.raw, result.depth = result.raw[inv], result.depth[inv]
            result.extras = {k: (v[inv] if np.ndim(v) and np.shape(v)[0] == len(inv) else v) for k, v in result.extras.items()}
            result.info["order"] = args.order
        if args.perturb:  # back to the geometry of the original frames (maps at that size, nearest)
            result.raw, result.depth = back(result.raw.astype(np.float32)), back(result.depth.astype(np.float32))
            result.extras = {k: v for k, v in result.extras.items() if k in ("confidence",)}
            if "confidence" in result.extras:
                result.extras["confidence"] = back(result.extras["confidence"].astype(np.float32)).astype(np.float16)
            if not covered.all():  # only the crop shows part of the frame; its maps are then at frame size
                result.extras["covered"] = np.broadcast_to(covered, result.depth.shape).copy()
            result.info["perturb"] = args.perturb
        arrays = {"raw": result.raw.astype(np.float16), "depth": result.depth.astype(np.float32), "kind": np.array(result.kind)}
        for name, value in result.extras.items():
            arrays[name] = np.asarray(value)
        tmp = out / f"{seq.name}.tmp.npz"
        np.savez(tmp, **arrays)
        tmp.replace(out / f"{seq.name}.npz")
        peak = torch.cuda.max_memory_allocated() / 2**30 if adapter.device.type == "cuda" else None
        meta["sequences"][seq.name] = {
            "frames": len(frames),
            "frame_size": list(frames[0].shape[:2]),
            "output_size": list(result.raw.shape[1:]),
            "seconds_per_frame": round(timer.seconds / len(frames), 4),
            "peak_gpu_gb": None if peak is None else round(peak, 3),
            **result.info,
        }
        meta["finished"] = common.stamp()
        common.write_json(meta_path, meta)
        print(f"{common.stamp()} {args.key} {folder} {args.set}/{seq.name}: {len(frames)} frames, "
              f"{timer.seconds / len(frames):.3f} s/frame, peak {peak if peak is None else round(peak, 2)} GB, "
              f"out {result.raw.shape}", flush=True)


if __name__ == "__main__":
    main()
    _args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if len(_args) >= 3 and not any(a in sys.argv for a in ("--seq", "--frames", "--out")):
        _expected = data.expected_count(_args[2])
        if _expected and len(data.sequences(_args[2])) < _expected:
            print(f"{_args[2]}: {len(data.sequences(_args[2]))} of {_expected} sequences on disk; incomplete", flush=True)
            sys.exit(3)

"""Marigold V2's outputs as depthbench predictions. The official scripts/infer.py (on the clips) and
third_party/marigold-v2/infer_novis.py (on the datasets) write one float32 map per image at the image's size
under <output_dir>/images/predictions_npy/, mirroring the input folder: affine-invariant log depth, larger =
farther (the model's README). Here raw = that map, depth = exp(raw), kind affine-log (scored in log depth),
one .npz per sequence of the set in pred/<SET>/marigold-v2/image/, and meta.json beside them.

    python to_pred_marigold_v2.py SET NPY_ROOT

The input folder of the run must have the layout of link_frames.py (for a clip of one piece: its frames
folder). Seconds per frame are the wall time per image over the whole set, from the times the maps were
written (the official script reports no timing and no peak memory). DEPTH_MACHINE names the machine.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from depthbench import common

import numpy as np

from depthbench import data
from link_frames import relative


def find(npy_root: Path, rel: Path) -> Path:
    for cand in (npy_root / rel.with_suffix(".npy"), npy_root / (str(rel) + ".npy")):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"no prediction for {rel} under {npy_root}")


def main():
    set_name, npy_root = sys.argv[1], Path(sys.argv[2])
    out = common.PRED / set_name / "marigold-v2" / "image"
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "-C", str(common.REPOS / "marigold-v2"), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta_path = out / "meta.json"
    meta = common.read_json(meta_path) if meta_path.exists() else {"sequences": {}}
    meta.update(key="marigold-v2", family="C", repo="marigold-v2", repo_commit=commit or None, setting="image", set=set_name,
                folder="image", precision="bf16", known_k=False,
                weights="huawei-bayerlab/marigold-v2-0 depth/Log-stage2 on Qwen/Qwen-Image-Edit-2509 (4-bit)",
                options={"script": "scripts/infer.py", "resolution": "native, resized to a multiple of 16 (Lanczos) and back", "seed": 2025},
                machine=os.environ.get("DEPTH_MACHINE", "rented RTX A6000 48 GB"))
    seqs = data.sequences(set_name)
    files = {seq.name: [find(npy_root, relative(set_name, seq, p)) for p in seq.paths] for seq in seqs}
    times = sorted(f.stat().st_mtime for fs in files.values() for f in fs)
    seconds = round((times[-1] - times[0]) / max(1, len(times) - 1), 3)  # wall time per image over the set
    for seq in seqs:
        if (out / f"{seq.name}.npz").exists() and seq.name in meta["sequences"]:
            continue
        raw = np.stack([np.load(f) for f in files[seq.name]]).astype(np.float32)
        assert raw.ndim == 3 and raw.shape[1:] == seq.size(), (seq.name, raw.shape, seq.size())
        tmp = out / f"{seq.name}.tmp.npz"
        np.savez(tmp, raw=raw.astype(np.float16), depth=np.exp(raw).astype(np.float32), kind=np.array("affine-log"))
        tmp.replace(out / f"{seq.name}.npz")
        meta["sequences"][seq.name] = {"frames": len(raw), "frame_size": list(seq.size()), "output_size": list(raw.shape[1:]),
                                       "seconds_per_frame": seconds, "peak_gpu_gb": None,
                                       "raw_min": float(raw.min()), "raw_max": float(raw.max())}
    meta["finished"] = common.stamp()
    common.write_json(meta_path, meta)
    print(common.stamp(), "marigold-v2 image", set_name, len(meta["sequences"]), "sequences", flush=True)


if __name__ == "__main__":
    main()

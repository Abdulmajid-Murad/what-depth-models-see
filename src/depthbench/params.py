"""Parameter counts of every row's model, from its weight files (the ones its runs recorded in meta.json):
safetensors headers, or .pt/.pth files memory-mapped with weights_only=True. Counts every stored tensor
(heads and auxiliary networks included; Marigold: the U-Net, the VAE and the text encoder).

    python -m depthbench.params            # writes results/params.json and prints a table
"""

from __future__ import annotations

import json
from pathlib import Path

from depthbench import common

import numpy as np


def count_file(path: Path) -> dict:
    if path.suffix == ".safetensors":
        from safetensors import safe_open

        total, n = 0, 0
        with safe_open(str(path), "pt") as f:
            for name in f.keys():
                shape = f.get_slice(name).get_shape()
                total += int(np.prod(shape)) if shape else 1
                n += 1
        return {"params": total, "tensors": n}
    import torch

    state = torch.load(str(path), map_location="cpu", weights_only=True, mmap=True)
    total, n = 0, 0

    def walk(x):
        nonlocal total, n
        if torch.is_tensor(x):
            total += x.numel()
            n += 1
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)

    walk(state)
    return {"params": total, "tensors": n}


def main():
    out = {}
    for meta_path in sorted(common.PRED.glob("*/*/*/meta.json")):
        meta = json.loads(meta_path.read_text())
        key = meta.get("key")
        if not key or key in out or not meta.get("weights"):
            continue
        files = {}
        paths = [Path(w["path"]) for w in meta["weights"]]
        if key == "marigold":  # the run records the U-Net; the VAE and the text encoder sit beside it
            snap = paths[0].parent.parent
            paths += [snap / "vae" / "diffusion_pytorch_model.safetensors", snap / "text_encoder" / "model.safetensors"]
        for p in paths:
            if p.exists():  # named by repository and folder: several files share a name (model.safetensors)
                parts = p.parts
                repo = next((x[len("models--"):].replace("--", "/") for x in parts if x.startswith("models--")), p.parent.name)
                files[f"{repo}:{p.parent.name}/{p.name}"] = count_file(p)
        if files:
            out[key] = {"params": sum(f["params"] for f in files.values()), "files": files}
    common.write_json(common.RESULTS / "params.json", out)
    for key, v in sorted(out.items(), key=lambda kv: kv[1]["params"]):
        print(f"{key:18s} {v['params'] / 1e6:9.1f} M  ({', '.join(f'{n}: {f['params'] / 1e6:.1f} M' for n, f in v['files'].items())})")


if __name__ == "__main__":
    main()

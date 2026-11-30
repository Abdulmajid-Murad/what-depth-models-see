"""Lotus-G v2.1 disparity (He et al., ICLR 2025; code `EnVision-Research/Lotus`, repos/Lotus), as its
`infer.sh` runs it: `LotusGPipeline` in float16 (--half_precision), seed 42, one step at timestep 999,
generation mode, processing resolution 768 (the pipeline default), output resized bilinearly to the input.
The prediction (mean over its three channels) is affine-invariant disparity. `tensorboard`, imported by
the pipeline module and unused at inference, is replaced by an empty module while the pipeline imports, if missing.
"""

from __future__ import annotations

import importlib.machinery
import sys
import types
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download

from .base import Adapter, Output

REPO_ID = "jingheya/lotus-depth-g-v2-1-disparity"
REVISION = "5a6f234319"  # the weights the post used


class LotusAdapter(Adapter):
    key = "lotus"
    family = "C"
    settings = ("image",)
    repo = "Lotus"
    precision = "fp16"  # the official infer.sh

    def load(self):
        self.add_repo_to_path()
        stub = False
        try:
            import tensorboard  # noqa: F401
        except ImportError:
            # accelerate, imported by the pipeline's own imports, asks importlib.util.find_spec for
            # tensorboard; a module without a spec makes that raise. With one, accelerate finds no installed
            # package metadata and treats tensorboard as unavailable, as it is.
            module = types.ModuleType("tensorboard")
            module.__spec__ = importlib.machinery.ModuleSpec("tensorboard", None)
            sys.modules["tensorboard"] = module
            stub = True
        from pipeline import LotusGPipeline
        if stub:
            del sys.modules["tensorboard"]

        path = snapshot_download(REPO_ID, revision=REVISION)
        dtype = torch.float16 if self.precision == "fp16" else torch.float32
        self.pipe = LotusGPipeline.from_pretrained(path, torch_dtype=dtype).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.weight_files = [p for p in Path(path).rglob("*.safetensors")][:1]

    @torch.no_grad()
    def predict(self, frames, setting, K=None):
        generator = torch.Generator(device=self.device).manual_seed(42)
        out = []
        task_emb = torch.tensor([1, 0]).float().unsqueeze(0).to(self.device)
        task_emb = torch.cat([torch.sin(task_emb), torch.cos(task_emb)], dim=-1)
        for rgb in frames:
            x = torch.tensor(rgb.astype(np.float32)).permute(2, 0, 1)[None].to(self.device) / 127.5 - 1.0
            with torch.autocast(self.device.type):
                pred = self.pipe(rgb_in=x, prompt="", num_inference_steps=1, generator=generator, output_type="np",
                                 timesteps=[999], task_emb=task_emb, processing_res=None, match_input_res=True,
                                 resample_method="bilinear").images[0]
            out.append(pred.mean(axis=-1).astype(np.float32))
        raw = np.stack(out)
        with np.errstate(divide="ignore"):
            depth = np.where(raw > 0, 1.0 / raw, np.inf).astype(np.float32)
        return Output(raw=raw, depth=depth, kind="affine-disparity", info={"timestep": 999, "seed": 42, "processing_res": 768})

"""Marigold v1.1 (Ke et al., CVPR 2024; TPAMI 2025), official code `prs-eth/Marigold`.

Official inference: `MarigoldDepthPipeline.from_pretrained("prs-eth/marigold-depth-v1-1")` in float32
(the CLI's default; --half_precision is optional and "might lead to suboptimal result"), with the
settings the README gives "for academic comparison": denoise_steps 1, ensemble_size 10, processing
resolution from the checkpoint (768), output bilinearly resized to the input. Each frame gets the same
fixed seed. The output is affine-invariant depth in [0, 1]; the ensemble's spread (MAD) is kept as an
uncertainty. Options: steps=N, ensemble=N (for the sweep over denoising steps), seed=N.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image

from .base import Adapter, Output


class MarigoldAdapter(Adapter):
    key = "marigold"
    family = "C"
    settings = ("image",)
    repo = "Marigold"
    precision = "fp32"

    def load(self):
        self.add_repo_to_path()
        from marigold import MarigoldDepthPipeline

        path = snapshot_download("prs-eth/marigold-depth-v1-1", revision="9571e7123e",
                                 allow_patterns=["*.json", "*.txt", "unet/diffusion_pytorch_model.safetensors",
                                                 "vae/diffusion_pytorch_model.safetensors", "text_encoder/model.safetensors"])
        dtype = torch.float16 if self.precision == "fp16" else torch.float32
        self.pipe = MarigoldDepthPipeline.from_pretrained(path, torch_dtype=dtype).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.weight_files = [Path(path) / "unet" / "diffusion_pytorch_model.safetensors"]

    @torch.no_grad()
    def predict(self, frames, setting, K=None):
        steps = int(self.options.get("steps", 1))
        ensemble = int(self.options.get("ensemble", 10))
        seed = int(self.options.get("seed", 0))
        depths, spread = [], []
        for rgb in frames:
            generator = torch.Generator(device=self.device).manual_seed(seed)
            out = self.pipe(Image.fromarray(rgb), denoising_steps=steps, ensemble_size=ensemble, processing_res=None,
                            match_input_res=True, batch_size=0, generator=generator, color_map=None, show_progress_bar=False)
            depths.append(out.depth_np.astype(np.float32))
            if out.uncertainty is not None:
                spread.append(np.asarray(out.uncertainty, np.float32))
        raw = np.stack(depths)
        extras = {"uncertainty": np.stack(spread).astype(np.float16)} if spread else {}
        return Output(raw=raw, depth=raw.copy(), kind="affine-depth", extras=extras,
                      info={"denoise_steps": steps, "ensemble_size": ensemble, "seed": seed,
                            "processing_res": int(self.pipe.default_processing_resolution)})

"""π³X (Wang et al., `yyfz233/Pi3X`; code `yyfz233/Pi3`), as its README and example_mm.py run it:
images resized to at most 255,000 pixels (multiples of 14) by `load_images_as_tensor`, `Pi3X.from_pretrained`
with the multimodal branch disabled when no conditions are given, fp16 autocast on GPUs below compute
capability 8 (the example's own rule). Output: local point maps in an approximate metric scale (the
model's metric head); depth = their z. No reference view: the model is built to be equivariant to frame
order. Settings as for VGGT (image, video = one pass over the sequence, frames-N).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from .base import Output, stitch_scale, to_numpy, windows
from .vggt import SETTINGS, _MultiView


class Pi3XAdapter(_MultiView):
    key = "pi3x"
    settings = SETTINGS
    repo = "Pi3"

    def load(self):
        self.add_repo_to_path()
        from pi3.models.pi3x import Pi3X

        weights = hf_hub_download("yyfz233/Pi3X", "model.safetensors", revision="bb1deea4d7")
        model = Pi3X.from_pretrained(str(Path(weights).parent))
        model.disable_multimodal()
        # the conv heads decode 64 frames at a time (the model's _chunked_conv_head); a 35-frame clip piece
        # at 255,000 pixels runs out of 8 GB there. Same call with fewer frames per chunk (head_chunk, 4).
        chunk = int(self.options.get("head_chunk", 4))
        model._chunked_conv_head = lambda head, feat, ph, pw, chunk_size=chunk: Pi3X._chunked_conv_head(
            model, head, feat, ph, pw, chunk_size=chunk_size)
        self.model = model.to(self.device).eval()
        self.weight_files = [Path(weights)]

    def _pass(self, frames):
        from pi3.utils.basic import load_images_as_tensor

        with tempfile.TemporaryDirectory() as folder:
            self._paths(frames, folder)
            imgs = load_images_as_tensor(folder, interval=1, verbose=False).to(self.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.precision != "fp32"):
            res = self.model(imgs=imgs[None])
        lp = to_numpy(res["local_points"])[0]
        return {"depth": lp[..., 2], "conf": 1 / (1 + np.exp(-to_numpy(res["conf"])[0][..., 0])),
                "metric": float(to_numpy(res["metric"]).ravel()[0])}

    @torch.no_grad()
    def predict(self, frames, setting, K=None):
        info, extras = {}, {}
        if setting == "image":
            outs = [self._pass([f]) for f in frames]
            raw = np.concatenate([o["depth"] for o in outs])
            extras["confidence"] = np.concatenate([o["conf"] for o in outs]).astype(np.float16)
            info["metric_scale"] = [o["metric"] for o in outs]
        elif setting == "video":
            o = self._pass(frames)
            raw = o["depth"]
            extras["confidence"] = o["conf"].astype(np.float16)
            info["metric_scale"] = [o["metric"]]
        else:
            n = int(setting.split("-")[1])
            spans = windows(len(frames), n, n // 4)
            chunks = [(a, b, self._pass(frames[a:b])["depth"]) for a, b in spans]
            raw, scales = stitch_scale(chunks, len(frames))
            info.update(windows=spans, window_scales=scales, windowing="ours")
        raw = raw.astype(np.float32)
        return Output(raw=raw, depth=raw.copy(), kind="metric", extras=extras, info=info)

"""Perturbations of the input for the robustness sweep. Each takes the frames of one sequence
(RGB uint8) and returns perturbed frames plus a function that brings a prediction (T, h, w) back to the
geometry of the original frames, and a coverage mask (pixels of the original frame the prediction is
about; all True except for the crop). Fixed seeds.

    res360 res540 res720     short side resized to that many pixels (the model then does what it does)
    hflip                    mirrored left-right, prediction mirrored back
    vflip                    upside down, prediction turned back
    crop                     central half of width and height, resized to the full size (focal length x2)
    gray                     luminance in all three channels
    noise                    Gaussian noise, sigma 0.05 of the range
    blur                     Gaussian blur, sigma 2 px at 1080p (scaled with the frame)
    jpeg20                   JPEG at quality 20
    dark                     two stops darker (linear light x 0.25)
    wb                       gray-world white balance (does the color cast act as a depth cue?)
    redstretch               red channel stretched to the range of the green one (the same question)
"""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

NAMES = ("res360", "res540", "res720", "hflip", "vflip", "crop", "gray", "noise", "blur", "jpeg20", "dark", "wb", "redstretch")


def _srgb_to_linear(x):
    x = x / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(y):
    y = np.clip(y, 0, 1)
    return np.round(255 * np.where(y <= 0.0031308, y * 12.92, 1.055 * y ** (1 / 2.4) - 0.055)).astype(np.uint8)


def _resize_back(pred, size):
    H, W = size
    T, h, w = pred.shape
    yi = np.minimum((np.arange(H) + 0.5) * h / H, h - 1).astype(int)
    xi = np.minimum((np.arange(W) + 0.5) * w / W, w - 1).astype(int)
    return pred[:, yi][:, :, xi]


def apply(name: str, frames: list[np.ndarray], seed: int = 0):
    H, W = frames[0].shape[:2]
    full = np.ones((H, W), bool)
    ident = lambda p: p  # noqa: E731
    rng = np.random.default_rng(seed)
    if name.startswith("res"):
        short = int(name[3:])
        s = short / min(H, W)
        size = (int(round(W * s / 2) * 2), int(round(H * s / 2) * 2))
        out = [cv2.resize(f, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC) for f in frames]
        return out, (lambda p: _resize_back(p, (H, W))), full
    if name == "hflip":
        return [np.ascontiguousarray(f[:, ::-1]) for f in frames], (lambda p: p[:, :, ::-1]), full
    if name == "vflip":
        return [np.ascontiguousarray(f[::-1]) for f in frames], (lambda p: p[:, ::-1]), full
    if name == "crop":
        y0, x0, h, w = H // 4, W // 4, H // 2, W // 2
        out = [cv2.resize(f[y0 : y0 + h, x0 : x0 + w], (W, H), interpolation=cv2.INTER_CUBIC) for f in frames]
        cover = np.zeros((H, W), bool)
        cover[y0 : y0 + h, x0 : x0 + w] = True

        def back(p):
            small = _resize_back(p, (h, w))
            out = np.full((p.shape[0], H, W), np.nan, np.float32)
            out[:, y0 : y0 + h, x0 : x0 + w] = small
            return out

        return out, back, cover
    if name == "gray":
        return [np.repeat(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)[..., None], 3, 2) for f in frames], ident, full
    if name == "noise":
        return [np.clip(f + rng.normal(0, 0.05 * 255, f.shape), 0, 255).astype(np.uint8) for f in frames], ident, full
    if name == "blur":
        sigma = 2.0 * min(H, W) / 1080
        return [cv2.GaussianBlur(f, (0, 0), sigma) for f in frames], ident, full
    if name == "jpeg20":
        out = []
        for f in frames:
            buf = io.BytesIO()
            Image.fromarray(f).save(buf, format="JPEG", quality=20)
            out.append(np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")))
        return out, ident, full
    if name == "dark":
        return [_linear_to_srgb(_srgb_to_linear(f.astype(np.float64)) * 0.25) for f in frames], ident, full
    if name == "wb":
        out = []
        for f in frames:
            lin = _srgb_to_linear(f.astype(np.float64))
            means = lin.reshape(-1, 3).mean(0)
            out.append(_linear_to_srgb(lin * (means.mean() / np.maximum(means, 1e-6))))
        return out, ident, full
    if name == "redstretch":
        out = []
        for f in frames:
            g = f[..., 1].astype(np.float64)
            r = f[..., 0].astype(np.float64)
            glo, ghi = np.percentile(g, [1, 99])
            rlo, rhi = np.percentile(r, [1, 99])
            r2 = (r - rlo) / max(rhi - rlo, 1) * (ghi - glo) + glo
            o = f.copy()
            o[..., 0] = np.clip(np.round(r2), 0, 255).astype(np.uint8)
            out.append(o)
        return out, ident, full
    raise KeyError(name)

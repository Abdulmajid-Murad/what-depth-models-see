"""The adapter interface: one official model behind one call.

An adapter wraps a model's official inference path. `predict` takes the frames of one sequence (RGB
uint8 arrays of one size) and a setting, and returns an `Output` whose maps cover exactly the frames'
field of view (any padding or crop the model needs is undone), at the resolution the model produced.
Nothing downstream imports a model: depthbench.run writes the Output to disk and the metrics read the files.
"""

from __future__ import annotations

import contextlib
import hashlib
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from depthbench import common

KINDS = ("metric", "scale", "affine-disparity", "affine-depth", "affine-log")


@dataclass
class Output:
    """One sequence's prediction. Maps are (T, h, w); h:w equals the frames' aspect ratio."""

    raw: np.ndarray  # the network's own output (disparity, log depth, inverse depth over focal, z, ...)
    depth: np.ndarray  # the same converted to depth by the model's documented rule; inf allowed
    kind: str  # one of KINDS: what `depth` is known up to
    extras: dict = field(default_factory=dict)  # sky, valid, confidence, intrinsics, extrinsics, normals, ...
    info: dict = field(default_factory=dict)  # per-sequence facts for meta.json (focal used, windows, ...)

    def check(self, frames: int) -> None:
        assert self.kind in KINDS, self.kind
        assert self.raw.ndim == 3 and self.raw.shape == self.depth.shape, (self.raw.shape, self.depth.shape)
        assert self.raw.shape[0] == frames, (self.raw.shape, frames)


def windows(n: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Start/end of windows of `size` frames overlapping by `overlap`, covering 0..n; the last one is
    pulled back to a full window (as Depth Pro 2's buffered mode does)."""
    if n <= size:
        return [(0, n)]
    step = size - overlap
    starts = list(range(0, n - size + 1, step))
    if starts[-1] + size < n:
        starts.append(n - size)
    return [(s, s + size) for s in starts]


def stitch_scale(chunks: list[tuple[int, int, np.ndarray]], n: int, space: str = "inverse") -> tuple[np.ndarray, list[float]]:
    """"Our windowing" for multi-view rows without an official long-video procedure: each window is
    brought to the previous one by one scale fitted (median ratio) on the frames they share; shared
    frames keep the earlier window's value. Returns the (n, h, w) maps and the scale of each window."""
    out = np.zeros((n,) + chunks[0][2].shape[1:], np.float32)
    have = np.zeros(n, bool)
    scales = []
    for start, end, maps in chunks:
        maps = maps.astype(np.float32)
        shared = [t for t in range(start, end) if have[t]]
        scale = 1.0
        if shared:
            a = out[shared]
            b = maps[[t - start for t in shared]]
            ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
            if ok.sum() > 100:
                scale = float(np.median(a[ok] / b[ok]))
        scales.append(scale)
        for t in range(start, end):
            if not have[t]:
                out[t] = maps[t - start] * scale
                have[t] = True
    return out, scales


class Adapter:
    key: str = ""
    family: str = ""
    settings: tuple[str, ...] = ("image",)
    repo: str | None = None  # folder under repos/ in the lab folder
    precision: str = "fp16"  # default (bf16 is only emulated on older GPUs); "fp32" where fp16 fails checks/adapters.py

    def __init__(self, precision: str | None = None, device: str = "cuda", **options):
        self.precision = precision or self.precision
        self.device = torch.device(device)
        self.options = options
        self.weight_files: list[Path] = []
        self.loaded = False

    # --- to implement -------------------------------------------------------------------------
    def load(self) -> None:
        raise NotImplementedError

    def predict(self, frames: list[np.ndarray], setting: str, K: np.ndarray | None = None) -> Output:
        raise NotImplementedError

    # --- shared helpers ------------------------------------------------------------------------
    @property
    def dtype(self) -> torch.dtype:
        return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[self.precision]

    def autocast(self):
        if self.precision == "fp32" or self.device.type != "cuda":
            return contextlib.nullcontext()
        return torch.autocast("cuda", dtype=self.dtype)

    def add_repo_to_path(self, *sub: str) -> Path:
        root = common.REPOS / self.repo
        path = root.joinpath(*sub)
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
        return root

    def repo_commit(self) -> str | None:
        if not self.repo:
            return None
        try:
            return subprocess.run(["git", "-C", str(common.REPOS / self.repo), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None

    def meta(self) -> dict:
        return {
            "key": self.key,
            "family": self.family,
            "repo": self.repo,
            "repo_commit": self.repo_commit(),
            "weights": [{"path": str(p), "size": p.stat().st_size, "sha256_head": sha256_head(p)} for p in self.weight_files],
            "precision": self.precision,
            "options": self.options,
        }


def sha256_head(path: Path, nbytes: int = 1 << 24) -> str:
    """SHA-256 of the first 16 MB and the size: enough to tell checkpoints apart, cheap on 5 GB files."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(nbytes))
    h.update(str(path.stat().st_size).encode())
    return h.hexdigest()[:16]


class Timer:
    def __init__(self, device):
        self.device = device

    def __enter__(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.seconds = time.perf_counter() - self.t


def to_numpy(x) -> np.ndarray:
    return x.detach().float().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def resize_maps(maps: np.ndarray, size: tuple[int, int], mode: str = "nearest") -> np.ndarray:
    """Resize (T, h, w) maps to size (H, W) with nearest neighbor (the protocol) or bilinear."""
    import torch.nn.functional as F

    t = torch.from_numpy(np.ascontiguousarray(maps, dtype=np.float32))[:, None]
    out = F.interpolate(t, size=size, mode=mode) if mode == "nearest" else F.interpolate(t, size=size, mode=mode, align_corners=False)
    return out[:, 0].numpy()

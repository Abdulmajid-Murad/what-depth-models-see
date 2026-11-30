"""Sets of sequences the runner feeds to the models.

    sequences(name) -> list[Sequence]

A Sequence is a list of frame files of one size plus, where known, the intrinsics in pixels of those
frames. Ground truth is read by the set's own module (depthbench.datasets.spring, depthbench.datasets.sintel, depthbench.datasets.flsea, depthbench.datasets.bench); the
runner never sees it.

Sets:
  wreck              an earlier clip, used by the checks: three pieces p1, p2, p3 (looking only; no ground truth)
  canyon             another clip (DEPTH_CLIP=canyon): 60 FLSea frames in one piece p1, with true depth
  winch              the post's clip: 60 frames of the Madeirense wreck in one piece p1
                     (depthbench.datasets.winch; looking only, no ground truth)
  spring-50          Spring train, frames 1-50 of each of the 37 scenes (1,759 frames)
  spring-sweep       Spring train, frames 1-48 of scenes 0004 0006 0020 0038 0044 0045
  spring-5           five frames of five scenes, for the adapter checks
  sintel-clean       MPI Sintel train, clean pass (Depth Pro 2's protocol), frames 1-50 of each of the 23 scenes
  sintel             the same frames from the final pass (motion blur, depth of field, fog)
  flsea-500, flsea-heldout, diode, eth3d, nyu, ...: added by their modules
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from depthbench import common


@dataclass
class Sequence:
    set: str
    name: str
    paths: list[Path]
    K: np.ndarray | None = None  # (T, 3, 3) in pixels of the frames, or None
    info: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.paths)

    def frames(self, start: int = 0, end: int | None = None) -> list[np.ndarray]:
        return [np.asarray(Image.open(p).convert("RGB")) for p in self.paths[start:end]]

    def size(self) -> tuple[int, int]:
        with Image.open(self.paths[0]) as im:
            return im.height, im.width


CLIP_PIECES = {"wreck": ("p1", "p2", "p3"), "canyon": ("p1",), "winch": ("p1",)}


def clip(name: str) -> list[Sequence]:
    root = common.CLIPS / name
    return [Sequence(name, p, sorted((root / p / "frames").glob("*.png"))) for p in CLIP_PIECES[name]]


def wreck(pieces=("p1", "p2", "p3")) -> list[Sequence]:
    return [s for s in clip("wreck") if s.name in pieces]


SPRING_SWEEP = ("0004", "0006", "0020", "0038", "0044", "0045")


def spring_intrinsics(scene: str, count: int) -> np.ndarray:
    """Spring's cam_data/intrinsics.txt: one line per frame, fx fy cx cy, in pixels at 1920x1080."""
    rows = np.loadtxt(common.DATA / "spring" / "train" / scene / "cam_data" / "intrinsics.txt", ndmin=2)[:count]
    K = np.zeros((len(rows), 3, 3), np.float32)
    K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2] = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    K[:, 2, 2] = 1
    return K


def spring_counts() -> dict[str, int]:
    """Frames per training scene, from the archive index (so a scene still downloading is not taken
    for a short one)."""
    import collections
    import json

    members = json.loads((common.DATA / "spring" / "index" / "frames.json").read_text())
    return dict(collections.Counter(n.split("/")[2] for n, *_ in members if n.endswith(".png") and "/train/" in n))


def spring(scenes=None, first: int = 1, last: int = 50, name: str = "spring-50", complete_only: bool = True) -> list[Sequence]:
    root = common.DATA / "spring" / "train"
    counts = spring_counts()
    out = []
    for scene in scenes or sorted(counts):
        paths = sorted((root / scene / "frame_left").glob("frame_left_*.png"))
        paths = [p for p in paths if first <= int(p.stem.rsplit("_", 1)[1]) <= last]
        expected = max(0, min(last, counts.get(scene, 0)) - first + 1)
        if not paths or (complete_only and len(paths) < expected):
            continue
        disp = root / scene / "disp1_left"
        if complete_only and len([q for q in disp.glob("*.dsp5")]) < min(expected, len(paths)):
            continue
        out.append(Sequence(name, scene, paths, spring_intrinsics(scene, 10_000)[first - 1 : first - 1 + len(paths)]))
    return out


EXPECTED = {"spring-50": 37, "spring-sweep": 6, "spring-5": 5, "sintel": 23, "sintel-clean": 23, "wreck": 3, "canyon": 1, "winch": 1,
            **{f"spring-stride-{s}": 6 for s in (1, 2, 4, 7)}}


def expected_count(name: str) -> int | None:
    """How many sequences a complete set has (None if not fixed); depthbench.run exits with code 3 while a set
    is still downloading, so that a queue retries the step later."""
    return EXPECTED.get(name)


def sequences(name: str) -> list[Sequence]:
    if name in CLIP_PIECES:
        return clip(name)
    if name == "spring-50":
        return spring(name=name)
    if name == "spring-sweep":
        return spring(SPRING_SWEEP, 1, 48, name=name)
    if name == "spring-5":
        seqs = spring(("0004", "0020", "0038", "0044", "0045"), 1, 50, name=name)
        for s in seqs:  # five frames spread over the first 50
            pick = [0, 12, 24, 36, 48][: len(s)]
            s.paths = [s.paths[i] for i in pick]
            s.K = s.K[pick]
        return seqs
    if name.startswith("spring-stride-"):  # eight frames at stride s (1, 2, 4, 7) from frame 1
        s = int(name.rsplit("-", 1)[1])
        seqs = spring(SPRING_SWEEP, 1, 50, name=name)
        for q in seqs:
            pick = [i * s for i in range(8) if i * s < len(q)]
            q.paths = [q.paths[i] for i in pick]
            q.K = q.K[pick]
        return seqs
    if name in ("sintel", "sintel-clean"):
        from depthbench.datasets import sintel

        return sintel.sequences(name)
    if name.startswith("flsea"):
        from depthbench.datasets import flsea

        return flsea.sequences(name)
    if name in ("diode", "eth3d", "nyu", "kitti", "ibims") or name.endswith("-lite"):
        from depthbench.datasets import bench

        return bench.sequences(name)
    raise KeyError(name)

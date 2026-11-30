"""Cut the clip `wreck` from its source film (an earlier clip, used by the checks in checks/).

    python -m depthbench.datasets.wreck [--check]

The clip `wreck` is frames 1532 to 1634 of Maesha's "Plongée – Épave le Cordeca – Porto Santo"
(Wikimedia Commons, CC BY 3.0): three pieces joined by jump cuts. Frames are decoded by index (not by
time), cropped to 1664x936 from the top-left corner (which leaves the author's logo out), and written
as PNG to clips/wreck/<piece>/frames/000001.png ..., plus one lossless-ish mp4 per piece for adapters
that read video files. Nothing is rescaled.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess

from depthbench import common  # noqa: F401  (thread limits first)

import av
import numpy as np
from PIL import Image

SOURCE = common.DATA / "clip-sources" / "cordeca-porto-santo.webm"
SOURCE_SHA1 = "0f62276f71d31c89f10d317cb3a32780743c3e57"
PIECES = {"p1": (1532, 1564), "p2": (1565, 1599), "p3": (1600, 1634)}  # first and last frame index, 0-based
CROP = (0, 0, 1664, 936)  # x, y, width, height
FPS = 30000 / 1001
OUT = common.CLIPS / "wreck"


def sha1(path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def frames_by_index(first: int, last: int):
    """Yield (index, RGB uint8 array) for frames first..last, counting decoded frames from 0."""
    with av.open(str(SOURCE)) as container:
        stream = container.streams.video[0]
        for index, frame in enumerate(container.decode(stream)):
            if index > last:
                break
            if index >= first:
                yield index, frame.to_ndarray(format="rgb24")


def cut() -> None:
    assert sha1(SOURCE) == SOURCE_SHA1, "source film does not match its Commons checksum"
    first = min(a for a, _ in PIECES.values())
    last = max(b for _, b in PIECES.values())
    x, y, w, h = CROP
    for piece in PIECES:
        (OUT / piece / "frames").mkdir(parents=True, exist_ok=True)
    for index, rgb in frames_by_index(first, last):
        piece = next(p for p, (a, b) in PIECES.items() if a <= index <= b)
        number = index - PIECES[piece][0] + 1
        assert rgb.shape == (1080, 1920, 3), rgb.shape
        Image.fromarray(rgb[y : y + h, x : x + w]).save(OUT / piece / "frames" / f"{number:06d}.png")
    for piece in PIECES:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-framerate", "30000/1001", "-i", str(OUT / piece / "frames" / "%06d.png"),
             "-c:v", "libx264", "-preset", "slow", "-crf", "12", "-pix_fmt", "yuv420p", str(OUT / piece / f"{piece}.mp4")],
            check=True,
        )


def check() -> None:
    print("source sha1 ok:", sha1(SOURCE) == SOURCE_SHA1)
    digests = set()
    for piece, (a, b) in PIECES.items():
        files = sorted((OUT / piece / "frames").glob("*.png"))
        print(piece, "frames", len(files), "expected", b - a + 1)
        assert len(files) == b - a + 1
        for f in files:
            img = np.asarray(Image.open(f))
            assert img.shape == (936, 1664, 3), (f, img.shape)
            digests.add(hashlib.sha1(img.tobytes()).hexdigest())
        # consecutive-frame difference: a jump cut inside a piece would show as an outlier
        prev = None
        diffs = []
        for f in files:
            img = np.asarray(Image.open(f).resize((208, 117)), dtype=np.float32)
            if prev is not None:
                diffs.append(float(np.abs(img - prev).mean()))
            prev = img
        print(f"  mean abs diff between consecutive frames: median {np.median(diffs):.2f} max {max(diffs):.2f}")
    print("distinct frames:", len(digests), "of", sum(b - a + 1 for a, b in PIECES.values()))
    # differences across the cuts, for comparison with the within-piece ones above
    for (p, q) in (("p1", "p2"), ("p2", "p3")):
        last = sorted((OUT / p / "frames").glob("*.png"))[-1]
        first = sorted((OUT / q / "frames").glob("*.png"))[0]
        d = np.abs(np.asarray(Image.open(last).resize((208, 117)), dtype=np.float32)
                   - np.asarray(Image.open(first).resize((208, 117)), dtype=np.float32)).mean()
        print(f"  across the cut {p}->{q}: {d:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="only check what is on disk")
    args = parser.parse_args()
    if not args.check:
        cut()
    check()

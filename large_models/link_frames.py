"""Links the frames of a depthbench set into the folder layout Marigold V2's scripts read: one folder per
sequence, `<sequence>/<frame file>` (Spring: `<scene>/frame_left/<frame file>`, the layout of its own
folders). The official script mirrors the input folder in predictions_npy/, so to_pred_marigold_v2.py finds
each map with `relative` below. A clip of one piece is read from its frames folder, with no links.

    python link_frames.py SET OUT_DIR
"""
from __future__ import annotations

import sys
from pathlib import Path

from depthbench import common  # noqa: F401  (first: thread limits and the lab folder)
from depthbench import data


def relative(set_name: str, seq, path) -> Path:
    """Where a frame sits below the input folder of a Marigold V2 run, and its map below predictions_npy."""
    if len(data.CLIP_PIECES.get(set_name, ())) == 1:
        return Path(Path(path).name)
    if set_name.startswith("spring"):
        return Path(seq.name) / "frame_left" / Path(path).name
    return Path(seq.name) / Path(path).name


def main():
    set_name, out = sys.argv[1], Path(sys.argv[2])
    n = 0
    for seq in data.sequences(set_name):
        for p in seq.paths:
            link = out / relative(set_name, seq, p)
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.is_symlink():
                link.symlink_to(Path(p).resolve())
            n += 1
    print(set_name, n, "frames linked under", out, flush=True)


if __name__ == "__main__":
    main()

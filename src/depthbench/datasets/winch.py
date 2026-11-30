"""Cut the post's clip `winch` from its source film.

    python -m depthbench.datasets.winch [--sheet]

The clip is 60 frames of Victor Marafona's "Best Wreck dive in Portugal - Madeirense Porto Santo"
(Wikimedia Commons, CC BY 3.0; depthbench.datasets.films downloads the film to data/clip-sources in the lab
folder and checks it): the winch on the bow of the wreck, from 0:48, every second frame (15 a second, four
seconds), scaled from 1920x1080 to 1280x720. One take, no cut, no diver in the picture (air bubbles rise at
the left). Frames are written as PNG to clips/winch/p1/frames/000001.png ... in the lab folder, with
clip.json beside them. For looking only: the clip has no true depth.
"""

from __future__ import annotations

import argparse
import subprocess

from depthbench import common

import numpy as np
from PIL import Image

FILM = common.DATA / "clip-sources" / "madeirense-porto-santo.webm"
PAGE = "https://commons.wikimedia.org/wiki/File:Best_Wreck_dive_in_Portugal_-_Madeirense_Porto_Santo.webm"
CREDIT = "Victor Marafona, CC BY 3.0"
START, FRAMES, EVERY = 48.0, 60, 2  # seconds into the film; frames kept; one frame in this many
SIZE = (1280, 720)
OUT = common.CLIPS / "winch"


def cut() -> None:
    frames = OUT / "p1" / "frames"
    if frames.exists() and any(frames.iterdir()):
        raise SystemExit(f"{frames} is not empty: the predictions in pred/winch belong to these frames; remove both to cut again")
    frames.mkdir(parents=True, exist_ok=True)
    rate = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                           "-of", "csv=p=0", str(FILM)], capture_output=True, text=True, check=True).stdout.strip()
    a, b = (float(x) for x in rate.split("/"))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(START), "-i", str(FILM),
                    "-vf", f"select='not(mod(n\\,{EVERY}))',scale={SIZE[0]}:{SIZE[1]}:flags=lanczos", "-vsync", "0",
                    "-frames:v", str(FRAMES), str(frames / "%06d.png")], check=True)
    count = len(list(frames.glob("*.png")))
    assert count == FRAMES, count
    common.write_json(OUT / "clip.json", {"film": FILM.name, "page": PAGE, "credit": CREDIT, "start": START, "frames": FRAMES,
                                          "every": EVERY, "size": SIZE, "film_fps": a / b, "fps": a / b / EVERY})
    print(f"winch: {count} frames at {SIZE[0]}x{SIZE[1]}, {a / b / EVERY:.3f} per second, in {frames}")


def sheet(columns: int = 6, width: int = 320) -> None:
    paths = sorted((OUT / "p1" / "frames").glob("*.png"))
    pick = paths[:: max(1, len(paths) // (columns * 3))][: columns * 3]
    tiles = [np.asarray(Image.open(p).convert("RGB").resize((width, width * 9 // 16), Image.BILINEAR)) for p in pick]
    rows = [np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)]
    out = common.RENDERS / "winch" / "frames.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack(rows)).save(out, quality=88)
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sheet", action="store_true", help="a contact sheet of the frames instead of cutting them")
    sheet() if p.parse_args().sheet else cut()

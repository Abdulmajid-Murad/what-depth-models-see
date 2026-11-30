"""Download the two dive films the clips are cut from, whole and once, and check them.

    python -m depthbench.datasets.films

Both are on Wikimedia Commons under CC BY 3.0. `winch` (the post's clip, depthbench.datasets.winch) comes
from Victor Marafona's "Best Wreck dive in Portugal - Madeirense Porto Santo"; `wreck` (an earlier clip,
used by the equality checks in checks/, depthbench.datasets.wreck) from Maesha's "Plongée – Épave le
Cordeca – Porto Santo". Wikimedia answers bursts of range requests with HTTP 429, so each file is fetched
in one request.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request

from depthbench import common

FOLDER = common.DATA / "clip-sources"
FILMS = {
    "madeirense-porto-santo.webm": (
        "https://upload.wikimedia.org/wikipedia/commons/b/b7/Best_Wreck_dive_in_Portugal_-_Madeirense_Porto_Santo.webm",
        "b029e70faaf43ad14bc788784f9b54c6692a22f0",
    ),
    "cordeca-porto-santo.webm": (
        "https://upload.wikimedia.org/wikipedia/commons/2/20/PLONGEE_-_EPAVE_LE_CORDECA_-_PORTO_SANTO.webm",
        "0f62276f71d31c89f10d317cb3a32780743c3e57",
    ),
}
AGENT = "what-depth-models-see/1.0 (research code; https://github.com/Abdulmajid-Murad/what-depth-models-see)"


def sha1(path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILMS.items():
        path = FOLDER / name
        if not (path.exists() and sha1(path) == expected):
            print(f"downloading {name}", flush=True)
            part = path.with_suffix(".part")
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT})) as response, open(part, "wb") as f:
                shutil.copyfileobj(response, f, 1 << 20)
            part.replace(path)
        got = sha1(path)
        if got != expected:
            raise SystemExit(f"{name}: SHA-1 {got}, expected {expected}")
        print(f"{name}: ok")


if __name__ == "__main__":
    main()

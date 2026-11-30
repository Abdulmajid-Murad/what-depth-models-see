"""Fetch the Spring subsets the benchmark uses by HTTP range requests from DaRUS.

    python -m depthbench.datasets.spring_fetch list                 # write the member index of every archive
    python -m depthbench.datasets.spring_fetch get KIND [KIND ...]  # KIND in cam frames disp maps flow; sweep scenes first

Spring (Mehl et al., CVPR 2023) is CC BY 4.0, DOI 10.18419/darus-3376. The DaRUS server honors range
requests, so single members of its zip archives are read without downloading the archives (tens of
GB each). Members land in data/spring/train/<scene>/<folder>/<file>, written to .part and renamed, so
an interrupted run resumes. `spring-50` is frames 1 to 50 of each of the 37 training scenes; the
`spring-sweep` scenes come first.
"""

from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

from depthbench import common

URL = "https://darus.uni-stuttgart.de/api/access/datafile/{}"
ARCHIVES = {  # kind -> DaRUS data file id
    "frames": 199097,  # train_frame_left.zip
    "disp": 198961,  # train_disp1_left.zip
    "flow": 199011,  # train_flow_FW_left.zip
    "maps": 242149,  # train_maps.zip
    "cam": 198954,  # train_cam_data.zip
}
ROOT = common.DATA / "spring"
INDEX = ROOT / "index"
SWEEP_SCENES = ("0004", "0006", "0020", "0038", "0044", "0045")
FIRST = 50
# Of the 26 kinds of maps, the ones the metrics use: sky, detail of the depth (pixels whose four 4K
# samples disagree), rigid motion (static/dynamic), and the flow's match map and detail map (tracks).
MAPS = ("skymap_left", "detailmap_disp1_left", "rigidmap_FW_left", "matchmap_flow_FW_left", "detailmap_flow_FW_left")
AGENT = "range-reader"


class HttpFile(io.RawIOBase):
    """A seekable read-only file over HTTP range requests, retrying on network errors."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": AGENT})
        with self._open(request) as response:
            self.final = response.geturl()
            content_range = response.headers.get("Content-Range")
            if not content_range:
                raise SystemExit(f"server ignores Range ({response.status})")
            self.size = int(content_range.split("/")[1])

    @staticmethod
    def _open(request, timeout=120):
        for attempt in range(1, 30):
            try:
                return urllib.request.urlopen(request, timeout=timeout)
            except Exception as error:  # DNS dropouts, resets, 5xx
                print(f"  retry {attempt}: {type(error).__name__} {str(error)[:120]}", flush=True)
                time.sleep(min(120, 5 * attempt))
        raise SystemExit("network keeps failing")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        for attempt in range(1, 30):
            request = urllib.request.Request(self.final, headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": AGENT})
            try:
                with self._open(request, timeout=300) as response:
                    data = response.read()
                if len(data) == end - self.pos + 1:
                    break
            except Exception as error:
                print(f"  short read, retry {attempt}: {type(error).__name__}", flush=True)
            time.sleep(min(60, 3 * attempt))
        else:
            raise SystemExit("read keeps failing")
        self.pos += len(data)
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def open_zip(kind: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(HttpFile(URL.format(ARCHIVES[kind])), buffer_size=8 << 20))


def list_members() -> None:
    INDEX.mkdir(parents=True, exist_ok=True)
    for kind in ARCHIVES:
        path = INDEX / f"{kind}.json"
        if path.exists():
            continue
        members = [(i.filename, i.file_size, i.compress_size) for i in open_zip(kind).infolist()]
        common.write_json(path, members, indent=None)
        print(kind, len(members), "members", sum(m[1] for m in members) / 1e9, "GB", flush=True)


def frame_number(name: str) -> int | None:
    stem = name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    tail = stem.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else None


def wanted(kind: str) -> list[tuple[str, int]]:
    members = json.loads((INDEX / f"{kind}.json").read_text())
    out = []
    for name, size, _ in members:
        if name.endswith("/"):
            continue
        parts = name.split("/")  # spring/train/<scene>/<folder>/<file>
        if len(parts) < 5 or parts[1] != "train":
            continue
        number = frame_number(name)
        if kind in ("frames", "disp", "flow", "maps") and number is not None and number > FIRST:
            continue
        if kind == "maps" and parts[4] not in MAPS:
            continue
        out.append((name, size))
    out.sort(key=lambda m: (m[0].split("/")[2] not in SWEEP_SCENES, m[0]))
    return out


def target(name: str):
    return ROOT / "/".join(name.split("/")[1:])


def get(kind: str, workers: int = 3) -> None:
    todo = [(n, s) for n, s in wanted(kind) if not (target(n).exists() and target(n).stat().st_size == s)]
    if os.environ.get("SPRING_REVERSE"):  # a second fetcher can work from the other end of the list
        todo.reverse()
    workers = int(os.environ.get("SPRING_WORKERS", workers))
    total = sum(s for _, s in todo)
    print(f"{common.stamp()} {kind}: {len(todo)} members, {total / 1e9:.1f} GB to fetch", flush=True)
    local = threading.local()
    done = [0, time.time()]
    lock = threading.Lock()

    def one(item):
        name, size = item
        if not hasattr(local, "zip"):
            local.zip = open_zip(kind)
        path = target(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        for attempt in range(1, 6):
            try:
                data = local.zip.read(name)  # checks the CRC
                break
            except Exception as error:
                print(f"  {name}: {type(error).__name__} {str(error)[:100]}, reopening", flush=True)
                local.zip = open_zip(kind)
        else:
            raise SystemExit(f"cannot read {name}")
        part.write_bytes(data)
        part.replace(path)
        with lock:
            done[0] += size
            if int(done[0] / 2e9) != int((done[0] - size) / 2e9):
                rate = done[0] / (time.time() - done[1]) / 1e6
                print(f"{common.stamp()} {kind}: {done[0] / 1e9:.1f} of {total / 1e9:.1f} GB, {rate:.1f} MB/s", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, todo))
    print(f"{common.stamp()} {kind}: done", flush=True)


def get_whole(kind: str) -> None:
    """Download a whole archive (resumable, curl), extract the wanted members, delete the archive.
    For archives of many small members (maps), where one request per member is far slower."""
    import subprocess

    archive = ROOT / f"{kind}.zip"
    todo = [(n, s) for n, s in wanted(kind) if not (target(n).exists() and target(n).stat().st_size == s)]
    if os.environ.get("SPRING_REVERSE"):  # a second fetcher can work from the other end of the list
        todo.reverse()
    if not todo:
        print(f"{common.stamp()} {kind}: nothing to fetch", flush=True)
        return
    print(f"{common.stamp()} {kind}: whole archive for {len(todo)} members", flush=True)
    for attempt in range(1, 40):
        done = subprocess.run(["curl", "-sSL", "-A", AGENT, "--retry", "5", "-C", "-", "-o", str(archive),
                               URL.format(ARCHIVES[kind])]).returncode == 0
        if done:
            break
        time.sleep(min(120, 10 * attempt))
    with zipfile.ZipFile(archive) as z:
        for name, size in todo:
            path = target(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(z.read(name))
    archive.unlink()
    print(f"{common.stamp()} {kind}: done", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "list":
        list_members()
    else:
        list_members()
        for kind in sys.argv[2:]:
            get_whole(kind) if kind == "maps" else get(kind)

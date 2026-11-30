"""MPI Sintel (Butler et al., ECCV 2012), training split, final pass: frames, depth, cameras, forward
flow, occlusion and invalid masks. 23 scenes of 20 to 50 frames at 1024x436; all frames are used
(so "frames 1-50" is every frame here).

    python -m depthbench.datasets.sintel fetch      # members needed, by HTTP range, from the two official archives
    python -m depthbench.datasets.sintel check      # conventions: flow against depth + cameras on a static scene
    python -m depthbench.datasets.sintel clean      # the clean pass (set sintel-clean, the protocol's Sintel)

Files land in data/sintel/{final,depth,camdata_left,flow,occlusions,invalid}/<scene>/.
"""

from __future__ import annotations

import io
import sys
import zipfile
from functools import lru_cache

from depthbench import common

import numpy as np
from PIL import Image

ROOT = common.DATA / "sintel"
COMPLETE = "https://files.is.tue.mpg.de/sintel/MPI-Sintel-complete.zip"
DEPTH_ZIP = "https://files.is.tue.mpg.de/jwulff/sintel/MPI-Sintel-depth-training-20150305.zip"
TAG = 202021.25


def fetch():
    from depthbench.datasets.spring_fetch import HttpFile

    jobs = [
        (COMPLETE, ("training/final/", "training/flow/", "training/occlusions/", "training/invalid/")),
        (DEPTH_ZIP, ("training/depth/", "training/camdata_left/")),
    ]
    for url, prefixes in jobs:
        z = zipfile.ZipFile(io.BufferedReader(HttpFile(url), buffer_size=8 << 20))
        names = [i for i in z.infolist() if i.filename.startswith(prefixes) and not i.filename.endswith("/")]
        print(common.stamp(), url.rsplit("/", 1)[-1], len(names), "members", sum(i.compress_size for i in names) / 1e9, "GB", flush=True)
        for k, info in enumerate(names):
            out = ROOT / info.filename.split("/", 1)[1]
            if out.exists() and out.stat().st_size == info.file_size:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(out.suffix + ".part")
            tmp.write_bytes(z.read(info))
            tmp.replace(out)
            if k % 200 == 0:
                print(common.stamp(), k, info.filename, flush=True)
    print(common.stamp(), "done", flush=True)


CLEAN_TEST = ("alley_2", "bamboo_1", "market_5", "temple_2")  # the four scenes of the clean-pass test (fetch_clean)


def fetch_clean(scenes=CLEAN_TEST):
    """The clean pass (no motion blur, depth of field or fog). Depth Pro 2's Tables 4-5 used it, judging by a
    test on the four scenes of CLEAN_TEST: on the final pass our F1 was about half of the paper's. Set sintel-clean
    is the protocol's Sintel; set sintel (final pass) is kept as the condition with blur and fog."""
    from depthbench.datasets.spring_fetch import HttpFile

    z = zipfile.ZipFile(io.BufferedReader(HttpFile(COMPLETE), buffer_size=8 << 20))
    names = [i for i in z.infolist() if i.filename.startswith(tuple(f"training/clean/{s}/" for s in scenes))
             and not i.filename.endswith("/")]
    print(common.stamp(), len(names), "members", sum(i.compress_size for i in names) / 1e9, "GB", flush=True)
    for info in names:
        out = ROOT / info.filename.split("/", 1)[1]
        if out.exists() and out.stat().st_size == info.file_size:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".part")
        tmp.write_bytes(z.read(info))
        tmp.replace(out)
    print(common.stamp(), "done", flush=True)


def scenes() -> list[str]:
    return sorted(p.name for p in (ROOT / "final").iterdir() if p.is_dir())


def frame_paths(scene: str, render: str = "final"):
    return sorted((ROOT / render / scene).glob("frame_*.png"))


def _read_tagged(path, channels=1, dtype=np.float32):
    with open(path, "rb") as f:
        tag = np.frombuffer(f.read(4), np.float32)[0]
        assert abs(tag - TAG) < 1e-3, (path, tag)
        w, h = np.frombuffer(f.read(8), np.int32)
        data = np.frombuffer(f.read(), dtype)
    return data.reshape(h, w, channels) if channels > 1 else data.reshape(h, w)


NO_SURFACE = 1e10


def depth(scene: str, n: int) -> np.ndarray:
    return _read_tagged(ROOT / "depth" / scene / f"frame_{n:04d}.dpt").astype(np.float32)


def flow(scene: str, n: int) -> np.ndarray:
    return _read_tagged(ROOT / "flow" / scene / f"frame_{n:04d}.flo", channels=2)


def camera(scene: str, n: int):
    """Intrinsics M (3x3) and extrinsics N (3x4, world to camera) of the Sintel .cam format."""
    with open(ROOT / "camdata_left" / scene / f"frame_{n:04d}.cam", "rb") as f:
        tag = np.frombuffer(f.read(4), np.float32)[0]
        assert abs(tag - TAG) < 1e-3
        M = np.frombuffer(f.read(72), np.float64).reshape(3, 3)
        N = np.frombuffer(f.read(96), np.float64).reshape(3, 4)
    return M, N


@lru_cache(maxsize=32)
def intrinsics(scene: str) -> np.ndarray:
    return np.stack([camera(scene, int(p.stem.split("_")[1]))[0] for p in frame_paths(scene)]).astype(np.float32)


def masks(scene: str, n: int) -> dict[str, np.ndarray]:
    out = {}
    occ = ROOT / "occlusions" / scene / f"frame_{n:04d}.png"
    if occ.exists():
        out["occluded"] = np.asarray(Image.open(occ)) > 0  # pixels not visible in frame n + 1
    inv = ROOT / "invalid" / scene / f"frame_{n:04d}.png"
    if inv.exists():
        out["invalid"] = np.asarray(Image.open(inv)) > 0
    return out


def tracks(scene: str, starts=(1, 17, 33), last: int = 50, step: int = 8):
    """Point tracks by chaining the forward flow, as for Spring; a track ends at an occlusion, an
    invalid pixel or the image border."""
    from depthbench.datasets.spring import _bilinear

    count = len(frame_paths(scene))
    last = min(last, count)
    H, W = depth(scene, 1).shape
    out = []
    for s in starts:
        if s >= last:
            continue
        gy, gx = np.mgrid[step // 2 : H : step, step // 2 : W : step]
        x, y = gx.ravel().astype(np.float64), gy.ravel().astype(np.float64)
        alive = np.ones(x.shape, bool)
        xs, ys = [x.copy()], [y.copy()]
        for n in range(s, last):
            m = masks(scene, n)
            fl = flow(scene, n)
            xi = np.clip(np.round(x).astype(int), 0, W - 1)
            yi = np.clip(np.round(y).astype(int), 0, H - 1)
            if "occluded" in m:
                alive &= ~m["occluded"][yi, xi]
            if "invalid" in m:
                alive &= ~m["invalid"][yi, xi]
            d = _bilinear(fl, x, y)
            x, y = x + d[:, 0], y + d[:, 1]
            alive &= (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
            xs.append(np.where(alive, x, np.nan))
            ys.append(np.where(alive, y, np.nan))
        out.append((s, np.array(xs), np.array(ys)))
    return out


CACHE = ROOT / "cache"


def gt_sequence(scene: str, numbers: list[int], with_tracks: bool = True) -> dict:
    d = np.stack([depth(scene, n) for n in numbers])
    inv = np.stack([masks(scene, n).get("invalid", np.zeros(d.shape[1:], bool)) for n in numbers])
    # 1e11 is Sintel's "no surface" value (gaps in the geometry; market_2 and 3 frames of ambush_4): not a
    # depth. Left in, it would set the clipping range of the scored frame to 1e11 and break AbsRel.
    d[inv | (d >= NO_SURFACE)] = np.nan
    out = {"depth": d, "masks": {"sky": np.zeros(d.shape, bool)}, "first": numbers[0]}
    if with_tracks and numbers == list(range(numbers[0], numbers[-1] + 1)):
        CACHE.mkdir(parents=True, exist_ok=True)
        path = CACHE / f"{scene}.tracks-{numbers[0]}-{numbers[-1]}.npz"
        if path.exists():
            z = np.load(path)
            out["tracks"] = [(int(s), z[f"x{s}"], z[f"y{s}"]) for s in z["starts"]]
        else:
            tr = tracks(scene, starts=tuple(s for s in (1, 17, 33) if numbers[0] <= s < numbers[-1]), last=numbers[-1])
            np.savez(path, starts=np.array([s for s, _, _ in tr]), **{f"x{s}": x.astype(np.float32) for s, x, _ in tr},
                     **{f"y{s}": y.astype(np.float32) for s, _, y in tr})
            out["tracks"] = tr
    return out


def sequences(name: str = "sintel"):
    from depthbench import data

    out = []
    render = "clean" if name == "sintel-clean" else "final"
    for s in scenes():
        paths = frame_paths(s, render)[:50]
        out.append(data.Sequence(name, s, paths, intrinsics(s)[: len(paths)]))
    return out


def check(scene: str = "alley_2") -> None:
    d0, (M0, N0), (M1, N1) = depth(scene, 1), camera(scene, 1), camera(scene, 2)
    fl = flow(scene, 1)
    m = masks(scene, 1)
    H, W = d0.shape
    v, u = np.mgrid[0:H, 0:W]
    sel = ~m.get("occluded", np.zeros_like(d0, bool)) & ~m.get("invalid", np.zeros_like(d0, bool))
    z = d0[sel]
    X = np.stack([(u[sel] - M0[0, 2]) / M0[0, 0] * z, (v[sel] - M0[1, 2]) / M0[1, 1] * z, z])
    R0, t0, R1, t1 = N0[:, :3], N0[:, 3:], N1[:, :3], N1[:, 3:]
    Xw = R0.T @ (X - t0)
    Xc = R1 @ Xw + t1
    u2 = M1[0, 0] * Xc[0] / Xc[2] + M1[0, 2]
    v2 = M1[1, 1] * Xc[1] / Xc[2] + M1[1, 2]
    err = np.hypot(u2 - (u[sel] + fl[sel][:, 0]), v2 - (v[sel] + fl[sel][:, 1]))
    print(scene, "depth range", np.percentile(d0, [1, 50, 99]), "fx", M0[0, 0], "median reprojection error (all unoccluded pixels,"
          " moving ones included)", np.median(err), "share under 0.5 px", (err < 0.5).mean())


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch()
    elif sys.argv[1] == "check":
        check(*(sys.argv[2:3] or ["alley_2"]))
    elif sys.argv[1] == "clean":
        fetch_clean(scenes())

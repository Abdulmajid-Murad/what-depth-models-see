"""Real benchmarks with ground truth, from the evaluation archives the Marigold authors publish
(share.phys.ethz.ch/~pf/bingkedata/marigold/evaluation_dataset/), decoded as Marigold's loaders do
(repos/Marigold/src/dataset/*_dataset.py):

  nyu     NYUv2 labeled test split, 654 images 640x480; depth png / 1000 (m); valid 1e-3..10 m and the
          Eigen crop [45:471, 41:601]
  kitti   KITTI Eigen test with ground truth, 652 images (the split file's 45 rows without one dropped); benchmark crop to 352x1216 (bottom, centered);
          depth png / 256 (m); valid 1e-5..80 m and the Eigen mask
  diode   DIODE validation, indoor and outdoor, 771 images 1024x768; depth .npy (m) and the official
          validity mask; valid 0.6..350 m
  eth3d   ETH3D high-res training, 6048x4032 DSLR; depth float32 binary (inf invalid). The archive is 49 GB,
          so a fixed subset of 100 images (seed 0) is fetched member by member: `eth3d` is that subset

    python -m depthbench.datasets.bench fetch nyu kitti diode eth3d
    python -m depthbench.datasets.bench check nyu

Intrinsics (pixels of the given frames) for the metric tests with the true focal length:
  nyu: fx 518.8579, fy 519.4696, cx 325.5824, cy 253.7362 (the NYUv2 toolbox's color camera)
  kitti: fx per recording date from the KITTI raw calibration (P_rect_02), cx shifted by the crop
  diode: fx = fy = 886.81, cx 512, cy 384 (DIODE devkit)
  eth3d: none (the JPEGs are fisheye-distorted; evaluated at 1512x1008, ground truth every 4th sample)
These constants are recalled values: `check` prints what the archive itself holds, to confirm them.
"""

from __future__ import annotations

import json
import os
import sys
import tarfile
import time
import urllib.request

from depthbench import common

import numpy as np
from PIL import Image

BASE = "https://share.phys.ethz.ch/~pf/bingkedata/marigold/evaluation_dataset/"
ARCHIVES = {"nyu": "nyuv2/nyu_labeled_extracted.tar", "kitti": "kitti/kitti_eigen_split_test.tar",
            "diode": "diode/diode_val.tar", "eth3d": "eth3d/eth3d.tar"}
SPLITS = {"nyu": "data_split/nyu_depth/labeled/filename_list_test.txt",
          "kitti": "data_split/kitti_depth/eigen_test_files_with_gt.txt",
          "diode": "data_split/diode_depth/diode_val_all_filename_list.txt",
          "eth3d": "data_split/eth3d_depth/eth3d_filename_list.txt"}
ROOT = common.DATA / "bench"
AGENT = "range-reader"
KITTI_FX = {"2011_09_26": 721.5377, "2011_09_28": 707.0493, "2011_09_29": 718.3351, "2011_09_30": 707.0912, "2011_10_03": 718.856}
KITTI_CX = {"2011_09_26": 609.5593, "2011_09_28": 604.0814, "2011_09_29": 600.3891, "2011_09_30": 601.8873, "2011_10_03": 607.1928}
KITTI_CY = {"2011_09_26": 172.854, "2011_09_28": 180.5066, "2011_09_29": 181.5122, "2011_09_30": 183.1104, "2011_10_03": 185.2157}
ETH3D_COUNT = 100


def split(name):
    rows = (common.REPOS / "Marigold" / "data_split").parent.joinpath(SPLITS[name]).read_text().split("\n")
    return [r.split() for r in rows if r.strip()]


def _get(url, start, end):
    for attempt in range(1, 30):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": AGENT})
            with urllib.request.urlopen(req, timeout=300) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
        except Exception as error:
            print("  retry", attempt, type(error).__name__, flush=True)
        time.sleep(min(60, 3 * attempt))
    raise SystemExit("range reads keep failing")


def tar_index(url, cache):
    """Walk a remote tar by its 512-byte headers (one range read each); cached as JSON."""
    if cache.exists():
        return json.loads(cache.read_text())
    out, offset, longname = [], 0, None
    while True:
        h = _get(url, offset, offset + 511)
        if h == b"\0" * 512:
            break
        name = h[0:100].rstrip(b"\0").decode()
        size = int(h[124:136].rstrip(b"\0 ").decode() or "0", 8)
        kind = h[156:157]
        prefix = h[345:500].rstrip(b"\0").decode()
        if prefix:
            name = prefix + "/" + name
        data_at = offset + 512
        if kind == b"L":  # GNU long name: the data is the name of the next member
            longname = _get(url, data_at, data_at + size - 1).rstrip(b"\0").decode()
        elif kind in (b"0", b"\0"):
            out.append([longname or name, data_at, size])
            longname = None
        offset = data_at + (size + 511) // 512 * 512
        if len(out) % 500 == 0 and kind in (b"0", b"\0"):
            print(common.stamp(), "indexed", len(out), flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def fetch(name):
    url = BASE + ARCHIVES[name]
    folder = ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    if name != "eth3d":  # whole archive (resumable), then unpack
        import subprocess

        archive = ROOT / (name + ".tar")
        if not (folder / ".unpacked").exists():
            for attempt in range(1, 40):
                if subprocess.run(["curl", "-sSL", "-A", AGENT, "--retry", "5", "-C", "-", "-o", str(archive), url]).returncode == 0:
                    break
                time.sleep(min(120, 10 * attempt))
            with tarfile.open(archive) as t:
                t.extractall(folder, filter="data")
            (folder / ".unpacked").touch()
            archive.unlink()
        print(common.stamp(), name, "done", flush=True)
        return
    index = tar_index(url, ROOT / "eth3d.index.json")
    members = {m[0].lstrip("./"): m for m in index}
    rows = split("eth3d")
    pick = sorted(np.random.default_rng(0).choice(len(rows), ETH3D_COUNT, replace=False).tolist())
    wanted = [p for i in pick for p in rows[i]]
    wanted += [m for m in members if m.endswith((".txt",)) and "cameras" in m.lower()]
    for k, rel in enumerate(wanted):
        m = members.get(rel.lstrip("./"))
        if m is None:
            print("missing in archive:", rel, flush=True)
            continue
        out = folder / rel
        if out.exists() and out.stat().st_size == m[2]:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".part")
        tmp.write_bytes(_get(url, m[1], m[1] + m[2] - 1))
        tmp.replace(out)
        if k % 20 == 0:
            print(common.stamp(), "eth3d", k, "of", len(wanted), flush=True)
    (folder / "subset.json").write_text(json.dumps([rows[i] for i in pick]))
    print(common.stamp(), "eth3d done", flush=True)


# --- readers ------------------------------------------------------------------------------------

def rows(name):
    if name == "eth3d":
        return json.loads((ROOT / "eth3d" / "subset.json").read_text())
    if name == "kitti":  # the split lists 697 frames; 45 have no ground truth ("None"): 652 remain, the Eigen test set
        return [r for r in split(name) if len(r) > 1 and r[1] not in (None, "None")]
    return split(name)


def load(name, row):
    """(rgb uint8 HxWx3, depth float32 HxW with nan where invalid, K 3x3 or None)."""
    folder = ROOT / name
    if name == "nyu":
        rgb = np.asarray(Image.open(folder / row[0]).convert("RGB"))
        d = np.asarray(Image.open(folder / row[1])).astype(np.float32) / 1000.0
        valid = (d > 1e-3) & (d < 10.0)
        crop = np.zeros_like(valid)
        crop[45:471, 41:601] = True
        valid &= crop
        K = np.array([[518.8579, 0, 325.5824], [0, 519.4696, 253.7362], [0, 0, 1]], np.float32)
    elif name == "kitti":
        rgb = np.asarray(Image.open(folder / row[0]).convert("RGB"))
        d = np.asarray(Image.open(folder / row[1])).astype(np.float32) / 256.0
        H, W = d.shape
        top, left = H - 352, (W - 1216) // 2
        rgb, d = rgb[top : top + 352, left : left + 1216], d[top : top + 352, left : left + 1216]
        valid = (d > 1e-5) & (d < 80.0)
        h, w = d.shape  # Eigen mask (as Marigold's base dataset applies it)
        eig = np.zeros_like(valid)
        eig[int(0.3324324 * h) : int(0.91351351 * h), int(0.0359477 * w) : int(0.96405229 * w)] = True
        valid &= eig
        date = row[0].split("/")[0] if row[0].split("/")[0].startswith("20") else row[0].split("/")[1]
        date = date[:10]
        if len(row) > 2:  # the split file carries the focal length; it must agree with the table
            assert abs(float(row[2]) - KITTI_FX[date]) < 1e-3, (row, KITTI_FX[date])
        K = np.array([[KITTI_FX[date], 0, KITTI_CX[date] - left], [0, KITTI_FX[date], KITTI_CY[date] - top], [0, 0, 1]], np.float32)
    elif name == "diode":
        rgb = np.asarray(Image.open(folder / row[0]).convert("RGB"))
        d = np.load(folder / row[1]).squeeze().astype(np.float32)
        m = np.load(folder / row[2]).squeeze().astype(bool)
        valid = m & (d > 0.6) & (d < 350)
        K = np.array([[886.81, 0, 512], [0, 886.81, 384], [0, 0, 1]], np.float32)
    elif name == "eth3d":
        # a quarter of the resolution in each direction (1512x1008): the image by area averaging, the ground
        # truth by taking every 4th sample (no interpolation of depth). The JPEGs are fisheye-distorted
        # (COLMAP THIN_PRISM_FISHEYE, k1 about 0.2), so no pinhole intrinsics are given: K None.
        import cv2

        rgb = np.asarray(Image.open(folder / row[0]).convert("RGB"))
        rgb = cv2.resize(rgb, (1512, 1008), interpolation=cv2.INTER_AREA)
        d = np.frombuffer((folder / row[1]).read_bytes(), np.float32).reshape(4032, 6048)[::4, ::4].copy()
        valid = np.isfinite(d) & (d > 1e-5)
        K = None
    else:
        raise KeyError(name)
    d = np.where(valid, d, np.nan).astype(np.float32)
    return rgb, d, K


def sequences(name):
    """Each image is its own one-frame sequence; frames are written once as PNG under data/bench/<set>/rgb."""
    from depthbench import data

    base = name.removesuffix("-lite")
    rs = rows(base)
    picked = range(len(rs))
    if name.endswith("-lite"):  # 100 images of the full set, named by their index in it (the PNG cache is shared)
        picked = sorted(np.random.default_rng(0).choice(len(rs), min(100, len(rs)), replace=False).tolist())
    out = []
    for i in picked:
        row = rs[i]
        png = ROOT / base / "rgb" / f"{i:04d}.png"
        Kp = ROOT / base / "rgb" / f"{i:04d}.K.npy"
        if not png.exists():
            rgb, _, K = load(base, row)
            png.parent.mkdir(parents=True, exist_ok=True)
            # the camera first and each file under a temporary name, renamed when complete: another process
            # takes an existing PNG to mean both files are there, and must not read a half-written K
            if K is not None:
                tmp = Kp.with_name(f"{Kp.stem}.{os.getpid()}.tmp.npy")
                np.save(tmp, K)
                os.replace(tmp, Kp)
            tmp = png.with_name(f"{png.stem}.{os.getpid()}.tmp.png")
            Image.fromarray(rgb).save(tmp)
            os.replace(tmp, png)
        K = np.load(Kp)[None] if Kp.exists() else None
        out.append(data.Sequence(name, f"{i:04d}", [png], K, info={"row": row}))
    return out


def gt_sequence(name, seq):
    _, d, _ = load(name.removesuffix("-lite"), seq.info["row"])
    return {"depth": d[None], "masks": {"sky": np.zeros((1,) + d.shape, bool)}, "first": None}


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        for n in sys.argv[2:]:
            fetch(n)
    elif sys.argv[1] == "check":
        for n in sys.argv[2:]:
            r = rows(n)
            print(n, len(r), r[0])
            rgb, d, K = load(n, r[0])
            print(" rgb", rgb.shape, "depth valid", np.isfinite(d).mean(), "range", np.nanpercentile(d, [1, 50, 99]), "K", K)

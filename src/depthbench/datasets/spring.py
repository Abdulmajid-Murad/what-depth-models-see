"""Spring ground truth (Mehl et al., CVPR 2023; CC BY 4.0).

    python -m depthbench.datasets.spring check [SCENE]     # checks of the conventions (units, reprojection)

Readers for one frame of one training scene, at 1920x1080 (one ground-truth sample per pixel, the
top-left of each 2x2 block of the 4K ground truth, no averaging):
  depth(scene, n)       z in meters from disp1 (z = fx * B / d, B = 0.065 m); inf where d == 0 (sky)
  flow(scene, n)        forward flow n -> n+1 in pixels of the 1080p frame, (H, W, 2)
  maps(scene, n)        dict of boolean masks: sky, detail (the four 4K samples of the depth disagree),
                        static (rigid), matched (flow has a match in n+1), flow_detail
  extrinsics(scene)     (N, 4, 4) as stored (world-to-camera; checked by `check`)
  intrinsics(scene)     (N, 3, 3)
  tracks(scene, starts, last, step)   ground-truth point tracks by chaining the forward flow
"""

from __future__ import annotations

import sys
from functools import lru_cache

from depthbench import common  # noqa: F401

import h5py
import numpy as np
from PIL import Image

ROOT = common.DATA / "spring" / "train"
BASELINE = 0.065  # meters (Spring paper, Sec. 3; checked by `check` against the flow)
# Units of the stored maps relative to 1080p pixels. `check` on scene 0033 (camera moving
# 0.18 m per frame): with disparity and flow in 1080p pixels and world-to-camera extrinsics the static
# pixels reproject onto their flow with a median error of 0.006 px; any other reading gives 2 px or more.
DISP_UNIT = 1.0
FLOW_UNIT = 1.0


def _h5(path, key):
    with h5py.File(path, "r") as f:
        return f[key][()]


def disparity4k(scene: str, n: int) -> np.ndarray:
    return _h5(ROOT / scene / "disp1_left" / f"disp1_left_{n:04d}.dsp5", "disparity")


def flow4k(scene: str, n: int) -> np.ndarray:
    return _h5(ROOT / scene / "flow_FW_left" / f"flow_FW_left_{n:04d}.flo5", "flow")


@lru_cache(maxsize=64)
def intrinsics(scene: str) -> np.ndarray:
    rows = np.loadtxt(ROOT / scene / "cam_data" / "intrinsics.txt", ndmin=2)
    K = np.zeros((len(rows), 3, 3))
    K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], 1
    return K


@lru_cache(maxsize=64)
def extrinsics(scene: str) -> np.ndarray:
    return np.loadtxt(ROOT / scene / "cam_data" / "extrinsics.txt", ndmin=2).reshape(-1, 4, 4)


def depth(scene: str, n: int) -> np.ndarray:
    d = disparity4k(scene, n)[::2, ::2].astype(np.float64) * DISP_UNIT
    fx = intrinsics(scene)[n - 1, 0, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(d > 0, fx * BASELINE / d, np.where(d == 0, np.inf, np.nan))  # 0: sky; nan: no value
    return z.astype(np.float32)


def flow(scene: str, n: int) -> np.ndarray:
    return (flow4k(scene, n)[::2, ::2].astype(np.float32) * FLOW_UNIT)


def _png(path) -> np.ndarray:
    return np.asarray(Image.open(path))


def maps(scene: str, n: int) -> dict[str, np.ndarray]:
    root = ROOT / scene / "maps"
    out = {}

    def get(kind):
        p = root / kind / f"{kind}_{n:04d}.png"
        return _png(p) if p.exists() else None

    sky = get("skymap_left")
    if sky is not None:
        out["sky"] = (sky[::2, ::2] if sky.shape[0] == 2160 else sky) > 0
    detail = get("detailmap_disp1_left")
    if detail is not None:
        out["detail"] = detail > 0 if detail.shape[0] == 1080 else detail[::2, ::2] > 0
    rigid = get("rigidmap_FW_left")
    if rigid is not None:  # 1 marks pixels that move on their own (checked: 17 px reprojection error there)
        out["static"] = (rigid if rigid.shape[0] == 1080 else rigid[::2, ::2]) == 0
    match = get("matchmap_flow_FW_left")
    if match is not None:  # RGB; red marks pixels without a match in the next frame
        red = match[..., 0] if match.ndim == 3 else match
        out["matched"] = (red if red.shape[0] == 1080 else red[::2, ::2]) == 0
    fdetail = get("detailmap_flow_FW_left")
    if fdetail is not None:
        out["flow_detail"] = (fdetail if fdetail.shape[0] == 1080 else fdetail[::2, ::2]) > 0
    return out


def frame_count(scene: str) -> int:
    return len(list((ROOT / scene / "frame_left").glob("*.png")))


def _bilinear(field: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    H, W = field.shape[:2]
    x0 = np.clip(np.floor(x).astype(int), 0, W - 2)
    y0 = np.clip(np.floor(y).astype(int), 0, H - 2)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    f = field.reshape(H, W, -1)
    v = (f[y0, x0] * (1 - fx) * (1 - fy) + f[y0, x0 + 1] * fx * (1 - fy) + f[y0 + 1, x0] * (1 - fx) * fy
         + f[y0 + 1, x0 + 1] * fx * fy)
    return v


def tracks(scene: str, starts=(1, 17, 33), last: int = 50, step: int = 8):
    """Point tracks by chaining the forward flow (bilinear at subpixel positions), started on a grid of
    `step` px at each start frame. A track ends when its point is unmatched in the next frame (the
    flow's match map: occluded or leaving the frame), leaves the image, or lands on sky.
    Returns a list of (start, xs, ys) with xs, ys arrays (L, P) of positions for frames start..start+L-1
    (nan after a track ends)."""
    out = []
    H, W = 1080, 1920
    for s in starts:
        if s >= last:
            continue
        gy, gx = np.mgrid[step // 2 : H : step, step // 2 : W : step]
        x, y = gx.ravel().astype(np.float64), gy.ravel().astype(np.float64)
        alive = ~maps(scene, s).get("sky", np.zeros((H, W), bool))[gy.ravel(), gx.ravel()]
        xs, ys = [np.where(alive, x, np.nan)], [np.where(alive, y, np.nan)]
        for n in range(s, last):
            m = maps(scene, n)
            fl = flow(scene, n)
            xi = np.clip(np.round(x).astype(int), 0, W - 1)
            yi = np.clip(np.round(y).astype(int), 0, H - 1)
            matched = m["matched"][yi, xi] if "matched" in m else np.ones_like(alive)
            alive &= matched & np.isfinite(fl[yi, xi]).all(-1)
            d = _bilinear(fl, x, y)
            x, y = x + d[:, 0], y + d[:, 1]
            alive &= (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
            if n + 1 <= last:
                sky = maps(scene, n + 1).get("sky")
                if sky is not None:
                    alive &= ~sky[np.clip(np.round(y).astype(int), 0, H - 1), np.clip(np.round(x).astype(int), 0, W - 1)]
            xs.append(np.where(alive, x, np.nan))
            ys.append(np.where(alive, y, np.nan))
        out.append((s, np.array(xs), np.array(ys)))
    return out


def check(scene: str = "0004") -> None:
    """Conventions: compare the flow of static pixels with the motion predicted from depth and poses,
    for the candidate units of disparity (1080p or 4K pixels) and both readings of the extrinsics."""
    K = intrinsics(scene)
    E = extrinsics(scene)
    raw_d = disparity4k(scene, 1)
    raw_f = flow4k(scene, 1)
    print("disp4k", raw_d.shape, raw_d.dtype, "min", np.nanmin(raw_d), "max", np.nanmax(raw_d), "zeros", (raw_d == 0).mean(),
          "nan", np.isnan(raw_d).mean())
    print("flow4k", raw_f.shape, raw_f.dtype, "abs median", np.nanmedian(np.abs(raw_f)), "nan", np.isnan(raw_f).mean())
    m = maps(scene, 1)
    print({k: (v.shape, round(float(v.mean()), 3)) for k, v in m.items()})
    d = raw_d[::2, ::2].astype(np.float64)
    fl = raw_f[::2, ::2].astype(np.float64)
    H, W = d.shape
    v, u = np.mgrid[0:H, 0:W]
    rp = ROOT / scene / "maps" / "rigidmap_FW_left" / "rigidmap_FW_left_0001.png"
    rigid = np.asarray(Image.open(rp))[::2, ::2] > 0 if rp.exists() else np.zeros(raw_d[::2, ::2].shape, bool)
    sel = (d > 0) & m.get("matched", np.ones_like(d, bool)) & np.isfinite(fl).all(-1)
    rng = np.random.default_rng(0)
    idx = rng.choice(np.flatnonzero(sel), 20000, replace=False)
    uu, vv, dd, ff = u.ravel()[idx], v.ravel()[idx], d.ravel()[idx], fl.reshape(-1, 2)[idx]
    rr = rigid.ravel()[idx]
    print("sampled pixels with rigidmap == 1:", rr.sum())
    for disp_unit in (1.0, 0.5, 2.0):
        z = K[0, 0, 0] * BASELINE / (dd * disp_unit)
        X = np.stack([(uu - K[0, 0, 2]) / K[0, 0, 0] * z, (vv - K[0, 1, 2]) / K[0, 1, 1] * z, z, np.ones_like(z)], 0)
        for name, (A, B) in {"world-to-cam": (E[0], E[1]), "cam-to-world": (np.linalg.inv(E[0]), np.linalg.inv(E[1]))}.items():
            Xw = np.linalg.inv(A) @ X
            Xc = B @ Xw
            u2 = K[1, 0, 0] * Xc[0] / Xc[2] + K[1, 0, 2]
            v2 = K[1, 1, 1] * Xc[1] / Xc[2] + K[1, 1, 2]
            for flow_unit in (1.0, 0.5):
                err = np.hypot(u2 - (uu + ff[:, 0] * flow_unit), v2 - (vv + ff[:, 1] * flow_unit))
                print(f"disp x{disp_unit} {name:12s} flow x{flow_unit}: median reprojection error {np.median(err):.3f} px, "
                      f"90% {np.percentile(err, 90):.3f}; rigid=1 median {np.median(err[rr]) if rr.any() else np.nan:.3f}, "
                      f"rigid=0 median {np.median(err[~rr]):.3f}")
    z = depth(scene, 1)
    fin = np.isfinite(z)
    print("depth (current units): finite share", fin.mean(), "range", np.percentile(z[fin], [1, 50, 99]))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(*(sys.argv[2:3] or ["0004"]))


# --- ground truth for depthbench.evaluate ------------------------------------------------------------------
CACHE = common.DATA / "spring" / "cache"


def gt_sequence(scene: str, first: int = 1, last: int = 50, with_tracks: bool = True) -> dict:
    """Depth (T, 1080, 1920) float32 and masks (T, 1080, 1920) bool for frames first..last, plus the
    point tracks (cached in data/spring/cache/<scene>.tracks.npz)."""
    frames = range(first, last + 1)
    depth_stack = np.stack([depth(scene, n) for n in frames])
    ms = [maps(scene, n) for n in frames]
    masks = {k: np.stack([m[k] for m in ms]) for k in ("sky", "detail", "static") if all(k in m for m in ms)}
    out = {"depth": depth_stack, "masks": masks, "first": first, "K": intrinsics(scene)[first - 1 : last]}
    if with_tracks:
        out["tracks"] = cached_tracks(scene, first, last)
    return out


def cached_tracks(scene: str, first: int = 1, last: int = 50, step: int = 8):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{scene}.tracks-{first}-{last}-{step}.npz"
    starts = tuple(s for s in (1, 17, 33) if first <= s < last)
    if path.exists():
        z = np.load(path)
        return [(int(s), z[f"x{s}"], z[f"y{s}"]) for s in z["starts"]]
    tr = tracks(scene, starts=starts, last=last, step=step)
    np.savez(path, starts=np.array([s for s, _, _ in tr]), **{f"x{s}": x.astype(np.float32) for s, x, _ in tr},
             **{f"y{s}": y.astype(np.float32) for s, _, y in tr})
    return tr

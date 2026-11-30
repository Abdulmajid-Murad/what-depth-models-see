"""Score the predictions of one row on one set against its ground truth.

    python -m depthbench.evaluate SET KEY SETTING [--workers N]      # score what is there, then summarize
    python -m depthbench.evaluate --watch [--sets S ...] [--workers N] [--once]   # the evaluation daemon

Reads pred/<SET>/<KEY>/<SETTING>/*.npz (+ meta.json), writes
  results/<SET>/<KEY>/<SETTING>.json   per-sequence and pooled values, bootstrap intervals over sequences
  results/<SET>/<KEY>/<SETTING>.npz    per-frame arrays, and with --maps the aligned inverse depth and
                                       the signed log error at 384x216 for the agreement analysis
--prune deletes the prediction files afterwards except the first frame... (benchmarks are scored on the
fly and not kept), keeping meta.json.

Per frame (scope "frame"): accuracy under every alignment (raw only for metric rows); under the primary
alignment (affine-inv; affine-log for log-depth rows) also accuracy by region and by range, boundary
F1 (with precision and recall), flying pixels. Per sequence (scope "clip", video sets only): one
affine-inv fit for the whole sequence, accuracy under it, jitter along ground-truth tracks (pooled,
static and dynamic, per frame pair), the temporal spectrum of the track residual, and the wobble of the
per-frame fits around the clip fit.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import re
import time

from depthbench import common

import numpy as np

from depthbench import data
from depthbench.metrics import accuracy as acc_mod
from depthbench.metrics import align as al
from depthbench.metrics import boundary as bd
from depthbench.metrics import temporal as tp

LOG_ROWS = {"ppd", "marigold-v2"}  # rows that output log depth: primary alignment in log space
RANGES = [(0, 5), (5, 20), (20, 100), (100, np.inf)]
MAP_SIZE = (216, 384)


def primary_alignment(key: str, kind: str) -> str:
    """The alignment of the headline numbers: Depth Pro 2's protocol (F.3), scale and shift in inverse
    depth for every row, in log depth for rows that output log depth "following their evaluation
    protocols". Every row is also scored under every alignment. (A per-row choice by output space was
    tried and dropped: for DA3 Mono on Spring the better space flips between scenes, 0004:
    depth 0.91 vs inverse 0.61, 0020: depth 0.27 vs inverse 0.74, so it made rows less comparable.)"""
    if key in LOG_ROWS or kind == "affine-log":
        return "affine-log"
    return "affine-inv"


def frame_numbers(seq) -> list[int]:
    return [int(re.findall(r"(\d+)", p.stem)[-1]) for p in seq.paths]


def ground_truth(set_name: str, seq) -> dict:
    if set_name.startswith("spring"):
        from depthbench.datasets import spring

        numbers = frame_numbers(seq)
        contiguous = numbers == list(range(numbers[0], numbers[-1] + 1))
        if contiguous:
            gt = spring.gt_sequence(seq.name, numbers[0], numbers[-1], with_tracks=set_name != "spring-5")
        else:
            depth = np.stack([spring.depth(seq.name, n) for n in numbers])
            ms = [spring.maps(seq.name, n) for n in numbers]
            gt = {"depth": depth, "masks": {k: np.stack([m[k] for m in ms]) for k in ("sky", "detail", "static")}, "first": None}
        return gt
    if set_name in ("sintel", "sintel-clean"):
        from depthbench.datasets import sintel

        return sintel.gt_sequence(seq.name, frame_numbers(seq))
    if set_name.split("-")[0] in ("nyu", "kitti", "diode", "eth3d"):
        from depthbench.datasets import bench

        return bench.gt_sequence(set_name, seq)
    if set_name.startswith("flsea"):
        from depthbench.datasets import flsea

        return flsea.gt_sequence(set_name, seq)
    if set_name == "canyon":  # the post's clip (60 FLSea frames): depth/<frame>.npy beside frames/, NaN where none
        d = np.stack([np.load(p.parent.parent / "depth" / f"{p.stem}.npy") for p in seq.paths]).astype(np.float32)
        return {"depth": d, "masks": {"sky": np.zeros(d.shape, bool)}, "first": None}
    raise KeyError(set_name)


def resize_nearest(maps: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    T, h, w = maps.shape
    H, W = size
    if (h, w) == (H, W):
        return maps
    yi = np.minimum((np.arange(H) + 0.5) * h / H, h - 1).astype(int)
    xi = np.minimum((np.arange(W) + 0.5) * w / W, w - 1).astype(int)
    return maps[:, yi][:, :, xi]


def flying_pixels(pred: np.ndarray, gt: np.ndarray, edges: np.ndarray) -> float:
    """Among edge pixels, the share whose aligned depth lies between the near and far surface of the
    7x7 neighborhood in the ground truth, more than 5% from both."""
    from scipy.ndimage import maximum_filter, minimum_filter

    g = np.where(np.isfinite(gt), gt, np.nan)
    near = minimum_filter(np.nan_to_num(g, nan=np.inf), size=7)
    far = maximum_filter(np.nan_to_num(g, nan=-np.inf), size=7)
    far = np.where(np.isfinite(far), far, np.nanmax(g))  # sky counts as the farthest finite depth
    sel = edges & np.isfinite(near) & np.isfinite(far) & (far > near * 1.1) & np.isfinite(pred)
    if not sel.any():
        return np.nan
    p = pred[sel]
    return float(np.mean((p > near[sel] * 1.05) & (p < far[sel] / 1.05)))


class FrameGT:
    """Ground truth one frame at a time (Spring at 1080p is 0.4 GB per 50-frame sequence and per array);
    other sets are small and come as stacks from ground_truth()."""

    def __init__(self, set_name, seq):
        self.set_name, self.seq = set_name, seq
        self.numbers = frame_numbers(seq)
        self.spring = set_name.startswith("spring")
        if self.spring:
            from depthbench.datasets import spring

            self.mod = spring
            contiguous = self.numbers == list(range(self.numbers[0], self.numbers[-1] + 1)) and set_name != "spring-5"
            self.tracks = spring.cached_tracks(seq.name, self.numbers[0], self.numbers[-1]) if contiguous and len(self.numbers) > 1 else None
            self.first = self.numbers[0]
            self.H, self.W = 1080, 1920
        else:
            gt = ground_truth(set_name, seq)
            self.stack = gt
            self.tracks = gt.get("tracks")
            self.first = gt.get("first")
            self.H, self.W = gt["depth"].shape[1:]

    def frame(self, t):
        if self.spring:
            n = self.numbers[t]
            m = self.mod.maps(self.seq.name, n)
            return self.mod.depth(self.seq.name, n), {k: m[k] for k in ("sky", "detail", "static") if k in m}
        return self.stack["depth"][t], {k: v[t] for k, v in self.stack["masks"].items()}


ACC_SAMPLE = 300_000  # pixels per frame for the accuracy numbers (fixed seed); edges and F1 use every pixel
CLIP_SAMPLE = 20_000  # pixels per frame for the one fit per clip


def score_sequence(args):
    set_name, key, setting, seq, kind, want_maps = args
    t0 = time.time()
    folder = common.PRED / set_name / key / setting
    z = np.load(folder / f"{seq.name}.npz")
    Pn = z["depth"].astype(np.float32)
    covered_n = z["covered"].astype(np.float32) if "covered" in z.files else None
    gt = FrameGT(set_name, seq)
    T, H, W = Pn.shape[0], gt.H, gt.W
    assert T == len(gt.numbers), (T, len(gt.numbers))
    methods = ["affine-inv", "scale", "affine-depth", "affine-log"] + (["raw"] if kind == "metric" else [])
    primary = primary_alignment(key, kind)
    per = {f"{m}/{k}": [] for m in methods for k in acc_mod.NAMES}
    regions = ("static", "dynamic", "detail", "edge", "rest")
    per.update({f"region/{r}/{k}": [] for r in regions for k in ("absrel", "d105", "d125", "n")})
    per.update({f"range/{i}/{k}": [] for i in range(len(RANGES)) for k in ("absrel", "d125", "n")})
    per.update({k: [] for k in ("f1", "f1_p", "f1_r", "flying", "fit_a", "fit_b", "scale_ratio", "focal_ratio")})
    # predicted over true focal length (fx), for rows that predict a camera on sets with known intrinsics
    # (both in pixels of the given frame); NaN otherwise. Kept here because predictions are pruned.
    K_pred = z["intrinsics"].astype(np.float64) if "intrinsics" in z.files else None
    K_true = None if seq.K is None else np.asarray(seq.K, np.float64)
    small_inv, small_err, small_raw = [], [], []
    samples = []  # per frame: (p, g) at the accuracy sample, for the clip-aligned accuracy
    clip_p, clip_g = [], []
    track_points = {}  # (start, i) -> (p, g, static) at the track positions
    prof_sum, prof_n = np.zeros(2 * bd.PROFILE_RADIUS), 0  # edge profile (depthbench.metrics.boundary.edge_profile)
    for t in range(T):
        p = resize_nearest(Pn[t : t + 1], (H, W))[0]
        g, masks = gt.frame(t)
        sky = masks.get("sky", np.zeros((H, W), bool))
        v = np.isfinite(g) & (g > 0) & ~sky
        if covered_n is not None:  # a perturbation that shows only part of the frame (crop)
            v &= resize_nearest(covered_n[t : t + 1], (H, W))[0] > 0.5
        rng = np.random.default_rng(t)
        idx = np.flatnonzero(v.ravel())
        if len(idx) > ACC_SAMPLE:
            idx = np.sort(rng.choice(idx, ACC_SAMPLE, replace=False))
        ps, gs = p.ravel()[idx], g.ravel()[idx]
        ones = np.ones(len(idx), bool)
        for m in methods:
            f = al.fit(ps, gs, ones, m, seed=t)
            r = acc_mod.accuracy(al.apply(f, ps), gs, ones)
            for k in acc_mod.NAMES:
                per[f"{m}/{k}"].append(r[k])
            if m == primary:
                fit_p = f
        aligned = al.apply(fit_p, p)
        a_s = aligned.ravel()[idx]
        per["fit_a"].append(fit_p.a)
        per["fit_b"].append(fit_p.b)
        ok = np.isfinite(ps) & (ps > 0)
        per["scale_ratio"].append(float(np.median(ps[ok] / gs[ok])) if ok.any() else np.nan)
        # focal lengths as fractions of the width of the map they belong to: a row's intrinsics are in pixels
        # of its own output (VGGT: its 518-wide input), the true ones in pixels of the frame (focal_version 2;
        # version 1 divided pixels by pixels and was wrong for rows with smaller outputs)
        per["focal_ratio"].append(float((K_pred[t, 0, 0] / Pn.shape[2]) / (K_true[min(t, len(K_true) - 1), 0, 0] / W))
                                  if K_pred is not None and K_true is not None and K_pred.ndim == 3 and K_pred[t, 0, 0] > 0 else np.nan)
        edges = bd.edge_mask(np.where(np.isfinite(g), g, np.inf))
        static = masks.get("static", np.ones((H, W), bool)).ravel()[idx]
        detail = masks.get("detail", np.zeros((H, W), bool)).ravel()[idx]
        edge_s = edges.ravel()[idx]
        for name, sel in {"static": static, "dynamic": ~static, "detail": detail, "edge": edge_s, "rest": ~detail & ~edge_s}.items():
            r = acc_mod.accuracy(a_s, gs, sel)
            for k in ("absrel", "d105", "d125", "n"):
                per[f"region/{name}/{k}"].append(r[k])
        for i, (lo, hi) in enumerate(RANGES):
            r = acc_mod.accuracy(a_s, gs, (gs >= lo) & (gs < hi))
            for k in ("absrel", "d125", "n"):
                per[f"range/{i}/{k}"].append(r[k])
        gt_for_f1 = np.where(np.isfinite(g), g, np.inf)
        f1, prec, rec = bd.si_boundary_f1(np.nan_to_num(aligned, nan=np.inf), gt_for_f1, parts=True)
        per["f1"].append(f1)
        per["f1_p"].append(prec)
        per["f1_r"].append(rec)
        per["flying"].append(flying_pixels(aligned, g, edges & ~sky))
        e_sum, e_n = bd.edge_profile(aligned, g, v, seed=t)
        prof_sum += e_sum
        prof_n += e_n
        samples.append((ps, gs))
        ci = idx if len(idx) <= CLIP_SAMPLE else np.sort(rng.choice(idx, CLIP_SAMPLE, replace=False))
        clip_p.append(p.ravel()[ci])
        clip_g.append(g.ravel()[ci])
        if gt.tracks is not None:
            st_full = masks.get("static")
            for start, xs, ys in gt.tracks:
                i = t - (start - gt.first)
                if 0 <= i < len(xs):
                    okt = np.isfinite(xs[i])
                    xi = np.clip(np.round(np.nan_to_num(xs[i])).astype(int), 0, W - 1)
                    yi = np.clip(np.round(np.nan_to_num(ys[i])).astype(int), 0, H - 1)
                    pv, gv = p[yi, xi].astype(np.float64), g[yi, xi].astype(np.float64)
                    pv[~okt], gv[~okt] = np.nan, np.nan
                    stv = st_full[yi, xi] if st_full is not None else np.ones(len(xi), bool)
                    track_points[(start, i)] = (pv, gv, stv)
        if want_maps:
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = 1.0 / aligned
                # the error the accuracy numbers see: clipped to the range of the frame's sampled ground
                # truth, not positive -> nearest (depthbench.metrics.accuracy); maps version 2
                lo, hi = (float(gs.min()), float(gs.max())) if len(gs) else (np.nan, np.nan)
                clipped = np.clip(np.where(np.isnan(aligned) | (aligned <= 0), lo, aligned), lo, hi)
                err = np.log(clipped) - np.log(g)
                raw_inv = np.where(np.isfinite(p) & (p > 0), 1.0 / p, np.nan) if kind != "affine-depth" else p
            small_inv.append(resize_nearest(inv[None], MAP_SIZE)[0].astype(np.float16))
            small_raw.append(resize_nearest(raw_inv[None].astype(np.float32), MAP_SIZE)[0].astype(np.float32))
            e = resize_nearest(err[None], MAP_SIZE)[0]
            e[~resize_nearest(v[None].astype(np.uint8), MAP_SIZE)[0].astype(bool)] = np.nan
            small_err.append(e.astype(np.float16))
        del p, g, aligned, edges
    out = {"name": seq.name, "frames": T, "per_frame": per, "maps_version": 2 if want_maps else None,
           "profile": {"sum": prof_sum.tolist(), "n": int(prof_n)}, "focal_version": 2}
    if gt.tracks is not None and T > 1:
        cp, cg = np.concatenate(clip_p), np.concatenate(clip_g)
        f = al.fit(cp, cg, np.ones(len(cp), bool), primary, sample=400_000)
        clip_acc = [acc_mod.accuracy(al.apply(f, ps), gs, np.ones(len(ps), bool)) for ps, gs in samples]
        res, statics = [], {}
        for start, xs, ys in gt.tracks:
            L = sum(1 for (s, i) in track_points if s == start)
            if L == 0:
                continue
            r = np.full((L, xs.shape[1]), np.nan)
            st = np.ones((L, xs.shape[1]), bool)
            for i in range(L):
                pv, gv, stv = track_points[(start, i)]
                with np.errstate(divide="ignore", invalid="ignore"):
                    a = al.apply(f, pv.astype(np.float32)).astype(np.float64)
                    vv = np.log(a) - np.log(gv)
                vv[~(np.isfinite(a) & np.isfinite(gv) & (a > 0) & (gv > 0))] = np.nan
                r[i], st[i] = vv, stv
            res.append((start, r))
            statics[start] = st
        jit = tp.jitter(res, lambda start, i: statics[start][i])
        a_t = np.array(per["fit_a"])
        out["clip"] = {
            "fit": [f.a, f.b],
            "absrel": [c["absrel"] for c in clip_acc],
            "d125": [c["d125"] for c in clip_acc],
            "d105": [c["d105"] for c in clip_acc],
            "jitter": jit,
            "spectrum": tp.spectrum(res),
            "wobble_log_scale": float(np.nanstd(np.log(np.abs(a_t / f.a)))),
            "alignment": primary,
        }
    out["seconds"] = round(time.time() - t0, 1)
    if want_maps:
        out["maps"] = (np.stack(small_inv), np.stack(small_err), np.stack(small_raw))
    return out


def bootstrap(values: np.ndarray, weights: np.ndarray, draws: int = 1000, seed: int = 0) -> list[float]:
    """95% interval of the weighted mean over sequences, resampling sequences."""
    rng = np.random.default_rng(seed)
    n = len(values)
    if n < 2:
        return [np.nan, np.nan]
    idx = rng.integers(0, n, (draws, n))
    v, w = values[idx], weights[idx]
    means = (v * w).sum(1) / w.sum(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summarize(results: list[dict]) -> dict:
    keys = list(dict.fromkeys(k for r in results for k in r["per_frame"]))  # a key added later is NaN in older results

    def column(r, k):
        return np.asarray(r["per_frame"].get(k, np.full(r["frames"], np.nan)), float)

    pooled, ci, per_seq = {}, {}, {}
    for k in keys:
        if k.endswith("/n"):
            continue
        allv = np.concatenate([column(r, k) for r in results])
        pooled[k] = float(np.nanmean(allv)) if np.isfinite(allv).any() else None
        seqv = np.array([np.nanmean(column(r, k)) if np.isfinite(column(r, k)).any() else np.nan for r in results])
        per_seq[k] = seqv.tolist()
        w = np.array([r["frames"] for r in results], float)
        ok = np.isfinite(seqv)
        if k.split("/")[-1] in ("absrel", "d105", "d110", "d125", "f1", "rmse_log", "silog") or k in ("f1", "flying"):
            ci[k] = bootstrap(seqv[ok], w[ok]) if ok.sum() > 1 else None
    out = {"pooled": pooled, "ci95": ci, "per_sequence": per_seq, "sequences": [r["name"] for r in results],
           "frames": int(sum(r["frames"] for r in results))}
    out["focal_version"] = min((r.get("focal_version", 1) for r in results), default=1)
    profiles = [r.get("profile") for r in results]
    if results and all(p is not None for p in profiles):  # only when every sequence was scored with it
        n = sum(p["n"] for p in profiles)
        if n:
            mean = np.sum([p["sum"] for p in profiles], 0) / n
            out["profile"] = {"mean": mean.tolist(), "edges": int(n), **bd.profile_width(mean)}
    clips = [r for r in results if "clip" in r]
    if clips:
        s = np.array([c["clip"]["jitter"]["sum"] for c in clips])
        n = np.array([c["clip"]["jitter"]["n"] for c in clips], float)
        st = np.array([c["clip"]["jitter"]["static"] for c in clips])
        dy = np.array([c["clip"]["jitter"]["dynamic"] for c in clips])
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(clips), (1000, len(clips)))
        boot = s[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
        spec = np.array([c["clip"]["spectrum"] for c in clips], float)
        tm = np.array([c["clip"]["jitter"]["track_mean"] for c in clips], float)
        out["clip"] = {
            "jitter": float(s.sum() / max(n.sum(), 1)),
            "jitter_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "jitter_track_mean": float(tm[:, 0].sum() / max(tm[:, 1].sum(), 1)),
            "jitter_static": float(st[:, 0].sum() / max(st[:, 1].sum(), 1)),
            "jitter_dynamic": float(dy[:, 0].sum() / max(dy[:, 1].sum(), 1)),
            "jitter_per_sequence": (s / np.maximum(n, 1)).tolist(),
            "track_points": int(n.sum()),
            "absrel": float(np.nanmean(np.concatenate([c["clip"]["absrel"] for c in clips]))),
            "d125": float(np.nanmean(np.concatenate([c["clip"]["d125"] for c in clips]))),
            "spectrum": np.nanmean(spec, 0).tolist(),
            "wobble_log_scale": float(np.nanmean([c["clip"]["wobble_log_scale"] for c in clips if c["clip"]["wobble_log_scale"] is not None])) if clips[0]["clip"]["wobble_log_scale"] is not None else None,
        }
    return out


def seq_dir(set_name, key, setting):
    return common.RESULTS / set_name / key / f"{setting}.seq"


def score_and_store(job):
    """Score one sequence, store its result as a pickle, and (with prune) delete the prediction file,
    keeping the first DEBUG_FRAMES frames of the set's first sequence for debugging."""
    import pickle

    set_name, key, setting, seq, kind, want_maps, prune, first_seq = job
    r = score_sequence((set_name, key, setting, seq, kind, want_maps))
    out = seq_dir(set_name, key, setting)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{seq.name}.pkl.tmp"
    tmp.write_bytes(pickle.dumps(r))
    tmp.replace(out / f"{seq.name}.pkl")
    if prune:
        path = common.PRED / set_name / key / setting / f"{seq.name}.npz"
        if seq.name == first_seq:
            z = dict(np.load(path))
            keep = {k: (v[:DEBUG_FRAMES] if v.ndim >= 3 else v) for k, v in z.items()}
            np.savez(path.with_name(f"{seq.name}.debug.npz"), **keep)
        path.unlink()
    return seq.name, r["seconds"]


DEBUG_FRAMES = 20


def write_summary(set_name, key, setting):
    import pickle

    folder = common.PRED / set_name / key / setting
    meta = common.read_json(folder / "meta.json")
    names = [s.name for s in data.sequences(set_name)]
    results = [pickle.loads((seq_dir(set_name, key, setting) / f"{n}.pkl").read_bytes()) for n in names
               if (seq_dir(set_name, key, setting) / f"{n}.pkl").exists()]
    out = summarize(results)
    out.update(key=key, set=set_name, setting=setting, kind=meta.get("kind_seen"), primary=primary_alignment(key, meta.get("kind_seen") or ""),
               complete=len(results) == len(names), sequences_expected=len(names),
               meta={k: meta.get(k) for k in ("precision", "repo_commit", "options", "folder", "known_k")},
               seconds_per_frame=float(np.mean([v["seconds_per_frame"] for v in meta["sequences"].values()])),
               peak_gpu_gb=float(max(v["peak_gpu_gb"] or 0 for v in meta["sequences"].values())),
               evaluated=common.stamp(), eval_seconds=round(sum(r["seconds"] for r in results), 1))
    with_maps = [r for r in results if "maps" in r]
    if with_maps:  # 1: error maps from the unclipped alignment; depthbench.report.agree needs 2
        out["maps_version"] = min(r.get("maps_version") or 1 for r in with_maps)
    res_dir = common.RESULTS / set_name / key
    res_dir.mkdir(parents=True, exist_ok=True)
    common.write_json(res_dir / f"{setting}.json", out)
    arrays = {}
    for r in results:
        for k, v in r["per_frame"].items():
            arrays[f"{r['name']}|{k}"] = np.asarray(v, np.float32)
        if "clip" in r:
            pairs = r["clip"]["jitter"]["pairs"]
            arrays[f"{r['name']}|jitter_pairs"] = np.array([[k, s, n] for k, (s, n) in pairs.items()], np.float64)
        if "maps" in r:
            arrays[f"{r['name']}|inv"], arrays[f"{r['name']}|err"], arrays[f"{r['name']}|raw"] = r["maps"]
    np.savez(res_dir / f"{setting}.npz", **arrays)
    p = out["pooled"]
    line = (f"{common.stamp()} {set_name} {key} {setting}: {len(results)}/{len(names)} sequences, frames {out['frames']}, "
            f"absrel {p.get('affine-inv/absrel'):.4f} d125 {p.get('affine-inv/d125'):.4f} d105 {p.get('affine-inv/d105'):.4f} "
            f"F1 {p.get('f1'):.4f}" + (f" jitter {out['clip']['jitter']:.4f}" if "clip" in out else ""))
    print(line, flush=True)
    common.LOGS.mkdir(parents=True, exist_ok=True)
    with open(common.LOGS / "results.log", "a") as f:
        f.write(line + "\n")
    return out


MAPS_SETS = ("spring-sweep", "spring-50")  # sets whose small aligned maps are kept for the agreement analysis
BIG_SETS = ("spring-50", "spring-sweep", "spring-5", "spring-stride-1", "spring-stride-2", "spring-stride-4", "spring-stride-7", "sintel", "sintel-clean", "nyu", "kitti", "diode", "eth3d", "flsea-500", "flsea-heldout")  # pruned after scoring


def gt_ready(set_name: str, seq) -> bool:
    """The ground truth a sequence needs is on disk (Spring's flow for the tracks, Sintel's depth...)."""
    if set_name.startswith("spring"):
        from depthbench.datasets import spring

        numbers = frame_numbers(seq)
        contiguous = numbers == list(range(numbers[0], numbers[-1] + 1)) and set_name != "spring-5"
        maps_ok = all((spring.ROOT / seq.name / "maps" / "skymap_left" / f"skymap_left_{n:04d}.png").exists() for n in numbers)
        if not contiguous:
            return maps_ok
        cached = spring.CACHE / f"{seq.name}.tracks-{numbers[0]}-{numbers[-1]}-8.npz"
        flows = all((spring.ROOT / seq.name / "flow_FW_left" / f"flow_FW_left_{n:04d}.flo5").exists() for n in numbers[:-1])
        return maps_ok and (cached.exists() or flows)
    if set_name in ("sintel", "sintel-clean"):
        from depthbench.datasets import sintel

        return all((sintel.ROOT / "depth" / seq.name / p.name.replace(".png", ".dpt")).exists() for p in seq.paths)
    return True


def pending(set_filter=None):
    """(set, key, setting, sequence) whose prediction exists and has no stored result yet; and the rows
    whose summary is missing or older than their newest sequence result."""
    jobs, rows = [], []
    for set_dir in sorted(common.PRED.iterdir()):
        set_name = set_dir.name
        if set_name.startswith(("wreck", "winch")) or (set_filter and set_name not in set_filter):  # clips without truth
            continue
        try:
            seqs = data.sequences(set_name)
        except Exception:
            continue
        for key_dir in sorted(set_dir.iterdir()):
            for setting_dir in sorted(key_dir.iterdir()):
                if not (setting_dir / "meta.json").exists():
                    continue
                meta = common.read_json(setting_dir / "meta.json")
                sd = seq_dir(set_name, key_dir.name, setting_dir.name)
                for s in seqs:
                    npz = setting_dir / f"{s.name}.npz"
                    if (npz.exists() and s.name in meta.get("sequences", {}) and not (sd / f"{s.name}.pkl").exists()
                            and gt_ready(set_name, s)):
                        jobs.append((set_name, key_dir.name, setting_dir.name, s, seqs[0].name))
                if sd.exists():
                    done = list(sd.glob("*.pkl"))
                    summary = common.RESULTS / set_name / key_dir.name / f"{setting_dir.name}.json"
                    if done and (not summary.exists() or summary.stat().st_mtime < max(p.stat().st_mtime for p in done)):
                        rows.append((set_name, key_dir.name, setting_dir.name, len(done), len(seqs)))
    return jobs, rows


def watch(workers: int, sets=None, once=False):
    """Score new predictions as they appear (pool of `workers`), prune big sets, summarize rows."""
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, maxtasksperchild=2) as pool:
        running = {}
        while True:
            jobs, rows = pending(sets)
            for set_name, key, setting, seq, first in jobs:
                tag = (set_name, key, setting, seq.name)
                if tag in running:
                    continue
                kind = str(np.load(common.PRED / set_name / key / setting / f"{seq.name}.npz")["kind"])
                meta_path = common.PRED / set_name / key / setting / "meta.json"
                meta = common.read_json(meta_path)
                if meta.get("kind_seen") != kind:
                    meta["kind_seen"] = kind
                    common.write_json(meta_path, meta)
                job = (set_name, key, setting, seq, kind, set_name in MAPS_SETS, set_name in BIG_SETS, first)
                running[tag] = pool.apply_async(score_and_store, (job,))
            for tag, res in list(running.items()):
                if res.ready():
                    try:
                        res.get()
                    except Exception as error:
                        print(common.stamp(), "FAILED", tag, type(error).__name__, error, flush=True)
                        common.LOGS.mkdir(parents=True, exist_ok=True)
                        with open(common.LOGS / "results.log", "a") as f:
                            f.write(f"{common.stamp()} EVAL FAILED {tag}: {type(error).__name__} {error}\n")
                    del running[tag]
            if not running:
                for set_name, key, setting, done, expected in rows:
                    try:
                        write_summary(set_name, key, setting)
                    except Exception as error:
                        print(common.stamp(), "summary failed", set_name, key, setting, error, flush=True)
                if once and not pending(sets)[0]:
                    return
            time.sleep(20)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("set", nargs="?")
    parser.add_argument("key", nargs="?")
    parser.add_argument("setting", nargs="?")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--watch", action="store_true", help="score whatever appears, until stopped")
    parser.add_argument("--once", action="store_true", help="with --watch: stop when nothing is left")
    parser.add_argument("--sets", nargs="*")
    parser.add_argument("--summary", action="store_true", help="only rewrite the summary of SET KEY SETTING")
    args = parser.parse_args()
    if args.watch:
        watch(args.workers, args.sets, args.once)
    elif args.summary:
        write_summary(args.set, args.key, args.setting)
    else:
        jobs, _ = pending([args.set])
        jobs = [j for j in jobs if j[1] == args.key and j[2] == args.setting]
        with mp.get_context("fork").Pool(args.workers, maxtasksperchild=2) as pool:
            for name, seconds in pool.imap_unordered(score_and_store, [
                    (s, k, st, seq, str(np.load(common.PRED / s / k / st / f"{seq.name}.npz")["kind"]),
                     s in MAPS_SETS, s in BIG_SETS, first) for s, k, st, seq, first in jobs]):
                print(common.stamp(), "scored", name, seconds, flush=True)
        meta_path = common.PRED / args.set / args.key / args.setting / "meta.json"
        meta = common.read_json(meta_path)
        kinds = {str(np.load(p)["kind"]) for p in (common.PRED / args.set / args.key / args.setting).glob("*.npz")}
        if kinds:
            meta["kind_seen"] = kinds.pop()
            common.write_json(meta_path, meta)
        write_summary(args.set, args.key, args.setting)


if __name__ == "__main__":
    main()

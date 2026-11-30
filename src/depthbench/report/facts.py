"""Every number the post quotes, from result files only.

    python -m depthbench.report.facts table SET          # one line per row: accuracy, sharpness, stability, scale, cost
    python -m depthbench.report.facts repro              # our Spring/Sintel numbers against Depth Pro 2's Table 4/5
    python -m depthbench.report.facts align SET          # how much of the ranking is the alignment protocol
    python -m depthbench.report.facts camera SET         # metric scale and focal error of the rows that predict them
    python -m depthbench.report.facts edges SET          # edge width in frame pixels and in each row's own output pixels
    python -m depthbench.report.facts compare SET METRIC # rows in order, neighbors paired with bootstrap intervals (absrel, d125, f1, jitter)
    python -m depthbench.report.facts sizes SET          # Depth Pro 2 S, B, L, H+: each size against the next, paired, per mode and metric
    python -m depthbench.report.facts ranks [METRIC]     # the rank-datasets chart: each row on every set, on the images all rows ran on
    python -m depthbench.report.facts post-table         # the post's table of all rows (Markdown)

--post (align, compare): only the rows the post introduces (POST_ROWS), as its accuracy charts show them.

Rows trained on a set are marked "(seen)" and left out of ranks (SEEN). Means over a
set weigh every frame equally, as the charts' dots do (depthbench.evaluate pools frames); paired comparisons weigh each
sequence by its frames (Spring's scenes have 13 to 50).
"""

from __future__ import annotations

import json
import sys

from depthbench import common

import numpy as np

SEEN = {  # rows that saw the evaluation set in training (the training sets their papers list; pi3x below)
    "spring-50": {"da3-mono-l", "da3-metric-l", "da3-l", "da3-g", "mapanything", "foundationgeo", "flashdepth", "pi4", "pi3x"},
    "spring-sweep": {"da3-mono-l", "da3-metric-l", "da3-l", "da3-g", "mapanything", "foundationgeo", "flashdepth", "pi4", "pi3x"},
}  # pi4: arXiv 2611.23144, Table 1 lists Spring among its training sets
# pi3x: inferred, not stated (its training data is not published). Its meters with no fit are within 1.25x for 96%
# of Spring's pixels, the same as after a fit, where zero-shot metric rows have 21 to 45% and pi4 87 to 93%: Spring is
# a rendered film whose scale a model cannot know without having seen it (the same sign as MapAnything's). On Sintel
# its unfitted meters are ordinary.
LABELS = {
    "dav2-l": "Depth Anything V2 L", "dav2-s": "Depth Anything V2 S", "da3-mono-l": "DA3 Mono L", "da3-metric-l": "DA3 Metric L",
    "depthpro": "Depth Pro", "unidepth-v2-l": "UniDepth V2 L", "moge2-l": "MoGe-2 L", "moge3-l": "MoGe-3 L",
    "dp2-s": "Depth Pro 2 S", "dp2-b": "Depth Pro 2 B", "dp2-l": "Depth Pro 2 L", "dp2-h": "Depth Pro 2 H+",
    "marigold": "Marigold v1.1", "vda-l": "Video Depth Anything L", "vggt": "VGGT", "vggt-omega-416": "VGGT-Ω",
    "vggt-omega": "VGGT-Ω (512)", "da3-l": "DA3 L", "da3-g": "DA3 G", "pi3x": "π³X", "mapanything": "MapAnything",
    "dvd": "DVD", "ppd": "Pixel-Perfect Depth", "lotus": "Lotus", "metric3d-v2-l": "Metric3D v2 L", "dpt-large": "DPT-Large",
    "marigold-v2": "Marigold V2", "lotus-2": "Lotus-2", "iris-z-small": "Iris-Z small", "depthcrafter": "DepthCrafter", "pi4": "π⁴",
    "distill-any-depth-l": "Distill-Any-Depth L",
}  # fmt: skip
# The rows the post introduces: its models table (18 models) and Depth Pro 2's other sizes. Its accuracy
# charts and the numbers in "How accurate" use only these; the other rows that ran (Depth Anything V2 S, DPT-Large,
# Distill-Any-Depth, Lotus, Pixel-Perfect Depth, DA3 G, VGGT-Ω 512) stay in results/ and in the other charts.
# π³X ran too but is left out of the post: it most likely trained on Spring (see SEEN).
POST_ROWS = frozenset({
    "dav2-l", "da3-mono-l", "depthpro", "unidepth-v2-l", "moge2-l", "moge3-l", "da3-metric-l", "dp2-s", "dp2-b", "dp2-l",
    "dp2-h", "marigold", "marigold-v2", "lotus-2", "iris-z-small", "vda-l", "depthcrafter", "vggt", "vggt-omega-416", "da3-l",
    "pi4",
})  # fmt: skip
SHORT_LABEL = lambda key: LABELS.get(key, key).replace(" L", "").replace("Depth Anything V2", "DAv2")  # noqa: E731
RANK_SETS = [("spring-50", "Spring"), ("flsea-500", "FLSea"), ("nyu", "NYUv2"), ("kitti", "KITTI"), ("diode", "DIODE"), ("eth3d", "ETH3D")]

# Depth Pro 2 paper, Tables 4 and 5: boundary F1 % image / video on Spring, jitter x100 Sintel / Spring.
REFERENCE = {  # Depth Pro 2, Tables 4-5: F1 % Spring image, video; jitter x100 Sintel, Spring; F1 % Sintel image, video
    "depthpro": (12.7, 12.7, 11.26, 8.99, 36.3, 36.3), "moge2-l": (8.4, 8.4, 6.48, 3.75, 32.2, 32.2),
    "moge3-l": (None, None, None, None, None, None), "unidepth-v2-l": (7.0, 7.0, 5.31, 3.53, 34.3, 34.3),
    "vggt": (4.6, 4.7, 2.61, 1.02, 12.3, 12.2), "vggt-omega-416": (4.7, 4.9, 2.36, 0.99, 10.8, 10.8),
    "vda-l": (None, 9.1, 2.55, 0.88, None, 23.9), "dp2-h": (16.3, 16.8, 1.39, 0.86, 40.2, 43.4),
}
SINTEL = "sintel-clean"  # the protocol's Sintel (clean pass: depthbench.datasets.sintel.fetch_clean); "sintel" is the final pass


def load(set_name, key, setting):
    path = common.RESULTS / set_name / key / f"{setting}.json"
    return json.loads(path.read_text()) if path.exists() else None


def rows_of(set_name):
    out = []
    for d in sorted((common.RESULTS / set_name).glob("*/*.json")):
        r = json.loads(d.read_text())
        out.append(r)
    return out


def table(set_name):
    print(f"{set_name}: AbsRel, d<1.25, d<1.05 after a per-frame fit in the row's own space (column 'fit'); "
          f"boundary F1 (%); jitter x100 (one fit per sequence); median pred/gt scale; s/frame; peak GB")
    for r in rows_of(set_name):
        p = r["pooled"]
        m = r.get("primary", "affine-inv")
        seen = " (seen)" if r["key"] in SEEN.get(set_name, set()) else ""
        j = r.get("clip", {}).get("jitter")
        print(f"  {LABELS.get(r['key'], r['key']) + seen:30s} {r['setting']:10s} {m.replace('affine-', ''):5s} "
              f"{p[m + '/absrel']:.4f} {p[m + '/d125']:.3f} {p[m + '/d105']:.3f}  F1 {100 * p['f1']:5.1f}  "
              f"jit {'' if j is None else f'{100 * j:6.2f}'}  scale {p.get('scale_ratio', float('nan')):7.3f}  "
              f"{r['seconds_per_frame']:.2f} s {r['peak_gpu_gb']:.1f} GB  {r['frames']} fr{'' if r.get('complete', True) else ' INCOMPLETE'}")


def repro():
    print("Reproduction check (§7.13): ours (paper) against Depth Pro 2's Tables 4-5: F1 % on Spring and Sintel "
          f"({SINTEL}), image / video; jitter x100 on Sintel and Spring (video setting, else image). "
          "Sintel final pass in brackets.")
    for key, (f1i, f1v, js, jsp, sf1i, sf1v) in REFERENCE.items():
        ours = {}
        for set_name in ("spring-50", SINTEL, "sintel"):
            for setting in ("image", "video"):
                r = load(set_name, key, setting)
                if r:
                    ours[set_name, setting] = r
        if not ours:
            continue

        def f1(set_name, setting):
            r = ours.get((set_name, setting))
            return None if r is None else 100 * r["pooled"]["f1"]

        def jit(set_name):
            r = ours.get((set_name, "video")) or ours.get((set_name, "image"))
            return None if r is None or "clip" not in r else 100 * r["clip"]["jitter"]

        fmt = lambda x: "  -  " if x is None else f"{x:5.2f}"  # noqa: E731
        fin = lambda x: "" if x is None else f" [{x:5.2f}]"  # noqa: E731
        print(f"  {LABELS[key]:22s} Spring F1 {fmt(f1('spring-50', 'image'))} ({fmt(f1i)}) / {fmt(f1('spring-50', 'video'))} ({fmt(f1v)})   "
              f"Sintel F1 {fmt(f1(SINTEL, 'image'))} ({fmt(sf1i)}){fin(f1('sintel', 'image'))} / {fmt(f1(SINTEL, 'video'))} ({fmt(sf1v)}){fin(f1('sintel', 'video'))}   "
              f"jitter Sintel {fmt(jit(SINTEL))} ({fmt(js)}){fin(jit('sintel'))}  Spring {fmt(jit('spring-50'))} ({fmt(jsp)})")


def align(set_name, post=False):
    from scipy.stats import spearmanr

    rows = [r for r in rows_of(set_name) if r["key"] not in SEEN.get(set_name, set()) and "+" not in r["setting"]
            and (not post or r["key"] in POST_ROWS)]
    methods = ["affine-inv", "scale", "affine-depth", "affine-log"]
    names = [f"{r['key']}/{r['setting']}" for r in rows]
    vals = {m: np.array([r["pooled"][f"{m}/absrel"] for r in rows]) for m in methods}
    ranks = {m: np.argsort(np.argsort(vals[m])) for m in methods}
    print(f"{set_name}: {len(rows)} zero-shot rows; Spearman correlation of the AbsRel order between alignments")
    for i, a in enumerate(methods):
        for b in methods[i + 1 :]:
            rho = spearmanr(vals[a], vals[b]).correlation
            change = np.abs(ranks[a] - ranks[b])
            k = int(np.argmax(change))
            print(f"  {a:12s} vs {b:12s} rho {rho:.2f}; largest rank change {change[k]} ({names[k]})")


def focal_ratios(r):
    """Per-sequence predicted over true focal length, each as a fraction of the width of its own map.
    Results scored before focal_version 2 divided pixels by pixels, which is wrong for rows whose output
    is smaller than the frame (VGGT): corrected here with the run's frame and output widths (meta.json)."""
    vals = np.array([np.nan if v is None else v for v in r.get("per_sequence", {}).get("focal_ratio") or []], float)
    if not len(vals) or r.get("focal_version", 1) >= 2:
        return vals
    meta = json.loads((common.PRED / r["set"] / r["key"] / r["setting"] / "meta.json").read_text())["sequences"]
    fix = np.array([meta[s]["frame_size"][1] / meta[s]["output_size"][1] for s in r["sequences"]])
    return vals * fix


def scale_ratios(r):
    """Per-sequence median of the raw prediction over the truth (meters over meters for metric rows)."""
    return np.array([np.nan if v is None else v for v in r.get("per_sequence", {}).get("scale_ratio") or []], float)


def camera(set_name):
    """Metric scale (median pred/gt, its middle half over sequences) and focal error for every row
    that predicts a camera."""
    print(f"{set_name}: scale = median over sequences of the per-frame median of raw prediction / truth (middle half); "
          f"focal = predicted / true focal length, as fractions of each map's width")
    for r in rows_of(set_name):
        sr, fr = scale_ratios(r), focal_ratios(r)
        def q(v):
            v = v[np.isfinite(v)]
            return "   -   " if not len(v) else f"{np.median(v):6.3f} ({np.percentile(v, 25):.3f}-{np.percentile(v, 75):.3f}, n {len(v)})"
        metric = r["kind"] == "metric"
        print(f"  {LABELS.get(r['key'], r['key']):24s} {r['setting']:10s} {r['kind']:16s} "
              f"scale {q(sr) if metric else '  (not metric)  '}  focal {q(fr)}")


def edges(set_name):
    """The 10-90% width of each row's mean profile across true occlusion edges, in frame pixels, and in
    the row's own output pixels where its map is smaller than the frame (rows that resize their output to
    the frame inside their own code show "-"), with boundary F1."""
    print(f"{set_name}: edge width = 10%-90% rise of the mean profile across true depth edges (pixels); "
          f"own = the same in the row's output pixels (output width / frame width)")
    out = []
    for r in rows_of(set_name):
        prof = r.get("profile") or {}
        w = prof.get("width_10_90")
        if w is None:
            continue
        meta_path = common.PRED / set_name / r["key"] / r["setting"] / "meta.json"
        own = None
        if meta_path.exists():
            seqs = json.loads(meta_path.read_text()).get("sequences", {})
            first = next(iter(seqs.values()), {})
            if first.get("output_size") and first.get("frame_size") and first["output_size"][1] < first["frame_size"][1]:
                own = w * first["output_size"][1] / first["frame_size"][1]
                ow = first["output_size"][1]
        f1 = r["pooled"].get("f1")
        out.append((w, f"  {LABELS.get(r['key'], r['key']):24s} {r['setting']:10s} width {w:5.2f} px   "
                       + (f"own {own:4.2f} px (output {ow} wide)" if own else "own   -              ")
                       + (f"   F1 {100 * f1:4.1f}" if f1 is not None else "") + (f"   edges {prof.get('edges')}" if prof.get("edges") else "")
                       + ("" if r.get("complete", True) else "   INCOMPLETE")))
    for _, line in sorted(out):
        print(line)


def per_scene(r, metric):
    """{sequence: value}: metric "absrel", "d125", "d105" (the row's primary alignment), "f1", or "jitter"
    (per-sequence jitter, one fit per sequence)."""
    if metric == "jitter":
        vals = r.get("clip", {}).get("jitter_per_sequence")
    else:
        key = metric if metric in ("f1",) else f"{r.get('primary', 'affine-inv')}/{metric}"
        vals = r.get("per_sequence", {}).get(key)
    if vals is None or len(vals) != len(r["sequences"]):
        return {}
    return {s: float(v) for s, v in zip(r["sequences"], vals) if v is not None and np.isfinite(v)}


def frames_per_sequence(r):
    """{sequence: frames} from the run's meta.json: the weights that make a mean over sequences equal the mean
    over frames the charts show. Empty if unknown (then every sequence weighs 1)."""
    path = common.PRED / r["set"] / r["key"] / r["setting"] / "meta.json"
    if not path.exists():
        return {}
    seqs = json.loads(path.read_text()).get("sequences", {})
    return {s: seqs[s]["frames"] for s in r["sequences"] if s in seqs and seqs[s].get("frames")}


def weights_for(r, metric):
    """The weights that make a mean over sequences equal the pooled value the charts show: frames for the
    per-frame measures, track points for jitter (pooled over every track and frame pair; the counts are in
    results/<set>/<key>/<setting>.npz as <seq>|jitter_pairs)."""
    if metric != "jitter":
        return frames_per_sequence(r)
    path = common.RESULTS / r["set"] / r["key"] / f"{r['setting']}.npz"
    if not path.exists():
        return {}
    z = np.load(path)
    names = set(z.files)
    return {s: float(z[f"{s}|jitter_pairs"][:, 2].sum()) for s in r["sequences"] if f"{s}|jitter_pairs" in names}


def wmean(vals, weights, seqs=None):
    """The mean of {sequence: value} over `seqs` (default all), each sequence weighted by its frames."""
    seqs = list(vals) if seqs is None else list(seqs)
    w = np.array([weights.get(s, 1) for s in seqs], float)
    return float((np.array([vals[s] for s in seqs]) * w).sum() / w.sum())


def paired(a, b, weights, rng, draws=1000):
    """b minus a over their shared sequences, frame-weighted, with a 95% bootstrap interval resampling
    sequences: (mean, low, high, n), or None if fewer than two are shared."""
    shared = [s for s in a if s in b]
    if len(shared) < 2:
        return None
    d = np.array([b[s] - a[s] for s in shared])
    w = np.array([weights.get(s, 1) for s in shared], float)
    idx = rng.integers(0, len(d), (draws, len(d)))
    boot = (d[idx] * w[idx]).sum(1) / w[idx].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float((d * w).sum() / w.sum()), float(lo), float(hi), len(d)


def compare(set_name, metric, draws=1000, post=False):
    """The rows of a set in order of a metric (mean over frames, as the charts show it), and for each
    neighbor pair the difference paired over their shared sequences (each weighted by its frames) with a 95%
    bootstrap interval; "tie" if it includes 0. Rows trained on the set are listed apart and not compared.
    post: only POST_ROWS."""
    lower = metric != "f1" and not metric.startswith("d1")
    rows = [r for r in rows_of(set_name) if "+" not in r["setting"] and (not post or r["key"] in POST_ROWS)]
    vals = {(r["key"], r["setting"]): per_scene(r, metric) for r in rows}
    vals = {k: v for k, v in vals.items() if v}
    weights = {(r["key"], r["setting"]): weights_for(r, metric) for r in rows if (r["key"], r["setting"]) in vals}
    mean = {k: wmean(v, weights[k]) for k, v in vals.items()}
    seen = [k for k in vals if k[0] in SEEN.get(set_name, set())]
    ranked = sorted((k for k in vals if k not in seen), key=lambda k: mean[k] * (1 if lower else -1))
    scale = 100.0
    unit = "track points" if metric == "jitter" else "frames"
    print(f"{set_name}, {metric} x100 (mean over {unit}; {'lower' if lower else 'higher'} is better); neighbors paired over shared "
          f"sequences, each weighted by its {unit}, 95% bootstrap ({draws} draws){'; rows of the post' if post else ''}")
    rng = np.random.default_rng(0)
    for i, k in enumerate(ranked):
        line = f"  {i + 1:2d}. {LABELS.get(k[0], k[0]) + ' ' + k[1]:34s} {scale * mean[k]:8.2f}  (n {len(vals[k])})"
        if i + 1 < len(ranked):
            p = paired(vals[k], vals[ranked[i + 1]], weights[k], rng, draws)
            if p is not None:
                d, lo, hi, _ = p
                verdict = "tie" if lo <= 0 <= hi else "differs"
                line += f"   next: {scale * d:+.2f} [{scale * lo:+.2f}, {scale * hi:+.2f}] {verdict}"
        print(line)
    for k in seen:
        print(f"      {LABELS.get(k[0], k[0]) + ' ' + k[1] + ' (seen)':34s} {scale * mean[k]:8.2f}")


def on_common_images(metric, sets=RANK_SETS, setting="image", post=True):
    """Every zero-shot row that ran on all of `sets` (in `setting`), scored on the sequences all of them were
    scored on: three rows ran only on 100-image subsets of the four benchmarks (`<set>-lite`, named by their
    index in the full set), so on those sets every row is taken down to those 100 images. Values: the row's
    primary alignment, mean over frames. Returns (keys, {set: {key: value}}, {set: sequences used})."""
    keys, values, used, _ = _common_images(metric, sets, setting, post)
    return keys, values, used


def _common_images(metric, sets, setting, post):
    per = {}
    for s, _ in sets:
        rows = {}
        for r in rows_of(s) + rows_of(s + "-lite"):  # the full set first
            if r["setting"] != setting or r["key"] in SEEN.get(s, set()) or (post and r["key"] not in POST_ROWS):
                continue
            v = per_scene(r, metric)
            if v:
                rows.setdefault(r["key"], (v, frames_per_sequence(r)))
        per[s] = rows
    keys = sorted(set.intersection(*(set(per[s]) for s, _ in sets)))
    values, used, scenes = {}, {}, {}
    for s, _ in sets:
        shared = sorted(set.intersection(*(set(per[s][k][0]) for k in keys))) if keys else []
        used[s] = len(shared)
        values[s] = {k: wmean(per[s][k][0], per[s][k][1], shared) for k in keys} if shared else {}
        scenes[s] = {k: ({q: per[s][k][0][q] for q in shared}, per[s][k][1]) for k in keys}
    return keys, values, used, scenes


def ranks(metric="d125"):
    """The rank-datasets chart's numbers: each row's value and rank on every set (on the images all rows ran
    on) and the Spearman correlation of the order between every two sets, by `metric` and, for comparison,
    by the other of AbsRel and d125."""
    from scipy.stats import spearmanr

    rng = np.random.default_rng(0)
    for m in (metric, "absrel" if metric == "d125" else "d125"):
        keys, values, used, scenes = _common_images(m, RANK_SETS, "image", True)
        lower = m == "absrel"
        print(f"{m} (x100, mean over frames, image setting; {'lower' if lower else 'higher'} is better), {len(keys)} rows; "
              + ", ".join(f"{name} {used[s]} seq" for s, name in RANK_SETS))
        for k in sorted(keys, key=lambda k: values["spring-50"][k] * (1 if lower else -1)):
            cells = []
            for s, name in RANK_SETS:
                order = sorted(keys, key=lambda q: values[s][q] * (1 if lower else -1))
                cells.append(f"{name} {100 * values[s][k]:6.2f} ({order.index(k) + 1})")
            print(f"  {LABELS.get(k, k):22s} " + "  ".join(cells))
        for i, (a, na) in enumerate(RANK_SETS):
            line = []
            for b, nb in RANK_SETS[i + 1 :]:
                rho = spearmanr([values[a][k] for k in keys], [values[b][k] for k in keys]).correlation
                line.append(f"{nb} {rho:+.2f}")
            if line:
                print(f"  rho {na:7s} against " + ", ".join(line))
        print("  neighbors on each set, paired over those images, frame-weighted, 95% bootstrap (next minus this, x100):")
        for s, name in RANK_SETS:
            order = sorted(keys, key=lambda q: values[s][q] * (1 if lower else -1))
            cells = []
            for a, b in zip(order, order[1:]):
                d, lo, hi, _ = paired(scenes[s][a][0], scenes[s][b][0], scenes[s][a][1], rng)
                cells.append(f"{SHORT_LABEL(a)} {100 * values[s][a]:.2f} > {SHORT_LABEL(b)} {100 * d:+.2f} [{100 * lo:+.2f},{100 * hi:+.2f}]"
                             + ("" if lo > 0 or hi < 0 else " tie"))
            print(f"    {name}: " + "; ".join(cells[:5]))


def sizes(set_name, draws=1000):
    """Depth Pro 2's four sizes (same recipe, S/B/L/H+): for each mode, each size against the next larger one,
    paired over shared sequences with a 95% bootstrap interval, for AbsRel, delta < 1.25, F1 and jitter."""
    keys = ["dp2-s", "dp2-b", "dp2-l", "dp2-h"]
    rows = {(r["key"], r["setting"]): r for r in rows_of(set_name) if r["key"] in keys}
    rng = np.random.default_rng(0)
    print(f"{set_name}: Depth Pro 2 sizes, x100, mean over frames (jitter: over track points); next size minus this one, "
          f"paired, weighted the same way, 95% bootstrap ({draws} draws)")
    for setting in ("image", "video", "stream"):
        have = [k for k in keys if (k, setting) in rows]
        if not have:
            continue
        for metric in ("absrel", "d125", "f1", "jitter"):
            vals = {k: per_scene(rows[(k, setting)], metric) for k in have}
            weights = {k: weights_for(rows[(k, setting)], metric) for k in have}
            parts = []
            for a, b in zip(have, have[1:]):
                p = paired(vals[a], vals[b], weights[a], rng, draws)
                if p is None:
                    continue
                d, lo, hi, _ = p
                parts.append(f"{LABELS[b].split()[-1]}-{LABELS[a].split()[-1]} {100 * d:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"
                             + ("" if lo <= 0 <= hi else " *"))
            means = "  ".join(f"{LABELS[k].split()[-1]} {100 * wmean(vals[k], weights[k]):.2f}" for k in have if vals[k])
            print(f"  {setting:6s} {metric:6s} {means}   |  " + "; ".join(parts))
    print("  (* the interval excludes 0)")


def post_table():
    """The post's table of all rows (Markdown): Spring AbsRel, boundary F1 and jitter, Sintel jitter, and
    delta < 1.25 on FLSea and the four real benchmarks (per-frame fit; image setting except for video-only
    rows), plus time per frame on Spring relative to Depth Anything V2 L. "-": not run; "*": trained on the
    set (not ranked there)."""
    rows = {}
    for set_name in ("spring-50", SINTEL, "flsea-500", "nyu", "kitti", "diode", "eth3d"):
        for r in rows_of(set_name) + rows_of(set_name + "-lite"):
            if "+" in r["setting"] and not (r["key"] == "da3-metric-l" and r["setting"] == "image+K"):
                continue  # DA3 Metric gives meters only with the true focal length: its row is image+K
            rows.setdefault((r["key"], r["setting"].replace("image+K", "image, true focal")), {})[set_name] = r
    base = load("spring-50", "dav2-l", "image")
    t0 = base["seconds_per_frame"] if base else None

    def cell(r, set_name, what, digits=1):
        if r is None:
            return "–"
        p = r["pooled"]
        m = r.get("primary", "affine-inv")
        v = {"absrel": p.get(f"{m}/absrel"), "d125": p.get(f"{m}/d125"), "f1": p.get("f1"),
             "jitter": r.get("clip", {}).get("jitter")}[what]
        if v is None or not np.isfinite(v):
            return "–"
        star = "*" if r["key"] in SEEN.get(set_name, set()) else ""
        return f"{100 * v:.{digits}f}{star}"

    print("| Model | Setting | Spring AbsRel | Spring F1 | Spring jitter | Sintel jitter | FLSea δ1 | NYUv2 δ1 | KITTI δ1 | DIODE δ1 | ETH3D δ1 | Time |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (key, setting), by in sorted(rows.items(), key=lambda kv: (list(LABELS).index(kv[0][0]) if kv[0][0] in LABELS else 99, kv[0][1])):
        sp = by.get("spring-50")
        t = f"{sp['seconds_per_frame'] / t0:.1f}×" if sp and t0 else "–"
        print(f"| {LABELS.get(key, key)} | {setting} | {cell(sp, 'spring-50', 'absrel')} | {cell(sp, 'spring-50', 'f1')} | "
              f"{cell(sp, 'spring-50', 'jitter', 2)} | {cell(by.get(SINTEL), SINTEL, 'jitter', 2)} | "
              + " | ".join(cell(by.get(s), s, "d125") for s in ("flsea-500", "nyu", "kitti", "diode", "eth3d")) + f" | {t} |")


def passes(draws=1000):
    """Sintel final pass (motion blur, depth of field, fog) against the clean pass, per row: final minus clean
    in d<1.25, boundary F1 (%) and jitter x100, paired over the 23 scenes, mean and 95% bootstrap interval."""
    clean = {(r["key"], r["setting"]): r for r in rows_of("sintel-clean") if "+" not in r["setting"]}
    final = {(r["key"], r["setting"]): r for r in rows_of("sintel") if "+" not in r["setting"]}
    rng = np.random.default_rng(0)
    print("Sintel final minus clean, paired over scenes: mean [95% bootstrap]")
    for k in sorted(clean.keys() & final.keys(), key=lambda k: (list(LABELS).index(k[0]) if k[0] in LABELS else 99, k[1])):
        cells = []
        for metric in ("d125", "f1", "jitter"):
            a, b = per_scene(final[k], metric), per_scene(clean[k], metric)
            seq = sorted(a.keys() & b.keys())
            if not seq:
                cells.append(f"{metric} -"); continue
            d = np.array([a[q] - b[q] for q in seq]) * 100
            boot = rng.choice(d, (draws, len(d))).mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            cells.append(f"{metric} {d.mean():+6.2f} [{lo:+6.2f},{hi:+6.2f}]{'' if lo > 0 or hi < 0 else ' tie'} n={len(d)}")
        print(f"  {LABELS.get(k[0], k[0]):26s} {k[1]:7s} " + "   ".join(cells))


if __name__ == "__main__":
    post = "--post" in sys.argv
    argv = [a for a in sys.argv if a != "--post"]
    what = argv[1]
    if what == "table":
        table(argv[2])
    elif what == "repro":
        repro()
    elif what == "align":
        align(argv[2], post=post)
    elif what == "camera":
        camera(argv[2])
    elif what == "edges":
        edges(argv[2])
    elif what == "compare":
        compare(argv[2], argv[3], post=post)
    elif what == "sizes":
        sizes(argv[2])
    elif what == "ranks":
        ranks(*argv[2:3])
    elif what == "passes":
        passes()
    elif what == "post-table":
        post_table()

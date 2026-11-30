"""Charts of the depth post, one SVG panel per file in out/what-depth-models-see/charts/ (DEPTH_OUT moves
out/), drawn with the chart kit of the vision repository (vfm.charts: 300-unit panels, its stylesheet in
every file).

    python -m depthbench.report.charts [NAME ...] [--preview DIR]

Color follows the family of a row, never its rank: A blue, B orange, C green, D amber, E pink (the kit's
slots 1-5, checked with a color-vision validator against the background color: worst CVD deltaE 8.4,
normal 19.3, contrast >= 3:1). Every point carries its numbers in a native tooltip; rows are named next to
their marks where there is room, and the legend names the families.
"""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path

from depthbench import common

import numpy as np

from depthbench.report.facts import LABELS, POST_ROWS, RANK_SETS, SEEN, on_common_images
from vfm import charts as ch
from vfm import render as vfm_render

FAMILY_SLOT = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5}
SET_TITLES = {"sintel-clean": "Sintel", "sintel": "Sintel's final pass", "spring-50": "Spring"}  # sintel-clean is the protocol's Sintel
FAMILY_NAMES = {"A": "single image, relative", "B": "single image, metric", "C": "generative", "D": "video",
                "E": "multi-view"}
ROW_FAMILY = {"dav2-l": "A", "dav2-s": "A", "da3-mono-l": "A", "dpt-large": "A", "distill-any-depth-l": "A",
              "depthpro": "B", "unidepth-v2-l": "B", "moge2-l": "B", "moge3-l": "B", "da3-metric-l": "B",
              "metric3d-v2-l": "B", "dp2-l": "B", "dp2-s": "B", "dp2-b": "B", "dp2-h": "B",
              "marigold": "C", "ppd": "C", "lotus": "C", "marigold-v2": "C", "lotus-2": "C", "iris-z-small": "C",
              "vda-l": "D", "dvd": "D", "depthcrafter": "D",
              "vggt": "E", "vggt-omega-416": "E", "vggt-omega": "E", "da3-l": "E", "da3-g": "E", "pi3x": "E", "pi4": "E", "mapanything": "E"}
# Settings that ran on a 48 GB GPU instead of the 8 GB one: their times are from another card, so the chart of
# time leaves them out. Runs that record their machine say so in meta.json ("machine"); these do not.
RENTED = {"spring-50": {("pi4", "image"), ("pi4", "video"), ("pi3x", "video"), ("da3-g", "video"), ("dp2-h", "video"),
                        ("marigold-v2", "image")}}


def ran_elsewhere(set_name, key, setting):
    if (key, setting) in RENTED.get(set_name, set()):
        return True
    meta = common.PRED / set_name / key / setting / "meta.json"
    return meta.exists() and "rented" in str(json.loads(meta.read_text()).get("machine") or "")
VIDEO_FAMILY = {"dp2-l": "D", "dp2-s": "D", "dp2-b": "D", "dp2-h": "D"}  # same weights, frames together


def family_of(key, setting):
    if setting != "image" and key in VIDEO_FAMILY:
        return VIDEO_FAMILY[key]
    return ROW_FAMILY.get(key, "A")


def scatter(title, points, xs, ys, description, x_label, y_label, pairs=(), label_points=(), plot_height=190):
    """points: dicts with name, slot, x, y, tip. pairs: (name_a, name_b) joined by a thin line (the same
    weights in two settings). label_points: names written next to their marks."""
    panel = ch.Panel(title, description)
    panel.text(14, 22, title, "ch-title")
    legend = [(v, FAMILY_SLOT[k]) for k, v in FAMILY_NAMES.items()]
    top = ch._legend(panel, legend, 41, columns=2) + 22
    panel.text(14, top - 10, y_label, "ch-axis")
    left, right = 40.0, ch.WIDTH - 14.0
    bottom = top + plot_height

    def X(v):
        return left + xs.place(v) * (right - left)

    def Y(v):
        return bottom - ys.place(v) * plot_height

    placed = [(X(p["x"]) - 4, Y(p["y"]) - 4, X(p["x"]) + 4, Y(p["y"]) + 4) for p in points]  # the marks themselves

    def place_label(x, y, text):
        """Right of the mark, else left, above or below it; None if every place would overlap a mark or a
        label already placed. Returns the text's x and baseline."""
        w = 5.0 * len(text) + 2
        for x0, yc in ((x + 6, y), (x - 6 - w, y), (x - w / 2, y - 10), (x - w / 2, y + 10)):
            box = (x0, yc - 5, x0 + w, yc + 5)
            if box[0] < left or box[2] > right or box[1] < top - 4 or box[3] > bottom:
                continue
            if all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in placed):
                placed.append(box)
                return x0, yc + 3.2
        return None

    for t in ys.ticks:
        panel.line(left, Y(t), right, Y(t), "ch-grid")
        panel.text(left - 6, Y(t) + 3.2, ys.label(t), "ch-tick", "end")
    for t in xs.ticks:
        panel.line(X(t), top, X(t), bottom, "ch-grid")
        panel.text(X(t), bottom + 14, xs.label(t), "ch-tick", "middle")
    panel.line(left, bottom, right, bottom, "ch-base")
    panel.text(left, bottom + 29, x_label, "ch-axis")
    by_name = {p["name"]: p for p in points}
    for a, b in pairs:
        if a in by_name and b in by_name:
            pa, pb = by_name[a], by_name[b]
            panel.parts.append(f'<line class="ch-mark ch-s{pa["slot"]}" x1="{ch.number(X(pa["x"]), 1)}" y1="{ch.number(Y(pa["y"]), 1)}" '
                               f'x2="{ch.number(X(pb["x"]), 1)}" y2="{ch.number(Y(pb["y"]), 1)}" opacity="0.6"/>')
    for p in points:
        open_ = p.get("open", False)
        cls = f"ch-open ch-s{p['slot']}" if open_ else f"ch-dot ch-f{p['slot']}"
        panel.parts.append(f'<g class="ch-series" tabindex="0"><title>{escape(p["tip"])}</title>'
                           f'<circle class="{cls}" cx="{ch.number(X(p["x"]), 1)}" cy="{ch.number(Y(p["y"]), 1)}" r="{3.6 if not open_ else 3.4}"/></g>')
        if p["name"] in label_points:
            at = place_label(X(p["x"]), Y(p["y"]), p.get("short", p["name"]))
            if at is not None:
                panel.text(at[0], at[1], p.get("short", p["name"]), "ch-tick")
    panel.height = bottom + 40
    panel.attributes.update({"data-kind": "dots"})
    return panel.svg()


def load_results(set_name):
    out = {}
    for path in sorted((common.RESULTS / set_name).glob("*/*.json")):
        r = json.loads(path.read_text())
        out[(r["key"], r["setting"])] = r
    return out


SHORT = {"dav2-l": "DAv2", "dav2-s": "DAv2 S", "da3-mono-l": "DA3 Mono", "da3-metric-l": "DA3 Metric", "depthpro": "Depth Pro",
         "unidepth-v2-l": "UniDepth", "moge2-l": "MoGe-2", "moge3-l": "MoGe-3", "dp2-l": "DP2", "dp2-s": "DP2 S", "dp2-b": "DP2 B",
         "dp2-h": "DP2 H+", "marigold": "Marigold v1.1", "vda-l": "VDA", "vggt": "VGGT", "vggt-omega-416": "VGGT-Ω", "da3-l": "DA3",
         "da3-g": "DA3 G", "pi3x": "π³X", "ppd": "PPD", "lotus": "Lotus", "dpt-large": "DPT", "distill-any-depth-l": "Distill",
         "marigold-v2": "Marigold V2", "pi4": "π⁴", "lotus-2": "Lotus-2", "iris-z-small": "Iris-Z", "depthcrafter": "DepthCrafter"}


def short_name(key, setting):
    """A short label for marks in a scatter: the model, and its setting where the same weights run in
    several (1 frame, video, stream, N frames)."""
    name = SHORT.get(key, key)
    multi = key in ("dp2-l", "dp2-s", "dp2-b", "dp2-h", "vggt", "vggt-omega-416", "da3-l", "da3-g", "pi3x", "pi4")
    if not multi:
        return name
    if setting.startswith("frames-"):
        return f"{name} {setting.split('-')[1]} frames"
    return name + {"image": " 1 frame", "video": " video", "stream": " stream"}.get(setting, f" {setting}")


def f1_vs_jitter(set_name="spring-50"):
    res = load_results(set_name)
    points, pairs = [], []
    for (key, setting), r in res.items():
        if "clip" not in r or "+" in setting or key not in POST_ROWS:  # the post's models, as in the accuracy charts
            continue
        fam = family_of(key, setting)
        name = f"{LABELS.get(key, key)}" + ("" if setting == "image" else f" · {setting}")
        seen = key in SEEN.get(set_name, set())
        points.append({"name": name, "slot": FAMILY_SLOT[fam], "x": 100 * r["clip"]["jitter"], "y": 100 * r["pooled"]["f1"],
                       "open": seen, "short": short_name(key, setting),
                       "tip": f"{name}: boundary F1 {100 * r['pooled']['f1']:.1f}%, jitter {100 * r['clip']['jitter']:.2f}"
                              + (" (trained on this set)" if seen else "")})
        if setting != "image":
            pairs.append((LABELS.get(key, key), name))
    if not points:
        return None
    xmax, xt = nice_ticks(0.0, max(p["x"] for p in points) * 1.08)
    ymax, yt = nice_ticks(0.0, max(p["y"] for p in points) * 1.08)
    xs = ch.Scale(0, xmax, [v for v, _ in xt], digits=0 if xmax >= 5 else 1)
    ys = ch.Scale(0, ymax, [v for v, _ in yt], digits=0)
    return scatter("Sharp edges against steady depth", points, xs, ys,
                   f"Boundary F1 against jitter on {SET_TITLES.get(set_name, set_name)}, one point per model and setting; lines join the same weights run on one frame and on frames together. Open circles: trained on this set.",
                   "jitter ×100 (lower is steadier)", "boundary F1 (%)", pairs=pairs,
                   label_points={p["name"] for p in points})


CHARTS = {"f1-jitter": f1_vs_jitter}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*")
    p.add_argument("--preview")
    a = p.parse_args()
    folder = Path(a.preview) if a.preview else common.PUBLIC / "charts"
    folder.mkdir(parents=True, exist_ok=True)
    for name in a.names or CHARTS:
        try:
            svg = CHARTS[name]()
        except FileNotFoundError as error:
            print(name, "no data yet:", error.filename)
            continue
        if svg is None:
            print(name, "no data yet")
            continue
        (folder / f"{name}.svg").write_text(svg)
        print("wrote", folder / f"{name}.svg")



def row_dots(title, rows, low, high, ticks, description, x_label, label_width=118.0, families=None):
    """One row per model and setting, a dot in its family color with its 95% interval as a line.
    rows: (label, family, value, ci_low, ci_high, tip); sorted by the caller. families: the legend's
    families (default all five)."""
    legend = [(f"{k} · {v}", FAMILY_SLOT[k]) for k, v in FAMILY_NAMES.items() if families is None or k in families]
    items = [(label, [(FAMILY_SLOT[fam], v, lo if lo is not None else v, hi if hi is not None else v, tip)])
             for label, fam, v, lo, hi, tip in rows]
    return ch.dots(title, items, legend, description, low=low, high=high, ticks=ticks, x_label=x_label,
                   label_width=label_width, legend_columns=2 if len(legend) > 2 else 1)


def setting_label(key, setting):
    name = LABELS.get(key, key)
    if setting == "image" and (key.startswith("dp2") or key in ("vggt", "vggt-omega-416", "da3-l", "pi3x", "pi4")):
        return name + " · 1 frame"
    if setting in ("video", "stream") and key.startswith("dp2"):
        return f"{name} · {setting}"
    if setting.startswith("frames-"):  # π³X's 16-frame windows beside its whole-clip pass
        return f"{name} · {setting.split('-')[1]} frames"
    return name


# Three lines, the most moved, a middle one and the least moved (the description names the others): with the
# kit's six series colors only three-color sets pass the color-vision checks for every pair, and lines cross
# (slots 1, 4, 5).
DRIFT_KEYS = [("dav2-l", "Depth Anything V2", "dinov2-l", 1), ("depthpro/patch", "Depth Pro (patch encoder)", "dinov2-l", 4),
              ("vggt", "VGGT", "dinov2reg-l", 5)]


def drift():
    """Per layer, how far a depth encoder moved from the DINO checkpoint it started from (depthbench.inside.drift)."""
    data = json.loads((common.RESULTS / "inside" / "drift" / "identify_all.json").read_text())
    series = []
    for key, name, base, slot in DRIFT_KEYS:
        rel = data[key]["candidates"][base]["per_layer_rel"]
        series.append(ch.Series(name, slot, rel))
    scale = ch.Scale(0, 0.35, [0, 0.1, 0.2, 0.3], digits=1)
    return ch.lines("How far depth training moved the encoder", series, scale,
                    "Relative change of each layer's weights from the DINO checkpoint the model started from (DINOv2 L; DINOv2 L with registers for VGGT), averaged over the attention and MLP matrices. The other encoders lie between these lines: MoGe-2 11%, Depth Pro 2 15% from DINOv3 L.",
                    "relative change of the weights", x_label="layer ÷ depth", show_output=False, unit="layer")


CHARTS["drift"] = drift



# The clip's agreement as a lower triangle (a square matrix of 18 settings is crowded and its labels collide):
# one row per model, the setting the consensus uses (depthbench.report.figures.ROWS, in_consensus),
# each pair once with its value written in the cell, and each name on the diagonal at the head of its own
# column, so the names need no column of their own. The kit's square matrix (ch.matrix) is unchanged: the
# vision posts use it.
AGREE_NAMES = {"dav2-l__image": "Depth Anything V2", "da3-mono-l__image": "DA3 Mono", "depthpro__image": "Depth Pro",
               "unidepth-v2-l__image": "UniDepth V2", "moge2-l__image": "MoGe-2", "moge3-l__image": "MoGe-3",
               "da3-metric-l__image": "DA3 Metric", "marigold__image": "Marigold v1.1",
               "vda-l__video": "Video Depth Anything", "dp2-l__video": "Depth Pro 2 · video", "vggt__video": "VGGT",
               "vggt-omega__video": "VGGT-Ω", "da3-l__video": "DA3"}
TICK_ADVANCE = 9.4 * 0.6  # ch-tick is IBM Plex Mono at 9.4 px: every character 0.6 em wide, so names can be measured


def agreement_clip():
    """The distance between every pair of models (their consensus settings) on eight frames of the clip after
    one affine fit, as a lower triangle ordered by hierarchical clustering (average linkage, optimal leaf
    order, and of its two directions the one that leaves the larger cells). Agreement only: the clip has no
    ground truth."""
    from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
    from scipy.spatial.distance import squareform

    from depthbench.report.figures import ROWS as CLIP_ROWS
    from depthbench.report.figures import row_id

    a = json.loads((common.RESULTS / "agreement" / f"{common.CLIP}.json").read_text())
    members = [row_id(key, setting) for key, setting, _, _, in_consensus in CLIP_ROWS if in_consensus]
    idx = [a["rows"].index(r) for r in members if r in a["rows"]]
    names = [AGREE_NAMES.get(a["rows"][i], a["labels"][i]) for i in idx]
    M = np.array(a["matrix"])[np.ix_(idx, idx)]
    n = len(idx)
    condensed = squareform(M, checks=False)
    leaves = leaves_list(optimal_leaf_ordering(linkage(condensed, "average"), condensed)).tolist()
    left, right, top = 14.0, ch.WIDTH - 14.0, 34.0

    def largest_cell(order):  # every name must fit between its diagonal cell and the right edge
        return min((right - left - 4 - len(names[k]) * TICK_ADVANCE) / (i + 1) for i, k in enumerate(order))

    order = max((leaves, leaves[::-1]), key=largest_cell)
    cell = min(18.0, float(np.floor(largest_cell(order) * 10) / 10))
    font = min(8.6, (cell - 2.0) / 1.2)  # two digits of a 0.6 em font, at least a unit of room on each side
    ramp = vfm_render.similarity_ramp(256)[::-1]  # light = close agreement
    off = M[~np.eye(n, dtype=bool)]
    high = float(np.ceil(np.percentile(off, 95) * 20) / 20)  # the colors end at a round 95th percentile
    frames = sum(len(v) for v in a["frames"].values())
    title = "How much the models agree on the clip"
    description = (f"Each cell: the mean absolute difference of log depth between two models, times 100 (about the difference "
                   f"in percent), after one scale-and-shift fit of one onto the other, on {frames} frames of the clip with "
                   "the open water (the farthest fifth) left out. One setting per model, the one in the consensus: frames "
                   "together where the model has them. Lighter: closer agreement. Rows in the order of a clustering. "
                   "Agreement, not accuracy: the clip has no ground truth.")
    panel = ch.Panel(title, description)
    panel.text(14, 22, title, "ch-title")
    for i, k in enumerate(order):
        y = top + i * cell
        for j, m in enumerate(order[:i]):
            v = float(M[k, m])
            r, g, b = (int(c) for c in ramp[int(round(min(v / high, 1.0) * 255))])
            ink = "#141c19" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 150 else "#e6ebe4"
            x = left + j * cell
            panel.parts.append(
                f'<g><title>{escape(names[k])} and {escape(names[m])}: {100 * v:.0f} (mean difference of log depth ×100)</title>'
                f'<rect x="{ch.number(x, 2)}" y="{ch.number(y, 2)}" width="{ch.number(cell - 1, 2)}" height="{ch.number(cell - 1, 2)}" '
                f'fill="#{r:02x}{g:02x}{b:02x}"/>'
                f'<text x="{ch.number(x + (cell - 1) / 2, 2)}" y="{ch.number(y + (cell - 1) / 2 + font * 0.35, 2)}" text-anchor="middle" '
                f'style="font-family: \'IBM Plex Mono\', ui-monospace, monospace; font-size: {ch.number(font, 2)}px; '
                f'font-variant-numeric: tabular-nums; fill: {ink}">{100 * v:.0f}</text></g>')
        dx = left + i * cell  # the model's own cell: a small mark, its name to the right, its column below
        panel.parts.append(f'<rect x="{ch.number(dx + cell * 0.3, 2)}" y="{ch.number(y + cell * 0.3, 2)}" '
                           f'width="{ch.number(cell * 0.4 - 1, 2)}" height="{ch.number(cell * 0.4 - 1, 2)}" fill="#3a4a41"/>')
        panel.text(dx + cell + 3, y + (cell - 1) / 2 + 3.2, names[k], "ch-tick")
    bottom = top + n * cell
    bar_x, bar_w = left + 10, 90.0
    panel.text(left, bottom + 16, "0", "ch-tick")
    panel.parts.append(f'<image x="{ch.number(bar_x)}" y="{ch.number(bottom + 9.5)}" width="{bar_w}" height="6" '
                       f'preserveAspectRatio="none" href="{ch.ramp_image(np.linspace(0, 1, 90)[None], ramp)}"/>')
    panel.text(bar_x + bar_w + 5, bottom + 16, f"{100 * high:.0f}" + ("+" if off.max() > high else ""), "ch-tick")
    panel.text(left, bottom + 31, "difference of log depth ×100", "ch-axis")
    panel.height = bottom + 40
    return panel.svg()


CHARTS["agreement-clip"] = agreement_clip


def _value(r, metric):
    """metric: a pooled key ("f1"), "primary/<name>" for the row's own headline alignment, or "clip/<name>"."""
    if metric.startswith("clip/"):
        name = metric.split("/", 1)[1]
        c = r.get("clip", {})
        v = c.get(name)
        ci = c.get(f"{name}_ci95")
        return v, ci
    if metric.startswith("primary/"):
        metric = f"{r.get('primary', 'affine-inv')}/{metric.split('/', 1)[1]}"
    return r["pooled"].get(metric), r.get("ci95", {}).get(metric)


def nice_ticks(low, high, most=5):
    """An axis end at or above `high` and ticks at a round step (1, 2, 2.5 or 5 times a power of ten), at
    most `most` of them, labeled with as many decimals as the step needs."""
    span = max(high - low, 1e-9)
    for power in range(-3, 4):
        for m in (1, 2, 2.5, 5):
            step = m * 10.0**power
            n = int(np.ceil(span / step - 1e-9))
            if n + 1 <= most:
                decimals = max(0, -int(np.floor(np.log10(step) + 1e-9))) + (1 if m == 2.5 else 0)
                end = low + n * step
                return end, [(low + i * step, f"{low + i * step:.{decimals}f}") for i in range(n + 1)]
    return high, [(low, f"{low:g}"), (high, f"{high:g}")]


def metric_chart(set_name, metric, title, description, x_label, scale=100.0, lower_better=True, digits=1,
                 settings=None, include=None, ticks=None, low=None, high=None):
    """One row per model and setting on a set: the value as a dot in its family color (gray: trained on the
    set, not ranked), its 95% bootstrap interval over sequences as a line; best first. include: only these
    keys (POST_ROWS for the charts of "How accurate")."""
    res = load_results(set_name)
    rows = []
    for (key, setting), r in res.items():
        if "+" in setting and not (settings and setting in settings):
            continue
        if settings and setting not in settings:
            continue
        if include and key not in include:
            continue
        v, ci = _value(r, metric)
        if v is None or not np.isfinite(v):
            continue
        seen = key in SEEN.get(set_name, set())
        label = setting_label(key, setting)
        lo, hi = (ci if ci else (None, None))
        tip = (f"{label}: {scale * v:.{digits}f}" + ("" if lo is None else f" (95% interval {scale * lo:.{digits}f} to {scale * hi:.{digits}f})")
               + (" · trained on this set, not ranked" if seen else "") + ("" if r.get("complete", True) else " · INCOMPLETE"))
        rows.append((label + (" *" if seen else ""), "0" if seen else family_of(key, setting), scale * v,
                     None if lo is None else scale * lo, None if hi is None else scale * hi, tip, seen))
    if not rows:
        return None
    rows.sort(key=lambda x: (x[6], x[2] if lower_better else -x[2]))
    vals = [x for row in rows for x in (row[2], row[3], row[4]) if x is not None]
    lo_ax = 0.0 if low is None else low
    if ticks is None:
        hi_ax, ticks = nice_ticks(lo_ax, max(vals) * 1.04 if high is None else high)
    else:
        hi_ax = high if high is not None else max(v for v, _ in ticks)
    legend = [(v, FAMILY_SLOT[k]) for k, v in FAMILY_NAMES.items()] + [("trained on this set (*)", 0)]
    items = [(label, [(0 if fam == "0" else FAMILY_SLOT[fam], v, lo if lo is not None else v, hi if hi is not None else v, tip)])
             for label, fam, v, lo, hi, tip, _ in rows]
    return ch.dots(title, items, legend, description, low=lo_ax, high=hi_ax, ticks=ticks, x_label=x_label,
                   label_width=124.0, legend_columns=2)


CHARTS["spring-absrel"] = lambda: metric_chart(
    "spring-50", "primary/absrel", "Accuracy on Spring",
    "AbsRel on the first 50 frames of Spring's 37 scenes after one scale-and-shift fit per frame (inverse depth; log depth for Marigold V2); lower is better. Lines: each model's own 95% bootstrap interval over scenes; scenes differ more than models, so lines overlap even where a comparison scene by scene separates two models. Gray: trained on Spring, not ranked.",
    "AbsRel ×100", include=POST_ROWS)
CHARTS["spring-f1"] = lambda: metric_chart(
    "spring-50", "f1", "Sharp edges on Spring",
    "Boundary F1 of Depth Pro (scale-invariant, from depth ratios between neighbors), per frame at 1920x1080, mean over frames; higher is sharper. Lines: 95% intervals over scenes. Gray: trained on Spring.",
    "boundary F1 %", lower_better=False, include=POST_ROWS)
CHARTS["spring-jitter"] = lambda: metric_chart(
    "spring-50", "clip/jitter", "Steady depth on Spring",
    "Jitter (Depth Pro 2, Eq. F.1): the mean frame-to-frame change of the log-depth error along ground-truth point tracks, after one scale-and-shift fit per scene; lower is steadier. Lines: 95% intervals over scenes. Gray: trained on Spring.",
    "jitter ×100", digits=2, include=POST_ROWS)


def xy_lines(title, series, xs, ys, description, x_label, y_label, plot_height=170, dots=True):
    """Lines through given points: series = [(name, slot, [(x, y), ...], tip)]; xs, ys: ch.Scale."""
    panel = ch.Panel(title, description)
    panel.text(14, 22, title, "ch-title")
    names = [name for name, _, _, _ in series]
    # two columns unless a name in the left column is long enough to run into its right neighbor's key
    columns = 2 if all(len(names[i]) <= 21 for i in range(0, len(names) - 1, 2)) else 1
    top = ch._legend(panel, [(name, slot) for name, slot, _, _ in series], 41, columns=columns) + 22
    panel.text(14, top - 10, y_label, "ch-axis")
    left, right = 40.0, ch.WIDTH - 14.0
    bottom = top + plot_height

    def X(v):
        return left + xs.place(v) * (right - left)

    def Y(v):
        return bottom - ys.place(v) * plot_height

    for tk in ys.ticks:
        panel.line(left, Y(tk), right, Y(tk), "ch-base" if tk == 0 else "ch-grid")
        panel.text(left - 6, Y(tk) + 3.2, ys.label(tk), "ch-tick", "end")
    for tk in xs.ticks:
        panel.line(X(tk), bottom, X(tk), bottom + 3.5, "ch-base")
        panel.text(X(tk), bottom + 14, xs.label(tk), "ch-tick", "middle")
    panel.text(left, bottom + 29, x_label, "ch-axis")
    for name, slot, pts, tip in series:
        pts = [(x, y) for x, y in pts if y is not None and np.isfinite(y)]
        path = "M" + "L".join(f"{ch.number(X(x), 1)},{ch.number(Y(y), 1)}" for x, y in pts)
        g = [f'<g class="ch-series" tabindex="0"><title>{escape(tip)}</title>', f'<path class="ch-hit" d="{path}"/>',
             f'<path class="ch-line ch-s{slot}" d="{path}"/>']
        if dots:
            g += [f'<circle class="ch-dot ch-f{slot}" cx="{ch.number(X(x), 1)}" cy="{ch.number(Y(y), 1)}" r="2.6"/>' for x, y in pts]
        g.append("</g>")
        panel.parts.append("".join(g))
    panel.height = bottom + 40
    panel.attributes.update({"data-kind": "dots"})
    return panel.svg()


def attention_correspondence():
    """For each cross-frame layer, the share of query points whose attention peak in the other frames
    lies within 2 patches of the true correspondence (Spring, ground-truth tracks)."""
    series = []
    # slots 1, 5, 6: the three-color set that passes the color-vision checks for every pair (amber and green
    # do not, for protan vision)
    for key, name, slot in (("dp2-l", "Depth Pro 2 L", 1), ("vggt", "VGGT", FAMILY_SLOT["E"]),
                            ("vggt-omega-416", "VGGT-Ω", 6)):
        path = common.RESULTS / "inside" / "attention" / f"{key}.json"
        if not path.exists():
            continue
        s = json.loads(path.read_text())["summary"]
        pts = sorted((int(layer) + 1, 100 * v["within2_share"]) for layer, v in s.items())
        best = max(pts, key=lambda q: q[1])
        series.append((name, slot, pts, f"{name}: {', '.join(f'layer {x}: {y:.0f}%' for x, y in pts)} (highest at layer {best[0]})"))
    if not series:
        return None
    xs = ch.Scale(0, 24, [1, 6, 12, 18, 24], digits=0)
    ys = ch.Scale(0, 100, [0, 25, 50, 75, 100], digits=0)
    return xy_lines("Where attention lands near the same place", series, xs, ys,
                    "Share of query points on Spring whose strongest attention in the other frames lands within 2 patches of the true position there (ground-truth tracks, 8-frame windows), per layer whose patches attend across frames. Depth Pro 2 attends across frames in every other layer from layer 10; VGGT in all 24; VGGT-Ω in 19 of 24. The points move by a median of 4 pixels over a window, so a rule that always points at the query's own position scores 84% for Depth Pro 2 and 98% for VGGT and VGGT-Ω (their 2 patches span over 100 pixels of the frame): the chart shows where a layer looks at the same place, not that it follows a point.",
                    "layer", "% within 2 patches")


CHARTS["attention"] = attention_correspondence


# Three rows with fixed slots 1, 5, 6 as in the attention chart (the three-color set that passes the
# color-vision checks for every pair); DA3 L is left out: it was trained on Spring.
SWEEP_ROWS = [("dp2-l", "Depth Pro 2 L", 1), ("vggt", "VGGT", 5), ("vggt-omega-416", "VGGT-Ω", 6)]


WINDOWED_VIDEO = {"dp2-l"}  # rows whose own video setting is windows of 16 (= frames-16), not one pass over all 48


def frames_sweep(metric, title, y_label, description, scale=100.0, digits=1):
    """A metric on spring-sweep against the number of frames seen together (windows of N overlapping by
    N // 4; 'all' = one pass over the 48 frames). Depth Pro 2's video setting is its 16-frame window with
    overlap 4, the same run as frames-16 (identical to every printed digit), so it gets no 'all' point."""
    res = load_results("spring-sweep")
    series = []
    for key, name, slot in SWEEP_ROWS:
        pts = []
        for setting, n in [("image", 1)] + [(f"frames-{n}", n) for n in (1, 2, 4, 8, 16, 32)] + [("video", 48)]:
            r = res.get((key, setting))
            if r is None or (setting == "image" and key == "dp2-l" and ("dp2-l", "frames-1") in res):
                continue
            if setting == "video" and key in WINDOWED_VIDEO:
                continue
            v, _ = _value(r, metric)
            if v is not None and np.isfinite(v):
                pts.append((np.log2(n), scale * v, n, setting))
        if len(pts) < 2:
            continue
        pts.sort()
        tip = f"{name}: " + ", ".join(f"{'all 48' if n == 48 else n} frames {v:.{digits}f}" for _, v, n, _ in pts)
        series.append((name, slot, [(x, v) for x, v, _, _ in pts], tip))
    if not series:
        return None
    vals = [v for _, _, pts, _ in series for _, v in pts]
    hi, ticks = nice_ticks(0.0, max(vals) * 1.05)
    ys = ch.Scale(0, hi, [v for v, _ in ticks], digits=0 if hi >= 5 else 1)
    xs = ch.Scale(0, np.log2(48), [0, 1, 2, 3, 4, 5, np.log2(48)], digits=0)
    xs.label = lambda v: "all" if v > 5.2 else str(int(round(2 ** v)))
    return xy_lines(title, series, xs, ys, description, "frames seen together", y_label)


CHARTS["frames-absrel"] = lambda: frames_sweep("primary/absrel", "More frames, more accuracy?", "AbsRel ×100",
    "AbsRel on six Spring scenes (48 frames each) against the number of frames a model sees at once: windows of N frames overlapping by a quarter, stitched by one scale per window (Depth Pro 2 cross-fades them); all = one pass over the whole clip, which VGGT and VGGT-Ω make in their video setting. Depth Pro 2's video setting is its 16-frame point; it has no pass over all 48 frames. Per-frame scale-and-shift fit.")
CHARTS["frames-f1"] = lambda: frames_sweep("f1", "More frames, sharper edges?", "boundary F1 %",
    "Boundary F1 on six Spring scenes against the number of frames seen at once (windows and all as in the accuracy chart; Depth Pro 2's video setting is its 16-frame point).")
CHARTS["frames-jitter"] = lambda: frames_sweep("clip/jitter", "More frames, steadier depth?", "jitter ×100",
    "Jitter on six Spring scenes against the number of frames seen at once (windows and all as in the accuracy chart; Depth Pro 2's video setting is its 16-frame point); one scale-and-shift fit per scene, so changes of scale between windows count.", digits=2)


ALIGNMENTS = [("affine-inv", "scale and shift, inverse depth"), ("affine-depth", "scale and shift, depth"),
              ("affine-log", "scale and shift, log depth"), ("scale", "scale only")]


def alignment_chart(set_name="spring-50", metric="d125", include=POST_ROWS):
    """The same predictions scored under four alignments; one lane per alignment, rows in the order of
    each row's headline alignment (inverse depth; log depth for log-depth rows). Color here is the alignment
    (four fixed slots), not the family."""
    res = load_results(set_name)
    rows = []
    for (key, setting), r in res.items():
        if "+" in setting or (include and key not in include):
            continue
        vals = []
        for slot, (m, _) in enumerate(ALIGNMENTS, start=1):
            v = r["pooled"].get(f"{m}/{metric}")
            ci = r.get("ci95", {}).get(f"{m}/{metric}")
            if v is None:
                continue
            lo, hi = (ci if ci else (v, v))
            vals.append((slot, 100 * v, 100 * lo, 100 * hi, f"{setting_label(key, setting)}, {dict(ALIGNMENTS)[m]}: {100 * v:.1f}%"))
        if vals:
            seen = key in SEEN.get(set_name, set())
            primary_slot = 1 + [m for m, _ in ALIGNMENTS].index(r.get("primary", "affine-inv"))
            head = next((v for s, v, *_ in vals if s == primary_slot), 0)
            rows.append((setting_label(key, setting) + (" *" if seen else ""), vals, seen, head))
    if not rows:
        return None
    rows.sort(key=lambda x: (x[2], -x[3]))
    low = float(max(0, np.floor((min(lo for _, vals, _, _ in rows for _, _, lo, _, _ in vals) - 2) / 10) * 10))
    legend = [(name, slot) for slot, (_, name) in enumerate(ALIGNMENTS, start=1)]
    label = {"d125": "pixels within 1.25× (%)", "d105": "pixels within 1.05× (%)"}[metric]
    return ch.dots("How much the fit decides", [(name, vals) for name, vals, _, _ in rows], legend,
                   f"Share of pixels within {metric[1]}.{metric[2:]}× of the true depth on {SET_TITLES.get(set_name, set_name)}, for the same predictions under four ways of fitting them to the truth per frame; rows in the order of the fit each model is scored with elsewhere (log depth for Marigold V2, else inverse depth). Lines: each model's own 95% interval over scenes. *: trained on this set.",
                   low=low, high=100, ticks=[(v, f"{v:.0f}") for v in np.arange(low, 100.1, 10 if 100 - low <= 50 else 20)],
                   x_label=label, label_width=124.0, legend_columns=1)


CHARTS["alignments"] = alignment_chart


BENCH = [("flsea-500", "FLSea (under water)"), ("nyu", "NYUv2"), ("kitti", "KITTI"), ("diode", "DIODE"), ("eth3d", "ETH3D")]


def _bench_result(key, set_name, setting="image"):
    for s in (set_name, f"{set_name}-lite"):
        r = load_results(s).get((key, setting))
        if r is not None:
            return r, s.endswith("-lite")
    return None, False


def benchmarks_chart(metric="primary/d125", title="Accuracy on real data", raw=False, include=None):
    """One row per model (image setting), one lane per dataset. raw=True: metric rows without any fit
    (meters as predicted; +K where the model takes the true focal length is a separate chart). include: only
    these keys. Values are on the full sets where a row has them; the rows with only a 100-image subset are
    named in the description (the rank chart puts every row on those images)."""
    keys = sorted({k for s, _ in BENCH for (k, st) in {**load_results(s), **load_results(s + "-lite")} if st == "image"
                   and (include is None or k in include)})
    rows, on_subset = [], set()
    for key in keys:
        vals = []
        for slot, (s, name) in enumerate(BENCH, start=1):
            r, lite = _bench_result(key, s)
            if r is None:
                continue
            m = "raw/d125" if raw else metric
            v, ci = _value(r, m)
            if v is None or not np.isfinite(v):
                continue
            if lite:  # only rows that are drawn (Marigold has no meters, so not in the chart without a fit)
                on_subset.add(key)
            lo, hi = ci if ci else (v, v)
            vals.append((slot, 100 * v, 100 * lo, 100 * hi, f"{LABELS.get(key, key)} on {name}: {100 * v:.1f}%" + (" (100-image subset)" if lite else "")))
        if vals:
            rows.append((LABELS.get(key, key), vals, np.mean([v for _, v, *_ in vals])))
    if not rows:
        return None
    rows.sort(key=lambda x: -x[2])
    low = float(max(0, np.floor((min(lo for _, vals, _ in rows for _, _, lo, _, _ in vals) - 2) / 10) * 10))
    legend = [(name, slot) for slot, (_, name) in enumerate(BENCH, start=1)]
    what = "with no fit (meters as predicted)" if raw else "after one scale-and-shift fit per image (inverse depth; log depth for Marigold V2)"
    subset = sorted(LABELS.get(k, k) for k in on_subset)
    subset_text = (f" {', '.join(subset[:-1])} and {subset[-1]} ran on 100 images of each of the four benchmarks, the others on all of them."
                   if len(subset) > 1 else f" {subset[0]} ran on 100 images of each of the four benchmarks." if subset else "")
    return ch.dots(title, [(n, v) for n, v, _ in rows], legend,
                   f"Share of pixels within 1.25× of the true depth, {what}, one lane per dataset. Lines: each model's own 95% interval over images (FLSea: over its 36 runs of 14 frames).{subset_text}",
                   low=low, high=100, ticks=[(v, f"{v:.0f}") for v in np.arange(low, 100.1, 10 if 100 - low <= 50 else 20)],
                   x_label="pixels within 1.25× (%)", label_width=124.0, legend_columns=2)


CHARTS["benchmarks"] = lambda: benchmarks_chart(include=POST_ROWS)
CHARTS["benchmarks-metric"] = lambda: benchmarks_chart(title="Meters without help", raw=True)


def cost_chart(set_name="spring-50", include=POST_ROWS):
    """Seconds per frame relative to Depth Anything V2 L on the same GPU (log axis) against accuracy. Settings
    that ran on another GPU (ran_elsewhere) are left out: their times come from another card."""
    res = load_results(set_name)
    base = res.get(("dav2-l", "image"))
    if base is None:
        return None
    t0 = base["seconds_per_frame"]
    points = []
    for (key, setting), r in res.items():
        if "+" in setting or (include and key not in include) or ran_elsewhere(set_name, key, setting):
            continue
        rel = r["seconds_per_frame"] / t0
        v, _ = _value(r, "primary/d125")
        name = setting_label(key, setting)
        seen = key in SEEN.get(set_name, set())
        points.append({"name": name, "slot": FAMILY_SLOT[family_of(key, setting)], "x": rel, "y": 100 * v, "open": seen,
                       "short": short_name(key, setting), "tip": f"{name}: {rel:.1f}× the time of Depth Anything V2 L per frame, δ<1.25 {100 * v:.1f}%"})
    xs = ch.Scale(min(p["x"] for p in points) * 0.8, max(p["x"] for p in points) * 1.25, [0.25, 1, 4, 16, 64], digits=2, log=True)
    xs.ticks = [v for v in xs.ticks if xs.low <= v <= xs.high]
    lo = float(np.floor(min(p["y"] for p in points) / 10) * 10)
    ys = ch.Scale(lo, 100, list(np.arange(lo, 100.1, 10)), digits=0)
    return scatter("What accuracy costs", points, xs, ys,
                   f"Time per frame on {SET_TITLES.get(set_name, set_name)} relative to Depth Anything V2 L on the same 8 GB GPU (log scale; prediction only, at each model's own resolution) against the share of pixels within 1.25× after the per-frame fit. Runs on the rented GPU are left out: their times are from another card. Open circles: trained on this set.",
                   "time per frame, × Depth Anything V2 L", "pixels within 1.25× (%)", label_points={p["name"] for p in points})


CHARTS["cost"] = cost_chart



# ---- Experiments on spring-sweep: frame order, tap removal (depthbench.inside.taps), cut cross-frame pairs
# (depthbench.inside.drop), refinement steps, reach (depthbench.inside.reach). Here a lane's color is the
# quantity (tap, distance, order) where the legend says so, not the family.

INSIDE_METRICS = {"absrel": ("primary/absrel", "AbsRel ×100", 1, True, "AbsRel"),
                  "f1": ("f1", "F1 (points)", 1, False, "boundary F1"),
                  "jitter": ("clip/jitter", "jitter ×100", 2, True, "jitter")}


def range_ticks(lo, hi, most=6, zero=False):
    """Round axis ends around lo..hi (with zero inside if zero=True) and ticks at a round step (1, 2, 2.5
    or 5 times a power of ten); negative labels with a true minus sign."""
    if zero:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    if hi - lo < 1e-12:
        lo, hi = lo - 0.5, hi + 0.5
    for power in range(-3, 4):
        for m in (1, 2, 2.5, 5):
            step = m * 10.0**power
            a = np.floor(lo / step + 1e-9) * step
            b = np.ceil(hi / step - 1e-9) * step
            n = int(round((b - a) / step))
            if 1 <= n <= most - 1:
                decimals = max(0, -int(np.floor(np.log10(step) + 1e-9))) + (1 if m == 2.5 else 0)
                ticks = []
                for i in range(n + 1):
                    v = a + i * step
                    ticks.append((v, "0" if abs(v) < step * 1e-6 else f"{v:.{decimals}f}".replace("-", "−")))
                return float(a), float(b), ticks
    return lo, hi, [(lo, f"{lo:g}"), (hi, f"{hi:g}")]


def _per_scene(r, metric):
    """{sequence: value} of a metric ("primary/<name>", a pooled key, or "clip/<name>")."""
    if metric.startswith("clip/"):
        vals = r.get("clip", {}).get(f"{metric.split('/', 1)[1]}_per_sequence")
    else:
        if metric.startswith("primary/"):
            metric = f"{r.get('primary', 'affine-inv')}/{metric.split('/', 1)[1]}"
        vals = r.get("per_sequence", {}).get(metric)
    if vals is None or len(vals) != len(r["sequences"]):
        return {}
    return {s: float(v) for s, v in zip(r["sequences"], vals) if v is not None and np.isfinite(v)}


def paired_change(base, r, metric, draws=1000, seed=0):
    """Mean over the shared scenes of r's value minus base's, and its 95% bootstrap interval (scenes
    resampled, pairs kept). (None, None) if no scene is shared."""
    a, b = _per_scene(base, metric), _per_scene(r, metric)
    shared = [s for s in a if s in b]
    if not shared:
        return None, None
    d = np.array([b[s] - a[s] for s in shared])
    if len(d) < 2:
        return float(d.mean()), None
    means = d[np.random.default_rng(seed).integers(0, len(d), (draws, len(d)))].mean(1)
    return float(d.mean()), (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


TAP_ROWS = [("dav2-l", "image", "Depth Anything V2 L", (5, 12, 18, 24)),
            ("dp2-l", "video", "Depth Pro 2 L · video", (6, 12, 18, 24)),
            ("vggt", "video", "VGGT", (5, 12, 18, 24)),
            ("da3-l", "video", "DA3 L *", (12, 16, 20, 24))]
ORDINAL = ["first", "second", "third", "fourth"]
TAP_TITLES = {"absrel": "Which layers the decoder needs", "f1": "Which layers carry the edges",
              "jitter": "Which layers keep depth steady"}


def taps_chart(which="absrel"):
    """One of the four layers the head reads replaced by its mean over the frame; the change against
    the unchanged run, per model and tap (paired over the six scenes)."""
    metric, label, digits, lower, word = INSIDE_METRICS[which]
    res = load_results("spring-sweep")
    rows = []
    for key, setting, name, layers in TAP_ROWS:
        base = res.get((key, setting))
        if base is None:
            continue
        v0 = _value(base, metric)[0]
        marks = []
        for t in range(4):
            r = res.get((key, f"{setting}+tap{t}"))
            if r is None:
                continue
            d, ci = paired_change(base, r, metric)
            v = _value(r, metric)[0]
            if d is None or v is None or v0 is None:
                continue
            lo, hi = ci if ci else (d, d)
            marks.append((t + 1, 100 * d, 100 * lo, 100 * hi,
                          f"{name}, layer {layers[t]} of 24 replaced by its mean: {word} {100 * v:.{digits}f} against "
                          f"{100 * v0:.{digits}f} unchanged (change {100 * d:+.{digits}f}, 95% interval {100 * lo:+.{digits}f} to {100 * hi:+.{digits}f})"))
        if marks:
            rows.append((name, marks))
    if not rows:
        return None
    vals = [x for _, m in rows for mk in m for x in mk[1:4]]
    low, high, ticks = range_ticks(min(vals), max(vals), most=4, zero=True)
    legend = [(f"{o} layer read", t + 1) for t, o in enumerate(ORDINAL)]
    worse = "right of zero: worse" if lower else "left of zero: worse"
    return ch.dots(TAP_TITLES[which], rows, legend,
                   f"Six Spring scenes. One of the four layers the depth head reads is replaced by its mean over the frame (every patch gets the same token), and the change of {word} against the unchanged model is shown ({worse}). Layers read, of 24: Depth Anything V2 L and VGGT 5, 12, 18, 24; Depth Pro 2 L 6, 12, 18, 24; DA3 L 12, 16, 20, 24. Lines: 95% intervals over scenes. Color: which layer is replaced. *: trained on Spring.",
                   low=low, high=high, ticks=ticks, x_label=f"change of {label}", label_width=124.0, legend_columns=2)


for _m in INSIDE_METRICS:
    CHARTS[f"taps-{_m}"] = (lambda m: lambda: taps_chart(m))(_m)


DROP_ROWS = [("dp2-l", "Depth Pro 2 L", "D"), ("vggt", "VGGT", "E")]
DROP_TITLES = {"absrel": "Cutting attention across frames: accuracy", "f1": "Cutting attention across frames: edges",
               "jitter": "Cutting attention across frames: steadiness"}


def drop_chart(which="absrel"):
    """8-frame windows with each pair of frames cut off from each other with probability p in every
    cross-frame layer (the same pattern in all of them); mean over three draws."""
    metric, label, digits, lower, word = INSIDE_METRICS[which]
    res = load_results("spring-sweep")
    series = []
    for key, name, fam in DROP_ROWS:
        pts, notes = [], []
        base = res.get((key, "frames-8"))
        v = _value(base, metric)[0] if base is not None else None
        if v is not None and np.isfinite(v):
            pts.append((0, 100 * v))
            notes.append(f"none cut: {100 * v:.{digits}f}")
        for p in (20, 40, 60, 80, 100):
            vs = [_value(r, metric)[0] for s in (0, 1, 2) if (r := res.get((key, f"frames-8+drop{p}s{s}"))) is not None]
            vs = [x for x in vs if x is not None and np.isfinite(x)]
            if not vs:
                continue
            m = float(np.mean(vs))
            pts.append((p, 100 * m))
            notes.append(f"{p}% cut: {100 * m:.{digits}f}" + (f" ({100 * min(vs):.{digits}f} to {100 * max(vs):.{digits}f} over {len(vs)} draws)" if len(vs) > 1 else ""))
        if len(pts) < 2:
            continue
        alone = res.get((key, "frames-1")) or res.get((key, "image"))
        tip = f"{name}, 8 frames at once: " + "; ".join(notes)
        if alone is not None and _value(alone, metric)[0] is not None:
            tip += f"; each frame alone: {100 * _value(alone, metric)[0]:.{digits}f}"
        series.append((name, FAMILY_SLOT[fam], pts, tip))
    if not series:
        return None
    vals = [y for _, _, pts, _ in series for _, y in pts]
    low, high, ticks = range_ticks(min(vals), max(vals), most=5)
    ys = ch.Scale(low, high, [v for v, _ in ticks], digits=max(0, digits - (1 if high >= 10 else 0)))
    xs = ch.Scale(0, 100, [0, 20, 40, 60, 80, 100], digits=0)
    better = "lower is better" if lower else "higher is better"
    return xy_lines(DROP_TITLES[which], series, xs, ys,
                    f"Six Spring scenes in windows of 8 frames. In every layer that attends across frames, each pair of frames is cut off from each other with the given probability (the same pattern in all layers; mean of three draws). {word.capitalize()}, {better}; at 100% each frame sees only itself across those layers (Depth Pro 2 still shares its prefix tokens).",
                    "cross-frame pairs cut (%)", label)


for _m in INSIDE_METRICS:
    CHARTS[f"drop-{_m}"] = (lambda m: lambda: drop_chart(m))(_m)


REFINE_TITLES = {"absrel": "Refinement and accuracy", "f1": "Refinement and edges", "jitter": "Refinement and steadiness"}


def refine_chart(which="absrel"):
    """MoGe-3 after 0-3 refinement steps; Marigold by denoising steps (one run) and its default (one
    step, ten runs averaged). Rows in the order of the procedure, not by value."""
    metric, label, digits, lower, word = INSIDE_METRICS[which]
    res = load_results("spring-sweep")
    wanted = [("moge3-l", f"image+steps{s}", "MoGe-3 L · " + ("no refinement" if s == 0 else f"{s} step{'s' if s > 1 else ''}") + (" (default)" if s == 3 else ""), "B")
              for s in range(4)]
    wanted += [("marigold", f"image+s{s}e1", f"Marigold v1.1 · {s} step{'s' if s > 1 else ''}, 1 run", "C") for s in (1, 2, 4, 10)]
    wanted += [("marigold", "image", "Marigold v1.1 · 1 step, 10 runs", "C")]
    rows = []
    for key, setting, name, fam in wanted:
        r = res.get((key, setting))
        if r is None:
            continue
        # Marigold predicts depth: under the inverse-depth fit more steps look worse (AbsRel 0.44 to 0.66),
        # fitted in depth they help a little (0.50 to 0.42); its rows use the depth fit
        m = "affine-depth/absrel" if which == "absrel" and key == "marigold" else metric
        v, ci = _value(r, m)
        if v is None or not np.isfinite(v):
            continue
        lo, hi = ci if ci else (v, v)
        rows.append((name, fam, 100 * v, 100 * lo, 100 * hi,
                     f"{name}: {word} {100 * v:.{digits}f} (95% interval {100 * lo:.{digits}f} to {100 * hi:.{digits}f})"))
    if not rows:
        return None
    high, ticks = nice_ticks(0.0, max(x[4] for x in rows) * 1.04)
    better = "lower is better" if lower else "higher is better"
    return row_dots(REFINE_TITLES[which], rows, 0.0, high, ticks,
                    f"Six Spring scenes. MoGe-3 after each of its refinement steps (0 = the MoGe-2-style first estimate; 3 is its default), and Marigold v1.1 with 1 to 10 denoising steps in one run, or its default of one step averaged over ten runs. {word[0].upper() + word[1:]}, {better}{' (Marigold v1.1 fitted in depth, the space it predicts in; MoGe-3 in inverse depth)' if which == 'absrel' else ''}. Lines: 95% intervals over scenes.",
                    label, label_width=150.0, families={fam for _, fam, *_ in rows})


for _m in INSIDE_METRICS:
    CHARTS[f"refine-{_m}"] = (lambda m: lambda: refine_chart(m))(_m)


REACH_ROWS = [("dav2-l", "image"), ("depthpro", "image"), ("unidepth-v2-l", "image"), ("moge2-l", "image"),
              ("dp2-l", "image"), ("dp2-l", "frames-8"), ("vggt", "image"), ("vggt", "frames-8"),
              ("da3-l", "image"), ("da3-l", "frames-8")]
REACH_LANES = [("inside", "inside the patch"), ("0-1", "within 1 patch width"), ("2-4", "2 to 4 widths away"),
               ("16-1000", "over 16 widths away"), ("other", "in the other 7 frames")]


def reach_chart():
    """How far the change from one 64x64 patch (set to the frame's mean color) spreads: the change of
    aligned log depth inside the patch, at three distances from it, and in the untouched other frames
    of an 8-frame window. Log axis; dots are medians over 6 scenes x 5 positions, lines the middle half."""
    folder = common.RESULTS / "inside" / "reach"
    rows = []
    for key, setting in REACH_ROWS:
        path = folder / f"{key}__{setting}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        multi = key in ("dp2-l", "vggt", "da3-l")
        name = LABELS.get(key, key) + ((" · 8 frames" if setting.startswith("frames") else " · 1 frame") if multi else "") + (" *" if key in SEEN["spring-sweep"] else "")
        marks = []
        for slot, (lane, what) in enumerate(REACH_LANES, start=1):
            if lane == "inside":
                vals = [r["inside"]]
            elif lane == "other":
                vals = r.get("other_frames_all") or []
            else:
                vals = r["rings_all"].get(lane) or []
            vals = np.array([v for v in vals if v is not None and np.isfinite(v) and v > 0], float)
            if not len(vals):
                continue
            med, q1, q3 = (float(np.percentile(vals, q)) for q in (50, 25, 75))
            marks.append((slot, np.log10(100 * med), np.log10(100 * q1), np.log10(100 * q3),
                          f"{name}, {what}: median change of log depth {100 * med:.2g}%" + (f" (middle half {100 * q1:.2g} to {100 * q3:.2g}%)" if len(vals) > 1 else "")))
        if marks:
            rows.append((name, marks))
    if not rows:
        return None
    vals = [x for _, m in rows for mk in m for x in mk[1:4]]
    low, high = float(np.floor(min(vals))), float(np.ceil(max(vals)))
    ticks = [(float(e), f"{10.0 ** e:g}") for e in np.arange(low, high + 0.5)]
    legend = [(what, slot) for slot, (_, what) in enumerate(REACH_LANES, start=1)]
    return ch.dots("How far a patch reaches", rows, legend,
                   "Six Spring scenes, first 8 frames. One 64×64 patch of the first frame is set to the frame's mean color (five positions per scene), and the depth is compared with the unchanged run after a scale-and-shift fit outside the patch: the change of log depth inside the patch, at three distances from it, and in the other frames, which were not touched. Log axis; dots: medians over scenes and positions, lines: the middle half. *: trained on Spring.",
                   low=low, high=high, ticks=ticks, x_label="change of log depth (%)", label_width=124.0, legend_columns=2)


CHARTS["reach"] = reach_chart


ORDER_ROWS = [("dp2-l", "Depth Pro 2 L"), ("da3-l", "DA3 L *"), ("vggt", "VGGT"), ("vggt-omega-416", "VGGT-Ω")]
ORDERS = [("reversed", "reversed"), ("shuffled", "shuffled")]


def order_change(key, order, set_name="spring-sweep"):
    """Per frame, the mean |change| of aligned log depth between the video run in time order and the run
    fed the frames in another order (outputs put back in time order), from the stored small error maps:
    err = log(aligned prediction, clipped to the truth's range) - log(truth), so the truth cancels."""
    folder = common.RESULTS / set_name / key
    pa, pb = folder / "video.npz", folder / f"video+o-{order}.npz"
    if not (pa.exists() and pb.exists()):
        return None
    a, b = np.load(pa), np.load(pb)
    out = []
    for name in sorted({k.split("|")[0] for k in a.files}):
        k = f"{name}|err"
        if k not in a.files or k not in b.files:
            continue
        d = np.abs(a[k].astype(np.float32) - b[k].astype(np.float32))
        for t in range(len(d)):
            ok = np.isfinite(d[t])
            if ok.any():
                out.append(float(d[t][ok].mean()))
    return np.array(out) if out else None


def order_chart():
    """Does the order of the frames matter? Mean change over frames, line from the least to the
    most changed frame."""
    rows = []
    for key, name in ORDER_ROWS:
        marks = []
        for slot, (order, word) in enumerate(ORDERS, start=1):
            d = order_change(key, order)
            if d is None:
                continue
            marks.append((slot, 100 * float(d.mean()), 100 * float(d.min()), 100 * float(d.max()),
                          f"{name}, frames {word}: mean change of log depth {100 * d.mean():.2f}% over {len(d)} frames, at most {100 * d.max():.2f}% in one frame"))
        if marks:
            rows.append((name, marks))
    if not rows:
        return None
    high, ticks = nice_ticks(0.0, max(mk[3] for _, m in rows for mk in m) * 1.04)
    legend = [(f"frames {w}", slot) for slot, (_, w) in enumerate(ORDERS, start=1)]
    return ch.dots("Does the order of the frames matter?", rows, legend,
                   "Six Spring scenes, each model's video setting. The same frames fed in reverse or shuffled order (outputs put back in time order), against the run in time order: the mean change of log depth per frame after each run's own per-frame fit. Dots: mean over frames; lines: from the least to the most changed frame. *: trained on Spring.",
                   low=0.0, high=high, ticks=ticks, x_label="change of log depth (%)", label_width=124.0, legend_columns=2)


CHARTS["order"] = order_chart


# Three rows (slots 1, 4, 5 pass the color-vision checks for every pair); VGGT takes all 50 frames at once and
# has no windows. Video Depth Anything: windows with a fitted overlap and no seam.
SEAM_ROWS = [("dp2-l", "video", "Depth Pro 2 L · video", 4), ("vda-l", "video", "Video Depth Anything L", 1),
             ("dp2-l", "stream", "Depth Pro 2 L · stream", 5)]


def seams_chart(set_name="spring-50"):
    """Jitter per frame pair (t, t+1), pooled over the scenes, for rows that read a clip in windows and
    for stream mode, which has no windows: steps where windows meet are seams. Color here is the row (three
    fixed slots), named in the legend."""
    series = []
    for key, setting, name, slot in SEAM_ROWS:
        path = common.RESULTS / set_name / key / f"{setting}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        s, n = {}, {}
        for k in z.files:
            if k.endswith("|jitter_pairs"):
                for t, a, b in z[k]:
                    s[int(t)] = s.get(int(t), 0.0) + float(a)
                    n[int(t)] = n.get(int(t), 0) + int(b)
        pts = [(t, 100 * s[t] / n[t]) for t in sorted(s) if n[t] > 0]
        if len(pts) < 2:
            continue
        worst = max(pts, key=lambda q: q[1])
        series.append((name, slot, pts, f"{name}: jitter per frame pair from {min(v for _, v in pts):.2f} to {worst[1]:.2f} (frames {worst[0]} to {worst[0] + 1})"))
    if not series:
        return None
    vals = [v for _, _, pts, _ in series for _, v in pts]
    high, ticks = nice_ticks(0.0, max(vals) * 1.05)
    ys = ch.Scale(0, high, [v for v, _ in ticks], digits=1 if high < 10 else 0)
    last = max(t for _, _, pts, _ in series for t, _ in pts)
    xs = ch.Scale(1, last, [1, 13, 25, 37, 49] if last >= 49 else [1, 12, 24, 36, 48], digits=0)
    return xy_lines("Seams between windows", series, xs, ys,
                    f"Jitter from each frame to the next on {SET_TITLES.get(set_name, set_name)}, pooled over its scenes. Depth Pro 2's video mode reads windows of 16 frames that overlap by 4 and are cross-faded (frames 13 to 16, 25 to 28, 37 to 40); Video Depth Anything reads 32 frames, then the next window from frame 23. In stream mode each frame sees the 15 before it. Tracks start at frames 1, 17 and 33, so all lines step there.",
                    "frame", "jitter ×100", dots=False)


CHARTS["seams"] = seams_chart


# Two panels of at most three rows, one color per model in both (Depth Pro 2 L slot 1 and VGGT slot 5 as in
# the frames sweep; slots 1, 2 and 1, 4, 5 pass the color-vision checks for every pair); one y range for
# both, so the panels compare.
READOUT_PANELS = {"image": ("Depth from one frame", [("dav2-l", "image", "Depth Anything V2 L", 2),
                                                     ("dp2-l", "image", "Depth Pro 2 L", 1)]),
                  "video": ("Depth from frames together", [("dp2-l", "video", "Depth Pro 2 L", 1),
                                                           ("vggt", "video", "VGGT", 5), ("da3-l", "video", "DA3 L", 4)])}
READOUT_ROWS = [row for _, rows in READOUT_PANELS.values() for row in rows]


def _readout_series(rows, metric):
    series = []
    for key, setting, name, slot in rows:
        path = common.RESULTS / "inside" / "readout" / f"{key}__{setting}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text())
        layers = sorted(r["per_layer"], key=int)
        if f"{metric}_common" not in r["per_layer"][layers[0]]:
            continue  # scored on the model's own grid only (no common-grid scores): not comparable across models
        series.append(ch.Series(name, slot, [r["per_layer"][l][f"{metric}_common"] for l in layers], key=key))
    return series


def readout_chart(panel="image", metric="d125"):
    """A ridge readout of log depth from the patch tokens after each layer, fitted on flsea-heldout and
    scored on flsea-500 (one shift per frame in log depth) on one grid of 16x25 cells for all models
    (depthbench.inside.readout COMMON; the models' own grids differ threefold). VGGT's 48 layers: the DINOv2 L of
    its patch embedding, then its 24 aggregator layers. Color: the row (fixed slots, named). Panel "image":
    rows that read one frame; "video": rows that read frames together."""
    title, rows = READOUT_PANELS[panel]
    series = _readout_series(rows, metric)
    if not series:
        return None
    vals = [v for s in _readout_series(READOUT_ROWS, metric) for v in s.values]  # both panels' range
    if metric == "d125":
        low = float(np.floor(min(vals) * 10) / 10)
        step = 0.1 if low >= 0.6 else 0.2
        scale = ch.Scale(low, 1.0, list(np.round(np.arange(low, 1.0001, step), 1)), percent=True)
        label, what = "cells within 1.25× (%)", "share of cells within 1.25× of the true depth"
    else:
        high, ticks = nice_ticks(0.0, max(vals) * 1.05)
        scale = ch.Scale(0.0, high, [v for v, _ in ticks], digits=2)
        label, what = f"{metric} of the readout", metric
    return ch.lines(title, series, scale,
                    f"A linear readout of log depth from the patch tokens after each layer, fitted on 504 FLSea frames and scored on 504 others from other parts of the same dives: the {what}, after one shift per frame in log depth, on the same grid of 16 by 25 cells for every model (the models' own patch grids differ threefold, and coarser is easier). The x axis is the layer over the number of layers." + (" VGGT's first half is the DINOv2 L it uses to embed the patches." if panel == "video" else ""),
                    label, x_label="layer ÷ depth", show_output=False, unit="layer", legend_rows=2)


CHARTS["readout-image"] = lambda: readout_chart("image")
CHARTS["readout-video"] = lambda: readout_chart("video")


# Three of the five probed encoders (slots 1, 4, 5 pass the color-vision checks for every pair; lines cross):
# UniDepth V2 continues Depth Anything V2's encoder and DA3 Mono sits 13% from DINOv2 L like it
# (depthbench.inside.drift), so their curves are left to the post's text.
PROBE_ROWS = [("dav2-l", "Depth Anything V2 L", 1, "dinov2-l"), ("moge2-l", "MoGe-2 L", 4, "dinov2-l"),
              ("dp2-l", "Depth Pro 2 L", 5, "dinov3")]
PROBE_METRICS = {"depth": ("depth_delta1", "depth on NYUv2 (share of pixels within 1.25×)", "What depth training did to each layer: depth"),
                 "semantics": ("miou", "semantic segmentation on ADE20K (mIoU)", "What depth training did to each layer: semantics")}


def _probe(key):
    """Per-layer probe results: this repository's own (depth encoders, plain DINOv2 L), else the vision
    repository's stored curves (dinov3 = DINOv3 ViT-L/16), read only."""
    for folder in (common.LAB / "probes" / "results", common.VFM_LAB / "probes" / "results"):
        path = folder / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text())
    return None


def probe_change_chart(which="depth"):
    """Per layer, a depth model's probe score minus its starting checkpoint's (DINOv2 L without
    registers; DINOv3 L for Depth Pro 2), in points. Color: the model (fixed slots, named)."""
    metric, what, title = PROBE_METRICS[which]
    series = []
    for key, name, slot, start in PROBE_ROWS:
        a, b = _probe(key), _probe(start)
        if a is None or b is None or len(a[metric]) != len(b[metric]):
            continue
        series.append(ch.Series(name, slot, [100 * (x - y) for x, y in zip(a[metric], b[metric])], key=key))
    if not series:
        return None
    vals = [v for s in series for v in s.values]
    low, high, ticks = range_ticks(min(vals), max(vals), most=6, zero=True)
    scale = ch.Scale(low, high, [v for v, _ in ticks], digits=0)
    return ch.lines(title, series, scale,
                    f"Linear probes on every layer, as in the layers post: {what}. Each line is a depth model's encoder minus the checkpoint it started from (DINOv2 L; DINOv3 L for Depth Pro 2), so above zero the layer holds more of it after depth training. The x axis is the layer over the number of layers.",
                    "change from the start (points)", x_label="layer ÷ depth", show_output=False, unit="layer")


CHARTS["probes-depth"] = lambda: probe_change_chart("depth")
CHARTS["probes-semantics"] = lambda: probe_change_chart("semantics")


def edge_width_chart(set_name="sintel-clean"):
    """Edge profile: per row, the 10%-90% width in pixels of its mean profile across clean true
    occlusion edges (depthbench.evaluate, depthbench.metrics.boundary.edge_profile); narrower is sharper."""
    res = load_results(set_name)
    rows = []
    for (key, setting), r in res.items():
        if "+" in setting or "profile" not in r or r["profile"].get("width_10_90") is None or key not in POST_ROWS:
            continue
        pr = r["profile"]
        seen = key in SEEN.get(set_name, set())
        label = setting_label(key, setting)
        w = pr["width_10_90"]
        tip = (f"{label}: {w:.1f} px from 10% to 90% of its step across {pr['edges']:,} edges; it reaches "
               f"{100 * (pr['far_level'] - pr['near_level']):.0f}% of the true step" + (" · trained on this set" if seen else ""))
        rows.append((label + (" *" if seen else ""), "0" if seen else family_of(key, setting), w, w, w, tip, seen))
    if not rows:
        return None
    rows.sort(key=lambda x: (x[6], x[2]))
    high, ticks = nice_ticks(0.0, max(x[2] for x in rows) * 1.05)
    legend = [(v, FAMILY_SLOT[k]) for k, v in FAMILY_NAMES.items()] + ([("trained on this set (*)", 0)] if any(x[6] for x in rows) else [])
    items = [(label, [(0 if fam == "0" else FAMILY_SLOT[fam], v, v, v, tip)]) for label, fam, v, _, _, tip, _ in rows]
    return ch.dots("How wide an edge is", items, legend,
                   f"Across true occlusion edges on {SET_TITLES.get(set_name, set_name.capitalize())} (neighbors more than 1.25× apart in depth, flat for 8 pixels on both sides), the mean profile of each model's aligned depth: the width in pixels from 10% to 90% of its step. Narrower is sharper. The tooltip gives how much of the true step the model reaches.",
                   low=0.0, high=high, ticks=ticks, x_label="edge width (pixels)", label_width=124.0, legend_columns=2)


CHARTS["edge-width"] = edge_width_chart

# Three rows, the sharpest, the boundary-F1 reference and the smoothest (edge-width lists every row): with
# the kit's six series colors only three-color sets pass the color-vision checks for every pair (slots
# 1, 5, 6 here). Marigold would show the inverse-depth fit, not its edges.
PROFILE_ROWS = [("dp2-l", "image", "Depth Pro 2 L", 6), ("depthpro", "image", "Depth Pro", 1),
                ("vggt", "video", "VGGT", 5)]


def edge_profile_chart(set_name="sintel-clean"):
    """The mean profile itself for three rows, the truth as a gray step. 0: the near surface's true
    depth, 1: the far surface's."""
    res = load_results(set_name)
    series = []
    R = None
    for key, setting, name, slot in PROFILE_ROWS:
        r = res.get((key, setting))
        if r is None or "profile" not in r:
            continue
        m = r["profile"]["mean"]
        R = len(m) // 2
        w = r["profile"].get("width_10_90")
        series.append((name, slot, [(i - R + 0.5, v) for i, v in enumerate(m)],
                       f"{name}: from {m[0]:.2f} on the near side to {m[-1]:.2f} on the far side" + ("" if w is None else f", 10%-90% width {w:.1f} px")))
    if not series:
        return None
    series.insert(0, ("true depth", 0, [(-R + 0.5, 0.0), (-0.5, 0.0), (0.5, 1.0), (R - 0.5, 1.0)], "true depth: a step from the near to the far surface"))
    vals = [v for _, _, pts, _ in series for _, v in pts]
    low, high, ticks = range_ticks(min(vals), max(vals), most=6, zero=True)
    ys = ch.Scale(low, high, [v for v, _ in ticks], digits=1)
    xs = ch.Scale(-R + 0.5, R - 0.5, [-R + 0.5, -4, 0, 4, R - 0.5], digits=0)
    xs.label = lambda v: "0" if abs(v) < 1e-9 else (f"{v:+.0f}".replace("-", "−") if float(v).is_integer() else f"{v:+.1f}".replace("-", "−"))
    return xy_lines("Across an edge", series, xs, ys,
                    f"Mean log depth across true occlusion edges on {SET_TITLES.get(set_name, set_name.capitalize())}, from 8 pixels on the near side to 8 pixels on the far side, scaled so that the near surface's true depth is 0 and the far surface's is 1, after each model's per-frame fit.",
                    "pixels from the edge", "near 0, far 1", dots=False)


CHARTS["edge-profile"] = edge_profile_chart


RATIO_LABELS = {0.125: "⅛×", 0.25: "¼×", 0.5: "½×", 1.0: "1×", 2.0: "2×", 4.0: "4×", 8.0: "8×"}
FOCAL_SETS = [("nyu", "NYUv2"), ("kitti", "KITTI"), ("diode", "DIODE"), ("spring-50", "Spring"), ("sintel-clean", "Sintel")]


def ratio_chart(kind="scale"):
    """kind "scale": metric rows, the median over images (FLSea: runs) of raw prediction over truth,
    one lane per real dataset (the image setting and, where the model takes one, the true focal length).
    kind "focal": rows that predict a camera, predicted over true focal length on the sets with known
    intrinsics. Log axis; dots: medians; lines: the middle half."""
    from depthbench.report.facts import focal_ratios, scale_ratios

    sets = BENCH if kind == "scale" else FOCAL_SETS
    rows = {}
    for slot, (s, name) in enumerate(sets, start=1):
        res = {**load_results(s), **load_results(s + "-lite")}
        for (key, setting), r in res.items():
            if setting not in (("image", "image+K") if kind == "scale" else ("image",)) or key not in POST_ROWS:
                continue
            if kind == "scale" and r["kind"] != "metric":
                continue
            vals = scale_ratios(r) if kind == "scale" else focal_ratios(r)
            vals = vals[np.isfinite(vals) & (vals > 0)]
            if not len(vals):
                continue
            med, q1, q3 = (float(np.percentile(vals, q)) for q in (50, 25, 75))
            label = LABELS.get(key, key) + (" · true focal" if setting == "image+K" else "")
            unit = {"flsea-500": "runs", "spring-50": "scenes", "sintel-clean": "scenes"}.get(s, "images")
            rows.setdefault(label, []).append((slot, np.log2(med), np.log2(q1), np.log2(q3),
                                               f"{label} on {name}: {med:.2f}× the true {'depth' if kind == 'scale' else 'focal length'} (middle half {q1:.2f}× to {q3:.2f}× over {len(vals)} {unit})"))
    if not rows:
        return None
    order = sorted(rows, key=lambda n: np.mean([abs(m[1]) for m in rows[n]]))
    vals = [x for n in order for m in rows[n] for x in m[1:4]]
    low, high = float(np.floor(min(vals + [-1.0]))), float(np.ceil(max(vals + [1.0])))
    ticks = [(float(e), RATIO_LABELS.get(2.0 ** e, f"{2.0 ** e:g}×")) for e in np.arange(low, high + 0.5)]
    legend = [(name, slot) for slot, (_, name) in enumerate(sets, start=1)]
    if kind == "scale":
        return ch.dots("How far the meters are off", [(n, rows[n]) for n in order], legend,
                       "Models that predict meters, with no fit: the median over images (FLSea: over its runs) of each frame's median predicted depth over true depth, one lane per dataset; with its own focal estimate, and with the true focal length where the model takes one. 1× is right. Log axis; lines: the middle half. Spring's world has no reliable scale, so it is left out here.",
                       low=low, high=high, ticks=ticks, x_label="predicted ÷ true depth", label_width=134.0, legend_columns=2)
    return ch.dots("How far the focal length is off", [(n, rows[n]) for n in order], legend,
                   "Models that predict a camera: predicted over true focal length (each as a fraction of the width of its own map), median over images or scenes, one lane per dataset with known intrinsics. 1× is right; below 1× the model sees a wider view than the camera had. Log axis; lines: the middle half.",
                   low=low, high=high, ticks=ticks, x_label="predicted ÷ true focal", label_width=134.0, legend_columns=2)


CHARTS["scale"] = lambda: ratio_chart("scale")
CHARTS["focal"] = lambda: ratio_chart("focal")


COLOR_TESTS = [("wb", "gray-world white balance"), ("redstretch", "red channel stretched to green's range")]


def water_color_chart(set_name="flsea-500", which="absrel"):
    """Rerun after a color correction; the change of a metric against the original frames, paired
    over FLSea's runs. A large change means the color cast is used as a depth cue."""
    metric, label, digits, lower, word = INSIDE_METRICS[which]
    res = load_results(set_name)
    rows = []
    for (key, setting), base in res.items():
        if setting != "image":
            continue
        marks = []
        v0 = _value(base, metric)[0]
        for slot, (p, what) in enumerate(COLOR_TESTS, start=1):
            r = res.get((key, f"image+p-{p}"))
            if r is None or v0 is None:
                continue
            d, ci = paired_change(base, r, metric)
            if d is None:
                continue
            lo, hi = ci if ci else (d, d)
            marks.append((slot, 100 * d, 100 * lo, 100 * hi,
                          f"{LABELS.get(key, key)}, {what}: {word} {100 * _value(r, metric)[0]:.{digits}f} against {100 * v0:.{digits}f} (change {100 * d:+.{digits}f}, 95% interval {100 * lo:+.{digits}f} to {100 * hi:+.{digits}f})"))
        if marks:
            rows.append((LABELS.get(key, key), marks, max(abs(m[1]) for m in marks)))
    if not rows:
        return None
    rows.sort(key=lambda x: -x[2])
    vals = [x for _, m, _ in rows for mk in m for x in mk[1:4]]
    low, high, ticks = range_ticks(min(vals), max(vals), most=4, zero=True)
    legend = [(what, slot) for slot, (_, what) in enumerate(COLOR_TESTS, start=1)]
    worse = "right of zero: worse" if lower else "left of zero: worse"
    return ch.dots("Does the color of the water matter?", [(n, m) for n, m, _ in rows], legend,
                   f"FLSea, each frame alone. The same frames after a gray-world white balance, or with the red channel stretched to the range of the green one, against the original frames: the change of {word} ({worse}), paired over FLSea's 36 runs. Lines: 95% intervals over runs. Largest change first.",
                   low=low, high=high, ticks=ticks, x_label=f"change of {label}", label_width=124.0, legend_columns=1)


CHARTS["water-color"] = lambda: water_color_chart()


def rank_chart(kind="alignments", set_name="spring-50", metric="absrel", include=POST_ROWS):
    """The rank of each model (1 = lowest AbsRel) under each alignment on one set, or under the
    headline alignment on each dataset (rows that ran on all of them; the image setting), there on the
    images every one of those rows ran on (depthbench.report.facts.on_common_images: three rows have only 100 images of
    each benchmark). Rows trained on a set are left out. Lanes: the alignment (as in the alignment chart) or
    the dataset."""
    from scipy.stats import spearmanr

    used = {}
    if kind == "alignments":
        res = {k: r for k, r in load_results(set_name).items()
               if "+" not in k[1] and k[0] not in SEEN.get(set_name, set()) and (not include or k[0] in include)}
        lanes = [(m, name) for m, name in ALIGNMENTS]
        value = {lane: {k: r["pooled"].get(f"{lane}/{metric}") for k, r in res.items()} for lane, _ in lanes}
        label = lambda k: setting_label(*k)
    else:
        keys_, by_set, used = on_common_images(metric, RANK_SETS, "image", post=bool(include))
        lanes = [(s, name) for s, name in RANK_SETS if by_set.get(s)]
        value = {s: {(k, "image"): v for k, v in by_set[s].items()} for s, _ in lanes}
        label = lambda k: LABELS.get(k[0], k[0])
    keys = [k for k in value[lanes[0][0]] if all(value[l].get(k) is not None and np.isfinite(value[l][k]) for l, _ in lanes)] if lanes else []
    if len(keys) < 3 or len(lanes) < 2:
        return None
    sign = -1 if metric == "d125" else 1  # rank 1 = most accurate: lowest AbsRel, highest share within 1.25x
    ranks = {l: dict(zip(keys, np.argsort(np.argsort([sign * value[l][k] for k in keys])) + 1)) for l, _ in lanes}
    name_of = {"absrel": "AbsRel", "d125": "within 1.25×"}[metric]
    head = lanes[0][0]
    rows = []
    for k in sorted(keys, key=lambda k: ranks[head][k]):
        marks = [(slot, float(ranks[l][k]), float(ranks[l][k]), float(ranks[l][k]),
                  f"{label(k)}, {name}: rank {ranks[l][k]} of {len(keys)} ({name_of} {100 * value[l][k]:.1f}{'%' if metric == 'd125' else ''})")
                 for slot, (l, name) in enumerate(lanes, start=1)]
        rows.append((label(k), marks))
    rhos = [spearmanr([value[a][k] for k in keys], [value[b][k] for k in keys]).correlation for i, (a, _) in enumerate(lanes) for b, _ in lanes[i + 1 :]]
    n = len(keys)
    # the last rank is always labeled; a multiple of five just below it would print into it (20 beside 21)
    ticks = [(float(v), str(v)) for v in sorted({1, *(v for v in range(5, n + 1, 5) if n - v > 2), n})]
    legend = [(name, slot) for slot, (_, name) in enumerate(lanes, start=1)]
    if kind == "alignments":
        title, what = "How much the fit decides the ranking", f"on {set_name.split('-')[0].capitalize()}, under four ways of fitting each frame to the truth"
    else:
        bench = sorted({used[s] for s, _ in lanes if s not in ("spring-50", "flsea-500")})
        images = f"; on the benchmarks every model is scored on the same {bench[0]} images" if len(bench) == 1 else ""
        title, what = "Does the ranking hold across datasets?", f"on each dataset, after the per-frame fit (each frame alone){images}"
    return ch.dots(title, rows, legend,
                   f"The rank of each model by {'the share of pixels within 1.25× of the true depth' if metric == 'd125' else 'AbsRel'} (1 = most accurate) {what}. Rows in the order of the first lane; models trained on a set are left out. Rank correlation between lanes: {min(rhos):.2f} to {max(rhos):.2f}.",
                   low=0.5, high=n + 0.5, ticks=ticks, x_label="rank (1 = most accurate)", label_width=134.0,
                   legend_columns=1 if kind == "alignments" else 2)


CHARTS["rank-alignments"] = lambda: rank_chart("alignments")
# by the share within 1.25x: on the chart's ten rows and shared images (depthbench.report.facts ranks) DIODE's
# AbsRel order is unrelated to the other sets' or reversed (-0.45 to +0.33), while by the share it agrees with
# NYUv2, KITTI and ETH3D (0.64 to 0.78); the post's charts of real data use the share
CHARTS["rank-datasets"] = lambda: rank_chart("datasets", metric="d125")


ROBUST_ROWS = [("dp2-l", "image"), ("dav2-l", "image"), ("depthpro", "image"), ("moge2-l", "image"),
               ("unidepth-v2-l", "image"), ("da3-mono-l", "image"), ("dp2-l", "video"), ("vda-l", "video"), ("vggt", "video")]
ROBUST_GROUPS = {
    "geometry": ("What the model does with a changed frame", [("hflip", "mirrored"), ("vflip", "upside down"), ("crop", "center crop, 2× zoom"),
                                                             ("res720", "720 px tall"), ("res540", "540 px tall"), ("res360", "360 px tall")]),
    "image": ("What the model does with a worse image", [("gray", "gray"), ("blur", "blurred"), ("noise", "noisy"), ("jpeg20", "JPEG quality 20"), ("dark", "two stops darker")]),
}


def robust_chart(group="geometry", which="absrel"):
    """The change of a metric on spring-sweep when the input is perturbed (prediction brought back
    to the original geometry), paired over the six scenes. Lanes: the perturbation (fixed slots)."""
    metric, label, digits, lower, word = INSIDE_METRICS[which]
    title, perts = ROBUST_GROUPS[group]
    res = load_results("spring-sweep")
    rows = []
    for key, setting in ROBUST_ROWS:
        base = res.get((key, setting))
        if base is None:
            continue
        name = setting_label(key, setting) + (" *" if key in SEEN["spring-sweep"] else "")
        marks = []
        for slot, (p, what) in enumerate(perts, start=1):
            r = res.get((key, f"{setting}+p-{p}"))
            if r is None:
                continue
            d, ci = paired_change(base, r, metric)
            if d is None:
                continue
            lo, hi = ci if ci else (d, d)
            marks.append((slot, 100 * d, 100 * lo, 100 * hi, f"{name}, {what}: change of {word} {100 * d:+.{digits}f} (95% interval {100 * lo:+.{digits}f} to {100 * hi:+.{digits}f})"))
        if marks:
            rows.append((name, marks))
    if not rows:
        return None
    vals = [x for _, m in rows for mk in m for x in mk[1:4]]
    low, high, ticks = range_ticks(min(vals), max(vals), most=4, zero=True)
    legend = [(what, slot) for slot, (_, what) in enumerate(perts, start=1)]
    worse = "right of zero: worse" if lower else "left of zero: worse"
    return ch.dots(title, rows, legend,
                   f"Six Spring scenes. The frames changed as named, the prediction brought back to the original frame (flipped back, cropped region, original size), and the change of {word} against the clean run ({worse}), paired over scenes. Lines: 95% intervals. *: trained on Spring.",
                   low=low, high=high, ticks=ticks, x_label=f"change of {label}", label_width=134.0, legend_columns=2)


CHARTS["robust-geometry"] = lambda: robust_chart("geometry")
CHARTS["robust-image"] = lambda: robust_chart("image")


RANGE_LANES = [("flsea-500", 0, "FLSea, under 5 m"), ("flsea-500", 1, "FLSea, 5 to 20 m"),
               ("diode", 0, "DIODE, under 5 m"), ("diode", 1, "DIODE, 5 to 20 m")]


def water_range_chart():
    """Does error grow faster with distance in water? AbsRel (per-frame fit) by true range on FLSea
    against DIODE (in air), for the image setting of every row that ran on both. Lanes: set and range."""
    rows = []
    keys = set(load_results("flsea-500")) & (set(load_results("diode")) | set(load_results("diode-lite")))
    for key, setting in sorted(k for k in keys if k[1] == "image"):
        marks = []
        for slot, (s, i, what) in enumerate(RANGE_LANES, start=1):
            r, _ = _bench_result(key, s)
            v = None if r is None else r["pooled"].get(f"range/{i}/absrel")
            n = None if r is None else r["pooled"].get(f"range/{i}/n")
            if v is None or not np.isfinite(v):
                continue
            marks.append((slot, 100 * v, 100 * v, 100 * v, f"{LABELS.get(key, key)}, {what}: AbsRel {100 * v:.1f}"))
        if len(marks) == 4:
            rows.append((LABELS.get(key, key), marks, marks[1][1] - marks[0][1]))
    if not rows:
        return None
    rows.sort(key=lambda x: x[2])
    high, ticks = nice_ticks(0.0, max(m[1] for _, ms, _ in rows for m in ms) * 1.05)
    legend = [(what, slot) for slot, (_, _, what) in enumerate(RANGE_LANES, start=1)]
    return ch.dots("Does error grow faster with distance in water?", [(n, m) for n, m, _ in rows], legend,
                   "AbsRel after the per-frame fit, split by true distance: under 5 m and 5 to 20 m, on FLSea (under water) and on DIODE (in air, indoor and outdoor). Rows in the order of how much worse FLSea's far range is than its near range.",
                   low=0.0, high=high, ticks=ticks, x_label="AbsRel ×100", label_width=124.0, legend_columns=2)


CHARTS["water-range"] = water_range_chart

if __name__ == "__main__":
    main()

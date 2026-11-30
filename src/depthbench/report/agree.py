"""Agreement between rows.

    python -m depthbench.report.agree clip          # the clip: no truth, agreement only
    python -m depthbench.report.agree spring SET    # a set with truth (spring-50): the same matrix, shared mistakes,
                                  # consensus and oracle accuracy, and whether agreeing goes with being right

Clip: 24 frames (eight of each piece, evenly spaced), each row's prediction at 512x288 (renders/<clip>/inv),
one affine fit in inverse depth per piece of row i onto row j (depth-affine rows fitted in depth), mean
absolute log-depth difference between them (ratios clipped at 10); symmetrized. Hierarchical clustering (average linkage) orders the rows. Each
row's distance from the consensus is computed the same way. Writes results/agreement/<clip>.json.

Spring: from the unaligned predictions and the signed log error that depthbench.evaluate keeps at 384x216 for
every frame: a consensus built as on the clip, without the truth, and the same distances (farthest fifth
of the consensus left out); share of pixels where at least 80% of the zero-shot rows err in the same
direction by more than 5%; accuracy of the per-pixel median of the rows' errors; Spearman correlation over
rows between distance from the consensus and error. Writes results/agreement/<set>.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

from depthbench import common

import numpy as np

from depthbench.report import figures as F
from depthbench.metrics.agreement import fit_to

OUT = common.RESULTS / "agreement"


def _masked(x, mask):
    out = np.array(x, dtype=np.float32, copy=True)
    out[~mask] = np.nan
    return out


def _pair_distance(x, y, x_depth_affine):
    """Mean absolute difference of log depth between x brought onto y (one affine fit in inverse depth,
    or in depth for depth-affine rows) and y, over pixels where both are positive, each pixel's ratio
    clipped at a factor of 10. Bounded where AbsRel is not: a fit of one model onto another can push
    inverse depth to near zero in the open water, where depth, and AbsRel, explode."""
    if x_depth_affine:
        with np.errstate(divide="ignore"):
            ty = np.where(y > 0, 1 / y, np.nan)
        a, b = fit_to(x, ty)
        xa = F.to_inverse(a * x + b)
    else:
        a, b = fit_to(x, y)
        xa = a * x + b
    ok = np.isfinite(xa) & np.isfinite(y) & (xa > 0) & (y > 0)
    return float(np.mean(np.clip(np.abs(np.log(xa[ok]) - np.log(y[ok])), 0, np.log(10))))


def clip():
    rows = F.load_rows(extra=True)  # the video rows and the extra rows (F.EXTRA_ROWS)
    C = dict(np.load(F.OUT / "consensus.npz"))
    for r in rows:  # display alignment of rows outside the videos, computed as F.consensus() stores it
        for p in F.PIECES:
            k = f"{p}/aligned/{F.row_id(r['key'], r['setting'])}"
            if k not in C:
                C[k] = F.align_to(r, r[p], C[f"{p}/consensus"]).astype(np.float16)
    pick = {p: np.linspace(0, len(rows[0][p]) - 1, 8).round().astype(int) for p in F.PIECES}
    # the scene, not the open water: pixels nearer than the farthest 20% of the piece's consensus
    # (the water has a video of its own: depthbench.report.figures water)
    scene = {}
    for p in F.PIECES:
        c = C[f"{p}/consensus"][pick[p]].astype(np.float32)
        scene[p] = c > np.percentile(c[c > 0], 20)
    R = len(rows)
    M = np.zeros((R, R))
    cons = np.zeros(R)
    for i, ri in enumerate(rows):
        di = ri["kind"] == "affine-depth"
        for j, rj in enumerate(rows):
            if i == j:
                continue
            vals = []
            for p in F.PIECES:
                xj = rj[p][pick[p]]
                if rj["kind"] == "affine-depth":  # the target in inverse depth: its display alignment
                    xj = C[f"{p}/aligned/{F.row_id(rj['key'], rj['setting'])}"][pick[p]].astype(np.float32)
                vals.append(_pair_distance(_masked(ri[p][pick[p]], scene[p]), _masked(xj, scene[p]), di))
            M[i, j] = np.mean(vals)
        cons[i] = np.mean([_pair_distance(_masked(ri[p][pick[p]], scene[p]), _masked(C[f"{p}/consensus"][pick[p]], scene[p]), di)
                           for p in F.PIECES])
    S = (M + M.T) / 2
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    order = leaves_list(linkage(squareform(S, checks=False), "average")).tolist()
    labels = [r["label"] for r in rows]
    out = {"rows": [F.row_id(r["key"], r["setting"]) for r in rows], "labels": labels, "families": [r["family"] for r in rows],
           "matrix": S.round(4).tolist(), "order": order, "distance_from_consensus": cons.round(4).tolist(),
           "frames": {p: pick[p].tolist() for p in F.PIECES}, "stamp": common.stamp()}
    OUT.mkdir(parents=True, exist_ok=True)
    common.write_json(OUT / f"{common.CLIP}.json", out)
    for k in np.argsort(cons):
        print(f"{labels[k]:28s} {cons[k]:.3f}")


def spring(set_name, per_scene_frames=8):
    """With truth. The consensus is built exactly as on the clip, without the truth: from each row's
    unaligned prediction (depthbench.evaluate keeps it at 384x216 as `|raw`), one fit per scene over the sampled
    frames, medoid seed, median twice. Then per row: its distance from that consensus, and its error
    against the truth (per-frame affine fit in inverse depth, from the `|err` maps). The rank correlation
    of the two over the zero-shot rows says how far agreement can be read as quality."""
    import glob

    from scipy.stats import spearmanr

    rows = {}
    for path in sorted(glob.glob(str(common.RESULTS / set_name / "*" / "*.npz"))):
        key = path.split("/")[-2]
        setting = path.split("/")[-1][:-4]
        if "+" in setting:
            continue
        z = np.load(path)
        if not any(k.endswith("|raw") for k in z.files):
            continue
        summary = __import__("json").loads(Path(path[:-4] + ".json").read_text())
        if summary.get("maps_version") != 2:
            print(f"  {key} {setting}: error maps of version {summary.get('maps_version', 1)}, left out")
            continue
        if summary.get("complete") is False:  # the scenes all rows share would shrink to its partial run
            print(f"  {key} {setting}: incomplete ({len(summary.get('sequences', []))} scenes), left out")
            continue
        rows[f"{key}__{setting}"] = (z, summary.get("kind"), summary.get("primary", "affine-inv"))
    names = sorted(rows)
    zero_shot = [n for n in names if n.split("__")[0] not in __import__("depthbench.report.facts", fromlist=["SEEN"]).SEEN.get(set_name, set())]
    seqs = sorted(set.intersection(*({k.split("|")[0] for k in rows[n][0].files if k.endswith("|raw")} for n in names)))
    print(f"{set_name}: {len(names)} rows, {len(seqs)} sequences scored for all of them")
    rng = np.random.default_rng(0)
    R = len(names)
    M = np.zeros((R, R))
    dist, err, shared = {n: [] for n in names}, {n: [] for n in names}, []
    cons_err = []
    for s in seqs:
        T = rows[names[0]][0][f"{s}|raw"].shape[0]
        pick = np.sort(rng.choice(T, min(T, per_scene_frames), replace=False))
        raw = {n: rows[n][0][f"{s}|raw"][pick].astype(np.float32) for n in names}
        e = {n: rows[n][0][f"{s}|err"][pick].astype(np.float32) for n in names}
        members = [{"kind": rows[n][1], "name": n} for n in zero_shot]
        seed = [m for m in members if m["kind"] != "affine-depth"]
        from depthbench.metrics.agreement import consensus as make_consensus

        cons = make_consensus(np.stack([np.nan_to_num(raw[m["name"]], nan=0.0) for m in seed]))
        for _ in range(2):
            cons = np.nanmedian(np.stack([F.align_to(m, np.nan_to_num(raw[m["name"]], nan=0.0), cons) for m in members]), 0).astype(np.float32)
        # as on the clip: the farthest fifth of the consensus (sky, far background) left out, without the truth
        scene = cons > np.percentile(cons[cons > 0], 20)
        cons = _masked(cons, scene)
        for i, n in enumerate(names):
            x = _masked(np.nan_to_num(raw[n], nan=0.0), scene)
            dist[n].append(_pair_distance(x, cons, rows[n][1] == "affine-depth"))
            err[n].append(float(np.nanmean(rows[n][0][f"{s}|{rows[n][2]}/absrel"][pick])))  # as in the tables
            for j in range(i + 1, R):
                y = _masked(F.align_to({"kind": rows[names[j]][1]}, np.nan_to_num(raw[names[j]], nan=0.0), np.nan_to_num(cons, nan=0.0)), scene)
                d = _pair_distance(x, y, rows[n][1] == "affine-depth")
                M[i, j] += d
                M[j, i] += d
        stack = np.stack([e[n] for n in zero_shot])
        valid = np.isfinite(stack).all(0)
        sign = np.sign(stack) * (np.abs(stack) > np.log(1.05))
        agree = (np.abs(sign.sum(0)) >= 0.8 * len(zero_shot)) & valid
        shared.append(float(agree.sum() / max(valid.sum(), 1)))
        med = np.median(stack, 0)
        cons_err.append(float(np.mean(np.abs(np.expm1(med[valid])))))
    M /= len(seqs)
    d = np.array([np.mean(dist[n]) for n in names])
    er = np.array([np.mean(err[n]) for n in names])
    zs = [names.index(n) for n in zero_shot]
    rho = spearmanr(d[zs], er[zs])
    out = {"rows": names, "zero_shot": zero_shot, "matrix": M.round(4).tolist(),
           "distance_from_consensus": dict(zip(names, d.round(4).tolist())), "error_absrel": dict(zip(names, er.round(4).tolist())),
           "spearman_distance_vs_error": {"rho": float(rho.correlation), "p": float(rho.pvalue), "n": len(zs)},
           "shared_mistake_share": float(np.mean(shared)), "median_of_rows_absrel": float(np.mean(cons_err)),
           "frames": int(len(seqs) * per_scene_frames), "stamp": common.stamp()}
    OUT.mkdir(parents=True, exist_ok=True)
    common.write_json(OUT / f"{set_name}.json", out)
    print(f"{set_name}: {R} rows; rho(distance from consensus, error) = {rho.correlation:.2f} (p {rho.pvalue:.3f}, n {len(zs)}); "
          f"shared mistakes {np.mean(shared):.3f}; median-of-rows AbsRel {np.mean(cons_err):.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "clip":
        clip()
    else:
        spring(sys.argv[2])

"""Where depth appears inside the network. A linear (ridge) readout of log depth from the
patch tokens after every layer, fitted on real underwater frames (flsea-heldout) and scored on others
(flsea-500, different places of the same recordings); then applied to the clip for the readout video
(depthbench.inside.figures readout).

    python -m depthbench.inside.readout fit KEY SETTING      # results/inside/readout/<key>__<setting>.json + weights .npz
    python -m depthbench.inside.readout score KEY SETTING    # the scores on flsea-500 again from the saved weights
    python -m depthbench.inside.readout clip KEY SETTING     # renders/<clip>/readout/<key>__<setting>.npz: (T, layers, gh, gw)

Target per patch: the mean of log depth over the valid pixels of the patch (patches under half valid are
left out). Features are standardized per layer on the fit set. The penalty is chosen per layer on the
last third of the fit runs (held out from the fit), then the readout is refitted on all fit frames.
Scores: AbsRel and delta < 1.25 of exp(readout) against the patch depth, after one shift per frame in log
depth (the readout is not asked for metric scale), and the correlation of log depths; on the model's own
patch grid, and (keys *_common) on one grid for all models, COMMON cells of about 38 pixels: the readout
map upsampled to the frame and averaged with the truth over each cell's valid pixels. A coarser grid
averages depth over more pixels and is easier to predict, and the grids differ threefold between models
(DA3 and VGGT about 22x36 patches on FLSea, Depth Pro 2 about 60x96), so only the common scores compare
models. (`score` recomputes both scores of a fit from its saved weights.)
SETTING image: each frame alone; video: windows of 16 frames overlapping by 4 (Depth Pro 2's buffered
windows), a frame's tokens taken from the first window that holds it.
"""

from __future__ import annotations

import sys

from depthbench import common

import cv2
import numpy as np
import torch

from depthbench import data
from depthbench.inside import hooks as inside_hooks
from depthbench.adapters import adapter_class
from depthbench.adapters.base import windows

OUT = common.RESULTS / "inside" / "readout"
LAMBDAS = np.logspace(-1, 5, 13)
COMMON = (16, 25)  # cells of 38x39 pixels on FLSea's 968x608 frames


def patch_targets(depth: np.ndarray, grid: tuple[int, int]):
    gh, gw = grid
    valid = np.isfinite(depth) & (depth > 0)
    logd = np.where(valid, np.log(np.where(valid, depth, 1.0)), 0.0).astype(np.float32)
    s = cv2.resize(logd, (gw, gh), interpolation=cv2.INTER_AREA)
    v = cv2.resize(valid.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = s / v
    return t, v > 0.5


def cell_means(values: np.ndarray, valid: np.ndarray, grid: tuple[int, int]):
    """Mean of `values` over the valid pixels of each cell of `grid`; cells under half valid are not ok."""
    gh, gw = grid
    s = cv2.resize(np.where(valid, values, 0.0).astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
    v = cv2.resize(valid.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / v, v > 0.5


def _scores(p: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """AbsRel, delta < 1.25 and correlation of log depths, after one shift per frame in log depth."""
    p = p.astype(np.float64)
    y = y.astype(np.float64)
    p = p - np.median(p - y)
    dp, dg = np.exp(p), np.exp(y)
    r = np.maximum(dp / dg, dg / dp)
    return float(np.mean(np.abs(dp - dg) / dg)), float(np.mean(r < 1.25)), float(np.corrcoef(p, y)[0, 1])


def run_tokens(adapter, frames, setting, consumer):
    """consumer(frame_index, layer, tokens (gh, gw, C) torch) for every frame and layer."""
    if setting == "image":
        for i, f in enumerate(frames):
            inside_hooks.layer_tokens(adapter, [f], "image", lambda l, t, info, i=i: consumer(i, l, t[0]))
        return
    seen = set()
    for a, b in windows(len(frames), 16, 4):
        def cons(l, t, info, a=a, b=b):
            for k in range(t.shape[0]):
                if a + k not in seen:
                    consumer(a + k, l, t[k])
        inside_hooks.layer_tokens(adapter, frames[a:b], "frames-%d" % (b - a) if adapter.key.startswith("dp2") else "video", cons)
        seen.update(range(a, b))


class Normal:
    """Running sums for a ridge fit per layer: sum x, sum x x^T, sum x y, sum y, sum y^2, n."""

    def __init__(self):
        self.s = {}

    def add(self, layer, X: torch.Tensor, y: torch.Tensor):
        X = X.double()
        y = y.double()
        if layer not in self.s:
            C = X.shape[1]
            self.s[layer] = [torch.zeros(C, dtype=torch.float64, device=X.device), torch.zeros(C, C, dtype=torch.float64, device=X.device),
                             torch.zeros(C, dtype=torch.float64, device=X.device), 0.0, 0.0, 0]
        st = self.s[layer]
        st[0] += X.sum(0)
        st[1] += X.T @ X
        st[2] += X.T @ y
        st[3] += float(y.sum())
        st[4] += float((y * y).sum())
        st[5] += X.shape[0]

    def solve(self, layer, lam):
        sx, sxx, sxy, sy, _, n = self.s[layer]
        mx, my = sx / n, sy / n
        cov = sxx / n - torch.outer(mx, mx)
        sd = torch.sqrt(torch.clamp(torch.diag(cov), min=1e-12))
        C = cov / torch.outer(sd, sd)
        cxy = (sxy / n - mx * my) / sd
        w = torch.linalg.solve(C + lam / n * torch.eye(len(sd), dtype=C.dtype, device=C.device), cxy)
        return w, mx, sd, my


def predict(w, mx, sd, my, X):
    return ((X.double() - mx) / sd) @ w + my


def collect(adapter, set_name, setting, fn):
    from depthbench.datasets import flsea

    for seq in data.sequences(set_name):
        frames = seq.frames()
        gts = flsea.gt_sequence(set_name, seq)["depth"]
        cache = {}

        def consumer(i, layer, t, gts=gts, seq=seq):
            grid = tuple(t.shape[:2])
            if (i, grid) not in cache:
                cache[(i, grid)] = patch_targets(gts[i], grid)
            target, ok = cache[(i, grid)]
            ok_t = torch.from_numpy(ok).to(t.device)
            X = t[ok_t].float()
            y = torch.from_numpy(target[ok]).to(t.device)
            fn(seq.name, i, layer, X, y)

        run_tokens(adapter, frames, setting, consumer)


def fit(key, setting):
    adapter = adapter_class(key)()
    adapter.load()
    runs = sorted(s.name for s in data.sequences("flsea-heldout"))
    val_runs = set(r for r in runs if r.endswith("c"))  # one run in three, for the penalty
    train, val = Normal(), {}

    def add(name, i, layer, X, y):
        if name in val_runs:  # 128 patches per frame are enough to choose the penalty, and fit in memory
            g = torch.Generator(device="cpu").manual_seed(i * 100 + layer)
            pick = torch.randperm(X.shape[0], generator=g)[:128].to(X.device)
            val.setdefault(layer, []).append((X[pick].half().cpu(), y[pick].cpu()))
        else:
            train.add(layer, X, y)

    collect(adapter, "flsea-heldout", setting, add)
    full = Normal()
    full.s = {l: [x.clone() if torch.is_tensor(x) else x for x in st] for l, st in train.s.items()}
    for layer, items in val.items():
        for X, y in items:  # the penalty runs join the final fit (their 128-patch samples)
            full.add(layer, X.float().to(adapter.device), y.to(adapter.device))
    chosen, weights = {}, {}
    for layer in sorted(train.s):
        errs = []
        for lam in LAMBDAS:
            w, mx, sd, my = train.solve(layer, lam)
            e = []
            for X, y in val[layer]:
                p = predict(w, mx, sd, my, X.float().to(adapter.device))
                d = p - y.to(p.device).double()
                e.append(float(((d - d.median()) ** 2).mean()))  # after one shift per frame
            errs.append(np.mean(e))
        lam = float(LAMBDAS[int(np.argmin(errs))])
        chosen[layer] = lam
        w, mx, sd, my = full.solve(layer, lam)
        weights[layer] = (w.cpu().numpy(), mx.cpu().numpy(), sd.cpu().numpy(), float(my))
    OUT.mkdir(parents=True, exist_ok=True)
    rid = f"{key}__{setting}"
    np.savez(OUT / f"{rid}.weights.npz", **{f"{l}_{n}": np.asarray(v) for l, vals in weights.items()
                                             for n, v in zip(("w", "mx", "sd", "my"), vals)})
    del train, full, val  # their sums (C x C per layer, ~2 GB for VGGT's 48 layers) would crowd the scoring pass
    torch.cuda.empty_cache()
    scores = score_layers(adapter, setting, weights)
    result = {"key": key, "setting": setting, "fit": "flsea-heldout", "scored": "flsea-500", "lambda": chosen,
              "common_grid": list(COMMON), "per_layer": scores, "stamp": common.stamp()}
    common.write_json(OUT / f"{rid}.json", result)
    best = max(result["per_layer"], key=lambda l: result["per_layer"][l]["d125"])
    print(f"{rid}: best layer {best + 1} d125 {result['per_layer'][best]['d125']:.3f}; last layer "
          f"{result['per_layer'][max(weights)]['d125']:.3f}", flush=True)


def score_layers(adapter, setting, weights) -> dict:
    """Per layer, the mean over flsea-500 frames of the scores on the model's own grid and on COMMON."""
    from depthbench.datasets import flsea

    W = {l: [torch.from_numpy(np.asarray(v)).to(adapter.device) for v in vals[:3]] + [float(vals[3])] for l, vals in weights.items()}
    keys = ("absrel", "d125", "corr", "absrel_common", "d125_common", "corr_common")
    acc = {l: {k: [] for k in keys} for l in W}
    for seq in data.sequences("flsea-500"):
        gts = flsea.gt_sequence("flsea-500", seq)["depth"]
        cache = {}

        def consumer(i, layer, t, gts=gts, cache=cache):
            gh, gw = t.shape[:2]
            w, mx, sd, my = W[layer]
            p = predict(w, mx, sd, my, t.reshape(-1, t.shape[-1]).float()).reshape(gh, gw).float().cpu().numpy()
            if (i, (gh, gw)) not in cache:
                g = gts[i]
                valid = np.isfinite(g) & (g > 0)
                logg = np.log(np.where(valid, g, 1.0))
                cache[(i, (gh, gw))] = (patch_targets(g, (gh, gw)), cell_means(logg, valid, COMMON), valid, g.shape)
            (target, ok), (ctarget, cok), valid, (H, W_) = cache[(i, (gh, gw))]
            for name, value in zip(keys[:3], _scores(p[ok], target[ok])):
                acc[layer][name].append(value)
            up = cv2.resize(p, (W_, H), interpolation=cv2.INTER_LINEAR)
            cp, _ = cell_means(up, valid, COMMON)
            for name, value in zip(keys[3:], _scores(cp[cok], ctarget[cok])):
                acc[layer][name].append(value)

        run_tokens(adapter, seq.frames(), setting, lambda i, layer, t: consumer(i, layer, t))
    return {l: {k: float(np.mean(v)) for k, v in a.items()} for l, a in acc.items()}


def score(key, setting):
    """The scores again from the saved weights (the fit is unchanged), with the common grid."""
    adapter = adapter_class(key)()
    adapter.load()
    rid = f"{key}__{setting}"
    z = np.load(OUT / f"{rid}.weights.npz")
    layers = sorted({int(k.split("_")[0]) for k in z.files})
    weights = {l: (z[f"{l}_w"], z[f"{l}_mx"], z[f"{l}_sd"], float(z[f"{l}_my"])) for l in layers}
    path = OUT / f"{rid}.json"
    if path.exists():
        result = common.read_json(path)
    else:  # a fit whose own scoring failed after its weights were saved: penalties not kept
        result = {"key": key, "setting": setting, "fit": "flsea-heldout", "scored": "flsea-500", "lambda": None,
                  "per_layer": {}, "stamp": common.stamp()}
    old = result["per_layer"]
    new = score_layers(adapter, setting, weights)
    worst = max((abs(new[l]["d125"] - old[str(l)]["d125"]) for l in layers if str(l) in old), default=float("nan"))
    result.update({"common_grid": list(COMMON), "per_layer": new, "rescored": common.stamp()})
    common.write_json(OUT / f"{rid}.json", result)
    best = max(new, key=lambda l: new[l]["d125_common"])
    print(f"{rid}: own grid unchanged within {worst:.4f} (d125); common grid: best layer {best + 1} "
          f"d125 {new[best]['d125_common']:.3f}, last layer {new[max(new)]['d125_common']:.3f}", flush=True)


def clip(key, setting):
    adapter = adapter_class(key)()
    adapter.load()
    rid = f"{key}__{setting}"
    z = np.load(OUT / f"{rid}.weights.npz")
    layers = sorted({int(k.split("_")[0]) for k in z.files})
    W = {l: [torch.from_numpy(z[f"{l}_{n}"]).to(adapter.device) for n in ("w", "mx", "sd")] + [float(z[f"{l}_my"])] for l in layers}
    out = {}
    for seq in data.sequences(common.CLIP):
        frames = seq.frames()
        maps = {}

        def consumer(i, layer, t):
            w, mx, sd, my = W[layer]
            gh, gw = t.shape[:2]
            p = predict(w, mx, sd, my, t.reshape(-1, t.shape[-1]).float()).reshape(gh, gw)
            maps[(i, layer)] = p.float().cpu().numpy()

        run_tokens(adapter, frames, setting, consumer)
        T = len(frames)
        out[seq.name] = np.stack([np.stack([maps[(i, l)] for l in layers]) for i in range(T)]).astype(np.float16)
    folder = common.RENDERS / common.CLIP / "readout"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{rid}.npz", **out)
    print("wrote", folder / f"{rid}.npz", {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    what, key, setting = sys.argv[1:4]
    {"fit": fit, "score": score, "clip": clip}[what](key, setting)

# What do depth models see differently?

Code behind the blog post [What do depth models see differently?](https://amurad.com/blog/what-depth-models-see/):
eighteen open depth models from 2024 to 2026 run on one underwater clip, measured for accuracy, sharpness,
stability and metric scale on datasets with ground truth, and opened up to see what depth training did to
their encoders.

| Family | Models (key) |
| --- | --- |
| Single image, relative depth | Depth Anything V2 L (`dav2-l`), DA3 Mono L (`da3-mono-l`) |
| Single image, meters and camera | Depth Pro (`depthpro`), UniDepth V2 L (`unidepth-v2-l`), MoGe-2 L (`moge2-l`), MoGe-3 L (`moge3-l`), DA3 Metric L (`da3-metric-l`), Depth Pro 2 S/B/L/H+ (`dp2-s` ... `dp2-h`) |
| Generative | Marigold v1.1 (`marigold`), Marigold V2, Lotus-2, Iris-Z small |
| Video | Video Depth Anything L (`vda-l`), DepthCrafter, Depth Pro 2 in video mode |
| Multi-view | VGGT (`vggt`), VGGT-Ω (`vggt-omega-416`, `vggt-omega`), DA3 L (`da3-l`), π⁴ |

Marigold V2, Lotus-2, Iris-Z small, DepthCrafter and π⁴ need a 48 GB GPU (or native bfloat16) and their
own environments: they are in [large_models/](large_models/). The rest run through `depthbench`. Adapters
for models that ran but are not in the post (Depth Anything V2 S, DA3 G, π³X, DPT-Large, Distill-Any-Depth,
Lotus, Pixel-Perfect Depth) are kept as extra rows.

## What you need

- An NVIDIA GPU. Everything in `depthbench` ran on one RTX 2070 SUPER with 8 GB, one model at a time; some
  models need the exact memory-saving rewrites in `src/depthbench/adapters/lowmem.py`, checked equal to the
  official code by the scripts in `checks/`. That GPU has no native bfloat16, so models that pick bfloat16
  when PyTorch reports support are forced to float16 (VGGT-Ω keeps only its linear weights in float16).
- Python 3.12, `ffmpeg`, `curl`, and a lot of disk: the datasets take about 75 GB and the predictions of a
  full run several times that (the scorer deletes the large ones once a set is scored).
- A Hugging Face account that has accepted the licenses of the gated models (VGGT-Ω), logged in with
  `hf auth login`.
- The vision package of [what-vision-models-see](https://github.com/Abdulmajid-Murad/what-vision-models-see)
  (installed with this one): the charts, the video tiles and the layer probes are drawn with its code.

No results are included: the figures and numbers come from running the code.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu132
pip install -e . --no-deps
bash scripts/clone_repos.sh              # official code of every model, at the commits the post used
python -m depthbench.fetch must should   # weights, pinned to the revisions the post used
bash scripts/triton371_env.sh            # MoGe-3 only: Triton 3.7.1 beside the main environment
```

Cloned code, weights, datasets, predictions and results go to `lab/` in the checkout (set `DEPTH_LAB` to put
them elsewhere). Figures go to `out/what-depth-models-see/` (`DEPTH_OUT`).

## Data

```bash
python -m depthbench.datasets.spring_fetch get cam frames disp maps flow   # Spring training split
python -m depthbench.datasets.sintel fetch && python -m depthbench.datasets.sintel clean && python -m depthbench.datasets.sintel check
python -m depthbench.datasets.bench fetch nyu kitti diode eth3d             # the evaluation archives of the Marigold authors
python -m depthbench.datasets.flsea index && python -m depthbench.datasets.flsea plan \
  && python -m depthbench.datasets.flsea fetch && python -m depthbench.datasets.flsea extract
python -m depthbench.datasets.films                                       # the two dive films (Wikimedia Commons)
python -m depthbench.datasets.winch                                       # the post's clip, cut from one of them
python -m depthbench.datasets.wreck                                       # an earlier clip, used by checks/
```

Sets (`depthbench.data`): `spring-50` (the first 50 frames of Spring's 37 training scenes), `spring-sweep`
(48 frames of six scenes), `sintel-clean` (Sintel's clean pass, the protocol's) and `sintel` (its final
pass), `flsea-500` and `flsea-heldout`, `nyu`, `kitti`, `diode`, `eth3d` and their `-lite` lists of 100
images for slow models, and `winch`, the clip, which has no true depth and is for looking only. Each
dataset has its own terms ([THIRD_PARTY.md](THIRD_PARTY.md)); none of it is in this repository.

## Running and scoring

```bash
python checks/adapters.py dp2-l                       # trained weights, precision, accuracy with controls
python -m depthbench.run dp2-l video spring-50        # predictions to lab/pred/<set>/<key>/<setting>/
python -m depthbench.evaluate --watch --workers 3     # scores each sequence as its run finishes, prunes big sets
python -m depthbench.evaluate spring-50 dp2-l video   # or one row by hand
```

`depthbench.run` takes `--known-k` (the true focal length, where the model accepts one), `--perturb NAME`
(`depthbench.perturb`), `--order reversed|shuffled`, `--opt NAME=VALUE ...` (model options, such as
Marigold's steps) and `--tag`. Settings: `image` (each frame alone), `video` (the model's own clip
procedure), `stream` (Depth Pro 2, the past only) and `frames-N` (windows of N frames). Each row runs its
authors' inference function with their defaults; the adapters say where that was not possible and the run
records it in `meta.json`.

The scorer fits each frame to the truth (scale and shift in inverse depth, Depth Pro 2's protocol; every
other alignment is scored too), then computes AbsRel and δ thresholds, Depth Pro's boundary F1, the edge
profile, jitter along true point tracks with one fit per sequence, and per-frame scale and focal ratios
(`depthbench.metrics`, tested on synthetic depth maps by `python tests/test_metrics.py`, which also checks the
boundary metric against Apple's code in `lab/repos/ml-depth-pro`). Results go to
`lab/results/<set>/<key>/<setting>.json`.

## Numbers, charts and figures

```bash
python -m depthbench.report.facts table spring-50        # every row on a set
python -m depthbench.report.facts compare spring-50 f1   # rows in order, neighbors paired with bootstrap intervals
python -m depthbench.report.facts repro                  # against Depth Pro 2's Tables 4 and 5
python -m depthbench.report.facts align spring-50        # how much of the ranking is the alignment
python -m depthbench.report.facts camera spring-50       # metric scale and focal error
python -m depthbench.report.facts edges sintel-clean     # edge width, in frame pixels and in each model's own
python -m depthbench.params                              # parameter counts from the weight files
python -m depthbench.report.agree clip && python -m depthbench.report.agree spring spring-50
python -m depthbench.report.charts                       # every chart, to out/what-depth-models-see/charts/
python -m depthbench.report.figures prepare && python -m depthbench.report.figures consensus \
  && python -m depthbench.report.figures wall           # the clip videos
node diagrams/build.mjs                                  # the architecture cards and the lineage figure
```

Every number in the post appears first in the output of `depthbench.report.facts` or in a result file of
`depthbench.inside`.

## Inside the networks

```bash
python -m depthbench.inside.drift                         # each encoder's weights against the DINO checkpoints
python -m depthbench.inside.probes setup                  # link the vision repository's prepared probe data
python -m depthbench.inside.probes dp2-l                  # per-layer probes with the vision posts' pipeline
python -m depthbench.run dav2-l image spring-sweep --opt drop_tap=2 --tag tap2           # one tap replaced by its mean
python -m depthbench.inside.attention dp2-l               # where cross-frame attention lands, against true tracks
python -m depthbench.run dp2-l frames-8 spring-sweep --opt drop_cross=0.4 drop_seed=1 --tag drop40s1
python -m depthbench.inside.readout fit dp2-l video       # a linear depth readout from every layer (FLSea)
python -m depthbench.run moge3-l image spring-sweep --opt steps=1 --tag steps1          # refinement steps
python -m depthbench.inside.reach dp2-l frames-8          # how far a changed patch reaches
python -m depthbench.inside.figures readout && python -m depthbench.inside.figures attention
```

The per-layer probes reuse the prepared ADE20K, NYU Depth v2 and SPair-71k arrays of the vision repository:
run `python -m vfm.probes.data ade nyu spair` there first and point `VFM_LAB` at its lab folder.

## Layout

```
src/depthbench/
  common.py       paths (lab/, out/), thread limits, the clip
  data.py         sets of sequences fed to the models
  fetch.py        weights from the Hugging Face Hub, pinned
  adapters/       one wrapper per model around its official code, one contract (adapters/base.py)
  run.py          predictions for a model, setting and set
  evaluate.py     the scorer
  metrics/        alignment, accuracy, boundary F1, temporal jitter, agreement
  datasets/       Spring, Sintel, FLSea, the Marigold evaluation archives, the clips
  inside/         hooks into the networks: weight drift, probes, taps, attention, readouts, reach
  report/         the numbers of the post, charts, clip videos, agreement between models
checks/           equality and sanity checks of the adapters and memory rewrites
tests/            metric tests on synthetic depth maps (CPU; python tests/test_metrics.py)
large_models/     the five models that ran on a 48 GB GPU, with their own environments
diagrams/         the architecture cards and the lineage figure (Node, no dependencies)
scripts/          clone the model code, set up the Triton side environment
```

## License

The code is under the Apache License 2.0. The models' code and weights and the datasets have their own
licenses, listed in [THIRD_PARTY.md](THIRD_PARTY.md); many are for non-commercial use only.

If you use this code, please cite it with the metadata in [CITATION.cff](CITATION.cff).

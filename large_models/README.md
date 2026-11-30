# Models that ran on a 48 GB GPU

Five of the post's eighteen models do not run on the 8 GB card the rest of `depthbench` was made for:
Marigold V2, Lotus-2 and Iris-Z small (built on image generators of 9 to 20 B parameters), DepthCrafter
(built on a video generator) and π⁴, which fits in 8 GB but needs a GPU with native bfloat16. Each also
pins its own Python and PyTorch versions, which do not go together with the main environment. They ran on
one rented NVIDIA RTX A6000 (48 GB, Ampere), each in its own environment, from its authors' code with their
default settings. The scripts here convert their outputs into the files `depthbench` writes, so the same scorer
reads them.

## Running

```bash
export DEPTH_LAB=$PWD/lab                       # the lab folder of the main checkout (the default)
python -m depthbench.datasets.winch             # the clip (after depthbench.datasets.films)
bash large_models/run_clip.sh                   # all five on the clip `winch`
python -m depthbench.datasets.flsea clip        # 60 FLSea frames with true depth: the clip `canyon`
DEPTH_CLIP=canyon bash large_models/run_clip.sh
bash large_models/run_sets.sh pi4 marigold-v2   # the datasets (prepared as in the main README)
bash large_models/run_sets.sh depthbench        # depthbench settings that need the larger GPU
python -m depthbench.evaluate --watch --once    # score every new row
```

`run_clip.sh` takes model names (`pi4 depthcrafter marigold-v2 iris-z lotus-2`; default all five). For
each it clones the official code into `$DEPTH_LAB/repos` at the commit below, makes its environment with
[uv](https://docs.astral.sh/uv/) (in `$DEPTH_LAB/envs`, or the repository's own `.venv` where it has a lock
file), downloads the weights into the Hugging Face cache, runs the model and converts the result. Each step
runs once and leaves a log and a marker in `$DEPTH_LAB/logs/large_models`; run the script again after a
failure. The conversion steps run in the main environment (`DEPTHBENCH_PYTHON`, default `python3`).

What it takes:

- A CUDA GPU with native bfloat16 and about 40 GB of memory. Peaks on the 1280×720 clip: Lotus-2 34.2 GB,
  Iris-Z small 20.3 GB, DepthCrafter 13.6 GB (with its model offload), π⁴ 3.9 GB; Marigold V2's script
  does not report it (about 22 GB on 1920×1080 Spring frames, read from `nvidia-smi`).
- Roughly 140 GB of disk for the weights and environments (Marigold V2's base alone is 39 GB).
- A Hugging Face account that has accepted the licenses of the gated
  [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) (Lotus-2) and
  [FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) (Iris-Z, its autoencoder only), with
  `HF_TOKEN` set or a login made once with `hf auth login`.

`DEPTH_MACHINE` names the machine in `meta.json` (default `rented RTX A6000 48 GB`); the post's chart of
time leaves out rows whose machine says "rented", since their times come from another GPU.

## The five models

| Model (key, setting) | Official code at commit | Weights (revision used) | Environment as installed |
| --- | --- | --- | --- |
| π⁴ (`pi4`, `video` / `image`) | [yyfz/Pi4](https://github.com/yyfz/Pi4) `ee0d1f041b3b7cf5a7164d23722ec03673eb2e67` | `yyfz233/Pi4` (`59f307317fb6`) | Python 3.11.15, torch 2.12.1+cu126, the repository's `requirements-cu126.txt` |
| DepthCrafter (`depthcrafter`, `video`) | [Tencent/DepthCrafter](https://github.com/Tencent/DepthCrafter) `e5186120a71ecb56b69f9e89654198b4eadfaf60` | `tencent/DepthCrafter` (`f2207fa67e79`), the fp16 files of `stabilityai/stable-video-diffusion-img2vid-xt` (`9e43909513c6`) | `uv sync` from its lock file: Python 3.13.14, torch 2.7.1+cu118, diffusers 0.35.2, xformers 0.0.31.post1; plus opencv-python-headless 5.1.0.95 |
| Marigold V2 (`marigold-v2`, `image`) | [huawei-bayerlab/marigold-v2](https://github.com/huawei-bayerlab/marigold-v2) `9926d93b0780de5f64bee20895b25a56a98ffbf8` | `huawei-bayerlab/marigold-v2-0`, `depth/Log-stage2` and its prompt embeddings, on `Qwen/Qwen-Image-Edit-2509` (transformer, VAE, scheduler) (revisions not recorded) | Python 3.10.12, torch 2.10.0+cu128, torchvision 0.25.0, then the repository (diffusers 0.38.0, transformers 5.4.0, bitsandbytes 0.49.2, peft 0.18.1) |
| Iris-Z small (`iris-z-small`, `image`) | [speridlabs/iris-z-sdk](https://github.com/speridlabs/iris-z-sdk) `45ac2d270e8418d7e7fdba37dc2d47871603028b` | `speridlabs/iris-z`, `Iris-Z-small/` (`5d35ec0d3ebd`), `ae.safetensors` of `black-forest-labs/FLUX.2-dev` (`e8af80c9dd82`) | `uv sync` from its lock file: Python 3.10.12, torch 2.9.1+cu130, transformers 4.57.6 |
| Lotus-2 (`lotus-2`, `image`) | [EnVision-Research/Lotus-2](https://github.com/EnVision-Research/Lotus-2) `2d5e4522f7213611184fd31992d0fac17ec36035` | the depth files of `jingheya/Lotus-2` (`ea34cdb31ef9`) on `black-forest-labs/FLUX.1-dev` (`45d95c497444`) | Python 3.10.12, torch 2.5.1+cu121, torchvision 0.20.1, diffusers 0.32.2, transformers 4.57.6, peft 0.14.0, numpy 1.26.4, the other pins in `run_clip.sh` |

The scripts download the latest revision of each Hugging Face repository; the table gives the one the post
used. The clip runs on `canyon` did not record the commits of DepthCrafter, iris-z-sdk and Lotus-2; the
commits above were each repository's latest at the time and predate those runs, so they are almost
certainly the same.

Settings (the authors' defaults unless said otherwise):

- **π⁴**: frames resized as the repository's `pi4.io.load_images` does (longest side 512, sides rounded to
  multiples of 16, Lanczos), geometry only (no query frame), bfloat16. `video`: all frames of a sequence in
  one forward pass, one metric scale; `image`: each frame alone, one scale per frame. `video` on the clips
  runs through `pi4_clip.py`, which calls `load_images` (the path of the repository's `example.py`); the
  datasets and `image` on `canyon` run through `pi4_sets.py`, which does the same resize with PIL.
- **DepthCrafter**: its `run.py` settings: 5 steps, guidance 1.0, windows of 110 frames overlapping by 25
  (one window covers a 60-frame clip), longest side at most 1024 with sides in multiples of 64, seed 42,
  model CPU offload, float16. The frames are read from the clip's PNG files instead of a video file (no
  second lossy encoding) and resized with OpenCV.
- **Marigold V2**: its `scripts/infer.py` with the defaults: depth checkpoint `Log-stage2`, each image at
  its own resolution resized to a multiple of 16 (Lanczos) and the result back, seed 2025, one forward pass;
  the base model is quantized to 4 bits on loading and runs in bfloat16.
- **Iris-Z small**: the settings of the SDK's command line (`python -m iris_z.sample depth --model small`):
  4 steps, one seed (seed 0), resolution chosen by the SDK, no text encoder, bfloat16. The paper's
  benchmarks use an ensemble of 10 seeds (`iris_z_clip.py ... 10`).
- **Lotus-2**: its `infer.py --task_name depth` with the defaults: core predictor, continuity module and 10
  detail-sharpening steps, seed 0, bfloat16. One change in loading: FLUX.1-dev's transformer is loaded in
  bfloat16 directly instead of in float32 and then cast to bfloat16 (the same values; it saves a 48 GB
  float32 copy in host memory). OpenCV is the headless build of the pinned version (servers without libGL);
  the version of that build in the post's environment was not recorded.

Where each ran:

| Model | `winch` (the post's clip, no truth) | `canyon` (60 FLSea frames) | Datasets |
| --- | --- | --- | --- |
| π⁴ | `video` | `video`, `image` | `spring-50`, `sintel-clean`: `video` and `image` |
| DepthCrafter | `video` | `video` | |
| Marigold V2 | `image` | `image` | `sintel-clean`, `spring-50`, `flsea-500`, `nyu-lite`, `kitti-lite`, `eth3d-lite`, `diode-lite` |
| Iris-Z small | `image` | `image` | |
| Lotus-2 | `image` | `image` | |

On the datasets Marigold V2 ran `third_party/marigold-v2/infer_novis.py`, a copy of its `scripts/infer.py`
that leaves out the colored visualization of every image (its header says where it comes from and what
changed); `run_sets.sh` copies it into the checkout's `scripts/` and feeds it a folder of links to the
set's frames (`link_frames.py`), one folder per sequence.

## From the official outputs to the scorer's files

Each prediction is `pred/<set>/<key>/<setting>/<sequence>.npz` with `raw` (the network's output, float16),
`depth` (`raw` turned into depth by the model's documented rule, float32) and `kind` (what `depth` is known
up to), plus `meta.json` with the code commit, weights, precision, options and per-sequence facts, as
`depthbench.run` writes them (`src/depthbench/adapters/base.py`).

| Key | `raw` | `depth` | `kind` | Written by |
| --- | --- | --- | --- | --- |
| `pi4` | z of the local point maps | `raw` × the metric scale | `metric` (+ confidence, camera poses) | `pi4_clip.py` + `write_meta.py`; `pi4_sets.py` |
| `depthcrafter` | disparity, normalized to [0, 1] over the sequence, resized back to the frames (bilinear) | 1 / `raw` | `affine-disparity` | `depthcrafter_clip.py` + `write_meta.py` |
| `marigold-v2` | the official map: affine-invariant log depth | exp(`raw`) | `affine-log` | `to_pred_marigold_v2.py` |
| `iris-z-small` | relative log depth (distance along the ray) at the frames' size | exp(`raw`) | `affine-log` (+ sky mask) | `iris_z_clip.py` + `write_meta.py` |
| `lotus-2` | the official map: disparity in [0, 1] | 1 / `raw` | `affine-disparity` | `to_pred_lotus2.py` + `write_meta.py` |

The scorer fits Marigold V2 and Iris-Z in log depth and the others in inverse depth, as for every row:

```bash
python -m depthbench.evaluate canyon lotus-2 image        # -> lab/results/canyon/lotus-2/image.json
python -m depthbench.evaluate spring-50 pi4 video
```

The post's numbers on the 60 FLSea frames are shares of pixels whose depth, after the fit, lies within 5%
of the true depth (Lotus-2, Iris-Z and Marigold V2) or within 25% (DepthCrafter): the means over frames in
`pooled` under the row's `primary` alignment, e.g. `pooled["affine-log/d105"]` (`d125` for 25%). The clip
`winch` has no true depth and is not scored; its five rows join the post's opening video through
`depthbench.report.figures` (`LARGE_ROWS`).

## depthbench settings that ran on the larger GPU

These use `python -m depthbench.run` and the main environment (Python 3.12; torch 2.15.0+cu132 there),
with the code and weights of the main README; `run_sets.sh depthbench` runs them all.

| Command | What did not fit 8 GB |
| --- | --- |
| `python -m depthbench.run dp2-h video spring-50` | Depth Pro 2 H+ in video mode at 1920×1080 (peak 8.9 GB) |
| `python -m depthbench.run dp2-l frames-32 spring-sweep` | Depth Pro 2 L with a 32-frame window (peak 7.5 GB, more than the 8 GB card had free) |
| `python -m depthbench.run da3-g video spring-50` (also `sintel-clean`, `canyon`) | DA3 Giant on a whole sequence in one pass (peak 8.4 to 10.9 GB) |
| `python -m depthbench.run pi3x video spring-50` (also `sintel-clean`, `canyon`) | π³X on a whole sequence; not in the post, which leaves π³X out because it most likely trained on Spring |

Two checks of that machine against the 8 GB card: Depth Pro 2 H+ on 20 frames of Spring scene 0001
(`python -m depthbench.run dp2-h image spring-50 --seq 0001 --frames 0:20 --out <folder>`) gave the same
focal length within 0.1% and inverse depth with a median difference of 0.07%; `dp2-l frames-16` on
`spring-sweep` gave the 8 GB card's numbers to every printed digit (AbsRel 0.3185, 68.3% within 25%, F1
17.6, jitter 2.02).

## Files

```
run_clip.sh             the five models on one clip: code, environments, weights, runs, conversion
run_sets.sh             π⁴ and Marigold V2 on the datasets; the depthbench rows above
pi4_clip.py             π⁴ on a folder of frames (pi4.io.load_images, one pass)
pi4_sets.py             π⁴ on every sequence of a depthbench set, video or image
depthcrafter_clip.py    DepthCrafter on a folder of frames, with run.py's settings
iris_z_clip.py          Iris-Z small on a folder of frames
lotus2_clip.py          Lotus-2's infer.py on a folder of frames, transformer loaded in bfloat16
link_frames.py          a set's frames as a folder of links, one folder per sequence (Marigold V2's input)
to_pred_marigold_v2.py  Marigold V2's .npy maps -> pred/<set>/marigold-v2/image/
to_pred_lotus2.py       Lotus-2's .npy maps -> one prediction file
write_meta.py           meta.json for a one-sequence prediction
third_party/marigold-v2/   Marigold V2's scripts/infer.py without the visualizations, with its LICENSE and NOTICE
```

## Licenses

The scripts here are under the repository's Apache License 2.0, except
`third_party/marigold-v2/infer_novis.py`, Huawei's code under its own Apache License 2.0 (LICENSE and
NOTICE beside it). The
weights have their own terms; read the model cards before use: π⁴'s weights are CC BY-NC 4.0; DepthCrafter
is for academic, research and education use only, on Stable Video Diffusion (Stability AI's non-commercial
community license); Marigold V2's weights are Apache-2.0, on Qwen-Image-Edit-2509; Iris-Z is under the
FLUX Non-Commercial License and needs FLUX.2-dev's autoencoder; Lotus-2's weights are Apache-2.0 on
FLUX.1-dev (FLUX.1 [dev] Non-Commercial License).

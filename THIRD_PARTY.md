# Third-party code, weights and data

The code in this repository is under the Apache License 2.0 (`LICENSE`). It wraps each model's official
code, which `scripts/clone_repos.sh` clones at the commits in `third_party/repos.txt` and which is imported
from there, not copied. Everything below comes with its own terms; none of it is redistributed here except
where `large_models/README.md` says otherwise for a patched file. The license column is a pointer, not
advice: read each license before using the code, weights or data for anything.

## Weights

Downloaded by `python -m depthbench.fetch` (revisions pinned in `src/depthbench/fetch.py`) or on first use.

| Model | Hugging Face repository | Weights license |
| --- | --- | --- |
| Depth Anything V2 L | `depth-anything/Depth-Anything-V2-Large` | CC BY-NC 4.0 |
| DA3 Mono L, DA3 Metric L | `depth-anything/DA3MONO-LARGE`, `depth-anything/DA3METRIC-LARGE` | Apache-2.0 |
| DA3 L | `depth-anything/DA3-LARGE-1.1` | CC BY-NC 4.0 by the code's README (the model card says Apache-2.0) |
| Depth Pro | `apple/DepthPro` | Apple research-only |
| Depth Pro 2 S, B, L, H+ | `apple/DepthPro2-*`, `apple/DepthPro2-focal` | Apple research-only |
| UniDepth V2 L | `lpiccinelli/unidepth-v2-vitl14` | CC BY-NC (the code's license) |
| MoGe-2 L, MoGe-3 L | `Ruicheng/moge-2-vitl-normal`, `Ruicheng/moge-3-vitl` | MIT |
| Marigold v1.1 | `prs-eth/marigold-depth-v1-1` | OpenRAIL++ |
| Video Depth Anything L | `depth-anything/Video-Depth-Anything-Large` | CC BY-NC 4.0 |
| VGGT | `facebook/VGGT-1B` | CC BY-NC 4.0 |
| VGGT-Ω | `facebook/VGGT-Omega` (gated) | FAIR noncommercial research license, which also covers outputs |
| Marigold V2, Lotus-2, Iris-Z small, DepthCrafter, π⁴ | see [large_models/README.md](large_models/README.md) | see the model cards |
| Extra rows (Depth Anything V2 S, DA3 G, π³X, DPT-Large, Distill-Any-Depth L, Lotus, Pixel-Perfect Depth) | see `src/depthbench/fetch.py` and, for Lotus, `adapters/lotus.py` | see the model cards |
| DINOv2 L, DINOv3 L (weight comparison and probes of `depthbench.inside`) | `facebook/dinov2-large`, `facebook/dinov3-vitl16-pretrain-lvd1689m` (gated) | Apache-2.0, DINOv3 License |

## Model code

| Repository | Models |
| --- | --- |
| [DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) | Depth Anything V2 |
| [ByteDance-Seed/depth-anything-3](https://github.com/ByteDance-Seed/depth-anything-3) | DA3 Mono, DA3 Metric, DA3 |
| [apple-aiml-research/ml-depth-pro](https://github.com/apple-aiml-research/ml-depth-pro) | Depth Pro, and the boundary metric the tests compare with |
| [apple-aiml-research/ml-depth-pro-2](https://github.com/apple-aiml-research/ml-depth-pro-2) | Depth Pro 2 |
| [lpiccinelli-eth/UniDepth](https://github.com/lpiccinelli-eth/UniDepth) | UniDepth V2 |
| [microsoft/MoGe](https://github.com/microsoft/MoGe) (with utils3d-moge, pipeline and FlexGEMM from its lock) | MoGe-2, MoGe-3 |
| [prs-eth/Marigold](https://github.com/prs-eth/Marigold) | Marigold v1.1 |
| [DepthAnything/Video-Depth-Anything](https://github.com/DepthAnything/Video-Depth-Anything) | Video Depth Anything |
| [facebookresearch/vggt](https://github.com/facebookresearch/vggt), [facebookresearch/vggt-omega](https://github.com/facebookresearch/vggt-omega) | VGGT, VGGT-Ω |
| [yyfz/Pi3](https://github.com/yyfz/Pi3) | π³X |
| [gangweix/pixel-perfect-depth](https://github.com/gangweix/pixel-perfect-depth) | Pixel-Perfect Depth |
| [EnVision-Research/Lotus](https://github.com/EnVision-Research/Lotus) | Lotus |

## Data

Downloaded by the modules in `src/depthbench/datasets/` from their publishers. Read each dataset's terms;
several are for non-commercial research only.

- [Spring](https://spring-benchmark.org/) (training split)
- [MPI Sintel](https://sintel.is.tue.mpg.de/) (training split, clean and final passes)
- [FLSea](https://www.kaggle.com/datasets/viseaonlab/flsea-vi) ([paper](https://arxiv.org/abs/2302.12772), Randall and Treibitz;
  CC BY-NC-SA 4.0), read from a Hugging Face mirror
- [NYU Depth v2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html), [KITTI](https://www.cvlibs.net/datasets/kitti/),
  [DIODE](https://diode-dataset.org/) and [ETH3D](https://www.eth3d.net/), as the evaluation archives the
  Marigold authors publish

The clips are cut from two dive films on Wikimedia Commons, both CC BY 3.0:

- `winch`, the post's clip: Victor Marafona, "Best Wreck dive in Portugal - Madeirense Porto Santo"
  ([Commons](https://commons.wikimedia.org/wiki/File:Best_Wreck_dive_in_Portugal_-_Madeirense_Porto_Santo.webm))
- `wreck`, used by the checks: Maesha, "Plongée – Épave le Cordeca – Porto Santo"
  ([Commons](https://commons.wikimedia.org/wiki/File:PLONGEE_-_EPAVE_LE_CORDECA_-_PORTO_SANTO.webm))

"""Shared paths and settings.

Everything heavy (cloned model repositories, weights, datasets, the clip, predictions, results) lives in
a working directory, ``lab/`` in the checkout by default; set ``DEPTH_LAB`` to put it elsewhere. The
figures of the post are written to ``out/what-depth-models-see/`` (``DEPTH_OUT`` moves ``out/``).

Import this module first in every script: it sets the thread limits before NumPy or PyTorch start
their thread pools (a process per core with one BLAS thread per core can take a machine down).
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, os.environ.get("DEPTH_THREADS", "4"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]  # the checkout, for an editable install
if not (REPO / "pyproject.toml").exists():
    REPO = Path.cwd()
LAB = Path(os.environ.get("DEPTH_LAB", REPO / "lab")).resolve()
OUT = Path(os.environ.get("DEPTH_OUT", REPO / "out")).resolve()
# The prepared probe data of the vision repository (what-vision-models-see), read by inside.probes.
VFM_LAB = Path(os.environ.get("VFM_LAB", REPO.parent / "what-vision-models-see" / "lab")).resolve()

REPOS = LAB / "repos"  # official code of each model at a pinned commit (third_party/repos.txt)
WEIGHTS = LAB / "weights"  # weights that do not live in the Hugging Face cache
DATA = LAB / "data"  # datasets with ground truth, and the clip's source film
CLIPS = LAB / "clips"  # <clip>/<piece>/frames/000001.png ..., <clip>/<piece>/<piece>.mp4
PRED = LAB / "pred"  # pred/<set>/<key>/<setting>/<sequence>.npz + meta.json
RESULTS = LAB / "results"  # results/<set>/<key>/<setting>.json|.npz; results/inside/<name>/<key>.json
PROBES = LAB / "probes"  # per-layer probe results of the depth encoders
LOGS = LAB / "logs"  # one log per run; the hold file
RENDERS = LAB / "renders"  # intermediate frames and videos
HOLD = LOGS / "hold"  # while it exists, queues pause before their next step

SLUG = "what-depth-models-see"
PUBLIC = OUT / SLUG  # the post's videos, charts and diagrams, as the blog serves them

# The clip of the post: `winch` (depthbench.datasets.winch: 60 frames of a dive film of the Madeirense wreck, for
# looking only). DEPTH_CLIP=canyon selects 60 FLSea frames with true depth (`python -m
# depthbench.datasets.flsea clip`), on which three of the larger models were scored.
CLIP = os.environ.get("DEPTH_CLIP", "winch")


def hf_token() -> str | None:
    """The locally stored Hugging Face token, if there is one. Never print it."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    path = Path.home() / ".cache" / "huggingface" / "token"
    return path.read_text().strip() if path.exists() else None


def write_json(path: Path, data, indent: int | None = 1) -> None:
    """Write JSON atomically (a crash mid-write leaves the old file). The temporary name carries the process
    id: two processes writing the same file (the evaluator and a run, say) would otherwise rename each
    other's temporary file away."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=indent, sort_keys=False, allow_nan=True) + "\n")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")

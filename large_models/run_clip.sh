#!/bin/bash
# The five models that do not run on an 8 GB GPU (or need native bfloat16), on one clip: π⁴, DepthCrafter,
# Marigold V2, Iris-Z small and Lotus-2. For each: its official code at the commit the post used, its own
# environment, its weights, the run with its authors' default settings, and the conversion to the files the
# scorer reads (pred/<clip>/<key>/<setting>/p1.npz + meta.json).
#
#   bash large_models/run_clip.sh                                  # all five on the post's clip `winch`
#   DEPTH_CLIP=canyon bash large_models/run_clip.sh lotus-2 iris-z # some of them on the FLSea stretch `canyon`
#
# Models: pi4 depthcrafter marigold-v2 iris-z lotus-2 (default: all, in that order).
# DEPTH_LAB      the lab folder (default: lab/ in the checkout); code goes to repos/, environments to envs/
# DEPTH_CLIP     winch (default) or canyon; cut it first with python -m depthbench.datasets.winch, or
#                python -m depthbench.datasets.flsea clip for canyon
# DEPTHBENCH_PYTHON  the Python of the main installation (default python3), for the conversion steps
# DEPTH_MACHINE  how meta.json names the machine (default "rented RTX A6000 48 GB")
# Hugging Face: FLUX.1-dev (Lotus-2) and FLUX.2-dev (Iris-Z) are gated. Accept their licenses on the Hub,
# then set HF_TOKEN or log in once with `hf auth login`.
# Needs git, uv, a CUDA GPU with native bfloat16 and about 40 GB of memory, and about 140 GB of disk.
# Restartable: each finished step leaves a marker in $DEPTH_LAB/logs/large_models/ok and is skipped.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
LAB=${DEPTH_LAB:-$(dirname "$HERE")/lab}
mkdir -p "$LAB" && LAB=$(cd "$LAB" && pwd)
CLIP=${DEPTH_CLIP:-winch}
PY=${DEPTHBENCH_PYTHON:-python3}
R=$LAB/repos                  # official code
E=$LAB/envs                   # environments made here
F=$LAB/clips/$CLIP/p1/frames  # the clip's frames, 000001.png ...
P=$LAB/pred/$CLIP             # predictions in the scorer's format
W=$LAB/large_models/$CLIP     # official outputs before conversion
L=$LAB/logs/large_models
export DEPTH_LAB=$LAB DEPTH_CLIP=$CLIP PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p "$L/ok" "$R" "$E" "$P" "$W"

stage() {  # NAME COMMAND...: runs once, in a subshell; output in $L/NAME.log
  local name=$1; shift
  [ -f "$L/ok/$name.ok" ] && return 0
  echo "$(date -u '+%F %T') start $name"
  if ( "$@" ) > "$L/$name.log" 2>&1; then
    touch "$L/ok/$name.ok"; echo "$(date -u '+%F %T') done $name"
  else
    echo "$(date -u '+%F %T') FAILED $name (see $L/$name.log)"; return 1
  fi
}

clone() {  # NAME URL COMMIT
  [ -d "$R/$1/.git" ] || git clone -q "$2" "$R/$1" || return 1
  git -C "$R/$1" checkout -q "$3" && echo "$1 $(git -C "$R/$1" log -1 --format='%H %ad' --date=short)"
}

# Environments that live outside a project folder ignore any uv configuration found in the folders above
# (a pyproject.toml with its own package index would otherwise change what gets installed).
noconfig_uv() { UV_NO_CONFIG=1 uv "$@"; }

# --- downloads: one small environment with the Hugging Face client ----------------------------------------
HUB=$E/hub/bin/python
env_hub() { cd "$E" && noconfig_uv venv "$E/hub" --python 3.12 && noconfig_uv pip install --python "$HUB" huggingface_hub hf_xet; }

# --- π⁴ ---------------------------------------------------------------------------------------------------
pi4_code() { clone Pi4 https://github.com/yyfz/Pi4.git ee0d1f041b3b7cf5a7164d23722ec03673eb2e67; }
pi4_env() {
  cd "$R/Pi4" && uv venv "$E/pi4" --python 3.11 && uv pip install --python "$E/pi4/bin/python" -r requirements-cu126.txt &&
  PYTHONPATH="$R/Pi4" "$E/pi4/bin/python" -c "import torch, pi4, flex_gemm; print('torch', torch.__version__, torch.cuda.is_available(), 'bf16', torch.cuda.is_bf16_supported())"
}
pi4_weights() { "$HUB" -c 'from huggingface_hub import snapshot_download; print(snapshot_download("yyfz233/Pi4"))'; }
pi4_run() {
  PYTHONPATH="$R/Pi4" "$E/pi4/bin/python" "$HERE/pi4_clip.py" "$F" "$P/pi4/video/p1.npz" &&
  "$PY" "$HERE/write_meta.py" "$P/pi4/video" pi4 E bf16 "yyfz233/Pi4; large_models/pi4_clip.py: example.py's path, all frames in one pass" "$R/Pi4"
}

# --- DepthCrafter -----------------------------------------------------------------------------------------
depthcrafter_code() { clone DepthCrafter https://github.com/Tencent/DepthCrafter.git e5186120a71ecb56b69f9e89654198b4eadfaf60; }
depthcrafter_env() {
  cd "$R/DepthCrafter" && uv sync && uv pip install --python .venv/bin/python opencv-python-headless==5.1.0.95 &&
  .venv/bin/python -c "import torch, diffusers, xformers; print('torch', torch.__version__, torch.cuda.is_available(), 'diffusers', diffusers.__version__)"
}
depthcrafter_weights() {
  "$HUB" - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download("tencent/DepthCrafter"))
print(snapshot_download("stabilityai/stable-video-diffusion-img2vid-xt", allow_patterns=["*.json", "*fp16*", "*.txt"]))
PY
}
depthcrafter_run() {
  DEPTHCRAFTER_REPO="$R/DepthCrafter" "$R/DepthCrafter/.venv/bin/python" "$HERE/depthcrafter_clip.py" "$F" "$P/depthcrafter/video/p1.npz" &&
  "$PY" "$HERE/write_meta.py" "$P/depthcrafter/video" depthcrafter D fp16 \
    "tencent/DepthCrafter + stabilityai/stable-video-diffusion-img2vid-xt (fp16); large_models/depthcrafter_clip.py: run.py's settings on the clip's PNG frames" "$R/DepthCrafter"
}

# --- Marigold V2 ------------------------------------------------------------------------------------------
marigold_v2_code() { clone marigold-v2 https://github.com/huawei-bayerlab/marigold-v2.git 9926d93b0780de5f64bee20895b25a56a98ffbf8; }
marigold_v2_env() {
  cd "$E" && noconfig_uv venv "$E/marigold-v2" --python 3.10 &&
  noconfig_uv pip install --python "$E/marigold-v2/bin/python" torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128 &&
  noconfig_uv pip install --python "$E/marigold-v2/bin/python" -e "$R/marigold-v2"
}
marigold_v2_weights() {  # into the checkout's assets/, where scripts/infer.py looks; the text encoder is not needed
  cd "$R/marigold-v2" && "$HUB" - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("huawei-bayerlab/marigold-v2-0", local_dir="assets/checkpoints/Marigold-V2",
                  allow_patterns=["depth/Log-stage2/*", "qwen_text_embeddings/*", "*.md", "*.json", "*.yaml"])
snapshot_download("Qwen/Qwen-Image-Edit-2509", local_dir="assets/checkpoints/Qwen-Image-Edit-2509",
                  allow_patterns=["transformer/*", "vae/*", "scheduler/*", "model_index.json"])
PY
}
marigold_v2_run() {
  ( cd "$R/marigold-v2" && "$E/marigold-v2/bin/python" scripts/infer.py --image_dir "$F" --output_dir "$W/marigold-v2" ) &&
  "$PY" "$HERE/to_pred_marigold_v2.py" "$CLIP" "$W/marigold-v2/images/predictions_npy"
}

# --- Iris-Z small -----------------------------------------------------------------------------------------
iris_z_code() { clone iris-z-sdk https://github.com/speridlabs/iris-z-sdk.git 45ac2d270e8418d7e7fdba37dc2d47871603028b; }
iris_z_env() { cd "$R/iris-z-sdk" && uv sync && .venv/bin/python -c "import torch, iris_z; print('torch', torch.__version__, torch.cuda.is_available())"; }
iris_z_weights() {  # FLUX.2-dev is gated: its autoencoder only
  "$HUB" - <<'PY'
from huggingface_hub import snapshot_download, hf_hub_download
print(snapshot_download("speridlabs/iris-z", allow_patterns=["Iris-Z-small/*", "*.json", "*.md"]))
print(hf_hub_download("black-forest-labs/FLUX.2-dev", "ae.safetensors"))
PY
}
iris_z_run() {
  "$R/iris-z-sdk/.venv/bin/python" "$HERE/iris_z_clip.py" "$F" "$P/iris-z-small/image/p1.npz" 1 &&
  "$PY" "$HERE/write_meta.py" "$P/iris-z-small/image" iris-z-small C bf16 "speridlabs/iris-z Iris-Z-small, SDK command-line settings: 1 seed, 4 steps (large_models/iris_z_clip.py)" "$R/iris-z-sdk"
}

# --- Lotus-2 ----------------------------------------------------------------------------------------------
lotus2_code() { clone Lotus-2 https://github.com/EnVision-Research/Lotus-2.git 2d5e4522f7213611184fd31992d0fac17ec36035; }
lotus2_env() {  # the versions the post used; OpenCV's headless build in place of opencv-python (no libGL needed)
  cd "$E" && noconfig_uv venv "$E/lotus-2" --python 3.10 &&
  noconfig_uv pip install --python "$E/lotus-2/bin/python" torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121 &&
  noconfig_uv pip install --python "$E/lotus-2/bin/python" numpy==1.26.4 matplotlib==3.10.0 peft==0.14.0 protobuf==5.29.0 sentencepiece==0.2.0 \
    opencv-python-headless==4.11.0.86 huggingface-hub==0.36.0 diffusers==0.32.2 omegaconf==2.3.0 tabulate==0.9.0 transformers==4.57.6 accelerate &&
  "$E/lotus-2/bin/python" -c "import torch, diffusers, peft, transformers; print('torch', torch.__version__, torch.cuda.is_available(), 'diffusers', diffusers.__version__, 'transformers', transformers.__version__)"
}
lotus2_weights() {  # FLUX.1-dev is gated; infer.py fetches the LoRA weights itself, at their first use
  "$HUB" - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download("jingheya/Lotus-2", allow_patterns=["*depth*", "*.json", "*.md"]))
print(snapshot_download("black-forest-labs/FLUX.1-dev", allow_patterns=["model_index.json", "scheduler/*", "vae/*", "text_encoder/*", "text_encoder_2/*", "tokenizer/*", "tokenizer_2/*", "transformer/*"]))
PY
}
lotus2_run() {
  "$E/lotus-2/bin/python" "$HERE/lotus2_clip.py" "$R/Lotus-2" "$F" "$W/lotus-2" &&
  [ "$(ls "$W/lotus-2/depth_npy" | wc -l)" = "$(ls "$F" | grep -c '\.png$')" ] &&
  "$PY" "$HERE/to_pred_lotus2.py" "$W/lotus-2/depth_npy" "$P/lotus-2/image" &&
  "$PY" "$HERE/write_meta.py" "$P/lotus-2/image" lotus-2 C bf16 \
    "jingheya/Lotus-2 depth (core predictor + detail sharpener + LCM) on black-forest-labs/FLUX.1-dev, infer.py defaults: 10 steps, seed 0" "$R/Lotus-2"
}

# --- main -------------------------------------------------------------------------------------------------
[ -d "$F" ] || { echo "no frames in $F: cut the clip first (see the comments at the top)"; exit 1; }
models=("$@")
[ ${#models[@]} -gt 0 ] || models=(pi4 depthcrafter marigold-v2 iris-z lotus-2)
steps=()
for m in "${models[@]}"; do
  case $m in
    pi4) steps+=(pi4) ;; depthcrafter) steps+=(depthcrafter) ;; marigold-v2) steps+=(marigold_v2) ;;
    iris-z) steps+=(iris_z) ;; lotus-2) steps+=(lotus2) ;;
    *) echo "unknown model $m (pi4 depthcrafter marigold-v2 iris-z lotus-2)"; exit 1 ;;
  esac
done
stage env_hub env_hub || exit 1
for f in "${steps[@]}"; do
  stage "${f}_code" "${f}_code" && stage "${f}_env" "${f}_env" && stage "${f}_weights" "${f}_weights" && stage "${f}_${CLIP}" "${f}_run"
done
ls "$P"/*/*/p1.npz 2>/dev/null

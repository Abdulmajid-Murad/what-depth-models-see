#!/bin/bash
# The runs on datasets with ground truth that need the larger GPU.
#
#   bash large_models/run_sets.sh pi4          # π⁴ on spring-50 and sintel-clean (video and image), canyon (image)
#   bash large_models/run_sets.sh marigold-v2  # Marigold V2 on sintel-clean, spring-50, flsea-500 and the -lite sets
#   bash large_models/run_sets.sh depthbench   # depthbench settings that did not fit 8 GB
#
# Run large_models/run_clip.sh for π⁴ and Marigold V2 first: it clones their code, makes their environments
# and downloads their weights. Prepare the sets as in the main README (Data); canyon is cut with
# python -m depthbench.datasets.flsea clip. DEPTH_LAB, DEPTHBENCH_PYTHON and DEPTH_MACHINE as in run_clip.sh.
# Then score with python -m depthbench.evaluate (see large_models/README.md).
# Restartable: each finished step leaves a marker in $DEPTH_LAB/logs/large_models/ok and is skipped.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
LAB=${DEPTH_LAB:-$(dirname "$HERE")/lab}
mkdir -p "$LAB" && LAB=$(cd "$LAB" && pwd)
PY=${DEPTHBENCH_PYTHON:-python3}
R=$LAB/repos
E=$LAB/envs
W=$LAB/large_models  # frame links and official outputs before conversion
L=$LAB/logs/large_models
export DEPTH_LAB=$LAB PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p "$L/ok" "$W"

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

# π⁴ in its own environment, with depthbench's sources on the path for the sets and the prediction format.
pi4_set() { PYTHONPATH="$(dirname "$HERE")/src" "$E/pi4/bin/python" "$HERE/pi4_sets.py" "$1" "$2"; }

# Marigold V2: the set's frames linked into one folder, infer_novis.py (scripts/infer.py without the
# visualizations) on it, then the conversion.
marigold_v2_set() {
  local s=$1
  "$PY" "$HERE/link_frames.py" "$s" "$W/$s/frames" &&
  cp "$HERE/third_party/marigold-v2/infer_novis.py" "$R/marigold-v2/scripts/infer_novis.py" &&
  ( cd "$R/marigold-v2" && "$E/marigold-v2/bin/python" scripts/infer_novis.py --image_dir "$W/$s/frames" --output_dir "$W/$s/marigold-v2" ) &&
  "$PY" "$HERE/to_pred_marigold_v2.py" "$s" "$W/$s/marigold-v2/images/predictions_npy"
}

[ $# -gt 0 ] || { sed -n 2,12p "$0"; exit 1; }
for what in "$@"; do
  case $what in pi4|marigold-v2|depthbench) ;; *) echo "unknown: $what (pi4, marigold-v2, depthbench)"; exit 1 ;; esac
done
for what in "$@"; do
  case $what in
    pi4)
      for job in "spring-50 video" "sintel-clean video" "canyon image" "sintel-clean image" "spring-50 image"; do
        set -- $job; stage "pi4_$2_$1" pi4_set "$1" "$2"
      done ;;
    marigold-v2)
      for s in sintel-clean spring-50 flsea-500 nyu-lite kitti-lite eth3d-lite diode-lite; do
        stage "marigold_v2_$s" marigold_v2_set "$s"
      done ;;
    depthbench)  # π³X ran too but is not in the post (README.md says why)
      for job in "dp2-l frames-32 spring-sweep" "dp2-h video spring-50" "da3-g video spring-50" "da3-g video sintel-clean" \
                 "da3-g video canyon" "pi3x video spring-50" "pi3x video sintel-clean" "pi3x video canyon"; do
        set -- $job; stage "$1_$2_$3" "$PY" -m depthbench.run "$1" "$2" "$3"
      done ;;
    *) echo "unknown: $what (pi4, marigold-v2, depthbench)"; exit 1 ;;
  esac
done

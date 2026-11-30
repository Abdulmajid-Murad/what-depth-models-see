#!/bin/bash
# MoGe-3's refiner runs FlexGEMM's Triton kernels, which need Triton 3.7.1 (the version MoGe's lock pins);
# PyTorch 2.15 brings Triton 3.9. This puts Triton 3.7.1 in a side folder and writes a python wrapper that
# loads it ahead of the main environment's copy. Plain eager PyTorch does not use Triton.
#
#   bash scripts/triton371_env.sh
#   export DEPTH_PYTHON_TRITON371=$DEPTH_LAB/envs/python-triton371   # depthbench.run then runs MoGe-3 with it
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
lab="${DEPTH_LAB:-$here/lab}"
python="${PYTHON:-$(command -v python)}"
mkdir -p "$lab/envs"
"$python" -m pip install --quiet --no-deps --target "$lab/envs/triton371" triton==3.7.1
cat > "$lab/envs/python-triton371" <<WRAP
#!/bin/sh
PYTHONPATH="$lab/envs/triton371\${PYTHONPATH:+:\$PYTHONPATH}" exec "$python" "\$@"
WRAP
chmod +x "$lab/envs/python-triton371"
echo "export DEPTH_PYTHON_TRITON371=$lab/envs/python-triton371"

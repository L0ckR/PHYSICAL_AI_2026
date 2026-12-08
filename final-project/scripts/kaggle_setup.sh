#!/usr/bin/env bash
# Install the course's locked environment on the Kaggle machine.
set -euo pipefail
cd "$(dirname "$0")/.."
base="${KAGGLE_TEMP_DIR:-/kaggle/temp}/ur5e-capstone"
mkdir -p "$base"
export UV_CACHE_DIR="$base/uv-cache" UV_PYTHON_INSTALL_DIR="$base/python"
if ! command -v uv >/dev/null; then
    python -m pip install --disable-pip-version-check --target "$base/bootstrap" uv
    export PATH="$base/bootstrap/bin:$PATH"
fi
uv python install 3.12
uv venv --allow-existing --python 3.12 "$base/venv"
py="$base/venv/bin/python"
index="${PHYSICAL_AI_TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
uv pip install --python "$py" --index-url "$index" torch==2.7.1 torchvision==0.22.1
uv pip install --python "$py" -r requirements-lock.txt
"$py" -c 'import torch, mujoco; print("MuJoCo", mujoco.__version__, "PyTorch", torch.__version__, "CUDA available", torch.cuda.is_available())'

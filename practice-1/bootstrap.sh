#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
venv="${PANDA_VENV:-/kaggle/working/panda-venv}"
python_bin="$venv/bin/python"
mkdir -p "$(dirname "$venv")"
exec 9>"$venv.setup.lock"
flock 9

if [[ ! -x "$python_bin" ]]; then
    python -m venv "$venv"
fi
if [[ ! -f "$venv/.panda-ppo-ready-v1" ]]; then
    "$python_bin" -m pip install --no-cache-dir uv
    install=("$venv/bin/uv" pip install --no-cache --python "$python_bin")
    "${install[@]}" 'torch==2.6.0' 'torchvision==0.21.0' --index-url https://download.pytorch.org/whl/cu126
    "${install[@]}" 'torch==2.6.0+cu126' 'torchvision==0.21.0+cu126' \
        'playground[learning]==0.1.0' 'jax[cuda12-local]==0.6.2' 'jaxlib==0.6.2' \
        'rsl-rl-lib==5.0.1' 'mujoco==3.5.0' 'mujoco-mjx==3.5.0' 'numpy==2.2.6' \
        'gymnasium[mujoco]==1.3.0' 'imageio[ffmpeg]==2.37.3' 'tensorboard==2.22.0' 'pytest==9.2.0' \
        'brax==0.14.1' 'flax==0.10.7' 'orbax-checkpoint==0.11.39' 'warp-lang==1.19.0' \
        --index https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match
    # JAX 0.6.2 uses cuDNN >=9.8. The local run used these wheels with Torch 2.6.0.
    "${install[@]}" --no-deps 'nvidia-cudnn-cu12==9.8.0.87' \
        'nvidia-cuda-nvcc-cu12==12.6.85' 'nvidia-cuda-cccl-cu12==12.6.77'
fi

"$python_bin" - "$here/assets/franka_emika_panda" <<'PY'
import importlib.util
import sys
from pathlib import Path

source = Path(sys.argv[1]).resolve(strict=True)
assert (source / "mjx_panda.xml").is_file(), source
package = Path(importlib.util.find_spec("mujoco_playground").origin).parent
target = package / "external_deps" / "mujoco_menagerie" / "franka_emika_panda"
target.parent.mkdir(parents=True, exist_ok=True)
if not target.exists():
    if target.is_symlink():
        target.unlink()
    target.symlink_to(source, target_is_directory=True)
assert (target / "mjx_panda.xml").is_file()
PY
source "$here/activate_panda.sh"
"$python_bin" - <<'PY'
import torch
import jax
from mujoco_playground import registry
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules.distribution import GaussianDistribution

if not torch.cuda.is_available():
    raise SystemExit("Требуется ускоритель NVIDIA в настройках Kaggle.")
print("Torch", torch.__version__, torch.cuda.get_device_name(0))
print("JAX", jax.__version__, jax.devices("cuda"))
print("PandaPickCube episode_length", registry.get_default_config("PandaPickCube").episode_length)
PY
touch "$venv/.panda-ppo-ready-v1"

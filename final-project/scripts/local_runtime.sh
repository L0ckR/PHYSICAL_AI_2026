# Source from the repository root in WSL. Ubuntu's OSMesa library is available
# from .runtime/sysroot when it is not installed system-wide.
source .venv/bin/activate
export PATH="$PWD/.runtime/sysroot/usr/bin:$PATH"
export LD_LIBRARY_PATH="$PWD/.runtime/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=osmesa
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
export HF_HOME="$PWD/.runtime/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export MPLCONFIGDIR="$PWD/.runtime/matplotlib" WANDB_MODE=offline HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1

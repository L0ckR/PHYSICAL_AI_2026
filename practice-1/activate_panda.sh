#!/usr/bin/env bash
# Source this file before starting a Python process that uses the shared PPO environment.
export PANDA_VENV="${PANDA_VENV:-/kaggle/working/panda-venv}"
export PANDA_PYTHON="$PANDA_VENV/bin/python"
export PATH="$PANDA_VENV/bin:$PATH"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-/kaggle/temp/panda-jax-cache}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
site="$("$PANDA_PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
for lib in "$site"/nvidia/*/lib; do
    if [[ -d "$lib" ]]; then
        export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done
if [[ -x "$site/nvidia/cuda_nvcc/bin/ptxas" ]]; then
    export PATH="$site/nvidia/cuda_nvcc/bin:$PATH"
    export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_cuda_data_dir=$site/nvidia/cuda_nvcc"
fi

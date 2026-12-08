# Optional. Reuse an existing Linux PyTorch 2.7.1 CUDA build without copying
# its libraries or exposing the other packages in its environment.
: "${PHYSICAL_AI_CUDA_SITE_PACKAGES:?Set this to a Python 3.12 site-packages directory with torch 2.7.1+cu128}"
test -d "$PHYSICAL_AI_CUDA_SITE_PACKAGES/torch-2.7.1+cu128.dist-info" || return 1
overlay="$PWD/.runtime/cuda-imports"
mkdir -p "$overlay"
for package in torch torchgen nvidia triton torch-2.7.1+cu128.dist-info triton-3.3.1.dist-info; do
    test -e "$PHYSICAL_AI_CUDA_SITE_PACKAGES/$package" || return 1
    ln -sfn "$PHYSICAL_AI_CUDA_SITE_PACKAGES/$package" "$overlay/$package" || return 1
done
export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_CACHE_PATH="$PWD/.runtime/cuda-cache"
export TRITON_CACHE_DIR="$PWD/.runtime/triton-cache"

#!/usr/bin/env bash
# Run one stage or the remaining sequence in a Kaggle notebook.
set -euo pipefail
cd "$(dirname "$0")/.."
base="${KAGGLE_TEMP_DIR:-/kaggle/temp}/ur5e-capstone"
py="${PHYSICAL_AI_PYTHON:-$base/venv/bin/python}"
out=runs/ur5e/cup_plate
mkdir -p "$out/kaggle-logs"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
export HF_HOME="$base/hf" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export WANDB_MODE=offline HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$base/matplotlib" MUJOCO_GL="${MUJOCO_GL:-egl}"
jobs="${PHYSICAL_AI_JOBS:-2}"
run() {
    local stage="$1"
    local log="$out/kaggle-logs/$stage.log"
    case "$stage" in
        setup-check)
            "$py" -m physical_ai.scene_tools --robot ur5e --task cup_plate --snapshot "$out/kaggle-logs/check.png" |& tee -a "$log"
            "$py" -c 'import torch; assert torch.cuda.is_available(), "Select a CUDA accelerator before BC"; print(torch.cuda.get_device_name(0))' |& tee -a "$log"
            ;;
        rl) "$py" scripts/run_experiments.py rl |& tee -a "$log" ;;
        data) "$py" scripts/run_experiments.py "$stage" --jobs "$jobs" |& tee -a "$log" ;;
        development|locked)
            "$py" scripts/run_experiments.py "$stage" --jobs "$jobs" --resume-evaluation \
                --egl-devices "${PHYSICAL_AI_EGL_DEVICES:-0}" |& tee -a "$log"
            ;;
        bc) "$py" scripts/run_experiments.py bc --device cuda |& tee -a "$log" ;;
        evidence)
            "$py" scripts/replay_examples.py |& tee -a "$log"
            "$py" scripts/scene_contact_sheet.py locked_test |& tee -a "$log"
            "$py" scripts/plot_training.py |& tee -a "$log"
            "$py" scripts/result_tables.py |& tee -a "$log"
            ;;
        *) echo "Choose setup-check, rl, data, bc, development, locked, evidence or all" >&2; return 2 ;;
    esac
}
case "${1:-all}" in
    all) for stage in setup-check rl data bc development locked evidence; do run "$stage"; done ;;
    *) run "$1" ;;
esac

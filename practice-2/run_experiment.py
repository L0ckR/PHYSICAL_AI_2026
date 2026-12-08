"""Reproduce the course experiments using an unmodified official checkout."""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REWARD_CHANGES = {
    "baseline": None,
    "baseline_151": None,
    "half_iterations": None,
    "box_target_strong": ("box_target", 40.0),
    "qpos_strong": ("robot_target_qpos", 30.0),
    "no_target_reward": ("box_target", 0.0),
}


def run_logged(command, destination, cwd, environment):
    with destination.open("w", encoding="utf-8") as stream:
        subprocess.run(command, cwd=cwd, env=environment, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=REWARD_CHANGES)
    parser.add_argument("--source", type=Path, default=Path("/workspace"))
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--baseline-iters", type=int, default=1001)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--terminal-guard", action="store_true",
                        help="Zero a nonfinite reward only on an already terminal simulation failure")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--evaluation-device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    name = args.experiment
    label = name + ("_guard" if args.terminal_guard else "")
    directory = ROOT / "experiments" / label
    directory.mkdir(parents=True, exist_ok=True)
    if args.num_envs < 1 or args.baseline_iters < 2:
        parser.error("Use a positive environment count and at least two iterations.")
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    for module in ("config.py", "device_utils.py"):
        shutil.copyfile(args.source / module, directory / module)
    inference = (args.source / "inference.py").read_text(encoding="utf-8")
    render_line = "        traj_subset = trajectory[::render_every]"
    if inference.count(render_line) != 1:
        raise RuntimeError("The inference script differs from the course revision.")
    inference = inference.replace(render_line, "        if ep > 0:\n            continue\n" + render_line)
    (directory / "inference.py").write_text(inference, encoding="utf-8")

    training = (args.source / "train.py").read_text(encoding="utf-8")
    change = REWARD_CHANGES[name]
    if change:
        key, value = change
        marker = "    raw_env = registry.load(ENV_NAME, config=env_cfg)"
        if training.count(marker) != 1:
            raise RuntimeError("The training script differs from the course revision.")
        training = training.replace(
            marker, f"    env_cfg.reward_config.scales.{key} = {value!r}\n" + marker)
    if args.terminal_guard:
        shutil.copyfile(ROOT / "terminal_reward.py", directory / "terminal_reward.py")
        marker = "    raw_env = registry.load(ENV_NAME, config=env_cfg)"
        if training.count(marker) != 1:
            raise RuntimeError("The training script differs from the course revision.")
        training = training.replace(marker, marker + "\n    from terminal_reward import track_invalid_terminal_rewards"
                                    + "\n    track_invalid_terminal_rewards(raw_env)")
    (directory / "train.py").write_text(training, encoding="utf-8")
    iterations = args.baseline_iters // 2 if name == "half_iterations" else args.baseline_iters
    if not args.evaluate_only:
        train_command = [sys.executable, "-u", "train.py", "--exp_name", name,
                         "--num_envs", str(args.num_envs), "--max_iters", str(iterations),
                         "--seed", "1"]
        logdir = directory / "logs" / name
        if logdir.exists() and any(logdir.iterdir()):
            raise RuntimeError(f"Existing training output in {logdir}. Select a fresh directory or evaluate the saved checkpoint.")
        start = time.monotonic()
        run_logged(train_command, directory / "training.txt", directory, env)
        (directory / "wall_seconds.txt").write_text(f"{time.monotonic() - start:.1f}\n")

    checkpoint = args.checkpoint
    if checkpoint is None:
        checkpoints = list((directory / "logs" / name).glob("model_*.pt"))
        if not checkpoints:
            raise RuntimeError("No training checkpoint available.")
        checkpoint = max(checkpoints, key=lambda path: int(path.stem.split("_")[-1]))
    inference_args = [sys.executable, "-u", "inference.py", "--checkpoint", str(checkpoint.resolve()),
                      "--episodes", "10", "--seed", "42", "--record", "evaluation.mp4"]
    if args.evaluation_device:
        inference_args += ["--device", args.evaluation_device]
        if args.evaluation_device == "cpu":
            env["JAX_PLATFORMS"] = "cpu"
    run_logged(inference_args, directory / "evaluation.txt", directory, env)


if __name__ == "__main__":
    main()

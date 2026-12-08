"""Export learning curves and the ten held-out episodes from completed PPO runs."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import re
import shutil
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


NAMES = {
    "baseline": "Базовая политика",
    "half_iterations": "Половина обучения",
    "baseline_151": "База на 151 обновлении",
    "box_target_strong": "Награда за цель ×5",
    "qpos_strong": "Награда за позу ×100",
    "no_target_reward": "Без награды за цель",
}
COLORS = ["#253646", "#888888", "#804c8d", "#0072b2", "#ac4e00", "#009973"]
NUMBER = r"[-+\d.eE]+"


def training_curve(path, last, first=0):
    log = path.read_text(encoding="utf-8-sig", errors="replace")
    iterations = re.split(r"Learning iteration\s+(\d+)/\d+", log)
    rows = []
    for iteration, body in zip(iterations[1::2], iterations[2::2]):
        index = int(iteration)
        if index < first:
            continue
        if index > last:
            break
        reward = re.search(rf"Mean reward:\s*({NUMBER})", body)
        elapsed = re.search(r"Time elapsed:\s*(\d+):(\d+):(\d+)", body)
        steps = re.search(r"Total steps:\s*(\d+)", body)
        if elapsed is None or steps is None:
            raise ValueError(f"Missing training data for iteration {index} in {path}")
        hours, minutes, seconds = map(int, elapsed.groups())
        rows.append({"iteration": index + 1, "steps": int(steps[1]),
                     "mean_reward": float(reward[1]) if reward else None,
                     "elapsed_seconds": hours*3600 + minutes*60 + seconds})
    if [row["iteration"] for row in rows] != list(range(first + 1, last + 2)):
        raise ValueError(f"Incomplete training curve in {path}")
    return rows


def eval_episodes(path):
    log = path.read_text(encoding="utf-8-sig", errors="replace")
    parsed = re.findall(rf"Эпизод (\d+)/10:\s*reward = ({NUMBER}), захват: ([✔✘]),\s*"
                        rf"успех: ([✔✘]) \(расстояние до цели = ({NUMBER}) м", log)
    rows = [{"episode": int(ep), "seed": 41 + int(ep), "reward": float(reward), "grasp": int(grasp == "✔"),
             "success": int(success == "✔"), "final_distance_m": float(distance)}
            for ep, reward, grasp, success, distance in parsed]
    if [row["episode"] for row in rows] != list(range(1, 11)):
        raise ValueError(f"Expected ten held-out episodes in {path}")
    official = re.search(r"Итого: захватов (\d+)/10, success rate = (\d+)/10", log)
    if not official or [sum(row[key] for row in rows) for key in ("grasp", "success")] != list(map(int, official.groups())):
        raise ValueError(f"Official totals and individual episodes disagree in {path}")
    if any(not math.isfinite(row["reward"]) or not math.isfinite(row["final_distance_m"]) for row in rows):
        raise ValueError(f"Nonfinite evaluation in {path}")
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-log", required=True, type=Path)
    parser.add_argument("--baseline-resumed-log", type=Path)
    parser.add_argument("--baseline-saved-index", type=int, default=400)
    parser.add_argument("--baseline-checkpoints", required=True, type=Path)
    parser.add_argument("--experiments", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    summary, curves, evaluation = [], [], []
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for (name, label), color in zip(NAMES.items(), COLORS):
        reference = name in ("baseline", "half_iterations", "baseline_151")
        directory = args.experiments / (name if reference else name + "_guard")
        last = {"baseline": 1000, "half_iterations": 500}.get(name, 150)
        log_path = args.baseline_log if reference else directory / "training.txt"
        ckpt = (args.baseline_checkpoints if reference else directory / "logs" / name) / f"model_{last}.pt"
        if reference and args.baseline_resumed_log is not None and last > args.baseline_saved_index:
            curve = training_curve(log_path, args.baseline_saved_index)
            continuation = training_curve(args.baseline_resumed_log, last, args.baseline_saved_index + 1)
            elapsed_offset = curve[-1]["elapsed_seconds"]
            steps_per_iteration = curve[0]["steps"]
            for row in continuation:
                # The resumed RSL logger starts new elapsed-time and step counters.
                row["elapsed_seconds"] += elapsed_offset
                row["steps"] = row["iteration"] * steps_per_iteration
            curve.extend(continuation)
        else:
            curve = training_curve(log_path, last)
        scores = eval_episodes(directory / "evaluation.txt")
        evaluation.extend({"experiment": name, **row} for row in scores)
        curves.extend({"experiment": name, **row} for row in curve)
        digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        summary.append({"experiment": name, "iterations": len(curve), "steps": curve[-1]["steps"],
                        "final_training_mean_reward": curve[-1]["mean_reward"],
                        "training_seconds_in_log": curve[-1]["elapsed_seconds"],
                        "common_eval_mean_reward": round(statistics.mean(row["reward"] for row in scores), 3),
                        "grasps": sum(row["grasp"] for row in scores), "deliveries": sum(row["success"] for row in scores),
                        "episodes": len(scores),
                        "median_final_distance_m": statistics.median(row["final_distance_m"] for row in scores),
                        "checkpoint_sha256": digest})
        if name not in ("half_iterations", "baseline_151"):
            axes[0].plot([row["iteration"] for row in curve], [row["mean_reward"] for row in curve],
                         color=color, label=label, linewidth=1.1)
        else:
            axes[0].scatter([len(curve)], [curve[-1]["mean_reward"]], s=40, marker="D", color=color, label=label, zorder=5)
        axes[1].plot([row["seed"] for row in scores], [row["final_distance_m"] for row in scores],
                     color=color, marker="o", markersize=3, linewidth=1, label=label)
        video = directory / "evaluation.mp4"
        if video.stat().st_size == 0:
            raise ValueError(f"Missing representative video in {directory}")
        videos = args.destination / "videos"
        videos.mkdir(exist_ok=True)
        shutil.copyfile(video, videos / f"{name}.mp4")
    axes[0].set(xlabel="Итерация PPO", ylabel="Средняя тренировочная награда", title="Кривые обучения")
    axes[0].legend(fontsize=7.5, loc="best", frameon=False)
    axes[1].axhline(0.05, color="black", linewidth=1, linestyle="--", label="Порог доставки 5 см")
    axes[1].set(xlabel="Начальное состояние (seed)", ylabel="Расстояние до цели, м", title="Десять контрольных эпизодов")
    axes[1].set_xticks(range(42, 52))
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.savefig(args.destination / "training_and_distance.png", dpi=160)
    plt.close(figure)
    write_csv(args.destination / "training.csv", curves)
    write_csv(args.destination / "rollouts.csv", evaluation)
    write_csv(args.destination / "summary.csv", summary)


if __name__ == "__main__":
    main()

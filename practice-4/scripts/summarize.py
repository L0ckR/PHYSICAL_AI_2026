"""Verify the paired rollouts and export compact CSV evidence and a figure."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODES = {
    "image_mlp": "Камера",
    "both_mlp": "Камера и суставы, MLP",
    "proprio_mlp": "Суставы, MLP",
    "both_identity": "Камера и суставы, напрямую",
}
OUTCOMES = {
    "success": "Доставка",
    "cube not lifted": "Без подъёма",
    "cube dropped after lift": "Падение",
    "target not reached": "Вне цели",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_rollouts(records):
    records.sort(key=lambda row: int(row["episode"]))
    expected_seeds = np.random.RandomState(999).randint(0, 2**31, size=50)
    if len(records) != len(expected_seeds):
        raise ValueError(f"Expected 50 rollouts, found {len(records)}")
    for episode, (record, seed) in enumerate(zip(records, expected_seeds), 1):
        success = int(record["success"])
        maximum, final = float(record["max_cube_z"]), float(record["final_cube_z"])
        if int(record["episode"]) != episode or int(record["seed"]) != seed:
            raise ValueError(f"Unexpected seed or ordering at episode {episode}")
        if success not in (0, 1) or not np.isfinite([maximum, final]).all() or maximum < final:
            raise ValueError(f"Invalid rollout fields in episode {episode}")
        if not 1 <= int(record["steps"]) <= 600 or (not success and int(record["steps"]) != 600):
            raise ValueError(f"Invalid episode duration in episode {episode}")
        expected = "success" if success else "target not reached"
        if not success and maximum < 0.46:
            expected = "cube not lifted"
        elif not success and final < 0.45:
            expected = "cube dropped after lift"
        if expected != record["diagnostic"]:
            raise ValueError(f"Inconsistent diagnostic in episode {episode}")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    summary, success_vectors = [], {}
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    palette = ["#0072b2", "#d55e00", "#009e73", "#8258a0"]
    for (mode, label), color in zip(MODES.items(), palette):
        source = args.models / mode
        configuration = json.loads((source / "config.json").read_text())
        epochs = read_csv(source / "epochs.csv")
        if [int(record["epoch"]) for record in epochs] != list(range(1, 101)):
            raise ValueError(f"Incomplete training history for {mode}")
        best = min(epochs, key=lambda row: float(row["eval_loss"]))
        rollouts = verify_rollouts(read_csv(source / "rollout.csv"))
        outcomes = Counter(record["diagnostic"] for record in rollouts)
        success_vectors[mode] = np.array([int(record["success"]) for record in rollouts], dtype=bool)
        evidence = args.destination / mode
        evidence.mkdir(exist_ok=True)
        shutil.copyfile(source / "config.json", evidence / "config.json")
        shutil.copyfile(source / "epochs.csv", evidence / "epochs.csv")
        write_csv(evidence / "rollout.csv", rollouts)
        with (source / "best.pt").open("rb") as file:
            checksum = hashlib.sha256(file.read()).hexdigest()
        summary.append({
            "mode": mode, "train_episodes": configuration["train"]["episodes"],
            "train_frames": configuration["train"]["frames"], "best_epoch": best["epoch"],
            "best_eval_mse": best["eval_loss"], "last_eval_mse": epochs[-1]["eval_loss"],
            "training_seconds": round(sum(float(record["seconds"]) for record in epochs), 2),
            **{name.replace(" ", "_"): outcomes[name] for name in OUTCOMES},
            "rollouts": len(rollouts), "best_pt_sha256": checksum,
        })
        for axis, field in zip(axes, ("train_loss", "eval_loss")):
            values = np.array([float(record[field]) for record in epochs])
            if not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError(f"Invalid {field} in {mode}")
            axis.plot(range(1, 101), values, color=color, label=label, linewidth=1.6)
            axis.set_yscale("log")
            axis.set_xlabel("Эпоха")
            axis.grid(alpha=0.25, which="both")
    axes[0].set_ylabel("MSE действий")
    axes[0].set_title("Обучающие демонстрации")
    axes[1].set_title("Отложенные демонстрации")
    axes[1].legend(fontsize=8, loc="upper right", frameon=False)
    figure.savefig(args.destination / "loss.png", dpi=160)
    plt.close(figure)
    write_csv(args.destination / "summary.csv", summary)

    comparisons = []
    for first, second in [("both_mlp", "image_mlp"), ("both_mlp", "proprio_mlp"),
                          ("both_mlp", "both_identity")]:
        a, b = success_vectors[first], success_vectors[second]
        comparisons.append({"first": first, "second": second, "both": int((a & b).sum()),
                            "first_only": int((a & ~b).sum()), "second_only": int((~a & b).sum()),
                            "neither": int((~a & ~b).sum())})
    write_csv(args.destination / "paired_rollouts.csv", comparisons)
    print(f"Verified 400 epoch records and 200 complete rollouts in {args.models.name}")


if __name__ == "__main__":
    main()

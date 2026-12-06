"""Print the arrays in a recorded episode and draw an evenly spaced frame grid."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--out", type=Path, default=Path("episode_frames.png"))
    args = parser.parse_args()
    with np.load(args.episode, allow_pickle=False) as data:
        for key in data.files:
            print(f"{key}: shape={data[key].shape} dtype={data[key].dtype}")
        images = data["obs"]
        if not len(images):
            raise ValueError("Empty episode")
        n = min(len(images), 8)
        frames = np.linspace(0, len(images)-1, n, dtype=int)
        fig, axes = plt.subplots(2, 4, figsize=(9, 5), constrained_layout=True)
        for axis in axes.flat:
            axis.axis("off")
        for axis, index in zip(axes.flat, frames):
            axis.imshow(images[index], interpolation="nearest")
            axis.set_title(f"Шаг {index + 1}")
        fig.suptitle("Камера захвата Franka Panda")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out, dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()

"""Fit the image, multimodal, proprioceptive and identity variants with one split."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("train-cache", "eval-cache", "weights", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    script = Path(__file__).with_name("frozen_features.py")
    configs = [("image", "mlp"), ("both", "mlp"), ("proprio", "mlp"), ("both", "identity")]
    for mode, encoder in configs:
        target = args.output / f"{mode}_{encoder}"
        if (target / "last.pt").is_file() and (target / "best.pt").is_file():
            continue
        command = [sys.executable, "-u", str(script), "train", "--mode", mode, "--encoder", encoder,
                   "--train-cache", str(args.train_cache), "--eval-cache", str(args.eval_cache),
                   "--weights", str(args.weights), "--out", str(target), "--epochs", str(args.epochs),
                   "--cuda-graph"]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()

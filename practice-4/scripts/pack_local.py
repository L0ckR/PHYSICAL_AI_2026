"""Convert synchronized successful episodes to a single LeRobot v3 dataset."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collect_data import LeRobotWriter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staging", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args()
    writer = LeRobotWriter(str(args.destination), streaming=args.stream)
    saved = 0
    with (args.staging / "attempts.tsv").open() as ledger:
        while saved < args.count:
            line = ledger.readline()
            if not line:
                if not args.stream:
                    raise ValueError(f"Expected {args.count} finished episodes, found {saved}")
                time.sleep(2)
                continue
            attempt, success = map(int, line.split())
            if not success:
                continue
            path, = args.staging.glob(f"{attempt:07d}_*.npz")
            with np.load(path, allow_pickle=False) as data:
                writer.add_episode(data["obs"], data["state"], data["proprio"], data["actions"])
            saved += 1
            if saved % 25 == 0:
                print(f"{saved}/{args.count}", flush=True)
    writer.finalize()


if __name__ == "__main__":
    main()

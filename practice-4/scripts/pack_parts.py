"""Pack the remaining demonstrations into validated chunks and merge using LeRobot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys

from lerobot.datasets.aggregate import aggregate_datasets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("staging", "first", "parts", "dest"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--size", type=int, default=500)
    args = parser.parse_args()
    args.parts.mkdir(parents=True, exist_ok=True)
    initial = json.loads((args.first / "meta/info.json").read_text())["total_episodes"]

    def pack(offset):
        length = min(args.size, args.count - offset)
        finished = args.parts / f"part-{offset:05d}"
        if finished.is_dir():
            return finished
        # A partial directory retains evidence from an interrupted run.
        index = 0
        while (temporary := args.parts / f".part-{offset:05d}-attempt-{index}").exists():
            index += 1
        command = [sys.executable, "-u", str(Path(__file__).with_name("pack_local.py")),
                   str(args.staging), str(temporary), "--offset", str(offset),
                   "--count", str(length), "--seed", str(args.seed), "--stream"]
        log = args.parts / f"pack-{offset:05d}-{index}.log"
        with log.open("w") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
        info = json.loads((temporary / "meta/info.json").read_text())
        if info["total_episodes"] != length:
            raise RuntimeError(f"Incorrect number of episodes in {temporary}")
        temporary.rename(finished)
        print(f"Finished episodes {offset} to {offset + length - 1}", flush=True)
        return finished

    with ThreadPoolExecutor(args.workers) as executor:
        parts = list(executor.map(pack, range(initial, args.count, args.size)))
    roots = [args.first] + parts
    aggregate_datasets(repo_ids=[f"local/part{i}" for i in range(len(roots))],
                       aggr_repo_id="local/practice4", roots=roots, aggr_root=args.dest)
    info = json.loads((args.dest / "meta/info.json").read_text())
    if info["total_episodes"] != args.count:
        raise RuntimeError("Dataset aggregation omitted episodes")
    print(f"Verified {info['total_episodes']} episodes, {info['total_frames']} frames.", flush=True)


if __name__ == "__main__":
    main()

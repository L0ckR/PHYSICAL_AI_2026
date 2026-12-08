"""Evaluate one model on a fixed sequence of seeds, persisting every episode."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env import PandaPickCubeEnv
from inference import load_bc_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()
    rng = np.random.RandomState(args.seed)
    seeds = [int(rng.randint(0, 2**31)) for _ in range(args.episodes)]
    previous = set()
    if args.out.exists():
        with args.out.open(newline="") as file:
            for record in csv.DictReader(file):
                index = int(record["episode"]) - 1
                if int(record["seed"]) != seeds[index] or index in previous:
                    raise ValueError(f"Invalid record for episode {index + 1}")
                previous.add(index)
    pending = iter(i for i in range(len(seeds)) if i not in previous)
    policy = load_bc_policy(str(args.checkpoint), "cpu")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    create_header = not args.out.exists()
    with args.out.open("a", newline="", encoding="utf-8", buffering=1) as stream:
        writer = csv.writer(stream)
        if create_header:
            writer.writerow(["episode", "seed", "steps", "success", "diagnostic", "max_cube_z", "final_cube_z"])
        def reset(env):
            ep = next(pending, None)
            if ep is None:
                return None
            image = env.reset(seed=seeds[ep])
            return (env, ep, image, 0)
        envs = []
        try:
            for _ in range(min(args.batch, len(seeds) - len(previous))):
                env = PandaPickCubeEnv()
                if not policy.use_image:
                    # The policy never consumes RGB in the proprio-only run.
                    env._get_obs = lambda: None
                envs.append(env)
            active = [reset(env) for env in envs]
            with torch.inference_mode():
                while active:
                    images = proprio = None
                    if policy.use_image:
                        image_array = np.stack([obs for _, _, obs, _ in active])
                        images = torch.from_numpy(image_array).permute(0, 3, 1, 2).float() / 255.0
                    if policy.use_proprio:
                        proprio = torch.from_numpy(np.stack([env.get_proprio() for env, _, _, _ in active]))
                    actions = policy(obs=images, proprio=proprio).numpy()
                    next_states = []
                    for (env, ep, _, steps), action in zip(active, actions, strict=True):
                        obs, success, done = env.step(action)
                        if done:
                            writer.writerow([ep + 1, seeds[ep], steps + 1, int(success),
                                             env.get_rollout_diagnostic(), env._max_cube_z,
                                             float(env.data.xpos[env._cube_body_id][2])])
                            stream.flush()
                            entry = reset(env)
                        else:
                            entry = (env, ep, obs, steps + 1)
                        if entry is not None:
                            next_states.append(entry)
                    active = next_states
        finally:
            for env in envs:
                env.close()


if __name__ == "__main__":
    main()

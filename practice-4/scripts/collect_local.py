"""Collect real expert rollouts on a machine with native OpenGL, resumably.

On systems with a separate LeRobot environment, successful trajectories are
staged in compressed NPZ files and imported into LeRobot by pack_local.py.
Both passes use the same expert, physics, seed and episode termination rules.
The first pass omits the camera because the expert reads only privileged state.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env import PandaPickCubeEnv


def initialize(weights_path):
    global env, layers, camera
    with np.load(weights_path, allow_pickle=False) as archive:
        layers = [(archive[f"net.{i}.weight"], archive[f"net.{i}.bias"]) for i in [0, 2, 4, 6]]
    env = PandaPickCubeEnv()
    camera = env._get_obs


def action_for(state):
    for weight, bias in layers[:-1]:
        state = weight @ state + bias
        negative = state < 0
        state[negative] = np.expm1(state[negative])
    weight, bias = layers[-1]
    return np.tanh(weight @ state + bias)


def run_episode(seed, render):
    env._get_obs = camera if render else lambda: None
    image = env.reset(seed=seed)
    images, states, proprios, actions = [], [], [], []
    for step in range(env.episode_length):
        state = env.get_privileged_state()
        action = action_for(state)
        if render:
            images.append(image)
            states.append(state[:8])
            proprios.append(env.get_proprio())
            actions.append(action)
        image, success, done = env.step(action)
        if done:
            break
    return success, step + 1, (images, states, proprios, actions)


def attempt(job):
    directory, index, seed = job
    path = directory / f"{index:07d}_{seed}.npz"
    if path.exists():
        return index, True
    success, steps, _ = run_episode(seed, render=False)
    if success:
        repeated, new_steps, values = run_episode(seed, render=True)
        if not repeated or new_steps != steps:
            raise RuntimeError(f"Replay drift at seed {seed}: {steps} vs {new_steps}")
        temporary = path.with_suffix(".partial.npz")
        np.savez_compressed(temporary, obs=values[0], state=values[1], proprio=values[2],
                            actions=values[3], seed=seed, success=True)
        temporary.replace(path)
    return index, success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(args.seed)
    ledger = args.directory / "attempts.tsv"
    records = ledger.read_text().splitlines() if ledger.exists() else []
    start = len(records)
    saved = sum(int(line.split("\t")[1]) for line in records)
    rng.randint(0, 2**31, size=start)
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(args.weights,)) as pool:
        with ledger.open("a", buffering=1) as log:
            while saved < args.count:
                batch = min(args.workers * 2, args.count - saved)
                jobs = [(args.directory, start + i, int(rng.randint(0, 2**31))) for i in range(batch)]
                for index, success in pool.map(attempt, jobs):
                    print(index, int(success), sep="\t", file=log)
                    saved += int(success)
                    print(f"saved={saved}/{args.count} attempts={index + 1}", flush=True)
                start += batch


if __name__ == "__main__":
    main()

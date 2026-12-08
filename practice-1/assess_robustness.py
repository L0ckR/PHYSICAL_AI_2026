"""Reproduce the course's 10-episode grasp test and save selected rollouts.

Run with the official ap-physicalai-1 repository on PYTHONPATH. Positions are
absolute MuJoCo coordinates in metres, as accepted by inference.py.
"""

import argparse
import csv
from pathlib import Path

import imageio.v2 as imageio
import jax
import torch

import inference


EPISODES = 10
SEED = 42


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    directory = args.checkpoint.parent
    runner = inference.build_runner(str(args.checkpoint), args.device)
    policy = runner.get_inference_policy(device=args.device)
    cfg = inference.registry.get_default_config(inference.ENV_NAME)
    inference.apply_mjx_overrides_to_playground_cfg(cfg)
    env = inference.registry.load(inference.ENV_NAME, config=cfg)
    dict_obs = isinstance(env.observation_size, dict)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    results = []

    def evaluate(label, x=None, y=None, noise=0.0, video=None):
        torch.manual_seed(SEED)
        writer = None
        if video:
            writer = imageio.get_writer(directory / video, fps=1 / env.dt / 2)
        episodes = []
        try:
            for index in range(EPISODES):
                seed = SEED + index
                trajectory, reward, grasp, success, error = inference.rollout_single_episode(
                    env, policy, jax.random.PRNGKey(seed), cfg.episode_length,
                    dict_obs, reset, step, cube_x=x, cube_y=y, obs_noise=noise,
                )
                if writer:
                    for frame in env.render(trajectory[::2], height=480, width=640):
                        writer.append_data(frame)
                episodes.append({
                    "condition": label, "cube_x_m": x, "cube_y_m": y,
                    "obs_noise": noise, "seed": seed, "grasp": int(grasp),
                    "success": int(success), "reward": reward, "final_error_m": error,
                })
        finally:
            if writer:
                writer.close()

        if video is None or label == "in_domain":
            results.extend(episodes)
            with (directory / "rollouts.csv").open("w", newline="") as file:
                csv_writer = csv.DictWriter(file, fieldnames=episodes[0].keys())
                csv_writer.writeheader()
                csv_writer.writerows(results)
        grasps = sum(r["grasp"] for r in episodes)
        successes = sum(r["success"] for r in episodes)
        mean_reward = sum(r["reward"] for r in episodes) / EPISODES
        print(f"{label}: grasp={grasps}/10 success={successes}/10 reward={mean_reward:.3f}", flush=True)
        return grasps

    baseline = evaluate("in_domain", video="exp1_indomain.mp4")
    target = baseline / 2
    # The first two coordinates come from the lesson. The Panda XML puts the
    # home cube at x=0.7. Additional trials approach that training range.
    positions = [
        (0.15, 0.1), (0.25, 0.15), (0.40, 0.12), (0.45, 0.10),
        (0.50, 0.10), (0.55, 0.10), (0.60, 0.10), (0.7, 0.10),
        (0.72, 0.24), (0.72, 0.30), (0.72, 0.36), (0.7, 0.0),
    ]
    noises = [0.02, 0.05, 0.10, 0.20, 0.15, 0.075, 0.035, 0.30, 0.40, 0.01]
    for kind, trials, video in [
        ("position", [{"x": x, "y": y} for x, y in positions], "exp2_far.mp4"),
        ("noise", [{"noise": n} for n in noises], "exp3_noise.mp4"),
    ]:
        best_delta = float("inf")
        tested = []
        for i, params in enumerate(trials, 1):
            label = f"{kind}_{i:02}"
            score = evaluate(label, **params)
            tested.append((params, score))
            delta = abs(score - target)
            if delta < best_delta:
                best_delta, best_label, best_params, best_score = delta, label, params, score
            if i >= 2 and best_delta <= 1:
                break
        # If the coarse grid straddled the target without hitting it, refine
        # between the nearest measured pair on opposite sides.
        for j in range(6):
            if best_delta <= 1:
                break
            pairs = [
                (sum((a[k] - b[k]) ** 2 for k in a), a, b)
                for a, sa in tested for b, sb in tested
                if sa < target < sb
            ]
            if not pairs:
                break
            _, a, b = min(pairs, key=lambda pair: pair[0])
            mid = {k: (a[k] + b[k]) / 2 for k in a}
            label = f"{kind}_refine_{j+1:02}"
            score = evaluate(label, **mid)
            tested.append((mid, score))
            if abs(score - target) < best_delta:
                best_delta, best_label, best_params, best_score = abs(score - target), label, mid, score
        repeated = evaluate(best_label, **best_params, video=video)
        print(f"{video}: {best_label}, {best_params}, repeat={repeated}, first={best_score}", flush=True)


if __name__ == "__main__":
    main()

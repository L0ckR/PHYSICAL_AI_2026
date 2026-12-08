"""Replay selected episodes from sealed evaluation results and measure failure modes."""
import csv
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from physical_ai.env import ManipulationEnv
from physical_ai.evaluate import checkpoint_policy

RUN = ROOT / "runs/ur5e/cup_plate"


class ReplayMismatch(RuntimeError):
    """The recorded replay does not match the stored episode."""


def replay(result_path, row, checkpoint):
    result = json.loads(result_path.read_text())
    model, observation, metadata = checkpoint_policy(checkpoint, result["kind"], "ur5e", "cup_plate")
    if metadata["sha256"] != result["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint changed for {result_path}")
    folder = RUN / "examples"
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{result_path.stem}-{row['seed']}"
    with ManipulationEnv("ur5e", "cup_plate", parameters=result["parameters"]) as env:
        state, _ = env.reset(seed=row["seed"])
        if hasattr(model, "reset"):
            model.reset()
        start = env.data.body("cup0").xpos.copy()
        trace = []
        video = folder / f"{stem}.mp4"
        temporary = folder / f"{stem}.partial.mp4"
        with imageio.get_writer(temporary, fps=20, codec="libx264", macro_block_size=1) as writer:
            for step in range(1, result["max_steps"] + 1):
                image = env.render()
                writer.append_data(image)
                observation_value = state if observation == "state" else {"rgb":image, "proprio":env.proprio()}
                state, _, done, timeout, info = env.step(model(observation_value))
                cup = env.data.body("cup0")
                trace.append({"step":step,
                              "lift_m":float(cup.xpos[2] - start[2]),
                              "xy_goal_error_m":float(np.linalg.norm(cup.xpos[:2] - env.goals[0, :2])),
                              "grasp_distance_m":float(np.linalg.norm(cup.xpos - env.data.site("grasp").xpos)),
                              "upright_cosine":float(cup.xmat.reshape(3,3)[2,2]),
                              "min_finger_opening_m":float(np.min(env.data.qpos[env.jaw_q])),
                              "stable_steps":int(info["stable_steps"])})
                if done or timeout:
                    break
    if info["is_success"] != row["success"] or len(trace) != row["steps"]:
        temporary.unlink()
        raise ReplayMismatch(f"Replay differs from stored evaluation: {stem}")
    temporary.replace(video)
    with (folder / f"{stem}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=trace[0].keys())
        writer.writeheader()
        writer.writerows(trace)
    return {"video":video.relative_to(ROOT).as_posix(), "seed":row["seed"], "failure":row["failure"],
            "steps":len(trace), "max_lift_m":max(r["lift_m"] for r in trace),
            "min_grasp_distance_m":min(r["grasp_distance_m"] for r in trace),
            "min_goal_xy_error_m":min(r["xy_goal_error_m"] for r in trace),
            "peak_stable_steps":max(r["stable_steps"] for r in trace), "final":trace[-1]}


if __name__ == "__main__":
    from export_demonstrations import main as export_demonstrations
    export_demonstrations()
    examples = []
    for model, condition in [("baseline","base"), ("proprio","base"),
                             ("proprio","locked_test-*"), ("robust","locked_test-*")]:
        files = sorted((RUN / "evaluation").glob(f"{model}-{condition}-60000.json"))
        if not files:
            raise RuntimeError(f"Missing sealed evaluation for {model} in {condition}")
        records = [(p, row) for p in files for row in json.loads(p.read_text())["episodes"]]
        failures = [(p, r) for p,r in records if not r["success"]]
        # Show different termination reasons or scene shifts when available.
        chosen = []
        for path, row in failures or records:
            if not chosen or all((path, row["failure"]) != (p, r["failure"]) for p,r in chosen):
                chosen.append((path, row))
            if len(chosen) == 2:
                break
        if len(chosen) == 1 and len(failures) > 1:
            chosen.append(next((p,r) for p,r in failures if (p,r) != chosen[0]))
        confirmed = 0
        attempted = set()
        for path, row in chosen + (failures or records):
            key = path, row["seed"]
            if key in attempted:
                continue
            attempted.add(key)
            try:
                example = replay(path, row, RUN / model / "best.ts")
            except ReplayMismatch as error:
                print(error, file=sys.stderr, flush=True)
                continue
            examples.append(example)
            confirmed += 1
            if confirmed == len(chosen):
                break
        if not confirmed:
            raise RuntimeError(f"No matching replay for {model} in {condition}")
    (RUN / "examples/index.json").write_text(json.dumps(examples, indent=2))

"""Run the preregistered UR5e/cup_plate comparisons from the project root."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PLAN = json.loads((ROOT / "configs/experiment_plan.json").read_text())
RUNS = ROOT / "runs/ur5e/cup_plate"
DATA = ROOT / "data/ur5e/cup_plate"
COMMON = ["--robot", PLAN["robot"], "--task", PLAN["task"]]


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")
    return path


def run(module, *args, env=None):
    command = [sys.executable, "-m", "physical_ai." + module, *map(str, args)]
    print(subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def evaluate(kind, checkpoint, name, seed, scene=None, *, resume=False, device=None):
    out = RUNS / "evaluation" / f"{name}-{seed}.json"
    if not out.exists():
        extra = ["--parameters", scene] if scene else []
        if resume:
            extra.append("--resume")
        environment = dict(os.environ, MUJOCO_EGL_DEVICE_ID=str(device)) if device is not None else None
        run("evaluate", *COMMON, "--checkpoint", checkpoint, "--kind", kind,
            "--episodes", 50, "--seed", seed, "--out", out, *extra, env=environment)
    elif resume:
        print(f"Reuse complete evaluation {out.name}", flush=True)
    record = json.loads(out.read_text())
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    expected_scene = json.loads(scene.read_text()) if scene else {}
    if (record["checkpoint_sha256"] != digest or record["parameters"] != expected_scene
            or record["max_steps"] != 1000 or record["kind"] != kind
            or (record["robot"], record["task"]) != (PLAN["robot"], PLAN["task"])
            or [e["seed"] for e in record["episodes"]] != list(range(seed, seed + 50))):
        raise ValueError(f"Stale evaluation: {out}")
    return record["successes"]


def train_experts():
    base_recipe = ROOT / "configs/ppo_calibrated.json"
    normal = RUNS / "ppo"
    alternative = RUNS / "ppo-low-lr"
    target = "/".join([PLAN["robot"], PLAN["task"]])
    run("train_curriculum", "--recipe", base_recipe, "--target", target, "--out", normal)
    recipe = json.loads(base_recipe.read_text())
    changed = recipe["outputs"][target]
    nodes = {item["id"]: item for item in recipe["stages"]}
    nodes[changed]["train"]["learning_rate"] = 0.0001
    alternate_recipe = dump(RUNS / "ppo-low-lr-recipe.json", recipe)
    parent = nodes[changed]
    while parent.get("resume_from") or parent.get("transfer_from"):
        key = parent.get("resume_from") or parent["transfer_from"]
        stage = alternative / key
        stage.mkdir(parents=True, exist_ok=True)
        for name in ("recipe_node.json", "last.zip", "last.json"):
            if not (stage / name).is_file():
                shutil.copy2(normal / key / name, stage / name)
        parent = nodes[key]
    run("train_curriculum", "--recipe", alternate_recipe, "--target", target, "--out", alternative)
    candidates = [p / "experts" / target / "last.zip" for p in (normal, alternative)]
    scores = [evaluate("rl", p, "expert-" + p.parents[3].name, 50000) for p in candidates]
    if max(scores) < 40:
        raise RuntimeError(f"No expert has passed 40/50: {scores}. Development required.")
    chosen = candidates[scores.index(max(scores))]
    dump(RUNS / "selected-expert.json", {"path":str(chosen.relative_to(ROOT)), "development_successes":scores})


def expert():
    return ROOT / json.loads((RUNS / "selected-expert.json").read_text())["path"]


def scene_files(split):
    folder = RUNS / "scenes"
    configs = PLAN["scenes"][split]
    files = [dump(folder / f"{split}-{i}.json", scene) for i, scene in enumerate(configs)]
    return files, dump(folder / f"{split}-bank.json", configs)


def collect(name, count, seed, attempts, bank=None):
    directory = DATA / name
    if directory.exists():
        manifest = json.loads((directory / "manifest.json").read_text())
        provenance = [json.loads(row) for row in (directory / "meta/provenance.jsonl").read_text().splitlines()]
        digest = hashlib.sha256(expert().read_bytes()).hexdigest()
        bank_values = json.loads(bank.read_text()) if bank else [{}]
        if (manifest["format"] != "lerobot_v3" or not manifest["only_success"]
                or manifest["requested"] != count or len(provenance) != count
                or any(not r["success"] or r["expert_sha256"] != digest
                       or not seed <= r["seed"] < seed + attempts
                       or r["parameters"] != bank_values[(r["seed"] - seed) % len(bank_values)]
                       for r in provenance)):
            raise RuntimeError(f"Existing dataset has incomplete or incompatible provenance: {directory}")
        return
    # The 1000-frame storage pilot used 529,948 bytes after finalization and
    # about 6.8 MB for intermediate PNGs. Reserve extra space for motion,
    # codec variance and the final ZIP in addition to the system disk margin.
    free = shutil.disk_usage(ROOT).free
    estimated = 8 * 529948 * count + 2 * 6800000
    if free < estimated + 3 * 1024**3:
        raise OSError(f"Available storage {free:,} bytes is too low for {name}; "
                      f"estimated batch allowance {estimated:,} bytes plus system margin.")
    extra = ["--scene-bank", bank] if bank else []
    run("data", *COMMON, "--checkpoint", expert(), "--out", directory, "--episodes", count,
        "--seed", seed, "--max-attempts", attempts, *extra)


def train_bc(name, train_set, val_set, device, *options):
    out = RUNS / name
    history = out / "history.json"
    if history.exists() and len(json.loads(history.read_text())) == 30 and (out / "best.ts").is_file():
        return
    run("bc", "--train-dir", DATA / train_set, "--val-dir", DATA / val_set, "--out", out,
        "--epochs", 30, "--seed", 0, "--device", device, "--decoded-cache-gib", 12, *options)


def demonstrations(jobs):
    # Select under the dynamics used to collect data and evaluate BC. A
    # platform change can alter contact trajectories even at the same seed.
    variants = ("ppo","ppo-low-lr")
    candidates = [RUNS / v / "experts" / PLAN["robot"] / PLAN["task"] / "last.zip" for v in variants]
    scores = [evaluate("rl", checkpoint, "collection-expert-" + v, 50000)
              for checkpoint,v in zip(candidates, variants)]
    if max(scores) < 40:
        raise RuntimeError(f"No candidate passed the collection runtime gate: {scores}")
    selected = candidates[scores.index(max(scores))]
    dump(RUNS / "selected-expert.json", {"path":selected.relative_to(ROOT).as_posix(),
         "development_successes":scores, "selection_runtime":"collection runtime"})
    def collect_augmented(split, name, n, seed, attempts):
        files, bank = scene_files(split)
        for scene in files:
            if evaluate("rl", expert(), "expert-" + scene.stem, 50000, scene) < 40:
                raise RuntimeError(f"Scene {scene} needs a documented smaller perturbation.")
        collect(name, n, seed, attempts, bank)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [
            pool.submit(collect, "train",100,1000,500),
            pool.submit(collect, "val",20,10000,100),
            pool.submit(collect_augmented, "train","aug-train",100,20000,500),
            pool.submit(collect_augmented, "development","aug-val",20,30000,100),
        ]
        for future in futures:
            future.result()


def train_policies(device):
    train_bc("baseline", "train", "val", device)
    train_bc("proprio", "train", "val", device, "--use-proprio")
    train_bc("proprio-25", "train", "val", device, "--use-proprio", "--max-train-episodes", 25)
    train_bc("robust", "aug-train", "aug-val", device, "--use-proprio")


def compare(split, seed, jobs, resume=False, egl_devices=0):
    files, _ = scene_files(split)
    requests = []
    for name in ("baseline","proprio","proprio-25","robust"):
        checkpoint = RUNS / name / "best.ts"
        requests.append(("bc", checkpoint, name + "-base", seed))
        if name in ("proprio","robust"):
            for scene in files:
                requests.append(("bc", checkpoint, name + "-" + scene.stem, seed, scene))
    requests.append(("rl", expert(), "selected-expert-base", seed))
    if split == "locked_test":
        for variant in ("ppo", "ppo-low-lr"):
            checkpoint = RUNS / variant / "experts" / PLAN["robot"] / PLAN["task"] / "last.zip"
            requests.append(("rl", checkpoint, "expert-" + variant, seed))
    def worker(index):
        device = (index % egl_devices) if egl_devices else None
        for request in requests[index::jobs]:
            try:
                evaluate(*request, resume=resume, device=device)
            except subprocess.CalledProcessError as error:
                if resume and error.returncode == 75:
                    return False
                raise
        return True

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        completed = list(pool.map(worker, range(jobs)))
    if not all(completed):
        raise SystemExit(75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("rl", "data", "bc", "development", "locked"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--jobs", type=int, default=1, help="Independent rollouts or dataset partitions in parallel.")
    parser.add_argument("--resume-evaluation", action="store_true")
    parser.add_argument("--egl-devices", type=int, default=0, help="Distribute evaluation workers over the visible GPUs.")
    args = parser.parse_args()
    if args.step == "rl":
        train_experts()
    elif args.step == "data":
        demonstrations(args.jobs)
    elif args.step == "bc":
        train_policies(args.device)
    elif args.step == "development":
        compare("development", 50000, args.jobs, args.resume_evaluation, args.egl_devices)
    else:
        from seal_models import seal
        seal()
        compare("locked_test", 60000, args.jobs, args.resume_evaluation, args.egl_devices)

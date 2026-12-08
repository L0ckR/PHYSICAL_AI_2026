"""Verify and package one finished local submission, including data and evaluation evidence."""
import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/ur5e/cup_plate"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_submission(output):
    expert = ROOT / read(RUN / "selected-expert.json")["path"]
    expert_sha = digest(expert)
    models = dict(rl=expert, bc_baseline=RUN / "baseline/best.ts",
                  bc_proprio=RUN / "proprio/best.ts", bc_robust=RUN / "robust/best.ts")
    for path in models.values():
        if digest(path) != read(path.with_suffix(".json"))["sha256"]:
            raise ValueError(f"Model metadata hash mismatch: {path}")
    for name in ("baseline","proprio","proprio-25","robust","selected-expert"):
        expected = 50
        rec = read(RUN / "evaluation" / f"{name}-base-60000.json")
        if rec["n"] != expected or [r["seed"] for r in rec["episodes"]] != list(range(60000,60000+expected)):
            raise ValueError(f"Incorrect locked evaluation for {name}")
    for name in ("proprio","robust"):
        for i in range(3):
            heldout = read(RUN / "evaluation" / f"{name}-locked_test-{i}-60000.json")
            if heldout["n"] != 50:
                raise ValueError(f"Incorrect held-out scene evaluation: {name}-{i}")
    for folder, count in (("train",100),("val",20),("aug-train",100),("aug-val",20)):
        base = ROOT / "data/ur5e/cup_plate" / folder
        if read(base / "manifest.json")["accepted"] != count:
            raise ValueError(f"Dataset incomplete: {base}")
        provenance = [json.loads(line) for line in (base / "meta/provenance.jsonl").read_text().splitlines()]
        if len(provenance) != count or any(not r["success"] or r["expert_sha256"] != expert_sha for r in provenance):
            raise ValueError(f"Invalid demonstration provenance: {folder}")
    for required in ("figures/ppo.png","figures/bc.png","examples/index.json","examples/demonstrations.json"):
        if not (RUN / required).is_file():
            raise FileNotFoundError(required)
    if "## Результаты" not in (ROOT / "REPORT.md").read_text(encoding="utf-8"):
        raise ValueError("Report has not been filled with final results")
    submission = dict(schema=1, report="REPORT.md", models=[dict(robot="ur5e", task="cup_plate",
                      **{k: p.relative_to(ROOT).as_posix() for k,p in models.items()})])
    (ROOT / "submission.json").write_text(json.dumps(submission, indent=2) + "\n")
    if (ROOT / ".git").exists():
        tracked = subprocess.check_output(["git","ls-files","-z"], cwd=ROOT).decode().split("\0")
    else:
        tracked = (ROOT / "source-files.txt").read_text(encoding="utf-8").splitlines()
    paths = {ROOT / n for n in tracked if n}
    paths.update(ROOT / n for n in ("REPORT.md","submission.json","configs/experiment_plan.json",
                 "scripts/run_experiments.py","scripts/package_submission.py","scripts/replay_examples.py","scripts/export_demonstrations.py",
                 "scripts/plot_training.py","scripts/result_tables.py","scripts/scene_contact_sheet.py","scripts/seal_models.py","scripts/local_cuda_runtime.sh",
                 "scripts/local_runtime.sh","scripts/local_visual_runtime.ps1"))
    paths.update(p for p in (ROOT / "data/ur5e/cup_plate").rglob("*") if p.is_file())
    paths.update(p for p in RUN.rglob("*") if p.is_file())
    for name in ("scene.png","pytest.log","windows-visual-tests-fixed.log","cuda-compat-tests.log",
                 "render-backend-check.json","native-smoke-eval.json"):
        paths.add(ROOT / "runs/validation" / name)
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".part")
    already_compressed = {".mp4",".png",".zip",".pt",".ts",".parquet"}
    checksums = []
    with zipfile.ZipFile(temp, "w", allowZip64=True) as archive:
        for path in sorted(paths):
            name = path.relative_to(ROOT).as_posix()
            kind = zipfile.ZIP_STORED if path.suffix in already_compressed else zipfile.ZIP_DEFLATED
            archive.write(path, name, compress_type=kind)
            checksums.append(f"{digest(path)}  {name}")
        archive.writestr("SHA256SUMS", "\n".join(checksums) + "\n", compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(temp) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"ZIP CRC check failed for {bad}")
    temp.replace(output)
    print(output, output.stat().st_size, digest(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    build_submission(parser.parse_args().out)

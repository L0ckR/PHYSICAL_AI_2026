"""Verify development results and record model identities before held-out evaluation."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/ur5e/cup_plate"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seal():
    selected = ROOT / read(RUN / "selected-expert.json")["path"]
    models = {"selected-expert": selected}
    for model in ("baseline", "proprio", "proprio-25", "robust"):
        models[model] = RUN / model / "best.ts"
    for variant in ("ppo", "ppo-low-lr"):
        models[variant] = RUN / variant / "experts/ur5e/cup_plate/last.zip"
    manifest = {}
    for name, path in models.items():
        sha = digest(path)
        if read(path.with_suffix(".json"))["sha256"] != sha:
            raise ValueError(f"Unverified model: {name}")
        if name in ("ppo", "ppo-low-lr"):
            tests = [f"collection-expert-{name}"]
        else:
            tests = [f"{name}-base"]
        if name in ("proprio", "robust"):
            tests.extend(f"{name}-development-{i}" for i in range(3))
        for test in tests:
            result = read(RUN / "evaluation" / f"{test}-50000.json")
            if (result["checkpoint_sha256"] != sha or result["n"] != 50
                    or [r["seed"] for r in result["episodes"]] != list(range(50000, 50050))):
                raise ValueError(f"Incomplete development result: {test}")
            if name == "selected-expert" and result["successes"] < 40:
                raise ValueError("Selected expert is below 40/50")
        manifest[name] = dict(path=path.relative_to(ROOT).as_posix(), sha256=sha)
    target = RUN / "frozen-for-locked-test.json"
    if target.exists():
        if read(target)["models"] != manifest:
            raise ValueError("Model identities changed after the held-out evaluation was sealed")
        return
    with target.open("x", encoding="utf-8") as stream:
        json.dump(dict(time_utc=datetime.now(timezone.utc).isoformat(), models=manifest), stream, indent=2)


if __name__ == "__main__":
    seal()

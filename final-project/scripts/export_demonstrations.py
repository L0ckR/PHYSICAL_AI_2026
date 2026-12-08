"""Export whole recorded LeRobot episodes for the report."""
import json
import sys
from pathlib import Path

import imageio.v2 as imageio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from physical_ai.data import EpisodeDataset

DATA = ROOT / "data/ur5e/cup_plate"
OUT = ROOT / "runs/ur5e/cup_plate/examples"


def export_clip(dataset, index, path):
    with imageio.get_writer(path, fps=20, codec="libx264", macro_block_size=1) as writer:
        for frame_idx in range(dataset.offsets[index], dataset.offsets[index+1]):
            rgb, _, _ = dataset[frame_idx]
            image = rgb.permute(1,2,0).mul(255).round().clamp(0,255).byte().numpy()
            writer.append_data(image)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    examples = []
    for split, index in (("train",0), ("val",0), ("aug-train",1)):
        dataset = EpisodeDataset(DATA / split)
        meta = dataset.metadata[index]
        if not meta["success"]:
            raise ValueError(f"Unsuccessful episode in {split}")
        clip = OUT / f"demo-{split}-{meta['seed']}.mp4"
        export_clip(dataset, index, clip)
        examples.append(dict(split=split, episode_index=index, seed=meta["seed"], frames=meta["length"],
                             parameters=meta["parameters"], expert_sha256=meta["expert_sha256"],
                             video=clip.relative_to(ROOT).as_posix()))
    (OUT / "demonstrations.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

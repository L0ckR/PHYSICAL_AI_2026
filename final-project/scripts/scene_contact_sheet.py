"""Render the planned single-variable changes for visual inspection."""
import argparse
import json
import sys
from pathlib import Path
import mujoco
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from physical_ai.env import ManipulationEnv

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("split", choices=("train","development","locked_test"))
args = parser.parse_args()
scenes = json.loads((ROOT / "configs/experiment_plan.json").read_text())["scenes"][args.split]
scenes = [{}] + scenes
width, height = 330, 205
sheet = Image.new("RGB", (2 * width, ((len(scenes) + 1) // 2) * (height + 24)), "#ffffff")
draw = ImageDraw.Draw(sheet)
for i, parameters in enumerate(scenes):
    with ManipulationEnv("ur5e","cup_plate",parameters=parameters) as env:
        env.reset(seed=80004)
        with mujoco.Renderer(env.model, height=height, width=width) as renderer:
            renderer.update_scene(env.data, camera="overview")
            panel = Image.fromarray(renderer.render())
    x, y = (i % 2) * width, (i // 2) * (height + 24)
    sheet.paste(panel, (x, y))
    name = "base" if not parameters else f"{args.split}-{i-1}: {next(iter(parameters))}"
    draw.text((x+6, y+height+3), name, fill="black")
dst = ROOT / "runs/ur5e/cup_plate/scenes" / f"{args.split}.png"
dst.parent.mkdir(parents=True, exist_ok=True)
sheet.save(dst)
print(dst)

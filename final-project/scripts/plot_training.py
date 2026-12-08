"""Plot observed curriculum and BC optimization traces from their saved logs."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/ur5e/cup_plate"
OUT = RUN / "figures"
OUT.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(2, 1, figsize=(9.4, 6), sharex=True, constrained_layout=True)
offset = 0
for stage in sorted((RUN / "ppo").glob("stage_*")):
    if not (stage / "last.json").exists():
        continue
    with (stage / "progress.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    stage_id = int(stage.name[6:])
    config = json.loads((stage / "config.json").read_text())
    batch = config["n_steps"] * config["n_envs"]
    steps = [(offset + int(r["time/iterations"]) * batch)/1000 for r in rows]
    color = "#006c77" if stage_id % 2 == 0 else "#358e93"
    for ax, col in zip(axes, ("rollout/success_rate","rollout/ep_rew_mean")):
        observed = [(s, float(r[col])) for s,r in zip(steps, rows) if r.get(col)]
        if observed:
            ax.plot(*zip(*observed), color=color, lw=1.5)
        if stage_id:
            ax.axvline(offset/1000, color="#e1e4e6", lw=.65, zorder=-1)
    if stage_id == 27 and (RUN / "ppo-low-lr" / stage.name / "progress.csv").is_file():
        with (RUN / "ppo-low-lr" / stage.name / "progress.csv").open(newline="") as stream:
            other = list(csv.DictReader(stream))
        for ax, col in zip(axes, ("rollout/success_rate","rollout/ep_rew_mean")):
            points = [((offset + int(r["time/iterations"]) * batch)/1000, float(r[col]))
                      for r in other if r.get(col)]
            if points:
                ax.plot(*zip(*points), color="#c65324", label="Последняя стадия с LR 0,0001", lw=1.7)
                ax.legend(loc="best", frameon=False, fontsize=8)
    offset += len(rows) * batch
axes[0].set_ylabel("Успехи в curriculum")
axes[0].yaxis.set_major_formatter(PercentFormatter(1))
axes[0].set_ylim(-.04, 1.04)
axes[0].set_title("PPO · результаты учебных эпизодов по стадиям", loc="left")
axes[1].set_ylabel("Средняя награда")
axes[1].set_xlabel("Переходы по всей цепочке обучения, тыс.")
for ax in axes:
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top","right"]].set_visible(False)
fig.savefig(OUT / "ppo.png", dpi=170)
plt.close(fig)

models = {"baseline":("Только RGB", "#3884b2"), "proprio":("RGB и состояние", "#006c77"),
          "proprio-25":("RGB и состояние · 25 эпизодов", "#9d6c1a"),
          "robust":("RGB и состояние · новые сцены", "#a04670")}
available = [(name, title, color) for name, (title, color) in models.items()
             if (RUN / name / "history.json").exists()]
if available:
    fig, axes = plt.subplots(1,2, figsize=(10.5,4.2), sharey=True, constrained_layout=True)
    for name,title,color in available:
        history = json.loads((RUN / name / "history.json").read_text())
        for ax, key in zip(axes, ("train_mse","val_mse")):
            ax.plot([row["epoch"] for row in history], [row[key] for row in history],
                    lw=1.6, color=color, label=title)
    for ax,title in zip(axes, ("Обучающие эпизоды", "Валидационные эпизоды")):
        ax.set_title(title, loc="left")
        ax.set_xlabel("Эпоха")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Средняя квадратичная ошибка действий")
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "bc.png", dpi=170)
    plt.close(fig)

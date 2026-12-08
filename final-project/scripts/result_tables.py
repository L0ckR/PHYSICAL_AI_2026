"""Print Markdown tables derived from the completed run's logs."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "runs/ur5e/cup_plate"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def percent(record):
    lo, hi = record["wilson_95"]
    return f"{record['successes']}/{record['n']} ({100*record['success_rate']:.0f}%, ДИ {100*lo:.0f}–{100*hi:.0f}%)"


def eval_row(name, seed=60000):
    return read(R / "evaluation" / f"{name}-{seed}.json")


def paired_results(first, second):
    a = {r["seed"]: r["success"] for r in eval_row(first)["episodes"]}
    b = {r["seed"]: r["success"] for r in eval_row(second)["episodes"]}
    if a.keys() != b.keys() or len(a) != 50:
        raise ValueError(f"Unmatched final resets for {first} and {second}")
    improved = sum(b[k] and not a[k] for k in a)
    declined = sum(a[k] and not b[k] for k in a)
    return improved, declined, 100 * (improved - declined) / len(a)


def output():
    print("### Настройки PPO\n")
    print("| Эксперт | Допуск на seed 50000 | Итог на seed 60000 |\n|---|---|---|")
    for model,label in (("ppo","Исходный рецепт"),("ppo-low-lr","LR финальной стадии 0,0001")):
        print(f"| {label} | {percent(eval_row('collection-expert-'+model,50000))} | {percent(eval_row('expert-'+model))} |")
    print("\n### Демонстрации\n")
    print("| Выборка | Успешные эпизоды / попытки сбора | Кадры | Первый и последний принятые seeds |\n|---|---:|---:|---:|")
    for name in ("train","val","aug-train","aug-val"):
        directory = ROOT/"data/ur5e/cup_plate"/name
        meta = [json.loads(v) for v in (directory/"meta/provenance.jsonl").read_text().splitlines()]
        manifest = read(directory/"manifest.json")
        print(f"| {name} | {manifest['accepted']}/{len(manifest['attempts'])} | "
              f"{sum(r['length'] for r in meta)} | {meta[0]['seed']}–{meta[-1]['seed']} |")
    expert = ROOT / read(R/"selected-expert.json")["path"]
    with expert.open("rb") as stream:
        print("\nSHA-256 выбранного эксперта — `" + hashlib.file_digest(stream, "sha256").hexdigest() + "`.")
    print("\n### Политики на исходной сцене\n")
    print("| Модель | Эпоха | MSE на валидации | Разработка | Итог |\n|---|---:|---:|---|---|")
    for name in ("selected-expert","baseline","proprio","proprio-25","robust"):
        epoch, mse = "—", "—"
        if name != "selected-expert":
            epoch = read(R/name/"best.json")["epoch"]
            mse = f"{read(R/name/'history.json')[epoch-1]['val_mse']:.6f}"
        print(f"| {name} | {epoch} | {mse} | {percent(eval_row(name+'-base',50000))} | {percent(eval_row(name+'-base'))} |")
    print("\n### Устойчивость мультимодальных моделей\n")
    print("| Разбиение | Изменение сцены | Исходное обучение | Обучение с вариациями |\n|---|---|---|---|")
    for split,seed,label in (("development",50000,"Разработка"),("locked_test",60000,"Итог")):
        for i,change in enumerate(("Угол обзора","Яркость","Цвет столешницы")):
            suffix = f"-{split}-{i}"
            print(f"| {label} | {change} | {percent(eval_row('proprio'+suffix,seed))} | {percent(eval_row('robust'+suffix,seed))} |")
    print("\n### Результаты на парных стартах\n")
    print("Каждая строка сопоставляет две политики на одних и тех же 50 итоговых стартах. "
          "Столбцы показывают, в скольких эпизодах успех принадлежал только одной из политик.\n")
    print("| Замена | Успех только после замены | Успех только до замены | Изменение, п. п. |\n|---|---:|---:|---:|")
    pairs = [("PPO, уменьшение LR","expert-ppo","expert-ppo-low-lr"),
             ("Добавление проприоцепции","baseline-base","proprio-base"),
             ("Расширение с 25 до 100 эпизодов","proprio-25-base","proprio-base"),
             ("Обучение с вариациями · исходная сцена","proprio-base","robust-base")]
    for i, change in enumerate(("угол обзора","яркость","столешница")):
        pairs.append((f"Обучение с вариациями · {change}",f"proprio-locked_test-{i}",f"robust-locked_test-{i}"))
    for label, first, second in pairs:
        improved, declined, delta = paired_results(first, second)
        print(f"| {label} | {improved} | {declined} | {delta:+.0f} |")


if __name__ == "__main__":
    output()

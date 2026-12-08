"""Resume the course PPO run after its last completed, numbered update."""

import hashlib
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "course"))
import train


def main():
    run_dir = ROOT / "logs" / "my_first_run"
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    end = int(cfg["max_iterations"])
    accepted = []
    for candidate in run_dir.glob("model_*.pt"):
        match = re.fullmatch(r"model_(\d+)\.pt", candidate.name)
        if match and 400 <= int(match.group(1)) < end:
            accepted.append((int(match.group(1)), candidate))
    if not accepted:
        raise FileNotFoundError(f"В {run_dir} отсутствует исходный model_400.pt")
    iteration, checkpoint = max(accepted)
    if iteration == 400:
        expected = "5ae2cae1142dd5577e68e8efb78a69aa9825c0601d01d8541e03dcc8f0464bbf"
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Контрольная сумма {checkpoint} отличается от исходной")
    if iteration + 1 == end:
        print(f"Все {end} обновлений уже сохранены в {checkpoint}")
        return

    device = "cuda:0"
    env_cfg = train.registry.get_default_config(train.ENV_NAME)
    train.apply_mjx_overrides_to_playground_cfg(env_cfg)
    raw_env = train.registry.load(train.ENV_NAME, config=env_cfg)
    train.torch.manual_seed(cfg["seed"])
    env = train.wrapper_torch.RSLRLBraxWrapper(
        raw_env, num_actors=4096, seed=cfg["seed"], episode_length=env_cfg.episode_length,
        action_repeat=1, device_rank=train.rslrl_brax_wrapper_jax_device_rank(device),
    )
    env.device = train.torch.device(device)
    env.cfg = {}
    runner = train.OnPolicyRunner(env, cfg, str(run_dir), device=device)
    runner.load(str(checkpoint), map_location=device)
    if runner.current_learning_iteration != iteration:
        raise ValueError(f"Внутренняя итерация отличается от имени {checkpoint.name}")
    # RSL-RL 5 saves after each numbered update and restarts its range at current_learning_iteration.
    runner.current_learning_iteration += 1
    remaining = end - runner.current_learning_iteration
    print(f"Загружен {checkpoint.name}. Продолжение с {iteration+1} по {end-1}, {remaining} обновлений.", flush=True)
    runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=False)


if __name__ == "__main__":
    main()

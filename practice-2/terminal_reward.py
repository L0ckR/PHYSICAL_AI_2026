"""Handle a nonfinite reward only when MuJoCo already terminated an invalid state.

Playground 0.1.0 detects NaN in qpos/qvel and marks the transition terminal,
but the NaN from reward computation otherwise reaches the learner before reset.
"""
import jax.numpy as jnp


def track_invalid_terminal_rewards(env):
    original_reset, original_step = env.reset, env.step

    def reset(rng):
        state = original_reset(rng)
        return state.replace(metrics={**state.metrics, "invalid_terminal": jnp.float32(0)})

    def step(state, action):
        result = original_step(state, action)
        invalid = result.done.astype(bool) & ~jnp.isfinite(result.reward)
        metrics = {key: jnp.where(invalid & ~jnp.isfinite(value), 0.0, value)
                   for key, value in result.metrics.items()}
        metrics["invalid_terminal"] = invalid.astype(jnp.float32)
        return result.replace(reward=jnp.where(invalid, 0.0, result.reward), metrics=metrics)

    env.reset, env.step = reset, step
    return env

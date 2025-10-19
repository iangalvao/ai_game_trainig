from typing import Dict

def compute_reward(prev_state: Dict, action: int, next_state: Dict, cfg: dict) -> float:
    w = cfg.get("reward_weights", {})
    r = 0.0
    # step penalty first
    r += w.get("step_penalty", -0.01)
    # goal
    if next_state.get("at_goal", False):
        r += w.get("goal", 1.0)
    return float(r)


def make_annealer(total_steps: int, final_scale: float = 0.0):
    def f(step: int):
        t = min(1.0, step / max(1, total_steps))
        return (1 - t) + t * final_scale
    return f

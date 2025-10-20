from typing import Dict
import numpy as np

# Actions
UP=0; DOWN=1; LEFT=2; RIGHT=3; WAIT=4

# Tiles
EMPTY=0; WALL=1; GOAL=5

MOVE = {
    UP: (-1, 0),
    DOWN: (1, 0),
    LEFT: (0, -1),
    RIGHT: (0, 1),
    WAIT: (0, 0),
}


def in_bounds(y: int, x: int, H: int, W: int) -> bool:
    """Return True if (y, x) lies within [0..H)×[0..W)."""
    return 0 <= y < H and 0 <= x < W


def step_transition(state: Dict, action: int, rng: np.random.Generator, cfg: dict):
    """Apply one environment step with wall/bounds blocking.

    Args:
      state: Previous state dict.
      action: Discrete action (UP/DOWN/LEFT/RIGHT/WAIT).
      rng: Seeded NumPy generator (reserved for stochastic dynamics).
      cfg: Env configuration dictionary.

    Returns:
      Tuple of (next_state, terminated, truncated).
    """
    H, W = state["grid"].shape
    y, x = state["agent_pos"]
    dy, dx = MOVE.get(int(action), (0,0))
    ny, nx = y + dy, x + dx

    bumped = False
    # clamp to bounds
    if not in_bounds(ny, nx, H, W):
        ny, nx = y, x
        bumped = True
    else:
        # wall block
        if state["grid"][ny, nx] == WALL:
            ny, nx = y, x
            bumped = True

    step_count = state["step_count"] + 1
    max_steps = state["max_steps"]

    at_goal = (ny, nx) == tuple(state["goal_pos"])

    next_state = {
        "grid": state["grid"],
        "agent_pos": (ny, nx),
        "goal_pos": state["goal_pos"],
        "step_count": step_count,
        "max_steps": max_steps,
        "at_goal": at_goal,
        "bumped": bumped,
    }

    terminated = bool(at_goal)
    truncated = bool(step_count >= max_steps and not terminated)

    return next_state, terminated, truncated

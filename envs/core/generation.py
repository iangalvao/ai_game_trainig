import numpy as np
from typing import Dict, Tuple

Tile = int
EMPTY: Tile = 0
GOAL: Tile = 5


def generate_level(rng: np.random.Generator, H: int, W: int) -> Dict:
    """M0: trivial empty grid with fixed start (0,0) and goal (H-1,W-1)."""
    grid = np.zeros((H, W), dtype=np.int8)
    start = (0, 0)
    goal = (H - 1, W - 1)
    grid[goal] = GOAL
    return {
        "grid": grid,
        "agent_pos": start,
        "goal_pos": goal,
    }

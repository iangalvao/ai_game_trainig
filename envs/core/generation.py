import numpy as np
from typing import Dict, Tuple
from collections import deque

Tile = int
EMPTY: Tile = 0
WALL: Tile = 1
GOAL: Tile = 5


def has_path(grid: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int]) -> bool:
    """Check reachability with BFS on non-wall cells.

    Args:
      grid: 2D tile map where walls are marked with WALL (1).
      start: (y, x) start cell.
      goal: (y, x) goal cell.

    Returns:
      True if a path of 4-neighbor moves exists from start to goal.
    """
    H, W = grid.shape
    sy, sx = start
    gy, gx = goal
    if grid[sy, sx] == WALL or grid[gy, gx] == WALL:
        return False
    seen = np.zeros_like(grid, dtype=bool)
    q = deque([(sy, sx)])
    seen[sy, sx] = True
    while q:
        y, x = q.popleft()
        if (y, x) == (gy, gx):
            return True
        for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
            ny, nx = y+dy, x+dx
            if 0 <= ny < H and 0 <= nx < W and not seen[ny, nx] and grid[ny, nx] != WALL:
                seen[ny, nx] = True
                q.append((ny, nx))
    return False


def generate_level(rng: np.random.Generator, H: int, W: int, wall_density: float = 0.10) -> Dict:
    """Create a random map with walls and a guaranteed path from start to goal.

    Start is (0, 0) and goal is (H-1, W-1). If the sampled map is not traversable,
    we resample (with an upper bound) until reachable.

    Args:
      rng: Seeded NumPy generator.
      H: Grid height.
      W: Grid width.
      wall_density: Probability of placing a wall on a tile.

    Returns:
      Level dict: {'grid', 'agent_pos', 'goal_pos'}.
    """
    start = (0, 0)
    goal = (H - 1, W - 1)
    for _ in range(10_000):  # regenerate until valid; upper bound to avoid infinite loop
        grid = np.zeros((H, W), dtype=np.int8)
        # sample walls
        if wall_density > 0:
            mask = rng.random((H, W)) < float(wall_density)
            grid[mask] = WALL
        # ensure start/goal are free
        grid[start] = EMPTY
        grid[goal] = GOAL  # mark goal tile (also non-wall semantics)
        # path check
        tmp = grid.copy()
        tmp[goal] = EMPTY  # treat goal as traversable for BFS
        if has_path(tmp, start, goal):
            return {
                "grid": grid,
                "agent_pos": start,
                "goal_pos": goal,
            }
    # fallback: empty grid if we somehow failed
    grid = np.zeros((H, W), dtype=np.int8)
    grid[goal] = GOAL
    return {"grid": grid, "agent_pos": start, "goal_pos": goal}

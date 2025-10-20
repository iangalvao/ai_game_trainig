from envs.core.generation import generate_level, has_path
import numpy as np


def test_path_exists_after_generation():
    rng = np.random.default_rng(0)
    lvl = generate_level(rng, 9, 9, wall_density=0.2)
    grid = lvl["grid"].copy()
    start = lvl["agent_pos"]
    goal = lvl["goal_pos"]
    grid[goal] = 0  # treat GOAL as traversable
    assert has_path(grid, start, goal)

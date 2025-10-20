# envs/visual.py
"""Rendering helpers for GridMiner.

Provides a pure function `render_rgb` that turns a state dict into an
RGB uint8 image. Kept separate so env.render() stays thin and we can
unit-test visuals without touching the environment.
"""

from typing import Dict, Tuple
import numpy as np

# Palette defaults (BGR-friendly or RGB-agnostic)
_COLOR_BG   = np.array([240, 240, 240], dtype=np.uint8)
_COLOR_WALL = np.array([ 60,  60,  60], dtype=np.uint8)
_COLOR_GOAL = np.array([ 80, 170,  90], dtype=np.uint8)
_COLOR_AGENT= np.array([ 30, 120, 240], dtype=np.uint8)
_COLOR_GRID = np.array([210, 210, 210], dtype=np.uint8)

def _paint_cell(img: np.ndarray, y: int, x: int, tile: int, color: np.ndarray):
    """Fill one tile (y, x) with color in-place."""
    img[y:y+tile, x:x+tile, :] = color

def render_rgb(state: Dict, tile: int = 16) -> np.ndarray:
    """Render an RGB image from the env state.

    Args:
      state: Environment state dict with keys:
        - 'grid': (H, W) np.int8 map (WALL=1, GOAL=5, others=0..).
        - 'agent_pos': (y, x) tuple.
      tile: Pixel size per cell.

    Returns:
      RGB uint8 image of shape (H*tile, W*tile, 3).
    """
    grid: np.ndarray = state["grid"]
    H, W = grid.shape
    img = np.empty((H*tile, W*tile, 3), dtype=np.uint8)
    # background
    img[:] = _COLOR_BG

    # light grid lines
    for y in range(H):
        for x in range(W):
            yy = y * tile
            xx = x * tile
            # grid lines as a light border
            img[yy:yy+1, xx:xx+tile, :] = _COLOR_GRID
            img[yy:yy+tile, xx:xx+1, :] = _COLOR_GRID

    # draw walls and goal
    WALL = 1
    GOAL = 5
    for y in range(H):
        for x in range(W):
            yy = y * tile
            xx = x * tile
            if grid[y, x] == WALL:
                _paint_cell(img, yy, xx, tile, _COLOR_WALL)
            elif grid[y, x] == GOAL:
                _paint_cell(img, yy, xx, tile, _COLOR_GOAL)

    # agent on top
    ay, ax = state["agent_pos"]
    _paint_cell(img, ay*tile, ax*tile, tile, _COLOR_AGENT)
    return img

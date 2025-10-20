# envs/interfaces.py
"""
Typed interfaces (protocols) for GridMiner components.

These are contracts only; they contain no behavior and should remain stable.
Use them in tests and call sites to ensure refactors don’t break the API.
"""

from typing import Protocol, Tuple, Dict, Callable, Optional
import numpy as np

class LevelGenerator(Protocol):
    def __call__(self, rng: np.random.Generator, H: int, W: int, wall_density: float = ...) -> Dict:
        """Create an episode-level dictionary for the environment.

        Args:
            rng: Numpy random generator (seeded per episode).
            H: Grid height (rows).
            W: Grid width (cols).
            wall_density: Probability (0..1) to place a wall on a free tile.

        Returns:
            Dict with at least: {"grid": np.ndarray[int8](H,W),
                                 "agent_pos": tuple[int,int],
                                 "goal_pos": tuple[int,int]}
        """

class PathChecker(Protocol):
    def __call__(self, grid: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int]) -> bool:
        """Return True if a free path exists from start to goal."""

class Transition(Protocol):
    def __call__(self, state: Dict, action: int, rng: np.random.Generator, cfg: dict) -> Tuple[Dict, bool, bool]:
        """Apply one step; returns (next_state, terminated, truncated)."""

class RewardFn(Protocol):
    def __call__(self, prev_state: Dict, action: int, next_state: Dict, cfg: dict) -> float:
        """Compute scalar reward for a transition."""

Annealer = Callable[[int], float]
"""Callable mapping a global step integer -> shaping scale factor."""

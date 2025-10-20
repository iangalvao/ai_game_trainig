import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .core.generation import generate_level
from .core.mechanics import step_transition, WALL
from .core.rewards import compute_reward
from .visual import render_rgb

class GridMinerEnv(gym.Env):
    """Gymnasium-compatible 2D grid env (M1: walls + reachability).

    Observation (H, W, 3): one-hot channels for [agent, goal, walls].
    Action space: Discrete(5) → [UP, DOWN, LEFT, RIGHT, WAIT].
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 15}

    def __init__(self, config=None, render_mode=None, seed=None):
        super().__init__()
        self.cfg = config or {}
        self.render_mode = render_mode
        self.rng = np.random.default_rng(seed)
        self.H = int(self.cfg.get("H", 7))
        self.W = int(self.cfg.get("W", 7))
        self.max_steps = int(self.cfg.get("max_steps", 100))
        self.wall_density = float(self.cfg.get("densities", {}).get("wall", 0.10))
        # M1 observation: agent, goal, walls
        self.C = 3
        self.observation_space = spaces.Box(0.0, 1.0, (self.H, self.W, self.C), dtype=np.float32)
        self.action_space = spaces.Discrete(5)
        self.state = None

    def seed(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def reset(self, *, seed=None, options=None):
        """Start a new episode; returns (observation, info)."""
        if seed is not None:
            self.seed(seed)
        lvl = generate_level(self.rng, self.H, self.W, wall_density=self.wall_density)
        self.state = {
            **lvl,
            "step_count": 0,
            "max_steps": self.max_steps,
            "at_goal": False,
            "bumped": False,
        }
        obs = self._obs(self.state)
        return obs, {}

    def step(self, action):
        """Apply one action; returns (obs, reward, terminated, truncated, info)."""
        ns, terminated, truncated = step_transition(self.state, int(action), self.rng, self.cfg)
        r = compute_reward(self.state, action, ns, self.cfg)
        self.state = ns
        return self._obs(self.state), r, terminated, truncated, {}
    
    def _obs(self, s):
        """Build observation tensor from state (agent, goal, walls)."""        
        agent = np.zeros((self.H, self.W), dtype=np.float32)
        goal = np.zeros((self.H, self.W), dtype=np.float32)
        walls = (s["grid"] == WALL).astype(np.float32)
        ay, ax = s["agent_pos"]
        gy, gx = s["goal_pos"]
        agent[ay, ax] = 1.0
        goal[gy, gx] = 1.0
        return np.stack([agent, goal, walls], axis=-1)

    def render(self):
        """Render the current state.

        For 'rgb_array' mode, returns an RGB uint8 image.
        For 'human' mode, prints a tiny ASCII grid (non-blocking).
        """
        mode = self.render_mode or "rgb_array"
        if mode == "rgb_array":
            tile = int(self.cfg.get("tile_size", 16))
            return render_rgb(self.state, tile=tile)
        elif mode == "human":
            # Minimal ASCII for now to avoid GUI deps
            grid = self.state["grid"]
            ay, ax = self.state["agent_pos"]
            gy, gx = self.state["goal_pos"]
            chars = {0: ".", 1: "#", 5: "G"}
            lines = []
            for y in range(self.H):
                row = []
                for x in range(self.W):
                    if (y, x) == (ay, ax):
                        row.append("A")
                    else:
                        row.append(chars.get(int(grid[y, x]), "."))
                lines.append("".join(row))
            print("\\n".join(lines))
        else:
            raise NotImplementedError(f"Unsupported render mode: {mode}")
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .core.generation import generate_level
from .core.mechanics import step_transition
from .core.rewards import compute_reward

class GridMinerEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 15}

    def __init__(self, config=None, render_mode=None, seed=None):
        super().__init__()
        self.cfg = config or {}
        self.render_mode = render_mode
        self.rng = np.random.default_rng(seed)
        self.H = int(self.cfg.get("H", 7))
        self.W = int(self.cfg.get("W", 7))
        self.max_steps = int(self.cfg.get("max_steps", 100))
        # For M0, observation is a simple one-hot on two planes: agent and goal.
        self.C = 2
        self.observation_space = spaces.Box(0.0, 1.0, (self.H, self.W, self.C), dtype=np.float32)
        self.action_space = spaces.Discrete(5)
        self.state = None

    def seed(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.seed(seed)
        lvl = generate_level(self.rng, self.H, self.W)
        self.state = {
            **lvl,
            "step_count": 0,
            "max_steps": self.max_steps,
            "at_goal": False,
        }
        obs = self._obs(self.state)
        return obs, {}

    def step(self, action):
        ns, terminated, truncated = step_transition(self.state, int(action), self.rng, self.cfg)
        r = compute_reward(self.state, action, ns, self.cfg)
        self.state = ns
        return self._obs(self.state), r, terminated, truncated, {}

    def _obs(self, s):
        agent = np.zeros((self.H, self.W), dtype=np.float32)
        goal = np.zeros((self.H, self.W), dtype=np.float32)
        ay, ax = s["agent_pos"]
        gy, gx = s["goal_pos"]
        agent[ay, ax] = 1.0
        goal[gy, gx] = 1.0
        return np.stack([agent, goal], axis=-1)

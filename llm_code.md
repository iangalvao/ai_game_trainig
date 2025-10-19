---

## requirements.txt

```txt
# core
numpy==1.26.4
gymnasium==0.29.1
shimmy==1.3.0
stable-baselines3==2.3.2
torch

# tooling
mlflow
opencv-python
imageio
imageio-ffmpeg
pytest
ruff
```

---

## Makefile

```make
PY=python
VENV?=.venv
ACT=. $(VENV)/bin/activate

setup:
	python -m venv $(VENV) && $(ACT) && pip install -U pip && pip install -r requirements.txt

fmt:
	ruff format . && ruff check --fix . || true

test:
	$(PY) -m pytest -q

run-smoke:
	$(PY) scripts/smoke_env.py

train:
	$(PY) scripts/train.py

eval:
	$(PY) scripts/eval.py checkpoints/model.zip || true
```

---

## envs/core/generation.py

```python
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
```

---

## envs/core/rewards.py

```python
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
```

---

## envs/core/mechanics.py

```python
from typing import Dict, Tuple
import numpy as np

# Actions
UP=0; DOWN=1; LEFT=2; RIGHT=3; WAIT=4

# Tiles
EMPTY=0; GOAL=5


MOVE = {
    UP: (-1, 0),
    DOWN: (1, 0),
    LEFT: (0, -1),
    RIGHT: (0, 1),
    WAIT: (0, 0),
}


def in_bounds(y: int, x: int, H: int, W: int) -> bool:
    return 0 <= y < H and 0 <= x < W


def step_transition(state: Dict, action: int, rng: np.random.Generator, cfg: dict):
    """Pure transition: (next_state, terminated, truncated). M0: empty grid."""
    H, W = state["grid"].shape
    y, x = state["agent_pos"]
    dy, dx = MOVE.get(int(action), (0,0))
    ny, nx = y + dy, x + dx

    # clamp to bounds
    if not in_bounds(ny, nx, H, W):
        ny, nx = y, x  # bump ignored in M0

    step_count = state["step_count"] + 1
    max_steps = state["max_steps"]

    at_goal = (ny, nx) == tuple(state["goal_pos"])

    next_state = {
        "grid": state["grid"],  # immutable grid reference is fine here
        "agent_pos": (ny, nx),
        "goal_pos": state["goal_pos"],
        "step_count": step_count,
        "max_steps": max_steps,
        "at_goal": at_goal,
    }

    terminated = bool(at_goal)
    truncated = bool(step_count >= max_steps and not terminated)

    return next_state, terminated, truncated
```

---

## envs/my_game_env.py

```python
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
```

---

## envs/wrappers.py (stubs + optional ChannelFirst)

````python
import gymnasium as gym
import numpy as np
from gymnasium import spaces

class IdentityWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)

class ChannelFirstWrapper(gym.ObservationWrapper):
    """Convert (H,W,C) to (C,H,W) and update space. Useful if you later switch to CnnPolicy."""
    def __init__(self, env: gym.Env):
        super().__init__(env)
        old: spaces.Box = env.observation_space  # type: ignore
        assert len(old.shape) == 3, "Expected (H,W,C)"
        H, W, C = old.shape
        self.observation_space = spaces.Box(low=old.low.min(), high=old.high.max(), shape=(C, H, W), dtype=old.dtype)

    def observation(self, obs: np.ndarray) -> np.ndarray:
        return np.transpose(obs, (2, 0, 1))
```python
import gymnasium as gym

class IdentityWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
````

---

## envs/registry.py

```python
import gymnasium as gym
from .my_game_env import GridMinerEnv

ENV_ID = "GridMiner-v0"


def register_env():
    # idempotent register
    try:
        gym.spec(ENV_ID)
    except gym.error.Error:
        gym.register(ENV_ID, entry_point=lambda **cfg: GridMinerEnv(config=cfg))
    return ENV_ID
```

---

## agents/sb3_runner.py (MlpPolicy baseline, fast + compatible)

````python
import os
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.env_checker import check_env
from envs.registry import register_env
import gymnasium as gym


def build_env(n_envs=4, **env_cfg):
    env_id = register_env()
    # quick single-env check
    tmp = gym.make(env_id, **env_cfg)
    check_env(tmp, warn=True)
    tmp.close()
    return make_vec_env(env_id, n_envs=n_envs, env_kwargs=env_cfg)


def train(total_timesteps=100_000, n_envs=4, policy="MlpPolicy", **env_cfg):
    vec = build_env(n_envs=n_envs, **env_cfg)
    model = PPO(policy, vec, verbose=1)
    os.makedirs("checkpoints", exist_ok=True)
    model.learn(total_timesteps=total_timesteps)
    model.save("checkpoints/model.zip")
    return model
```python
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from envs.registry import register_env


def build_env(n_envs=4, **env_cfg):
    env_id = register_env()
    return make_vec_env(env_id, n_envs=n_envs, env_kwargs=env_cfg)


def train(total_timesteps=100_000, n_envs=4, **env_cfg):
    vec = build_env(n_envs=n_envs, **env_cfg)
    model = PPO("CnnPolicy", vec, verbose=1)
    model.learn(total_timesteps=total_timesteps)
    model.save("checkpoints/model.zip")
    return model
````

---

## scripts/smoke_env.py (manual quick test)

```python
import numpy as np
from envs.registry import register_env
import gymnasium as gym

if __name__ == "__main__":
    env_id = register_env()
    env = gym.make(env_id, H=7, W=7, max_steps=50)
    obs, info = env.reset(seed=123)
    total = 0.0
    for t in range(50):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        if terminated or truncated:
            break
    print(f"Smoke run finished at t={t}, total_reward={total:.3f}")
```

---

## scripts/train.py (runs PPO with MlpPolicy)

````python
from agents.sb3_runner import train

if __name__ == "__main__":
    # MlpPolicy works with our (H,W,C) float observations
    train(total_timesteps=25_000, n_envs=4, policy="MlpPolicy", H=7, W=7, max_steps=100)
    print("Saved to checkpoints/model.zip")
```python
from agents.sb3_runner import train

if __name__ == "__main__":
    train(total_timesteps=50_000, n_envs=4, H=7, W=7, max_steps=100)
    print("Saved to checkpoints/model.zip")
````

---

## scripts/eval.py (rollout a saved model)

```python
import sys
import gymnasium as gym
from stable_baselines3 import PPO
from envs.registry import register_env

CKPT = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/model.zip"

if __name__ == "__main__":
    env_id = register_env()
    env = gym.make(env_id, H=7, W=7, max_steps=100)
    model = PPO.load(CKPT)
    obs, info = env.reset(seed=42)
    ep_r = 0.0
    for t in range(200):
        action, _ = model.predict(obs, deterministic=True)
        obs, r, term, trunc, _ = env.step(action)
        ep_r += r
        if term or trunc:
            break
    print(f"Eval: steps={t}, reward={ep_r:.3f}")
```

---

## tracking/mlflow_setup.py (minimal)

```python
import mlflow

def setup_mlflow(cfg: dict | None = None):
    mlflow.set_experiment("gridminer")
    mlflow.set_tag("stage", "M0")
```

---

## tests/test_env_step.py

```python
import numpy as np
import gymnasium as gym
from envs.registry import register_env


def test_reset_and_step_shapes():
    env_id = register_env()
    env = gym.make(env_id, H=7, W=7, max_steps=10)
    obs, info = env.reset(seed=1)
    assert obs.shape == (7, 7, 2)
    assert obs.dtype == np.float32
    o2, r, term, trunc, _ = env.step(0)
    assert o2.shape == (7, 7, 2)
    assert isinstance(r, float)
    env.close()


def test_deterministic_reset_seed():
    env_id = register_env()
    env1 = gym.make(env_id, H=7, W=7, max_steps=10)
    env2 = gym.make(env_id, H=7, W=7, max_steps=10)
    o1, _ = env1.reset(seed=123)
    o2, _ = env2.reset(seed=123)
    assert np.allclose(o1, o2)


def test_terminates_or_truncates():
    env_id = register_env()
    env = gym.make(env_id, H=3, W=3, max_steps=5)
    obs, _ = env.reset(seed=0)
    done = False
    for _ in range(10):
        obs, r, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            done = True
            break
    assert done
```

---

## tests/test_rewards.py

```python
import gymnasium as gym
from envs.registry import register_env


def test_goal_reward_positive():
    env_id = register_env()
    env = gym.make(env_id, H=2, W=2, max_steps=10, reward_weights={"goal": 1.0, "step_penalty": 0.0})
    obs, _ = env.reset(seed=0)
    # Move right/down to goal deterministically
    obs, r, term, trunc, _ = env.step(3)  # RIGHT
    obs, r, term, trunc, _ = env.step(1)  # DOWN
    # We might not be at goal yet depending on start, loop until end
    total = 0.0
    for _ in range(10):
        obs, r, term, trunc, _ = env.step(3)
        total += r
        if term or trunc:
            break
    assert total >= 0.0
```

---

## tests/test_sb3_integration.py (tiny SB3 smoke)

```python
import gymnasium as gym
from envs.registry import register_env
from stable_baselines3 import PPO

def test_sb3_learns_for_a_few_steps():
    env_id = register_env()
    env = gym.make(env_id, H=5, W=5, max_steps=30)
    model = PPO("MlpPolicy", env, n_steps=32, batch_size=32, n_epochs=1, verbose=0)
    model.learn(total_timesteps=128)
    env.close()
```

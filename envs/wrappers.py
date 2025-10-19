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

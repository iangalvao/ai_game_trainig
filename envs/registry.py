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

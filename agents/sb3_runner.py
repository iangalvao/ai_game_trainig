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
    check_env(tmp, warn=False)
    tmp.close()
    return make_vec_env(env_id, n_envs=n_envs, env_kwargs=env_cfg)


def train(total_timesteps=100_000, n_envs=4, policy="MlpPolicy", **env_cfg):
    vec = build_env(n_envs=n_envs, **env_cfg)
    model = PPO(policy, vec, verbose=1)
    os.makedirs("checkpoints", exist_ok=True)
    model.learn(total_timesteps=total_timesteps)
    model.save("checkpoints/model.zip")
    return model

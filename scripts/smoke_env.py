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

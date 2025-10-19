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

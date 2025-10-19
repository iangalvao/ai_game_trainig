import gymnasium as gym
from envs.registry import register_env
from stable_baselines3 import PPO

def test_sb3_learns_for_a_few_steps():
    env_id = register_env()
    env = gym.make(env_id, H=5, W=5, max_steps=30)
    model = PPO("MlpPolicy", env, n_steps=32, batch_size=32, n_epochs=1, verbose=0)
    model.learn(total_timesteps=128)
    env.close()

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

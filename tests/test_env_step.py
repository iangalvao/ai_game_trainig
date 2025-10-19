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

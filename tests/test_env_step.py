import numpy as np
import gymnasium as gym
from envs.registry import register_env


def test_reset_and_step_shapes():
    env_id = register_env()
    env = gym.make(env_id, H=7, W=7, max_steps=10, densities={"wall": 0.1})
    obs, info = env.reset(seed=1)
    assert obs.shape == (7, 7, 3)  # agent, goal, walls
    assert obs.dtype == np.float32
    o2, r, term, trunc, _ = env.step(0)
    assert o2.shape == (7, 7, 3)
    assert isinstance(r, float)
    env.close()


def test_deterministic_reset_seed():
    env_id = register_env()
    env1 = gym.make(env_id, H=7, W=7, max_steps=10, densities={"wall": 0.15})
    env2 = gym.make(env_id, H=7, W=7, max_steps=10, densities={"wall": 0.15})
    o1, _ = env1.reset(seed=123)
    o2, _ = env2.reset(seed=123)
    assert np.allclose(o1, o2)


def test_terminates_or_truncates():
    env_id = register_env()
    env = gym.make(env_id, H=5, W=5, max_steps=5, densities={"wall": 0.0})
    obs, _ = env.reset(seed=0)
    done = False
    for _ in range(20):
        obs, r, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            done = True
            break
    assert done


def test_bump_against_wall():
    env_id = register_env()
    # Start at (0,0); put a wall at (0,1) deterministically via manual patch
    env = gym.make(env_id, H=3, W=3, max_steps=3, densities={"wall": 0.0}, reward_weights={"bump": -0.1, "step_penalty": 0.0})
    obs, _ = env.reset(seed=0)
    # monkey-patch a wall to the right of start
    s = env.state
    s["grid"][0,1] = 1  # WALL
    env.state = s
    # try to move RIGHT
    before = env.state["agent_pos"]
    obs, r, term, trunc, _ = env.step(3)  # RIGHT
    after = env.state["agent_pos"]
    assert before == after  # blocked
    assert r <= 0.0  # includes bump penalty if configured

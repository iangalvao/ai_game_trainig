# tests/test_render.py
import numpy as np
import gymnasium as gym
from envs.registry import register_env

def test_rgb_render_shape_and_dtype():
    env_id = register_env()
    env = gym.make(env_id, H=5, W=6, max_steps=5, densities={"wall": 0.15}, tile_size=8, render_mode="rgb_array")
    obs, _ = env.reset(seed=0)
    frame = env.render()
    assert isinstance(frame, np.ndarray)
    assert frame.dtype == np.uint8
    assert frame.shape == (5*8, 6*8, 3)

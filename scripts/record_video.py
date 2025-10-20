"""Record a short rollout as MP4 and GIF using the rgb_array renderer.

Usage:
  python -m scripts.record_video               # default params
  python -m scripts.record_video --steps 200 --tile 16 --fps 8
"""
from __future__ import annotations
import sys
import argparse, os, time
import numpy as np
import imageio.v2 as imageio
import gymnasium as gym

from stable_baselines3 import PPO
from envs.registry import register_env

CKPT =  "checkpoints/model.zip"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=7)
    ap.add_argument("--W", type=int, default=7)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--tile", type=int, default=16, help="pixels per cell")
    ap.add_argument("--wall", type=float, default=0.15, help="wall density")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs("outputs", exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = f"outputs/gridminer-{stamp}"
    mp4_path = base + ".mp4"
    gif_path = base + ".gif"

    env_id = register_env()
    env = gym.make(
        env_id,
        H=args.H, W=args.W, max_steps=args.steps,
        densities={"wall": args.wall},
        tile_size=args.tile,
        render_mode="rgb_array",
    )
    obs, _ = env.reset(seed=args.seed)
    model = PPO.load(CKPT)
    frames = []
    # grab initial frame
    frames.append(env.render())
    for t in range(args.steps):
        a, _ = model.predict(obs, deterministic=False)
        obs, r, terminated, truncated, _ = env.step(a)
        frame = env.render()
        assert isinstance(frame, np.ndarray) and frame.dtype == np.uint8
        frames.append(frame)
        if terminated or truncated:
            break

    # write MP4 (requires imageio-ffmpeg)
    with imageio.get_writer(mp4_path, fps=args.fps) as w:
        for f in frames:
            w.append_data(f)
    # write GIF (larger; handy for quick viewing)
    imageio.mimsave(gif_path, frames, duration=1/args.fps)

    print(f"Wrote {mp4_path} and {gif_path} ({len(frames)} frames)")


if __name__ == "__main__":
    main()

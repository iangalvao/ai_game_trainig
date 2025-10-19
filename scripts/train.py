from agents.sb3_runner import train


if __name__ == "__main__":
    train(total_timesteps=50_000, n_envs=4, H=7, W=7, max_steps=100)
    print("Saved to checkpoints/model.zip")

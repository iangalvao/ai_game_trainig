from agents.sb3_runner import train

if __name__ == "__main__":
    # MlpPolicy works with our (H,W,C) float observations
    train(total_timesteps=125_000, n_envs=4, policy="MlpPolicy", H=9, W=9, max_steps=100)
    print("Saved to checkpoints/model.zip")

# GridMiner – M0 scaffold

A minimal, testable RL environment (Gymnasium) with unit tests and a smoke runner.

## Quickstart
```bash
make setup      # create venv and install deps
make test       # run unit tests
make run-smoke  # interact with env using random policy
make train      # (optional) quick PPO baseline; saves checkpoints/model.zip
````

### Manual test

* Run `make run-smoke` and confirm it prints something like: `Smoke run finished ...`
* Try changing `H`, `W`, or `max_steps` in `scripts/smoke_env.py` to see effects.

## Next (M1)

* Add walls and shortest-path check in `generation.py`.
* Expand observation channels (walls, agent, goal).
* Tighten tests to verify start→goal reachability.

````

---

## LICENSE
```text
MIT
````

---

## tests/test_sb3_integration.py (tiny SB3 smoke)

```python
import gymnasium as gym
from envs.registry import register_env
from stable_baselines3 import PPO

def test_sb3_learns_for_a_few_steps():
    env_id = register_env()
    env = gym.make(env_id, H=5, W=5, max_steps=30)
    model = PPO("MlpPolicy", env, n_steps=32, batch_size=32, n_epochs=1, verbose=0)
    model.learn(total_timesteps=128)
    env.close()

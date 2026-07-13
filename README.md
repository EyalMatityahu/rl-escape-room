# RL Escape Room

Final project for a Reinforcement Learning course: an escape-room game with five rooms, each demonstrating a different RL algorithm.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Cloud

1. Push this repository to GitHub.
2. Go to [https://streamlit.io/cloud](https://streamlit.io/cloud).
3. Create a new app from the repo.
4. Set main file to `app.py`.
5. Deploy.

## Room overview

| Room | Algorithm | State space | Action space |
|------|-----------|-------------|--------------|
| 1 | Dynamic Programming | Valid grid cells on 10x10 map | 4 directions |
| 2 | SARSA | Valid grid cells | 4 directions |
| 3 | Q-Learning | Valid grid cells | 4 directions |
| 4 | Linear FA Q-Learning | `(x, y, vx, vy)` | 9 velocity pairs |
| 5 | Linear FA Q-Learning | `(x, y, vx, vy, dx, dy, count)` | 9 velocity pairs |

## Room 1 — Dynamic Programming

- **States:** Non-wall cells in a 10x10 grid.
- **Actions:** Up, Right, Down, Left.
- **Rewards:** `-0.1` per step, `+12` on goal, key required before exit.
- **Dynamics:** Slippery cells move as intended with probability `0.7`.
- **Termination:** Reaching goal with key, trap, or max steps.
- **Best hyperparameters:**
  - `gamma = 0.99`
  - `method = policy_iteration`

## Room 2 — SARSA

- **States / actions:** Same grid encoding as Room 1, different map.
- **Rewards:** `-0.15` per step, `+15` on goal, `-10` on trap.
- **Termination:** Goal, trap, or max steps.
- **Best hyperparameters:**
  - `alpha = 0.12`
  - `gamma = 0.99`
  - `epsilon_start = 1.0`
  - `epsilon_end = 0.05`
  - `epsilon_decay = 0.995`
  - `episodes = 800`

## Room 3 — Q-Learning

- **States / actions:** Grid with teleports and moving enemy.
- **Rewards:** `-0.2` per step, `+20` on goal, `-12` on trap/enemy.
- **Termination:** Goal, trap, enemy collision, or max steps.
- **Best hyperparameters:**
  - `alpha = 0.15`
  - `gamma = 0.99`
  - `epsilon_start = 1.0`
  - `epsilon_end = 0.05`
  - `epsilon_decay = 0.995`
  - `episodes = 1000`

## Room 4 — Continuous Function Approximation

- **States:** `(x, y, vx, vy)` with `x,y in [0,10]`, `vx,vy in {-1,0,1}`.
- **Actions:** Choose velocity pair each `0.02s` step.
- **Rewards:** `-0.05` per step, `+15` in goal zone.
- **Termination:** Enter goal zone or max steps.
- **Best hyperparameters:**
  - `alpha = 0.05`
  - `gamma = 0.95`
  - `num_tilings = 8`
  - `tile_width = 1.0`
  - `episodes = 500`

## Room 5 — Obstacles and Vision

- **States:** Agent dynamics plus nearest visible obstacle offsets and visible count.
- **Actions:** Same as Room 4.
- **Rewards:** Room 4 rewards plus `-8` on collision.
- **Observation:** Obstacles within configurable vision range.
- **Evaluation:** Random-room test after training.
- **Best hyperparameters:**
  - `alpha = 0.05`
  - `gamma = 0.95`
  - `vision_range = 3.0`
  - `episodes = 700`

## Defense cheat sheet

- **DP:** Uses the known transition model and Bellman equations to compute optimal values/policy.
- **SARSA:** On-policy update uses the action actually taken next.
- **Q-Learning:** Off-policy update uses the max over next actions.
- **Function approximation:** Tabular methods do not scale to continuous `(x,y,vx,vy)`; tile coding approximates Q(s,a).
- **Room 5:** Partial observability is handled by augmenting the state with relative obstacle features.

## Project structure

- `app.py` — Streamlit UI
- `environments/` — custom room environments
- `algorithms/` — DP, SARSA, Q-Learning, tile-coded FA
- `training/` — training loops and metrics
- `ui/` — plots, replay, sidebar widgets
- `tests/` — basic unit tests

## Tests

```bash
python -m pytest tests -q
```

## Notes

Training logs and solved policies are saved under `assets/` when you train or solve from the UI.

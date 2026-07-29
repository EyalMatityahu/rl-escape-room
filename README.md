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

| 1 | Dynamic Programming | position on 10×10 grid | 4 directions |

| 2 | SARSA | Non-wall cell index on 10×10 grid | 4 directions |

| 3 | Q-Learning | `(position, enemy_pos)` on 10×10 grid | 4 directions |

| 4 | Linear FA Q-Learning | `(x, y, vx, vy)` continuous | 9 velocity pairs |

| 5 | Linear FA Q-Learning | `(x, y, vx, vy, dx, dy, count)` | 9 velocity pairs |



## Room 1 — Dynamic Programming



- **States:** Agent position on non-wall cells (10×10).

- **Actions:** Up, Right, Down, Left.

- **Rewards:** `0` per step, `+100` on goal. Faster paths still preferred via discount **γ**.

- **Dynamics:** Slippery (`S`) cells: slip probability `0.20` → intended move `0.8`; remaining split left/right.

- **Termination:** Goal, or max steps.

- **Sidebar:** Dynamics (Slip, γ) · Algorithm (Policy / Value Iteration, max iterations) · Goal reward · Max steps.
  Policy Iteration (default) uses **synchronous** policy evaluation (fixed π, no max) then improvement.
  Value Iteration uses **synchronous** Bellman backups (class style: value spreads one ring per iteration).

- **Defaults:** `slip=0.20`, `γ=0.95`, `max_iterations=1000`, goal `+100` (step cost fixed at `0`, solver tolerance fixed at `1e-4`).

- **UI:** Randomize map, inline HTML board, Solve, mean-V convergence chart, V(s) heatmap + arrows, final path, optional explore-by-iteration (PE sweeps + improvement).

- **Bounds:** No outer wall ring — walking off the board or into `#` keeps the agent in place.



## Room 2 — SARSA



- **States:** Non-wall cell index (unknown model; learns by interaction).

- **Map:** 10×10 with slippery cells and traps.

- **Rewards:** Default step `0` (Benny-style), goal `+15`, trap penalty `10`. Optional **potential-based goal shaping**: \(r' = r + \gamma\Phi(s') - \Phi(s)\), \(\Phi=-\)Manhattan-to-goal.

- **Dynamics:** Slip probability `0.30` → intended move `0.70`.

- **Termination:** Goal, trap, or max steps.

- **Update:** SARSA \(Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma Q(s',a')-Q(s,a)]\) (same as class / Benny).

- **Sidebar:** Dynamics · Rewards (incl. shaping toggle) · Algorithm (episodes, α, ε, exploring starts) · Play / Analysis.

- **Defaults:** `α=0.10`, `γ=0.95`, `ε: 1.0→0.01`, decay `0.998`, `episodes=1000`, shaping on, exploring starts on.

- **UI:** Randomize map, Train Agent, learning curves, value table, Play from Start, episode-number replay.



## Room 3 — Q-Learning



- **States:** `(position, enemy_phase)` so the patrol enemy is Markov for tabular Q-Learning. Teleports `1↔2` on the map.

- **Rewards:** Step reward `-0.2`, goal `+20`, trap penalty `12`, enemy penalty `12` (both editable in the sidebar).

- **Dynamics:** Slip probability `0.40` → intended move `0.6`; enemy advances **1 adjacent cell** on a fixed patrol after every agent move.

- **Termination:** Goal, trap, enemy collision, or max steps.

- **Sidebar:** Same sections as Room 2, plus an **Enemy penalty** control (Q-Learning instead of SARSA).

- **Defaults:** `α=0.15`, `γ=0.99`, `ε: 1.0→0.05`, decay `0.995`, `episodes=1000`.

- **UI:** Randomize map, Train Agent, learning curves, Q heatmap + policy,
  Play from Start, and episode-number replay. Results appear only after training.



## Room 4 — Continuous Function Approximation



- **States:** `(x, y, vx, vy)` with `x,y ∈ [0,10]` meters; `vx,vy ∈ {-1,0,1}` (assignment spec).

- **Actions:** Choose a velocity pair every `dt=0.02` seconds (9 discrete actions).

- **Rewards:** `-0.05` per step, `+15` in the goal zone; potential-based shaping toward the goal during training.

- **Termination:** Enter goal zone or max steps.

- **Sidebar:** Dynamics (γ) · Algorithm (episodes, α, ε, tile codings, tile width) · Play / Replay (delay).

- **Defaults:** `α=0.1` (÷ tilings internally), `γ=0.95`, `num_tilings=8`, `tile_width=1.0`, `episodes=200`, ε decay `0.98`.

- **UI:** Train FA, learning curves, EARLY→MID→LATE greedy stages, Play from Start.



## Room 5 — Obstacles and Vision (optional / creative)



- **States:** Room 4 dynamics plus nearest visible obstacle `(dx, dy)` and visible count.

- **Obstacles:** Width `0.5` m; count and positions resampled each episode (dynamic).

- **Observation control:** Vision range (meters, center-to-center) in sidebar **Observation**.

- **Rewards:** Room 4 rewards plus `-8` on collision.

- **Evaluation:** After training, evaluate the policy on newly sampled random rooms.

- **Sidebar:** Same as Room 4 + Vision range.

- **Defaults:** `α=0.1`, `γ=0.95`, `vision_range=3.0`, `episodes=500`.
- **Notes:** Obstacle features are normalized for tile coding; collisions are soft
  (bounce + penalty) so the agent can keep learning toward the goal.

- **UI:** Train Agent, learning curves, EARLY→MID→LATE greedy stages, Play from Start, random-room evaluation.



## Defense cheat sheet



- **DP:** Uses the known transition model and Bellman equations to compute optimal values/policy.

- **SARSA:** On-policy update uses the action actually taken next.

- **Q-Learning:** Off-policy update uses the max over next actions.

- **Function approximation:** Tabular methods do not scale to continuous `(x,y,vx,vy)`; tile coding approximates Q(s,a).

- **Room 5:** Partial observability is handled by augmenting the state with relative obstacle features within vision range.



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


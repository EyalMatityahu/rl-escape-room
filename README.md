# RL Escape Room

Final project for a Reinforcement Learning course (Benny Bornfeld / תשפ״ו):
an escape-room game where an agent progresses through rooms of **rising difficulty**.
Each room uses a **different RL algorithm** and a **different task**. A single terminal
goal state lets the agent exit the room; **faster escape yields higher return**
(via discount γ, step cost, and/or shaping).

**Team:** Amit Cohen · Adi Vaknin · Eyal Matityahu

**Stack:** Python · Streamlit · NumPy · Matplotlib / Plotly

**Repository:** https://github.com/EyalMatityahu/rl-escape-room

**Live app:** Streamlit Community Cloud (deploy from `main` — see below).  
Do **not** use Vercel; this is a Streamlit app, not a serverless function.

---

## Assignment checklist

Mapped to the course brief:

| Requirement | Status | Where |
|-------------|--------|--------|
| ≥ 4 rooms, each with a different algorithm + task | Yes (5 rooms) | `app.py` |
| Faster escape → higher return | Yes | γ / step penalty / shaping |
| Rooms 1–3 on a 10×10 grid | Yes | `environments/grid_env.py` |
| Room 1: known model → **Dynamic Programming** + slippery cells | Yes | Room 1 |
| Room 2: unknown model → **SARSA** + slippery cells | Yes | Room 2 |
| Room 3: unknown model → **Q-Learning** | Yes | Room 3 (+ enemy, teleports, traps) |
| Room 4: continuous `(x,y,vx,vy)`, 10×10 m, `dt=0.02`, `vx,vy∈{-1,0,1}` | Yes | Room 4 |
| Room 5 (optional): obstacles width 0.5 m, dynamic count/position, controllable observation range, random-room eval | Yes | Room 5 |
| Sidebar control of algorithm / training hyperparameters | Yes | `ui/sidebar.py` |
| Learning / exploration graphs | Yes | Rooms 2–5 |
| Replay individual episodes / stages after training | Yes | Play from Start, stage / episode replay |
| Rising difficulty (enemies, traps, teleports, continuous, partial obs) | Yes | Rooms 1 → 5 |
| Python + Streamlit UI | Yes | `app.py` |
| GitHub + README (states, rewards, best hyperparameters) | Yes | This file |
| Publish on Streamlit Cloud | Deploy from `main` | See Deploy section |

---

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Windows helpers: `setup.bat` then `run.bat`.

---

## Deploy to Streamlit Cloud

1. Push this repository to GitHub (`main`).
2. Open [https://share.streamlit.io](https://share.streamlit.io).
3. New app → select the repo and branch `main`.
4. Main file path: `app.py`.
5. **Advanced settings → Python version: 3.12** (not 3.13/3.14).
6. Deploy. First boot can take a few minutes.

If it stays stuck:
- Confirm Python **3.12** under Manage app → Settings → Advanced
- Delete and recreate the app (clean environment)
- Check Manage app → Logs for install errors

---

## Room overview

| Room | Algorithm | State / observation | Actions | Notes |
|------|-----------|---------------------|---------|--------|
| 1 | Dynamic Programming | agent position on 10×10 grid | 4 directions | Known model; slippery cells |
| 2 | SARSA | non-wall cell index | 4 directions | Unknown model; traps + ice |
| 3 | Q-Learning | `(position, enemy_phase)` | 4 directions | Teleports + fixed patrol enemy |
| 4 | Linear FA Q-Learning + tile coding | `(x, y, vx, vy)` continuous | 9 velocity pairs | `dt = 0.02` s |
| 5 | Same FA family | `(x, y, vx, vy, dx, dy, count)` | 9 velocity pairs | Dynamic obstacles + limited vision |

---

## Room 1 — Dynamic Programming

**Goal:** reach exit `G` on a known 10×10 grid with slippery (`S`) cells.

| Item | Detail |
|------|--------|
| **States** | Agent position on non-wall cells |
| **Actions** | Up, Right, Down, Left |
| **Rewards** | Step `0`, goal `+100`. Faster paths win through discount **γ** |
| **Dynamics** | Slip prob `0.20` → intended move `0.80`; remainder split left/right. Leaving the board or hitting `#` stays in place |
| **Termination** | Goal or max steps |
| **Algorithms** | **Policy Iteration** (default): synchronous policy evaluation of a fixed π, then greedy improvement. **Value Iteration**: synchronous Bellman optimality backups |
| **UI** | Randomize map · Solve · mean-V chart · V heatmap + arrows · final path · explore-by-iteration |

### Best / default hyperparameters

| Parameter | Value |
|-----------|-------|
| Method | `policy_iteration` |
| Slip probability | `0.20` |
| γ | `0.95` |
| Max iterations | `1000` |
| Goal reward | `+100` |
| Solver θ | `1e-4` (fixed) |

---

## Room 2 — SARSA

**Goal:** learn by interaction (unknown model) in a slippery maze with traps.

| Item | Detail |
|------|--------|
| **States** | Non-wall cell index |
| **Actions** | 4 directions |
| **Rewards** | Step `0`, goal `+15`, trap penalty `10` (**raw rewards only** — no potential shaping) |
| **Dynamics** | Slip `0.30` → intended `0.70` |
| **Update** | \(Q(s,a) \leftarrow Q(s,a) + \alpha[r + \gamma Q(s',a') - Q(s,a)]\) (on-policy) |
| **UI** | Randomize · Train · reward / steps / ε curves · value table · Play from Start · episode replay |

### Best / default hyperparameters

| Parameter | Value |
|-----------|-------|
| α | `0.10` |
| γ | `0.95` |
| ε | `1.0 → 0.01`, decay `0.998` |
| Episodes | `1000` |
| Exploring starts | Off |

---

## Room 3 — Q-Learning

**Goal:** harder maze with teleports (`1↔2`) and a **fixed adjacent-cell patrol** enemy.
State includes patrol phase so the problem stays Markov for tabular Q-Learning.

| Item | Detail |
|------|--------|
| **States** | `(position, enemy_phase)` |
| **Actions** | 4 directions |
| **Rewards** | Step `-0.2`, goal `+20`, trap `12`, enemy collision `12` |
| **Dynamics** | Slip `0.40` → intended `0.60`; enemy advances one adjacent cell after each agent move |
| **Update** | \(Q(s,a) \leftarrow Q(s,a) + \alpha[r + \gamma \max_{a'} Q(s',a') - Q(s,a)]\) (off-policy) |
| **UI** | Randomize · Train · learning curves · Q heatmap + policy · Play from Start · episode replay |

### Best / default hyperparameters

| Parameter | Value |
|-----------|-------|
| α | `0.15` |
| γ | `0.99` |
| ε | `1.0 → 0.05`, decay `0.995` |
| Episodes | `1000` |
| Slip | `0.40` |

---

## Room 4 — Continuous Function Approximation

**Goal:** continuous 10×10 m room; tabular Q-tables no longer fit.

| Item | Detail |
|------|--------|
| **States** | `(x, y, vx, vy)` with `x,y ∈ [0,10]`, `vx,vy ∈ {-1,0,1}` |
| **Actions** | 9 discrete velocity pairs, every `dt = 0.02` s |
| **Rewards** | `-0.05` / step, `+15` in goal zone; potential-based shaping toward the goal during training |
| **Method** | Linear FA Q-Learning with **tile coding**: \(Q(s,a) \approx w_a^\top \phi(s)\) |
| **UI** | Train · reward / steps / ε graphs · EARLY → MID → LATE greedy paths · Play from Start |

### Best / default hyperparameters

| Parameter | Value |
|-----------|-------|
| α | `0.1` (divided by #tilings internally) |
| γ | `0.95` |
| Tilings | `8` |
| Tile width | `1.0` |
| Episodes | `200` |
| ε decay | `0.98` |

---

## Room 5 — Obstacles & Vision (optional / creative)

**Goal:** Room 4 dynamics plus **dynamic obstacles** and **limited vision** (partial observability).

| Item | Detail |
|------|--------|
| **Observation** | `(x, y, vx, vy, dx_n, dy_n, count_n)` — nearest **visible** obstacle offsets + visible count (normalized for tile coding) |
| **Obstacles** | Width `0.5` m; count and positions resampled each episode (corridor kept clear so a path exists) |
| **Vision** | Sidebar **Observation / vision range**: only obstacles within that distance (center-to-center) are observed |
| **Collisions** | Soft bounce + penalty (default collision penalty `3`) so learning can continue toward the goal |
| **Evaluation** | After training: **Evaluate on random rooms** — newly sampled layouts test generalization |
| **UI** | Same FA UX as Room 4 + vision slider + random-room eval |

### Best / default hyperparameters

| Parameter | Value |
|-----------|-------|
| α | `0.1` |
| γ | `0.95` |
| Vision range | `3.0` m |
| Episodes | `500` |
| ε decay | `0.992` |
| Obstacle width | `0.5` m |

Training keeps a **best greedy checkpoint** for LATE / Play (late updates can overwrite a good policy).

---

## Defense cheat sheet

- **DP (Room 1):** full model `P(s'|s,a)` + Bellman; planning, not sample learning.
- **SARSA:** on-policy — bootstraps from the next action actually taken.
- **Q-Learning:** off-policy — bootstraps from `max` over next actions.
- **FA (Rooms 4–5):** tile coding → sparse binary features; \(Q(s,a) \approx w_a^\top \phi(s)\).
- **Observation:** what the agent *sees* each step. In Room 5 this is partial — obstacles outside vision range are hidden.
- **Room 5 evaluation:** random unseen layouts test whether the policy generalizes.

---

## Project structure

```
app.py                 # Streamlit entry point
environments/          # Rooms 1–5 environments
algorithms/            # DP, SARSA, Q-Learning, tile-coded FA
training/              # Train / solve loops, metrics, assets I/O
ui/                    # Theme, sidebars, plots, replay
tests/                 # Unit tests
assets/                # Saved solutions / training logs / weights (created when you train)
```

## Tests

```bash
python -m pytest tests -q
```

## Notes

- Solved policies and training logs are written under `assets/` when you Solve / Train in the UI.
- Room 1 does not use a key; state is position only.
- Prefer Streamlit Cloud for hosting; see Deploy section above.

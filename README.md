# RL Escape Room

Final project for a Reinforcement Learning course (Benny Bornfeld): an escape-room game where an agent progresses through rooms of rising difficulty. Each room uses a different RL algorithm. Faster escape yields higher return (via discount / shaping).

**Stack:** Python · Streamlit · NumPy · Matplotlib / Plotly  

**Live app:** deploy with Streamlit Community Cloud (not Vercel — this is a Streamlit app, not a serverless function).

## Assignment checklist

| Requirement | Status |
|-------------|--------|
| 4 required rooms (DP, SARSA, Q-Learning, continuous FA) | Yes |
| Optional Room 5 (obstacles + vision) | Yes |
| Streamlit UI with hyperparameter controls | Yes |
| Learning graphs | Yes (Rooms 2–5) |
| Episode / path replay (“Play from Start”, stage replays) | Yes |
| GitHub + README (states, rewards, hyperparameters) | This file |
| Deployable Streamlit app | `streamlit run app.py` / Streamlit Cloud |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Cloud

1. Push this repository to GitHub (`main`).
2. Open [https://share.streamlit.io](https://share.streamlit.io).
3. New app → select the repo and branch `main`.
4. Main file path: `app.py`.
5. **Important — Python version:** in **Advanced settings**, set Python to **3.12** (not 3.13/3.14). Cloud often defaults to a newer Python that hangs forever on “Your app is in the oven”.
6. Deploy. First boot can take a few minutes.

If it stays stuck after reboot:
- Open **Manage app → Settings → Advanced** and confirm Python **3.12**
- Delete the app and create it again from the same repo (forces a clean environment)
- Check **Manage app → Logs** for red pip/install errors

Do **not** deploy this project on Vercel — Vercel expects a WSGI/ASGI `app`/`handler` export; Streamlit does not provide one.

## Room overview

| Room | Algorithm | State | Actions | Notes |
|------|-----------|-------|---------|--------|
| 1 | Dynamic Programming | agent position on 10×10 grid | 4 directions | Known model; slippery cells; **no key** |
| 2 | SARSA | non-wall cell index | 4 directions | Unknown model; traps + ice |
| 3 | Q-Learning | `(position, enemy_phase)` | 4 directions | Teleports + fixed adjacent patrol |
| 4 | Linear FA Q-Learning + tile coding | `(x, y, vx, vy)` continuous | 9 velocity pairs | `dt = 0.02` s |
| 5 | Same FA + obstacles | `(x, y, vx, vy, dx, dy, count)` | 9 velocity pairs | Dynamic obstacles, limited vision |

---

## Room 1 — Dynamic Programming

**Goal:** reach the exit on a known 10×10 grid with slippery (`S`) cells.

| Item | Detail |
|------|--------|
| **States** | Agent position on non-wall cells only (no key / no `has_key` flag) |
| **Actions** | Up, Right, Down, Left |
| **Rewards** | Step `0`, goal `+100` (default). Faster paths win through discount **γ** |
| **Dynamics** | Slippery cells: slip prob `0.20` → intended move `0.80`; remainder split left/right. Leaving the board or hitting `#` stays in place |
| **Termination** | Goal or max steps |
| **Algorithms** | **Policy Iteration** (default): synchronous policy evaluation of a fixed π (no max), then greedy improvement. **Value Iteration**: synchronous Bellman optimality backups (value spreads one ring per iteration) |
| **UI** | Randomize map · Solve · mean-V chart · V heatmap + arrows · final path · optional explore-by-iteration (`Iteration X.Y` = outer PE · PE sweep) |

### Best / default hyperparameters (Room 1)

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
| **Rewards** | Step `0`, goal `+15`, trap penalty `10`. Optional potential-based goal shaping: \(r' = r + \gamma\Phi(s') - \Phi(s)\), \(\Phi = -\)Manhattan-to-goal |
| **Dynamics** | Slip `0.30` → intended `0.70` |
| **Update** | \(Q(s,a) \leftarrow Q(s,a) + \alpha[r + \gamma Q(s',a') - Q(s,a)]\) |
| **UI** | Randomize · Train · reward/steps/ε curves · value table · Play from Start · episode replay |

### Best / default hyperparameters (Room 2)

| Parameter | Value |
|-----------|-------|
| α | `0.10` |
| γ | `0.95` |
| ε | `1.0 → 0.01`, decay `0.998` |
| Episodes | `1000` |
| Potential shaping | On |
| Exploring starts | Off |

---

## Room 3 — Q-Learning

**Goal:** harder maze with teleports (`1↔2`) and a **fixed adjacent-cell patrol** enemy. State includes patrol phase so the problem stays Markov for tabular Q-Learning.

| Item | Detail |
|------|--------|
| **States** | `(position, enemy_phase)` |
| **Actions** | 4 directions |
| **Rewards** | Step `-0.2`, goal `+20`, trap `12`, enemy collision `12` |
| **Dynamics** | Slip `0.40` → intended `0.60`; enemy advances one adjacent cell on its patrol after each agent move |
| **Update** | \(Q(s,a) \leftarrow Q(s,a) + \alpha[r + \gamma \max_{a'} Q(s',a') - Q(s,a)]\) |
| **UI** | Randomize · Train · learning curves · Q heatmap + policy · Play from Start · episode replay |

### Best / default hyperparameters (Room 3)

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
| **Actions** | 9 discrete velocity pairs, applied every `dt = 0.02` s |
| **Rewards** | `-0.05` / step, `+15` in goal zone; potential-based shaping toward the goal during training |
| **Method** | Linear FA Q-Learning with **tile coding** |
| **UI** | Train · reward / steps / ε graphs · EARLY → MID → LATE greedy paths · Play from Start (path shown after tap) |

### Best / default hyperparameters (Room 4)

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

**Goal:** Room 4 dynamics plus dynamic obstacles and limited vision (partial observability).

| Item | Detail |
|------|--------|
| **States** | `(x, y, vx, vy, dx_n, dy_n, count_n)` — nearest visible obstacle offsets and visible count, **normalized** for tile coding |
| **Obstacles** | Width `0.5` m; count and positions resampled each episode (corridor kept clear so a path exists) |
| **Vision** | Sidebar control: only obstacles within `vision_range` meters are observed |
| **Collisions** | Soft bounce + penalty (default collision penalty `3`) so learning can continue toward the goal |
| **Evaluation** | After training: evaluate on newly sampled random rooms with visible paths |
| **UI** | Same FA UX as Room 4 + vision slider + random-room eval |

### Best / default hyperparameters (Room 5)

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

- **DP (Room 1):** full model `P(s'|s,a)` + Bellman; no learning from samples.
- **SARSA:** on-policy — bootstraps from the next action actually taken.
- **Q-Learning:** off-policy — bootstraps from `max` over next actions.
- **FA (Rooms 4–5):** tile coding → sparse binary features; \(Q(s,a) \approx w_a^\top \phi(s)\).
- **Room 5:** partial observability handled by putting visible obstacle features into the state.

## Project structure

```
app.py                 # Streamlit entry point
environments/          # Room 1–5 environments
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
- Room 1 no longer uses a key; state is position only (assignment did not require a key).
- Prefer Streamlit Cloud for hosting; see Deploy section above.

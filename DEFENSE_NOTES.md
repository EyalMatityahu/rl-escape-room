# Defense Notes

## 2-minute demo flow

1. Show Home tab progress bar.
2. Room 1: click Solve, show value/policy heatmap and greedy replay.
3. Room 2: show SARSA learning curves and one replay episode.
4. Room 3: show Q-Learning curves and mention teleports/enemy.
5. Room 4: show continuous trajectory replay.
6. Room 5: train/evaluate random room and explain vision-limited observation.

## Algorithm talking points

### Dynamic Programming
- We know the full model `P(s'|s,a)` including slippery transitions.
- Policy iteration alternates policy evaluation and improvement.
- Value iteration directly updates `V(s)` with the Bellman optimality backup.

### SARSA
- Update: `Q(s,a) <- Q(s,a) + alpha * (r + gamma * Q(s',a') - Q(s,a))`
- Learns the value of the exploration policy currently followed.

### Q-Learning
- Update: `Q(s,a) <- Q(s,a) + alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))`
- Learns optimal action values while exploring.

### Function Approximation
- Continuous states cannot use a table for every `(x,y,vx,vy)`.
- Tile coding maps states to sparse binary features.
- Q(s,a) ~= w_a^T phi(s)

### Room 5
- Observation augments dynamics with relative obstacle features.
- Agent only sees obstacles within `vision_range`.
- Random-room evaluation tests generalization to unseen layouts.

## Core files to know

- `environments/grid_env.py` — grid dynamics, slippery cells, traps, teleports, enemy
- `algorithms/dynamic_programming.py` — DP solvers
- `algorithms/tabular_rl.py` — SARSA and Q-Learning
- `algorithms/function_approx.py` — tile coding and linear FA Q-learning
- `training/trainer.py` — training loops and persistence
- `app.py` — Streamlit interface

## Likely exam questions

- Why is DP only used in Room 1?
- What happens on slippery cells?
- Difference between SARSA and Q-Learning in risky environments?
- Why faster escape yields higher reward?
- How is partial observability represented in Room 5?

# Defense Notes

**Team:** Amit Cohen · Adi Vaknin · Eyal Matityahu

## 2-minute demo flow

1. Home: brand + enter Room 1.
2. Room 1: Randomize map if you want, Solve, show convergence + heatmap + path.
3. Room 2: SARSA curves + replay.
4. Room 3: Q-Learning + teleports/enemy.
5. Room 4: continuous trajectory.
6. Room 5: vision + random-room eval.

## Algorithm talking points

### Dynamic Programming
- We know the full model `P(s'|s,a)` including slippery transitions.
- Policy Iteration (default): synchronous policy evaluation of a *fixed* π
  (no max over actions) until δ < θ, then one greedy improvement step; repeat
  until the policy is stable.
- Value Iteration: synchronous Bellman optimality backup — each iteration
  updates every state from the *previous* V only, so value spreads one ring from the goal.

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

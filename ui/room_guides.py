"""Short in-app guides for each room (assignment context + how to read the UI)."""

from __future__ import annotations

import streamlit as st


def render_sarsa_guide() -> None:
    """Room 2 — unknown model, learn by playing (SARSA)."""
    st.markdown(
        """
**Assignment:** unknown environment model → learn with **SARSA** (not Dynamic Programming).

**Goal:** reach the exit **G**. Prefer faster escapes (step reward and/or discount + shaping).
Avoid the trap marked **X**. Cells marked **~** are slippery — you may slide sideways.

**Map symbols:**
- **A** — start
- **G** — goal / exit
- **~** — slippery floor (move can slip left/right)
- **X** — trap (big penalty, episode ends)
- dark cells — walls
- pink circle — agent / path

**How learning works (simple):**
1. The agent starts knowing nothing (Q-table of zeros).
2. It plays many **episodes** (optionally from random starts).
3. After each move it updates Q with the class / Benny SARSA equation:
   \(Q(s,a) \leftarrow Q(s,a) + \alpha[r + \gamma Q(s',a') - Q(s,a)]\)
4. Optional **potential shaping** trains on \(r' = r + \gamma\Phi(s') - \Phi(s)\).
5. **ε-greedy:** sometimes explore randomly, sometimes pick the best known action.

**What to do:** set sidebar params → press **Train Agent** → read value table / visit counts / graphs → Play from Start.
        """
    )
    with st.expander("What each sidebar parameter does", expanded=False):
        st.markdown(
            """
| Parameter | Meaning |
|-----------|---------|
| **Slip probability** | Chance to slip left/right on **~** cells (harder = more noise). |
| **Discount γ** | How much future reward matters (near 1 = plan farther ahead). |
| **Step reward** | Per-step reward (0 like Benny, or negative for shorter paths). |
| **Goal reward** | Bonus for reaching **G**. |
| **Trap penalty** | Extra cost if you hit **X** (episode ends). |
| **Potential-based goal shaping** | Benny method: denser training signal toward the goal. |
| **Episodes** | How many practice runs during training. |
| **Learning rate α** | How strongly each experience updates Q. |
| **Epsilon start / end / decay** | Exploration schedule: start random → gradually exploit. |
| **Exploring starts** | Randomize start cell each episode (Benny-style). |
| **Play max steps** | Episode length limit. |
| **Delay per step** | Animation speed for **Play** only (not training). |
            """
        )
    with st.expander("How to read the graphs after training", expanded=False):
        st.markdown(
            """
- **Episode Reward** — raw environment return that episode. Should trend **up**.
- **Episode Length** — steps until termination. Successful escapes get shorter.
- **Off-policy Steps** — non-greedy (exploratory) actions that episode.
- **Time per Episode / Cumulative Time** — training wall-clock cost.
- **Epsilon (ε)** — exploration rate decay curve.

**Value table:** cell = **max_a Q(s,a)**; goal/trap show terminal rewards; **arrows** = greedy policy.
**Visit counts:** how often each cell was visited in training.
**Q-table expander:** full Q(s,a) numbers for every action.
            """
        )


def render_qlearning_guide() -> None:
    """Room 3 — Q-Learning with a harder maze."""
    st.markdown(
        """
**Assignment:** unknown model → learn with **Q-Learning** (off-policy; uses max next Q).

**Goal:** reach exit **G**. Faster escapes score higher. Avoid trap **X** and enemy **E**.

**Map symbols:**
- **A** — start
- **G** — goal / exit
- **~** — slippery floor (move can slip left/right)
- **X** — trap (big penalty, episode ends)
- **1 / 2** — teleport pair (step on 1 → jump to 2, and vice versa)
- **E** — patrol enemy (moves **1 adjacent cell** along a fixed route after every agent move)
- dark cells — walls
- pink circle — agent / path

**State:** `(position, enemy phase)` so the moving enemy is Markov for tabular Q-Learning.

**Q-Learning update (class / Benny):**
\\[
Q(s,a) \\leftarrow Q(s,a) + \\alpha\\big[r + \\gamma \\max_{a'} Q(s',a') - Q(s,a)\\big]
\\]
Uses the **max** next Q (off-policy), not the action that was actually explored.

**What to do:** set sidebar params → press **Train Agent** → read the graphs → run **Play from Start**
(the learned greedy policy) → replay early/mid/late training episodes.
        """
    )
    with st.expander("What each sidebar parameter does", expanded=False):
        st.markdown(
            """
| Parameter | Meaning |
|-----------|---------|
| **Slip probability** | Chance to slip left/right on **~** cells. |
| **Discount γ** | How much future reward matters (near 1 = plan farther ahead). |
| **Step reward** | Cost per move (negative → prefer short paths). |
| **Goal reward** | Bonus for reaching **G**. |
| **Trap penalty** | Extra cost if you hit **X** (episode ends). |
| **Enemy penalty** | Cost if the patrol enemy **E** catches you (episode ends). |
| **Episodes** | How many practice runs during training. |
| **Learning rate α** | How strongly each experience updates Q. |
| **Epsilon start / end / decay** | Exploration schedule: start random → gradually exploit. |
| **Play max steps** | Episode length limit. |
| **Delay per step** | Animation speed for **Play** only (not training). |
            """
        )
    with st.expander("SARSA vs Q-Learning (why Room 3 is different)", expanded=False):
        st.markdown(
            """
- **SARSA** updates with the **next action it actually took** (including random exploration).
- **Q-Learning** updates with the **best** next action in the table (`max Q`).
- This room is harder on purpose: teleports + a patrol enemy, so the state includes enemy phase.
            """
        )


def render_room4_guide() -> None:
    """Room 4 — continuous state + linear FA Q-Learning with tile coding."""
    st.markdown(
        """
**Assignment:** continuous room → **Linear Function Approximation Q-Learning** + **tile coding**
(not a Q-table — the state space is continuous).

**Goal:** reach the green **goal zone** (top-right). Faster escapes score higher.

**State / actions (assignment spec):**
- State: `(x, y, vx, vy)` with `x,y ∈ [0,10]` meters
- Every `dt = 0.02` s choose a velocity pair `vx,vy ∈ {-1,0,1}` → **9 actions**

**How learning works (simple):**
1. Tile coding turns the continuous state into a few active features (“tiles”).
2. Q is approximated linearly: \(Q(s,a) \\approx w_a^\\top \\phi(s)\).
3. Updates use **Q-Learning** (off-policy, `max` next Q).
4. Potential shaping toward the goal helps training.

**What to do:** set sidebar params → **Train Agent** → read the learning graph →
pick **EARLY / MID / LATE** training stages → **Play from Start**.
        """
    )
    with st.expander("What each sidebar parameter does", expanded=False):
        st.markdown(
            """
| Parameter | Meaning |
|-----------|---------|
| **Discount γ** | How much future reward matters. |
| **Episodes** | How many practice runs during training. |
| **Learning rate α** | Update strength (internally ÷ #tilings). |
| **Epsilon start / end / decay** | Explore a lot early → gradually exploit. |
| **Tile codings** | Number of overlapping tilings. |
| **Tile width** | Size of each tile (larger = more generalization). |
| **Delay per step** | Animation speed for **Play** only. |
            """
        )


def render_room5_guide() -> None:
    """Room 5 — continuous FA with dynamic obstacles and limited vision."""
    st.markdown(
        """
**Assignment (optional Room 5):** continuous room like Room 4, plus **dynamic obstacles**
(width **0.5 m**, new count/positions every episode) and a controllable **vision range**.

**Goal:** reach the green goal zone without hitting black obstacles. Faster escapes score higher.

**State / observation:**
- Dynamics: `(x, y, vx, vy)` with `dt = 0.02`, `vx,vy ∈ {-1,0,1}` (9 actions)
- Extra features the agent *sees*: nearest visible obstacle `(dx, dy)` + visible count
- Obstacles outside vision range are **hidden** (partial observability)

**Learning:** linear function approximation + tile coding (same family as Room 4).

**What to do:** set **Vision range** → **Train Agent** → read learning curves →
EARLY/MID/LATE greedy stages → **Play from Start** → **Evaluate on random rooms**.
        """
    )
    with st.expander("What each sidebar parameter does", expanded=False):
        st.markdown(
            """
| Parameter | Meaning |
|-----------|---------|
| **Discount γ** | How much future reward matters. |
| **Episodes** | Practice runs (default 500). |
| **Learning rate α** | Update strength (internally ÷ #tilings). |
| **Epsilon schedule** | Explore a lot early, then exploit. |
| **Tile codings / width** | How fine the tile-coding features are. |
| **Vision range** | How far (meters) the agent can see obstacles. |
| **Delay per step** | Animation speed for Play only. |

Collisions are soft (bounce + penalty) so training can keep going toward the goal.
The LATE stage shows the **best** greedy policy found during training.
            """
        )

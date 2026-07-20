from __future__ import annotations

import streamlit as st

from algorithms.function_approx import FAConfig
from algorithms.tabular_rl import TabularConfig


def _key(prefix: str, name: str) -> str:
    return f"{prefix}_{name}"


def room1_sidebar(key_prefix: str = "room1") -> dict:
    st.sidebar.subheader("Room 1 — Dynamic Programming")
    st.sidebar.caption("Hover the **?** next to each control for a short explanation.")

    with st.sidebar.expander("Quick guide (Room 1 params)", expanded=False):
        st.markdown(
            """
**DP Method** — How we solve the known model (Policy vs Value Iteration).

**Gamma** — How much future reward matters (closer to 1 = longer-term).

**Tolerance (theta)** — When to stop: left = stricter/more iterations, right = stop earlier.

**Max Iterations** — Hard cap on DP loops (safety limit).

**Intended move prob** — On ice: chance to go the chosen way (rest slips sideways).

**Goal reward** — Bonus for exiting with the key.

**Step penalty** — Cost per move (higher = stronger push to escape fast).

**Replay max steps** — Only for evaluation rollouts after Solve, not for DP math.
            """
        )

    method = st.sidebar.selectbox(
        "DP Method",
        ["policy_iteration", "value_iteration"],
        key=_key(key_prefix, "method"),
        help=(
            "Which Dynamic Programming algorithm to run on the known transition model. "
            "Policy Iteration: evaluate a policy, then improve it, repeat until stable. "
            "Value Iteration: update state values with max over actions until they converge, "
            "then read off a greedy policy. Both aim for an optimal policy."
        ),
    )
    gamma = st.sidebar.slider(
        "Gamma",
        0.80,
        0.999,
        0.95,
        0.001,
        key=_key(key_prefix, "gamma"),
        help=(
            "Discount factor γ: how much future rewards matter vs immediate ones. "
            "Near 1.0 → long-term planning (willing to take many step penalties to reach the exit). "
            "Near 0.80 → more short-sighted. Affects the value of every state and the arrows you see."
        ),
    )
    theta = st.sidebar.select_slider(
        "Tolerance (theta)",
        options=[1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
        value=1e-4,
        key=_key(key_prefix, "theta"),
        format_func=lambda x: f"{x:g}",
        help=(
            "Convergence threshold for DP. Left (smaller, e.g. 1e-8) = stricter: keep iterating "
            "until values barely change → more iterations, more precise. "
            "Right (larger, e.g. 0.01) = stop earlier. "
            "A policy may already escape (success=True) before theta is fully met."
        ),
    )
    max_iterations = st.sidebar.slider(
        "Max Iterations",
        50,
        2000,
        1000,
        50,
        key=_key(key_prefix, "max_iterations"),
        help=(
            "Hard upper limit on DP iterations. If the algorithm has not yet reached theta, "
            "it stops here anyway. Raise this if you use a very small theta and still hit the cap."
        ),
    )

    st.sidebar.markdown("**Environment rewards / dynamics**")
    intended_move_probability = st.sidebar.slider(
        "Intended move prob (slippery)",
        0.50,
        1.0,
        0.80,
        0.05,
        key=_key(key_prefix, "intended"),
        help=(
            "On a slippery (S) cell: probability of moving in the chosen direction. "
            "The remaining probability is split equally between the two perpendicular slips "
            "(e.g. 0.80 → 10% left + 10% right). "
            "1.0 = no slip. Lower = harder / more random. Normal floor cells always move with 100%."
        ),
    )
    goal_reward = st.sidebar.slider(
        "Goal reward",
        10,
        100,
        100,
        5,
        key=_key(key_prefix, "goal_reward"),
        help=(
            "Bonus added when the agent reaches the exit (G) with the key. "
            "Higher → exiting is more valuable → DP pushes harder toward the goal. "
            "Shows up in the total reward when success=True in replay."
        ),
    )
    step_penalty = st.sidebar.slider(
        "Step penalty (positive number, applied as negative)",
        0.1,
        5.0,
        1.0,
        0.1,
        key=_key(key_prefix, "step_penalty"),
        help=(
            "Cost subtracted on every step (you set a positive number; the env applies it as negative). "
            "Higher penalty → stronger incentive to escape in fewer steps (assignment: faster = higher return). "
            "Example: goal 100 and 15 steps with penalty 1 ≈ reward around 85."
        ),
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Replay / Evaluation")
    st.sidebar.caption("Used only when rolling out / replaying a policy — not for DP learning.")
    max_steps = st.sidebar.slider(
        "Replay max steps",
        50,
        300,
        150,
        10,
        key=_key(key_prefix, "max_steps"),
        help=(
            "Maximum steps allowed in a single replay episode after Solve / in Explore. "
            "Does NOT change how DP computes the policy. "
            "If the agent has not exited by this limit → success=False and steps equals this value."
        ),
    )

    return {
        "method": method,
        "gamma": float(gamma),
        "theta": float(theta),
        "max_iterations": int(max_iterations),
        "slippery_prob": float(intended_move_probability),
        "goal_bonus": float(goal_reward),
        "step_penalty": float(step_penalty),
        "max_steps": int(max_steps),
    }


def tabular_sidebar(
    default_alpha: float = 0.1,
    key_prefix: str = "tabular",
    title: str = "Tabular RL Settings",
) -> tuple[TabularConfig, int]:
    st.sidebar.subheader(title)
    st.sidebar.caption("Hover the **?** next to each control for a short explanation.")

    with st.sidebar.expander("Quick guide (tabular params)", expanded=False):
        st.markdown(
            """
**Episodes** — How many training games.

**Alpha** — Learning rate (how big each Q update is).

**Gamma** — How much future reward matters.

**Epsilon Start/End/Decay** — Exploration: start random, then gradually act greedier.
            """
        )

    episodes = st.sidebar.slider(
        "Episodes",
        100,
        3000,
        800,
        100,
        key=_key(key_prefix, "episodes"),
        help=(
            "Number of training episodes (full attempts from start until done). "
            "More episodes → usually better learning, but slower. "
            "Too few → agent may not learn to escape reliably."
        ),
    )
    alpha = st.sidebar.slider(
        "Alpha",
        0.01,
        0.5,
        default_alpha,
        0.01,
        key=_key(key_prefix, "alpha"),
        help=(
            "Learning rate α: how strongly each new experience updates Q(s,a). "
            "Too high → unstable / noisy learning. Too low → learns very slowly."
        ),
    )
    gamma = st.sidebar.slider(
        "Gamma",
        0.80,
        0.999,
        0.99,
        0.001,
        key=_key(key_prefix, "gamma"),
        help=(
            "Discount factor γ: weight of future rewards. "
            "Near 1 → long-term planning toward the exit. Lower → more short-term."
        ),
    )
    epsilon_start = st.sidebar.slider(
        "Epsilon Start",
        0.1,
        1.0,
        1.0,
        0.05,
        key=_key(key_prefix, "epsilon_start"),
        help=(
            "Initial exploration rate: probability of taking a random action at the beginning. "
            "1.0 = fully random at start (good for discovering the map)."
        ),
    )
    epsilon_end = st.sidebar.slider(
        "Epsilon End",
        0.01,
        0.2,
        0.05,
        0.01,
        key=_key(key_prefix, "epsilon_end"),
        help=(
            "Minimum exploration rate after decay. "
            "Keeping a small epsilon helps avoid getting stuck in a bad policy forever."
        ),
    )
    epsilon_decay = st.sidebar.slider(
        "Epsilon Decay",
        0.990,
        0.999,
        0.995,
        0.001,
        key=_key(key_prefix, "epsilon_decay"),
        help=(
            "Each episode: epsilon ← max(epsilon_end, epsilon × decay). "
            "Closer to 1.0 → epsilon falls slowly (explore longer). "
            "Smaller → switch to greedy behavior faster."
        ),
    )
    config = TabularConfig(
        alpha=alpha,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_end=epsilon_end,
        epsilon_decay=epsilon_decay,
    )
    return config, episodes


def fa_sidebar(
    key_prefix: str = "fa",
    title: str = "Function Approximation",
) -> tuple[FAConfig, int]:
    st.sidebar.subheader(title)
    st.sidebar.caption("Hover the **?** next to each control for a short explanation.")

    with st.sidebar.expander("Quick guide (FA params)", expanded=False):
        st.markdown(
            """
**Episodes / Alpha / Gamma / Epsilon** — Same ideas as tabular RL.

**Tile Codings** — How many overlapping grids cover the continuous state.

**Tile Width** — How coarse each tile is (smaller = finer, but needs more data).
            """
        )

    episodes = st.sidebar.slider(
        "Episodes",
        100,
        2000,
        500,
        50,
        key=_key(key_prefix, "episodes"),
        help=(
            "Number of training episodes in the continuous room. "
            "Continuous control often needs more experience than a small grid."
        ),
    )
    alpha = st.sidebar.slider(
        "Alpha",
        0.01,
        0.2,
        0.05,
        0.01,
        key=_key(key_prefix, "alpha"),
        help=(
            "Learning rate for linear function approximation. "
            "Usually kept smaller than tabular RL for stability."
        ),
    )
    gamma = st.sidebar.slider(
        "Gamma",
        0.80,
        0.999,
        0.95,
        0.01,
        key=_key(key_prefix, "gamma"),
        help=(
            "Discount factor γ: how much future rewards matter. "
            "Near 1 → long-term planning toward the goal zone."
        ),
    )
    epsilon_start = st.sidebar.slider(
        "Epsilon Start",
        0.1,
        1.0,
        1.0,
        0.05,
        key=_key(key_prefix, "epsilon_start"),
        help="Initial probability of random actions (exploration) at the start of training.",
    )
    epsilon_end = st.sidebar.slider(
        "Epsilon End",
        0.01,
        0.2,
        0.05,
        0.01,
        key=_key(key_prefix, "epsilon_end"),
        help="Minimum exploration rate after decay (keeps a little randomness).",
    )
    epsilon_decay = st.sidebar.slider(
        "Epsilon Decay",
        0.990,
        0.999,
        0.995,
        0.001,
        key=_key(key_prefix, "epsilon_decay"),
        help="Per-episode multiplier for epsilon. Closer to 1 → explore for longer.",
    )
    num_tilings = st.sidebar.slider(
        "Tile Codings",
        4,
        16,
        8,
        1,
        key=_key(key_prefix, "num_tilings"),
        help=(
            "Number of overlapping tilings in tile coding. "
            "More tilings → richer features / smoother approximation, but heavier computation."
        ),
    )
    tile_width = st.sidebar.slider(
        "Tile Width",
        0.5,
        2.0,
        1.0,
        0.1,
        key=_key(key_prefix, "tile_width"),
        help=(
            "Size of each tile in state space. "
            "Smaller → finer resolution (can overfit / need more data). "
            "Larger → coarser generalization."
        ),
    )
    config = FAConfig(
        alpha=alpha,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_end=epsilon_end,
        epsilon_decay=epsilon_decay,
        num_tilings=num_tilings,
        tile_width=tile_width,
    )
    return config, episodes


def room5_sidebar(key_prefix: str = "room5") -> tuple[FAConfig, int, float]:
    config, episodes = fa_sidebar(
        key_prefix=key_prefix,
        title="Room 5 — Function Approximation + Vision",
    )
    vision_range = st.sidebar.slider(
        "Vision Range (m)",
        1.0,
        5.0,
        3.0,
        0.5,
        key=_key(key_prefix, "vision_range"),
        help=(
            "How far (meters, center-to-center) the agent can 'see' obstacles. "
            "Only obstacles within this range enter the observation. "
            "Smaller vision → harder partial observability; larger → easier avoidance."
        ),
    )
    return config, episodes, vision_range

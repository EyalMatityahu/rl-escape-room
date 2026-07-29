from __future__ import annotations

import streamlit as st

from algorithms.function_approx import FAConfig
from algorithms.tabular_rl import TabularConfig


def _key(prefix: str, name: str) -> str:
    return f"{prefix}_{name}"


def room1_sidebar(key_prefix: str = "room1") -> dict:
    """Room 1 sidebar — Dynamic Programming (known model), assignment Room 1."""
    st.sidebar.subheader("Room 1 — Dynamic Programming")

    st.sidebar.markdown("### Dynamics")
    slip_probability = st.sidebar.slider(
        "Slip probability",
        0.0,
        0.5,
        0.20,
        0.05,
        key=_key(key_prefix, "slip"),
        help=(
            "On slippery (S) cells: chance to slip sideways. "
            "Intended move = 1 − slip (rest split left/right)."
        ),
    )
    gamma = st.sidebar.slider(
        "Discount γ",
        0.50,
        1.0,
        0.95,
        0.01,
        key=_key(key_prefix, "gamma"),
        help="How much future reward matters. Closer to 1 = longer-term planning.",
    )

    st.sidebar.markdown("### Algorithm")
    method = st.sidebar.selectbox(
        "DP method",
        ["policy_iteration", "value_iteration"],
        format_func=lambda m: "Policy Iteration" if m == "policy_iteration" else "Value Iteration",
        key=_key(key_prefix, "method"),
        help=(
            "Assignment: Dynamic Programming with a known model. "
            "Policy Iteration (default): evaluate fixed π until δ < θ, then improve. "
            "Value Iteration: synchronous Bellman optimality backups."
        ),
    )
    max_iterations = st.sidebar.slider(
        "Max iterations",
        50,
        2000,
        1000,
        50,
        key=_key(key_prefix, "max_iterations"),
        help="Hard cap on DP outer loops.",
    )

    st.sidebar.markdown("### Rewards")
    goal_reward = st.sidebar.number_input(
        "Goal reward",
        min_value=1.0,
        max_value=200.0,
        value=100.0,
        step=5.0,
        key=_key(key_prefix, "goal_reward"),
        help="Bonus when reaching the exit.",
    )

    max_steps = st.sidebar.number_input(
        "Max steps",
        min_value=50,
        max_value=300,
        value=150,
        step=10,
        key=_key(key_prefix, "max_steps"),
        help="Max steps for policy rollouts.",
    )

    intended = 1.0 - float(slip_probability)
    return {
        "method": method,
        "gamma": float(gamma),
        "theta": 1e-4,
        "max_iterations": int(max_iterations),
        "slippery_prob": intended,
        "goal_bonus": float(goal_reward),
        "step_penalty": 0.0,
        "max_steps": int(max_steps),
    }


def tabular_sidebar(
    default_alpha: float = 0.1,
    default_episodes: int = 800,
    default_slip: float = 0.35,
    default_step_reward: float = -0.15,
    default_goal_reward: float = 15.0,
    default_trap_penalty: float = 10.0,
    key_prefix: str = "tabular",
    title: str = "Tabular RL",
    default_enemy_penalty: float | None = None,
    default_gamma: float = 0.99,
    default_epsilon_end: float = 0.05,
    default_epsilon_decay: float = 0.995,
    default_potential_shaping: bool = False,
    default_exploring_starts: bool = False,
    show_benny_training_options: bool = False,
) -> tuple[TabularConfig, int, dict]:
    """SARSA / Q-Learning sidebar — Dynamics + Rewards + Algorithm + Play (Benny-style)."""
    st.sidebar.subheader(title)

    st.sidebar.markdown("### Dynamics")
    slip_probability = st.sidebar.slider(
        "Slip probability",
        0.0,
        0.5,
        default_slip,
        0.05,
        key=_key(key_prefix, "slip"),
        help=(
            "On slippery cells: chance to slip sideways. "
            "Intended move = 1 − slip (split remaining 50/50 left/right)."
        ),
    )
    gamma = st.sidebar.slider(
        "Discount γ",
        0.50,
        1.0,
        default_gamma,
        0.01,
        key=_key(key_prefix, "gamma"),
        help="Weight of future rewards. Near 1 = long-term planning.",
    )

    st.sidebar.markdown("### Rewards")
    step_reward = st.sidebar.number_input(
        "Step reward",
        min_value=-5.0,
        max_value=0.0,
        value=float(default_step_reward),
        step=0.05,
        key=_key(key_prefix, "step_reward"),
        help="Per-step reward (0 like Benny, or negative to prefer short paths).",
    )
    goal_reward = st.sidebar.number_input(
        "Goal reward",
        min_value=1.0,
        max_value=100.0,
        value=float(default_goal_reward),
        step=1.0,
        key=_key(key_prefix, "goal_reward"),
        help="Bonus for reaching the exit.",
    )
    trap_penalty = st.sidebar.number_input(
        "Trap penalty",
        min_value=0.0,
        max_value=50.0,
        value=float(default_trap_penalty),
        step=1.0,
        key=_key(key_prefix, "trap_penalty"),
        help="Extra cost when hitting a trap (applied as negative).",
    )
    enemy_penalty = None
    if default_enemy_penalty is not None:
        enemy_penalty = st.sidebar.number_input(
            "Enemy penalty",
            min_value=0.0,
            max_value=50.0,
            value=float(default_enemy_penalty),
            step=1.0,
            key=_key(key_prefix, "enemy_penalty"),
            help="Cost when the patrol enemy catches the agent (ends the episode).",
        )
    potential_shaping = default_potential_shaping
    if show_benny_training_options:
        potential_shaping = st.sidebar.checkbox(
            "Potential-based goal shaping",
            value=default_potential_shaping,
            key=_key(key_prefix, "potential_shaping"),
            help=(
                "Train with r' = r + γ Φ(s') − Φ(s), Φ = −Manhattan-to-goal "
                "(0 on terminals). Same method as Benny's trainer."
            ),
        )

    st.sidebar.markdown("### Algorithm / Run Setup")
    episodes = st.sidebar.slider(
        "Episodes",
        100,
        3000,
        default_episodes,
        100,
        key=_key(key_prefix, "episodes"),
        help="Number of training episodes.",
    )
    alpha = st.sidebar.slider(
        "Learning rate α",
        0.01,
        0.5,
        default_alpha,
        0.01,
        key=_key(key_prefix, "alpha"),
        help="How strongly each experience updates Q(s,a).",
    )
    epsilon_start = st.sidebar.slider(
        "Epsilon start (ε)",
        0.1,
        1.0,
        1.0,
        0.05,
        key=_key(key_prefix, "epsilon_start"),
        help="Initial exploration rate (ε-greedy).",
    )
    epsilon_end = st.sidebar.slider(
        "Epsilon end",
        0.01,
        0.2,
        default_epsilon_end,
        0.01,
        key=_key(key_prefix, "epsilon_end"),
        help="Minimum exploration after decay.",
    )
    epsilon_decay = st.sidebar.slider(
        "Epsilon decay",
        0.990,
        0.999,
        default_epsilon_decay,
        0.001,
        key=_key(key_prefix, "epsilon_decay"),
        help="Each episode: ε ← max(ε_end, ε × decay).",
    )
    exploring_starts = default_exploring_starts
    if show_benny_training_options:
        exploring_starts = st.sidebar.checkbox(
            "Exploring starts (randomize start)",
            value=default_exploring_starts,
            key=_key(key_prefix, "exploring_starts"),
            help="Each episode starts from a random non-wall cell (Benny-style).",
        )

    st.sidebar.markdown("### Play / Analysis")
    max_steps = st.sidebar.number_input(
        "Play max steps",
        min_value=50,
        max_value=400,
        value=200,
        step=10,
        key=_key(key_prefix, "max_steps"),
        help="Episode / replay step limit.",
    )
    play_delay = st.sidebar.number_input(
        "Delay per step (s)",
        min_value=0.0,
        max_value=1.0,
        value=0.15,
        step=0.05,
        key=_key(key_prefix, "play_delay"),
        help="Animation delay for step-by-step play.",
    )

    config = TabularConfig(
        alpha=float(alpha),
        gamma=float(gamma),
        epsilon_start=float(epsilon_start),
        epsilon_end=float(epsilon_end),
        epsilon_decay=float(epsilon_decay),
    )
    env_params = {
        "slippery_prob": 1.0 - float(slip_probability),
        "step_penalty": abs(float(step_reward)),
        "goal_bonus": float(goal_reward),
        "trap_penalty": float(trap_penalty),
        "max_steps": int(max_steps),
        "play_delay": float(play_delay),
        "potential_shaping": bool(potential_shaping),
        "exploring_starts": bool(exploring_starts),
    }
    if enemy_penalty is not None:
        env_params["enemy_penalty"] = float(enemy_penalty)
    return config, int(episodes), env_params


def fa_sidebar(
    key_prefix: str = "fa",
    title: str = "Function Approximation",
    default_episodes: int = 200,
    default_alpha: float = 0.1,
    default_epsilon_decay: float = 0.98,
) -> tuple[FAConfig, int, dict]:
    st.sidebar.subheader(title)

    st.sidebar.markdown("### Dynamics")
    gamma = st.sidebar.slider(
        "Discount γ",
        0.50,
        1.0,
        0.95,
        0.01,
        key=_key(key_prefix, "gamma"),
        help="Weight of future rewards.",
    )

    st.sidebar.markdown("### Algorithm")
    episodes = st.sidebar.slider(
        "Episodes",
        100,
        2000,
        default_episodes,
        50,
        key=_key(key_prefix, "episodes"),
    )
    alpha = st.sidebar.slider(
        "Learning rate α",
        0.01,
        0.2,
        default_alpha,
        0.01,
        key=_key(key_prefix, "alpha"),
        help="Tile-coding uses α / #tilings internally.",
    )
    epsilon_start = st.sidebar.slider(
        "Epsilon start (ε)",
        0.1,
        1.0,
        1.0,
        0.05,
        key=_key(key_prefix, "epsilon_start"),
    )
    epsilon_end = st.sidebar.slider(
        "Epsilon end",
        0.01,
        0.2,
        0.05,
        0.01,
        key=_key(key_prefix, "epsilon_end"),
    )
    epsilon_decay = st.sidebar.slider(
        "Epsilon decay",
        0.990,
        0.999,
        default_epsilon_decay,
        0.001,
        key=_key(key_prefix, "epsilon_decay"),
    )
    num_tilings = st.sidebar.slider(
        "Tile codings",
        4,
        16,
        8,
        1,
        key=_key(key_prefix, "num_tilings"),
        help="Number of overlapping tilings.",
    )
    tile_width = st.sidebar.slider(
        "Tile width",
        0.5,
        2.0,
        1.0,
        0.1,
        key=_key(key_prefix, "tile_width"),
        help="Coarser tiles = more generalization.",
    )

    st.sidebar.markdown("### Play / Replay")
    play_delay = st.sidebar.number_input(
        "Delay per step (s)",
        min_value=0.0,
        max_value=1.0,
        value=0.10,
        step=0.05,
        key=_key(key_prefix, "play_delay"),
    )

    config = FAConfig(
        alpha=float(alpha),
        gamma=float(gamma),
        epsilon_start=float(epsilon_start),
        epsilon_end=float(epsilon_end),
        epsilon_decay=float(epsilon_decay),
        num_tilings=int(num_tilings),
        tile_width=float(tile_width),
    )
    return config, int(episodes), {"play_delay": float(play_delay)}


def room5_sidebar(key_prefix: str = "room5") -> tuple[FAConfig, int, float, dict]:
    """Room 5 — continuous FA + obstacles (0.5 m) + vision range control."""
    config, episodes, play = fa_sidebar(
        key_prefix=key_prefix,
        title="Room 5 — Obstacles & Vision",
        default_episodes=500,
        default_alpha=0.1,
        default_epsilon_decay=0.992,
    )
    st.sidebar.markdown("### Observation")
    vision_range = st.sidebar.slider(
        "Vision range (m)",
        1.0,
        5.0,
        3.0,
        0.5,
        key=_key(key_prefix, "vision_range"),
        help=(
            "How far the agent can see obstacles (center-to-center). "
            "Assignment: control observation beyond position/velocity."
        ),
    )
    return config, episodes, float(vision_range), play

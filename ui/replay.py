from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import to_rgb
import numpy as np
import streamlit as st

from environments.grid_env import CellType, GridEnv
from environments.room4_continuous import ContinuousEnv
from environments.room5_obstacles import ObstacleEnv
from ui.grid_html import render_html_grid

# Compact maps — avoid full-width stretch on wide layouts
MAP_FIGSIZE = (4.2, 4.2)
HEATMAP_FIGSIZE = (5.0, 4.4)


def _show_fig(fig) -> None:
    """Render figure at a fixed comfortable width (not full container)."""
    left, mid, right = st.columns([1, 2, 1])
    with mid:
        st.pyplot(fig, use_container_width=True)
    plt.close(fig)


CELL_COLORS = {
    CellType.EMPTY: "#f0f0f0",
    CellType.WALL: "#2b2b2b",
    CellType.SLIPPERY: "#7ec8e3",
    CellType.GOAL: "#3cb371",
    CellType.START: "#f4c430",
    CellType.TRAP: "#e74c3c",
    CellType.KEY: "#9b59b6",
    CellType.TELEPORT_A: "#e67e22",
    CellType.TELEPORT_B: "#1abc9c",
}

CELL_LABELS = {
    CellType.EMPTY: ".",
    CellType.WALL: "",
    CellType.SLIPPERY: "S",
    CellType.GOAL: "G",
    CellType.START: "A",
    CellType.TRAP: "T",
    CellType.KEY: "K",
    CellType.TELEPORT_A: "1",
    CellType.TELEPORT_B: "2",
}


def _draw_grid_map(env: GridEnv, ax, show_agent: bool = True, title: str = "Room Map"):
    color_grid = np.ones((env.n_rows, env.n_cols, 3))
    for r in range(env.n_rows):
        for c in range(env.n_cols):
            cell = CellType(env.grid[r, c])
            hex_color = CELL_COLORS.get(cell, "#ffffff")
            color_grid[r, c] = np.array(to_rgb(hex_color))
            label = CELL_LABELS.get(cell, "")
            if label:
                ax.text(c, r, label, ha="center", va="center", fontsize=9, fontweight="bold", color="#111")

    enemy = env._enemy_pos()
    if enemy is not None:
        er, ec = enemy
        color_grid[er, ec] = np.array(to_rgb("#8B0000"))
        ax.text(ec, er, "E", ha="center", va="center", fontsize=9, fontweight="bold", color="white")

    if show_agent and env.agent_pos is not None:
        ar, ac = env.agent_pos
        ax.plot(ac, ar, "o", markersize=10, markerfacecolor="#ff6b6b", markeredgecolor="white", markeredgewidth=1.2)

    ax.imshow(color_grid, origin="upper")
    ax.set_xticks(range(env.n_cols))
    ax.set_yticks(range(env.n_rows))
    ax.set_xticks(np.arange(-0.5, env.n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, env.n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.set_title(title)
    ax.tick_params(length=0)


def render_room_map(env: GridEnv, title: str = "Room map"):
    """Inline HTML board (part of the page, not a plot image)."""
    snap = env
    # Show agent at start without mutating training env permanently
    saved = env.agent_pos
    env.reset(seed=0)
    render_html_grid(
        env,
        title=title,
        show_agent=True,
        show_legend=True,
        show_slip_info=True,
    )
    env.agent_pos = saved


def as_enemy_trajectory(raw) -> list[tuple[int, int]] | None:
    """Convert saved enemy cells to tuples; None if no enemy was recorded."""
    if not raw:
        return None
    out: list[tuple[int, int]] = []
    any_enemy = False
    for p in raw:
        if p is None:
            continue
        any_enemy = True
        out.append(tuple(p))
    return out if any_enemy else None


def _enemy_at(enemy_trajectory: list[tuple[int, int]] | None, i: int) -> tuple[int, int] | None:
    if not enemy_trajectory:
        return None
    if i < len(enemy_trajectory):
        return enemy_trajectory[i]
    return enemy_trajectory[-1]


def render_grid_replay(
    env: GridEnv,
    trajectory: list[tuple[int, int]],
    title: str = "Episode Replay",
    enemy_trajectory: list[tuple[int, int]] | None = None,
):
    enemy = _enemy_at(enemy_trajectory, len(trajectory) - 1) if enemy_trajectory else None
    render_html_grid(
        env,
        title=title,
        trajectory=trajectory,
        show_agent=True,
        show_legend=False,
        show_slip_info=False,
        draw_path_line=True,
        enemy_pos=enemy,
    )


def render_rollout_summary(
    env: GridEnv,
    rollout: dict,
    heading: str = "Rollout result",
    gamma: float = 0.95,
    values: np.ndarray | None = None,
) -> None:
    """Show discounted return G = Σ γ^t r_t (class Bellman style), plus V(start)."""
    steps = int(rollout.get("steps", 0))
    success = bool(rollout.get("success", False))
    rewards = [float(r) for r in rollout.get("rewards", [])]

    # Fallback if older saved rollouts have no per-step rewards
    if not rewards and steps > 0:
        step_r = -float(env.config.step_penalty)
        rewards = [step_r] * steps
        if success:
            rewards[-1] += float(env.config.goal_bonus)
        elif steps >= int(env.config.max_steps):
            rewards[-1] -= 1.0

    discounted = 0.0
    for t, r in enumerate(rewards):
        discounted += (gamma**t) * r

    if success:
        outcome = "Escaped — reached the exit **with the key**."
    elif steps >= int(env.config.max_steps):
        outcome = f"Failed — hit **max steps ({env.config.max_steps})** without exiting."
    else:
        outcome = "Failed — episode ended early."

    st.markdown(f"**{heading}**")
    st.markdown(outcome)
    st.markdown(
        f"Class / Bellman return (same idea as **R + γ·V**) with **γ = {gamma:g}**:"
    )
    st.latex(r"G = r_0 + \gamma r_1 + \gamma^2 r_2 + \cdots = \sum_{t=0}^{T-1} \gamma^{t}\, r_t")

    # Compact expansion of a few terms so it matches the lecture style
    if rewards:
        preview_n = min(4, len(rewards))
        parts = []
        for t in range(preview_n):
            if t == 0:
                parts.append(f"{rewards[t]:.2f}")
            else:
                parts.append(rf"{gamma:g}^{{{t}}}\cdot({rewards[t]:.2f})")
        preview = " + ".join(parts)
        if len(rewards) > preview_n:
            preview += r" + \cdots"
        st.latex(preview + rf" = {discounted:.2f}")

    st.markdown(f"**Discounted return G: {discounted:.2f}** · steps **{steps}**")

    if values is not None:
        # V(start) is what DP actually optimizes (expected discounted return)
        start_idx = env.state_to_idx[env.start_pos]
        if env.config.require_key and len(values) == env.dp_state_count():
            v_start = float(values[env.encode_dp_state(start_idx, False)])
            st.markdown(
                f"**V(start) from DP: {v_start:.2f}** "
                "(expected G under this policy, including slips — Bellman backup target)."
            )
        elif start_idx < len(values):
            v_start = float(values[start_idx])
            st.markdown(
                f"**V(start) from DP: {v_start:.2f}** "
                "(expected G under this policy)."
            )

    st.caption(
        "DP does not use the raw sum of rewards. "
        "It uses discounted returns via the Bellman equation: V(s) = E[R + γ V(s')]."
    )


def render_continuous_map(env: ContinuousEnv, title: str = "Continuous Room Map"):
    fig, ax = plt.subplots(figsize=MAP_FIGSIZE)
    env.reset(seed=0)
    ax.set_xlim(0, env.config.room_size)
    ax.set_ylim(0, env.config.room_size)
    ax.set_aspect("equal")
    ax.set_facecolor("#f7f7f7")
    xmin, xmax, ymin, ymax = env.config.goal_zone
    goal = mpatches.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, color="#3cb371", alpha=0.55, label="Goal zone")
    ax.add_patch(goal)
    ax.plot(env.x, env.y, "o", color="#ff6b6b", markersize=10, label="Agent start")
    ax.annotate("START", (env.x, env.y), textcoords="offset points", xytext=(8, 8), fontsize=8)
    ax.annotate("GOAL", ((xmin + xmax) / 2, (ymin + ymax) / 2), ha="center", va="center", fontweight="bold", fontsize=8)
    ax.set_xlabel("x (meters)")
    ax.set_ylabel("y (meters)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    _show_fig(fig)


def render_continuous_replay(
    trajectory: list[tuple[float, float]],
    room_size: float = 10.0,
    goal_zone: tuple[float, float, float, float] = (8.5, 10.0, 8.5, 10.0),
    title: str = "Episode Replay",
):
    fig, ax = plt.subplots(figsize=MAP_FIGSIZE)
    ax.set_xlim(0, room_size)
    ax.set_ylim(0, room_size)
    ax.set_aspect("equal")
    xmin, xmax, ymin, ymax = goal_zone
    ax.add_patch(mpatches.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, color="#3cb371", alpha=0.45, label="Goal"))
    if trajectory:
        xs = [p[0] for p in trajectory]
        ys = [p[1] for p in trajectory]
        ax.plot(xs, ys, "-o", color="#ff6b6b", markersize=2.5, linewidth=1.2)
        ax.scatter([xs[0]], [ys[0]], color="#f4c430", s=80, edgecolors="black", zorder=5, label="Start")
        ax.scatter([xs[-1]], [ys[-1]], color="#3498db", s=80, edgecolors="black", zorder=5, label="End")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    _show_fig(fig)


def render_policy_heatmap(
    env: GridEnv,
    values: np.ndarray,
    policy: np.ndarray,
    title: str | None = None,
):
    """Show one V(s) heatmap + greedy arrows + numeric value per cell.

    Goal (with key) / trap are terminal → V=0 and no policy arrow (class convention).
    """
    grid_values = np.zeros((env.n_rows, env.n_cols))
    grid_policy = np.full((env.n_rows, env.n_cols), -1, dtype=int)
    uses_key = policy.shape[0] == env.dp_state_count() and env.config.require_key

    for idx, pos in enumerate(env.valid_states):
        if uses_key:
            key_state = env.encode_dp_state(idx, True)
            no_key_state = env.encode_dp_state(idx, False)
            # At the exit, show the terminal state V(goal, has_key)=0
            if pos == env.goal_pos:
                grid_values[pos] = values[key_state]
                grid_policy[pos] = -1
            elif values[key_state] >= values[no_key_state]:
                grid_values[pos] = values[key_state]
                grid_policy[pos] = policy[key_state]
            else:
                grid_values[pos] = values[no_key_state]
                grid_policy[pos] = policy[no_key_state]
        else:
            grid_values[pos] = values[idx]
            if pos == env.goal_pos or env.grid[pos] == CellType.TRAP:
                grid_policy[pos] = -1
            else:
                grid_policy[pos] = policy[idx]

        if env.grid[pos] == CellType.TRAP:
            # Trap is terminal → display V=0
            if uses_key:
                grid_values[pos] = values[env.encode_dp_state(idx, True)]
            grid_policy[pos] = -1

    for r in range(env.n_rows):
        for c in range(env.n_cols):
            if env.grid[r, c] == CellType.WALL:
                grid_values[r, c] = np.nan

    fig, ax = plt.subplots(figsize=HEATMAP_FIGSIZE, constrained_layout=True)
    im = ax.imshow(grid_values, cmap="viridis")
    cbar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.08)
    cbar.set_label("V(s)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    cbar.formatter.set_useOffset(False)
    cbar.formatter.set_scientific(False)
    cbar.update_ticks()

    arrows = {0: "↑", 1: "→", 2: "↓", 3: "←"}
    for pos in env.valid_states:
        r, c = pos
        action = int(grid_policy[pos])
        v = float(grid_values[pos])
        if action >= 0:
            ax.text(
                c,
                r - 0.18,
                arrows[action],
                ha="center",
                va="center",
                color="white",
                fontsize=9,
                fontweight="bold",
            )
        ax.text(
            c,
            r + 0.18,
            f"{v:.2f}",
            ha="center",
            va="center",
            color="white",
            fontsize=6,
        )
        cell = CellType(env.grid[pos])
        if cell in (CellType.START, CellType.GOAL, CellType.KEY, CellType.SLIPPERY, CellType.TRAP):
            ax.text(
                c,
                r + 0.38,
                CELL_LABELS[cell],
                ha="center",
                va="center",
                fontsize=5,
                color="#ffeaa7",
            )
    ax.set_title(title or "V(s) + policy", fontsize=11, pad=10)
    _show_fig(fig)


def render_q_heatmap(
    env: GridEnv,
    q_table: np.ndarray,
    policy: np.ndarray,
    title: str = "Q-values (max over actions) + greedy policy",
):
    """Benny-style result view: max_a Q(s,a) + arrows; terminals show cell rewards."""
    q = np.asarray(q_table, dtype=float)
    pol = np.asarray(policy, dtype=int)
    values = np.zeros(env.n_states, dtype=float)
    grid_policy = np.zeros(env.n_states, dtype=int)

    if env.has_enemy:
        n_ph = env.n_enemy_phases
        for idx in range(env.n_states):
            # Average over enemy phases (Benny compact view). Using max() over
            # phases prefers unvisited zeros over learned negative values.
            block = q[idx * n_ph : (idx + 1) * n_ph]
            mean_q = block.mean(axis=0)
            values[idx] = float(np.max(mean_q))
            grid_policy[idx] = int(np.argmax(mean_q))
    else:
        values = np.max(q, axis=1)
        grid_policy = pol.copy()

    # Benny display convention: goal / trap cells show terminal rewards, no arrows
    for idx, pos in enumerate(env.valid_states):
        if pos == env.goal_pos:
            values[idx] = float(env.config.goal_bonus)
            grid_policy[idx] = -1
        elif env.grid[pos] == CellType.TRAP:
            values[idx] = -float(env.config.trap_penalty)
            grid_policy[idx] = -1

    render_policy_heatmap(env, values, grid_policy, title=title)


def render_visit_counts(env: GridEnv, visit_counts: np.ndarray, title: str = "Visit counts"):
    """Benny-style visit-count grid after training."""
    counts = np.asarray(visit_counts, dtype=float).copy()
    for r in range(env.n_rows):
        for c in range(env.n_cols):
            if env.grid[r, c] == CellType.WALL:
                counts[r, c] = np.nan

    fig, ax = plt.subplots(figsize=HEATMAP_FIGSIZE, constrained_layout=True)
    im = ax.imshow(counts, cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.08)
    cbar.set_label("Visits", fontsize=9)

    for pos in env.valid_states:
        r, c = pos
        v = float(visit_counts[r, c])
        label = f"{int(v)}"
        if pos == env.goal_pos:
            label = f"+{env.config.goal_bonus:.2f}\nvisits: {int(v)}"
        elif env.grid[pos] == CellType.TRAP:
            label = f"-{env.config.trap_penalty:.2f}\nvisits: {int(v)}"
        ax.text(c, r, label, ha="center", va="center", fontsize=6, color="#123")
    ax.set_title(title, fontsize=11, pad=10)
    _show_fig(fig)


def render_q_action_table(env: GridEnv, q_table: np.ndarray) -> None:
    """Show Q(s,a) for each action — same SARSA/Q numbers the agent learned."""
    from environments.grid_env import ACTION_NAMES

    q = np.asarray(q_table, dtype=float)
    rows = []
    if env.has_enemy:
        n_ph = env.n_enemy_phases
        for idx, pos in enumerate(env.valid_states):
            # Average over enemy positions for a compact table
            qs = q[idx * n_ph : (idx + 1) * n_ph].mean(axis=0)
            rows.append(
                {
                    "cell": f"{pos}",
                    **{ACTION_NAMES[a]: round(float(qs[a]), 3) for a in range(env.action_size)},
                    "max_Q": round(float(np.max(qs)), 3),
                }
            )
    else:
        for idx, pos in enumerate(env.valid_states):
            rows.append(
                {
                    "cell": f"{pos}",
                    **{ACTION_NAMES[a]: round(float(q[idx, a]), 3) for a in range(env.action_size)},
                    "max_Q": round(float(np.max(q[idx])), 3),
                }
            )
    st.dataframe(rows, use_container_width=True, hide_index=True)


def play_grid_path(
    env: GridEnv,
    trajectory: list[tuple[int, int]],
    delay: float = 0.15,
    title: str = "Play from Start",
    enemy_trajectory: list[tuple[int, int]] | None = None,
):
    """Animate a trajectory step-by-step (like teacher's Play from Start)."""
    import time

    placeholder = st.empty()
    status = st.empty()
    for i, pos in enumerate(trajectory):
        env.agent_pos = pos
        enemy = _enemy_at(enemy_trajectory, i)
        if enemy is not None:
            env.enemy_cell = enemy
        with placeholder.container():
            render_html_grid(
                env,
                title=f"{title} — step {i}/{len(trajectory) - 1}",
                trajectory=trajectory[: i + 1],
                show_agent=True,
                show_legend=False,
                show_slip_info=False,
                enemy_pos=enemy,
            )
        enemy_txt = f" | enemy {enemy}" if enemy is not None else ""
        status.caption(f"Position {pos}{enemy_txt} | step {i}")
        if delay > 0:
            time.sleep(delay)
    status.success(f"Finished in {len(trajectory) - 1} steps.")


def play_continuous_path(
    trajectory: list[tuple[float, float]],
    delay: float = 0.10,
    room_size: float = 10.0,
    goal_zone: tuple[float, float, float, float] = (8.5, 10.0, 8.5, 10.0),
    title: str = "Play from Start",
    stride: int = 5,
):
    """Animate a continuous trajectory (subsampled for responsiveness)."""
    import time

    if not trajectory:
        st.warning("Empty trajectory.")
        return
    placeholder = st.empty()
    status = st.empty()
    indices = list(range(0, len(trajectory), max(1, stride)))
    if indices[-1] != len(trajectory) - 1:
        indices.append(len(trajectory) - 1)
    for i in indices:
        with placeholder.container():
            render_continuous_replay(
                trajectory[: i + 1],
                room_size=room_size,
                goal_zone=goal_zone,
                title=f"{title} — step {i}/{len(trajectory) - 1}",
            )
        status.caption(f"Position ({trajectory[i][0]:.2f}, {trajectory[i][1]:.2f})")
        if delay > 0:
            time.sleep(delay)
    status.success(f"Finished ({len(trajectory) - 1} points).")


def render_obstacle_map(env: ObstacleEnv, title: str = "Obstacle Room Map"):
    fig, ax = plt.subplots(figsize=MAP_FIGSIZE)
    env.reset(seed=0)
    ax.set_xlim(0, env.obstacle_config.room_size)
    ax.set_ylim(0, env.obstacle_config.room_size)
    ax.set_aspect("equal")
    xmin, xmax, ymin, ymax = env.obstacle_config.goal_zone
    ax.add_patch(
        mpatches.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, color="#3cb371", alpha=0.5, label="Goal zone")
    )
    for obstacle in env.obstacles:
        half = obstacle.width / 2
        ax.add_patch(
            mpatches.Rectangle(
                (obstacle.x - half, obstacle.y - half),
                obstacle.width,
                obstacle.width,
                color="#333333",
                label="Obstacle" if obstacle is env.obstacles[0] else None,
            )
        )
    vision = mpatches.Circle(
        (env.x, env.y),
        env.obstacle_config.vision_range,
        color="#7ec8e3",
        alpha=0.2,
        label=f"Vision ({env.obstacle_config.vision_range}m)",
    )
    ax.add_patch(vision)
    ax.plot(env.x, env.y, "o", color="#ff6b6b", markersize=9, label="Agent")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    _show_fig(fig)


def render_obstacle_replay(env: ObstacleEnv, trajectory: list[tuple[float, float]]):
    fig, ax = plt.subplots(figsize=MAP_FIGSIZE)
    ax.set_xlim(0, env.obstacle_config.room_size)
    ax.set_ylim(0, env.obstacle_config.room_size)
    ax.set_aspect("equal")
    xmin, xmax, ymin, ymax = env.obstacle_config.goal_zone
    ax.add_patch(mpatches.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, color="#3cb371", alpha=0.45, label="Goal"))
    for i, obstacle in enumerate(env.obstacles):
        half = obstacle.width / 2
        ax.add_patch(
            mpatches.Rectangle(
                (obstacle.x - half, obstacle.y - half),
                obstacle.width,
                obstacle.width,
                color="#333333",
                label="Obstacle" if i == 0 else None,
            )
        )
    if trajectory:
        xs = [p[0] for p in trajectory]
        ys = [p[1] for p in trajectory]
        ax.plot(xs, ys, "-o", color="#ff6b6b", markersize=2.5)
        ax.scatter([xs[0]], [ys[0]], color="#f4c430", s=80, edgecolors="black", zorder=5, label="Start")
        ax.scatter([xs[-1]], [ys[-1]], color="#3498db", s=80, edgecolors="black", zorder=5, label="End")
    ax.set_title("Obstacle Room Replay")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    _show_fig(fig)

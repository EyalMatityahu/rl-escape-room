from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import to_rgb
import numpy as np
import streamlit as st

from environments.grid_env import CellType, GridEnv
from environments.room4_continuous import ContinuousEnv
from environments.room5_obstacles import ObstacleEnv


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
                ax.text(c, r, label, ha="center", va="center", fontsize=11, fontweight="bold", color="#111")

    enemy = env._enemy_pos()
    if enemy is not None:
        er, ec = enemy
        color_grid[er, ec] = np.array(to_rgb("#8B0000"))
        ax.text(ec, er, "E", ha="center", va="center", fontsize=11, fontweight="bold", color="white")

    if show_agent and env.agent_pos is not None:
        ar, ac = env.agent_pos
        ax.plot(ac, ar, "o", markersize=14, markerfacecolor="#ff6b6b", markeredgecolor="white", markeredgewidth=1.5)

    ax.imshow(color_grid, origin="upper")
    ax.set_xticks(range(env.n_cols))
    ax.set_yticks(range(env.n_rows))
    ax.set_xticks(np.arange(-0.5, env.n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, env.n_rows, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.set_title(title)
    ax.tick_params(length=0)


def render_room_map(env: GridEnv, title: str = "Room Map — look at Start / Goal / special cells"):
    """Clear colored map with legend so the room is understandable before training."""
    fig, ax = plt.subplots(figsize=(6, 6))
    env.reset(seed=0)
    _draw_grid_map(env, ax, show_agent=True, title=title)

    legend_items = [
        mpatches.Patch(color=CELL_COLORS[CellType.START], label="A = Start"),
        mpatches.Patch(color=CELL_COLORS[CellType.GOAL], label="G = Goal / Exit"),
        mpatches.Patch(color=CELL_COLORS[CellType.SLIPPERY], label="S = Slippery"),
        mpatches.Patch(color=CELL_COLORS[CellType.WALL], label="# = Wall"),
        mpatches.Patch(color=CELL_COLORS[CellType.EMPTY], label=". = Empty floor"),
    ]
    if env.key_pos is not None or any(CellType(c) == CellType.KEY for c in env.grid.flatten()):
        legend_items.append(mpatches.Patch(color=CELL_COLORS[CellType.KEY], label="K = Key"))
    if any(CellType(c) == CellType.TRAP for c in env.grid.flatten()):
        legend_items.append(mpatches.Patch(color=CELL_COLORS[CellType.TRAP], label="T = Trap"))
    if any(CellType(c) == CellType.TELEPORT_A for c in env.grid.flatten()):
        legend_items.append(mpatches.Patch(color=CELL_COLORS[CellType.TELEPORT_A], label="1/2 = Teleport"))
    if env.config.enemy_path:
        legend_items.append(mpatches.Patch(color="#8B0000", label="E = Enemy patrol"))
    legend_items.append(mpatches.Patch(color="#ff6b6b", label="Red circle = Agent"))

    ax.legend(handles=legend_items, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # Known dynamics — important for Room 1 (DP) and for understanding Rooms 2–3
    p = env.config.slippery_prob
    side = (1.0 - p) / 2.0
    st.info(
        f"**Slippery cell odds (known in code):** intended direction **{p:.0%}**, "
        f"each perpendicular slip **{side:.0%}** + **{side:.0%}**. "
        f"Normal floor cells move with **100%** certainty."
    )


def render_grid_replay(env: GridEnv, trajectory: list[tuple[int, int]], title: str = "Episode Replay"):
    fig, ax = plt.subplots(figsize=(6, 6))
    env.reset(seed=0)
    _draw_grid_map(env, ax, show_agent=False, title=title)
    if trajectory:
        ys = [p[0] for p in trajectory]
        xs = [p[1] for p in trajectory]
        ax.plot(xs, ys, "-", color="#ff6b6b", linewidth=2, alpha=0.9)
        ax.plot(xs, ys, "o", color="#ff6b6b", markersize=5)
        ax.scatter([xs[0]], [ys[0]], color="#f4c430", s=160, edgecolors="black", zorder=5, label="Path start")
        ax.scatter([xs[-1]], [ys[-1]], color="#3cb371", s=160, edgecolors="black", zorder=5, label="Path end")
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def render_continuous_map(env: ContinuousEnv, title: str = "Continuous Room Map"):
    fig, ax = plt.subplots(figsize=(6, 6))
    env.reset(seed=0)
    ax.set_xlim(0, env.config.room_size)
    ax.set_ylim(0, env.config.room_size)
    ax.set_aspect("equal")
    ax.set_facecolor("#f7f7f7")
    xmin, xmax, ymin, ymax = env.config.goal_zone
    goal = mpatches.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, color="#3cb371", alpha=0.55, label="Goal zone")
    ax.add_patch(goal)
    ax.plot(env.x, env.y, "o", color="#ff6b6b", markersize=14, label="Agent start")
    ax.annotate("START", (env.x, env.y), textcoords="offset points", xytext=(8, 8))
    ax.annotate("GOAL", ((xmin + xmax) / 2, (ymin + ymax) / 2), ha="center", va="center", fontweight="bold")
    ax.set_xlabel("x (meters)")
    ax.set_ylabel("y (meters)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def render_continuous_replay(
    trajectory: list[tuple[float, float]],
    room_size: float = 10.0,
    goal_zone: tuple[float, float, float, float] = (8.5, 10.0, 8.5, 10.0),
    title: str = "Episode Replay",
):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, room_size)
    ax.set_ylim(0, room_size)
    ax.set_aspect("equal")
    xmin, xmax, ymin, ymax = goal_zone
    ax.add_patch(mpatches.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, color="#3cb371", alpha=0.45, label="Goal"))
    if trajectory:
        xs = [p[0] for p in trajectory]
        ys = [p[1] for p in trajectory]
        ax.plot(xs, ys, "-o", color="#ff6b6b", markersize=3, linewidth=1.5)
        ax.scatter([xs[0]], [ys[0]], color="#f4c430", s=120, edgecolors="black", zorder=5, label="Start")
        ax.scatter([xs[-1]], [ys[-1]], color="#3498db", s=120, edgecolors="black", zorder=5, label="End")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def render_policy_heatmap(env: GridEnv, values: np.ndarray, policy: np.ndarray):
    grid_values = np.zeros((env.n_rows, env.n_cols))
    grid_policy = np.zeros((env.n_rows, env.n_cols))
    for idx, pos in enumerate(env.valid_states):
        if policy.shape[0] == env.dp_state_count():
            key_state = env.encode_dp_state(idx, True)
            no_key_state = env.encode_dp_state(idx, False)
            grid_values[pos] = max(values[key_state], values[no_key_state])
            grid_policy[pos] = (
                policy[key_state] if values[key_state] >= values[no_key_state] else policy[no_key_state]
            )
        else:
            grid_values[pos] = values[idx]
            grid_policy[pos] = policy[idx]

    # Hide walls in the heatmap
    for r in range(env.n_rows):
        for c in range(env.n_cols):
            if env.grid[r, c] == CellType.WALL:
                grid_values[r, c] = np.nan

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(grid_values, cmap="viridis")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="State value V(s)")
    for idx, pos in enumerate(env.valid_states):
        action = int(grid_policy[pos])
        arrows = {0: "↑", 1: "→", 2: "↓", 3: "←"}
        ax.text(pos[1], pos[0], arrows[action], ha="center", va="center", color="white", fontsize=12, fontweight="bold")
        cell = CellType(env.grid[pos])
        if cell in (CellType.START, CellType.GOAL, CellType.KEY, CellType.SLIPPERY, CellType.TRAP):
            ax.text(
                pos[1],
                pos[0] + 0.32,
                CELL_LABELS[cell],
                ha="center",
                va="center",
                fontsize=7,
                color="#ffeaa7",
            )
    ax.set_title("Value function + greedy policy arrows")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def render_obstacle_map(env: ObstacleEnv, title: str = "Obstacle Room Map"):
    fig, ax = plt.subplots(figsize=(6, 6))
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
        label=f"Vision range ({env.obstacle_config.vision_range}m)",
    )
    ax.add_patch(vision)
    ax.plot(env.x, env.y, "o", color="#ff6b6b", markersize=12, label="Agent")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def render_obstacle_replay(env: ObstacleEnv, trajectory: list[tuple[float, float]]):
    fig, ax = plt.subplots(figsize=(6, 6))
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
        ax.plot(xs, ys, "-o", color="#ff6b6b", markersize=3)
        ax.scatter([xs[0]], [ys[0]], color="#f4c430", s=120, edgecolors="black", zorder=5, label="Start")
        ax.scatter([xs[-1]], [ys[-1]], color="#3498db", s=120, edgecolors="black", zorder=5, label="End")
    ax.set_title("Obstacle Room Replay")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

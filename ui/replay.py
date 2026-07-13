from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from environments.grid_env import GridEnv
from environments.room4_continuous import ContinuousEnv
from environments.room5_obstacles import ObstacleEnv


def render_grid_replay(env: GridEnv, trajectory: list[tuple[int, int]], title: str = "Episode Replay"):
    fig, ax = plt.subplots(figsize=(5, 5))
    display = env.grid.copy().astype(float)
    display[display == 1] = np.nan
    ax.imshow(display, cmap="Greys", alpha=0.2)
    ys = [p[0] for p in trajectory]
    xs = [p[1] for p in trajectory]
    ax.plot(xs, ys, "-o", color="#ff6b6b", markersize=4)
    ax.scatter([xs[0]], [ys[0]], color="#2a9d8f", s=80, label="Start")
    ax.scatter([xs[-1]], [ys[-1]], color="#7bd389", s=80, label="End")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_continuous_replay(trajectory: list[tuple[float, float]], room_size: float = 10.0, title: str = "Episode Replay"):
    fig, ax = plt.subplots(figsize=(5, 5))
    xs = [p[0] for p in trajectory]
    ys = [p[1] for p in trajectory]
    ax.plot(xs, ys, "-o", color="#ff6b6b", markersize=3)
    ax.set_xlim(0, room_size)
    ax.set_ylim(0, room_size)
    ax.set_aspect("equal")
    ax.set_title(title)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_policy_heatmap(env: GridEnv, values: np.ndarray, policy: np.ndarray):
    grid_values = np.zeros((env.n_rows, env.n_cols))
    grid_policy = np.zeros((env.n_rows, env.n_cols))
    for idx, pos in enumerate(env.valid_states):
        if policy.shape[0] == env.dp_state_count():
            key_state = env.encode_dp_state(idx, True)
            no_key_state = env.encode_dp_state(idx, False)
            grid_values[pos] = max(values[key_state], values[no_key_state])
            grid_policy[pos] = policy[key_state] if values[key_state] >= values[no_key_state] else policy[no_key_state]
        else:
            grid_values[pos] = values[idx]
            grid_policy[pos] = policy[idx]
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(grid_values, cmap="viridis")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for idx, pos in enumerate(env.valid_states):
        action = int(grid_policy[pos])
        arrows = {0: "↑", 1: "→", 2: "↓", 3: "←"}
        ax.text(pos[1], pos[0], arrows[action], ha="center", va="center", color="white", fontsize=10)
    ax.set_title("Value Function and Greedy Policy")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_obstacle_replay(env: ObstacleEnv, trajectory: list[tuple[float, float]]):
    fig, ax = plt.subplots(figsize=(5, 5))
    for obstacle in env.obstacles:
        half = obstacle.width / 2
        ax.add_patch(plt.Rectangle((obstacle.x - half, obstacle.y - half), obstacle.width, obstacle.width, color="#333333"))
    xs = [p[0] for p in trajectory]
    ys = [p[1] for p in trajectory]
    ax.plot(xs, ys, "-o", color="#ff6b6b", markersize=3)
    ax.set_xlim(0, env.obstacle_config.room_size)
    ax.set_ylim(0, env.obstacle_config.room_size)
    ax.set_aspect("equal")
    ax.set_title("Obstacle Room Replay")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st

from environments.room1_frozen_path import create_room1
from environments.room2_slippery_maze import create_room2
from environments.room3_q_maze import create_room3
from environments.room4_continuous import create_room4
from environments.room5_obstacles import ObstacleEnv, create_room5
from training.metrics import TrainingMetrics
from training.trainer import (
    ASSETS_DIR,
    evaluate_random_room,
    load_json,
    solve_room1,
    train_function_approx,
    train_tabular,
)
from ui.plots import plot_dp_history, plot_learning_curves
from ui.replay import (
    render_continuous_replay,
    render_grid_replay,
    render_obstacle_replay,
    render_policy_heatmap,
)
from ui.sidebar import fa_sidebar, room1_sidebar, room5_sidebar, tabular_sidebar


st.set_page_config(page_title="RL Escape Room", page_icon="🚪", layout="wide")
st.title("RL Escape Room")
st.caption("Final project for Reinforcement Learning — navigate five rooms with different algorithms.")

if "room1_result" not in st.session_state:
    st.session_state.room1_result = None
if "room2_result" not in st.session_state:
    st.session_state.room2_result = None
if "room3_result" not in st.session_state:
    st.session_state.room3_result = None
if "room4_result" not in st.session_state:
    st.session_state.room4_result = None
if "room5_result" not in st.session_state:
    st.session_state.room5_result = None


def load_saved(room: str) -> dict | None:
    path = ASSETS_DIR / f"{room}.json"
    if path.exists():
        return load_json(path)
    alt = ASSETS_DIR / f"{room}_training.json"
    if alt.exists():
        return load_json(alt)
    alt2 = ASSETS_DIR / f"{room}_solution.json"
    if alt2.exists():
        return load_json(alt2)
    return None


tab_home, tab1, tab2, tab3, tab4, tab5, tab_compare = st.tabs(
    ["Home", "Room 1", "Room 2", "Room 3", "Room 4", "Room 5", "Compare"]
)

with tab_home:
    st.markdown(
        """
        Welcome to the **RL Escape Room** project.

        - **Room 1:** Dynamic Programming on a known 10x10 grid with slippery tiles and a key.
        - **Room 2:** SARSA in an unknown slippery maze with traps.
        - **Room 3:** Q-Learning with teleports and a patrol enemy.
        - **Room 4:** Continuous state `(x, y, vx, vy)` with tile-coded linear function approximation.
        - **Room 5:** Continuous obstacle avoidance with limited vision and random-room evaluation.
        """
    )
    progress = {
        "Room 1": st.session_state.room1_result is not None or load_saved("room1_solution") is not None,
        "Room 2": st.session_state.room2_result is not None or load_saved("room2_training") is not None,
        "Room 3": st.session_state.room3_result is not None or load_saved("room3_training") is not None,
        "Room 4": st.session_state.room4_result is not None or load_saved("room4_training") is not None,
        "Room 5": st.session_state.room5_result is not None or load_saved("room5_training") is not None,
    }
    st.write("Progress")
    st.progress(sum(progress.values()) / len(progress))
    for room, done in progress.items():
        st.write(f"- {room}: {'Done' if done else 'Not trained yet'}")

with tab1:
    st.subheader("Room 1 — Dynamic Programming")
    params = room1_sidebar(key_prefix="room1")
    env = create_room1()
    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("Solve Room 1", type="primary", key="room1_solve"):
            with st.spinner("Running dynamic programming..."):
                st.session_state.room1_result = solve_room1(env, **params)
            st.success("Room 1 solved.")
    with col2:
        saved = load_saved("room1_solution")
        if saved:
            st.session_state.room1_result = saved

    result = st.session_state.room1_result
    if result:
        policy = np.array(result["policy"], dtype=int)
        values = np.array(result["values"], dtype=float)
        st.plotly_chart(plot_dp_history(result["history"], "DP Convergence"), use_container_width=True)
        render_policy_heatmap(env, values, policy)
        rollout = result["rollout"]
        st.write(f"Greedy rollout reward: {rollout['total_reward']:.2f} | steps: {rollout['steps']} | success: {rollout['success']}")
        render_grid_replay(env, rollout["trajectory"], "Greedy Policy Replay")

with tab2:
    st.subheader("Room 2 — SARSA")
    config, episodes = tabular_sidebar(default_alpha=0.12, key_prefix="room2")
    env = create_room2()
    if st.button("Train SARSA", type="primary", key="room2_train"):
        progress = st.progress(0)

        def callback(ep, metrics):
            progress.progress(min(ep / episodes, 1.0))

        with st.spinner("Training SARSA..."):
            st.session_state.room2_result = train_tabular(env, "sarsa", episodes, config, callback)
        st.success("SARSA training complete.")

    result = st.session_state.room2_result or load_saved("room2_training")
    if result:
        metrics = TrainingMetrics.from_dict(result["metrics"])
        st.plotly_chart(plot_learning_curves(metrics, "SARSA Learning Curves"), use_container_width=True)
        replays = result.get("replay_episodes", [])
        if replays:
            choice = st.selectbox("Replay episode", [r["episode"] for r in replays], key="room2_replay")
            selected = next(r for r in replays if r["episode"] == choice)
            render_grid_replay(env, [tuple(p) for p in selected["trajectory"]], f"SARSA Episode {choice}")

with tab3:
    st.subheader("Room 3 — Q-Learning")
    config, episodes = tabular_sidebar(default_alpha=0.15, key_prefix="room3")
    env = create_room3()
    if st.button("Train Q-Learning", type="primary", key="room3_train"):
        progress = st.progress(0)

        def callback(ep, metrics):
            progress.progress(min(ep / episodes, 1.0))

        with st.spinner("Training Q-Learning..."):
            st.session_state.room3_result = train_tabular(env, "q_learning", episodes, config, callback)
        st.success("Q-Learning training complete.")

    result = st.session_state.room3_result or load_saved("room3_training")
    if result:
        metrics = TrainingMetrics.from_dict(result["metrics"])
        st.plotly_chart(plot_learning_curves(metrics, "Q-Learning Learning Curves"), use_container_width=True)
        replays = result.get("replay_episodes", [])
        if replays:
            choice = st.selectbox("Replay episode", [r["episode"] for r in replays], key="room3_replay")
            selected = next(r for r in replays if r["episode"] == choice)
            render_grid_replay(env, [tuple(p) for p in selected["trajectory"]], f"Q-Learning Episode {choice}")

with tab4:
    st.subheader("Room 4 — Continuous FA Q-Learning")
    config, episodes = fa_sidebar(key_prefix="room4")
    env = create_room4()
    if st.button("Train Room 4", type="primary", key="room4_train"):
        progress = st.progress(0)

        def callback(ep, metrics):
            progress.progress(min(ep / episodes, 1.0))

        with st.spinner("Training function approximation agent..."):
            st.session_state.room4_result = train_function_approx(env, episodes, config, callback)
        st.success("Room 4 training complete.")

    result = st.session_state.room4_result or load_saved("room4_training")
    if result:
        metrics = TrainingMetrics.from_dict(result["metrics"])
        st.plotly_chart(plot_learning_curves(metrics, "Room 4 Learning Curves"), use_container_width=True)
        replays = result.get("replay_episodes", [])
        if replays:
            choice = st.selectbox("Replay episode", [r["episode"] for r in replays], key="room4_replay")
            selected = next(r for r in replays if r["episode"] == choice)
            render_continuous_replay([tuple(p) for p in selected["trajectory"]])

with tab5:
    st.subheader("Room 5 — Obstacles and Vision")
    config, episodes, vision_range = room5_sidebar(key_prefix="room5")
    env = create_room5()
    env.obstacle_config.vision_range = vision_range
    if st.button("Train Room 5", type="primary", key="room5_train"):
        progress = st.progress(0)

        def callback(ep, metrics):
            progress.progress(min(ep / episodes, 1.0))

        with st.spinner("Training obstacle avoidance agent..."):
            st.session_state.room5_result = train_function_approx(env, episodes, config, callback)
        st.success("Room 5 training complete.")

    result = st.session_state.room5_result or load_saved("room5_training")
    if result:
        metrics = TrainingMetrics.from_dict(result["metrics"])
        st.plotly_chart(plot_learning_curves(metrics, "Room 5 Learning Curves"), use_container_width=True)
        replays = result.get("replay_episodes", [])
        if replays:
            choice = st.selectbox("Replay episode", [r["episode"] for r in replays], key="room5_replay")
            selected = next(r for r in replays if r["episode"] == choice)
            env.reset(seed=selected["episode"])
            render_obstacle_replay(env, [tuple(p) for p in selected["trajectory"]])

        if st.button("Evaluate on Random Rooms", key="room5_eval"):
            eval_result = evaluate_random_room(env, np.array(result["weights"]), episodes=10)
            st.write(
                f"Random-room success rate: {eval_result['success_rate']:.1%} | "
                f"average reward: {eval_result['avg_reward']:.2f}"
            )

with tab_compare:
    st.subheader("SARSA vs Q-Learning")
    room2 = st.session_state.room2_result or load_saved("room2_training")
    room3 = st.session_state.room3_result or load_saved("room3_training")
    if room2 and room3:
        m2 = TrainingMetrics.from_dict(room2["metrics"])
        m3 = TrainingMetrics.from_dict(room3["metrics"])
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(plot_learning_curves(m2, "SARSA"), use_container_width=True)
        with col2:
            st.plotly_chart(plot_learning_curves(m3, "Q-Learning"), use_container_width=True)
        st.write(
            f"SARSA final success rate (last 20): {m2.rolling_success():.1%} | "
            f"Q-Learning final success rate (last 20): {m3.rolling_success():.1%}"
        )
    else:
        st.info("Train both Room 2 and Room 3 to compare learning curves.")

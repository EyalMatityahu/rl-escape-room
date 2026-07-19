from __future__ import annotations

import numpy as np
import streamlit as st

from environments.room1_frozen_path import create_room1
from environments.room2_slippery_maze import create_room2
from environments.room3_q_maze import create_room3
from environments.room4_continuous import create_room4
from environments.room5_obstacles import create_room5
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
    render_continuous_map,
    render_continuous_replay,
    render_grid_replay,
    render_obstacle_map,
    render_obstacle_replay,
    render_policy_heatmap,
    render_room_map,
)
from ui.sidebar import fa_sidebar, room1_sidebar, room5_sidebar, tabular_sidebar
from ui import study_notes as notes


st.set_page_config(page_title="RL Escape Room", page_icon="🚪", layout="wide")
st.title("RL Escape Room")
st.caption("Final project for Reinforcement Learning — navigate five rooms with different algorithms.")

# TEMP STUDY: sidebar toggle — turn OFF later for a clean demo
show_notes = notes.temp_banner()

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
    if show_notes:
        notes.note("How to use this app", notes.HOME_NOTES)
        notes.step(1, "Open a room tab", "Start with Room 1. Always look at the colored map first.")
        notes.step(2, "Read the yellow TEMP STUDY boxes", "They explain what the algorithm does — remove later.")
        notes.step(3, "Solve / Train", "Use the sidebar hyperparameters, then press the main button.")
        notes.step(4, "Read graphs + replay", "Check if reward/success improves, then watch the path.")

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
    if show_notes:
        notes.note("Room 1 — what is going on?", notes.ROOM1_INTRO)

    params = room1_sidebar(key_prefix="room1")
    env = create_room1()

    st.markdown("### 1) Look at the room map first")
    if show_notes:
        notes.step(1, "Understand the map", "Find Start (A), Key (K), Slippery (S), Goal (G) before solving.")
    render_room_map(env, title="Room 1 Map — Ice corridor (must collect KEY before EXIT)")

    st.markdown("### 2) Solve with Dynamic Programming")
    if show_notes:
        notes.step(2, "Choose method + gamma in sidebar", "Policy Iteration vs Value Iteration. Then click Solve.")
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
            st.caption("Loaded previous solution from assets/ if available.")

    result = st.session_state.room1_result
    if result:
        st.markdown("### 3) Read the results")
        if show_notes:
            notes.note("How to read Room 1 results", notes.ROOM1_AFTER)
        policy = np.array(result["policy"], dtype=int)
        values = np.array(result["values"], dtype=float)
        st.plotly_chart(plot_dp_history(result["history"], "DP Convergence"), use_container_width=True)
        render_policy_heatmap(env, values, policy)
        rollout = result["rollout"]
        st.write(
            f"Greedy rollout reward: **{rollout['total_reward']:.2f}** | "
            f"steps: **{rollout['steps']}** | success: **{rollout['success']}**"
        )
        st.markdown("### 4) Replay the solved path")
        if show_notes:
            notes.step(4, "Replay", "Red path on the colored map. Did it pick the key then exit?")
        render_grid_replay(env, rollout["trajectory"], "Greedy Policy Replay on Room 1 map")
    else:
        st.info("Press **Solve Room 1** to compute the optimal policy.")

with tab2:
    st.subheader("Room 2 — SARSA")
    if show_notes:
        notes.note("Room 2 — what is going on?", notes.ROOM2_INTRO)

    config, episodes = tabular_sidebar(default_alpha=0.12, key_prefix="room2")
    env = create_room2()

    st.markdown("### 1) Look at the room map first")
    render_room_map(env, title="Room 2 Map — Slippery maze + TRAPS")

    st.markdown("### 2) Train SARSA (learns by trial and error)")
    if show_notes:
        notes.step(2, "Train", "Model unknown → agent explores with epsilon-greedy and updates Q with SARSA.")
    if st.button("Train SARSA", type="primary", key="room2_train"):
        progress_bar = st.progress(0)

        def callback(ep, metrics):
            progress_bar.progress(min(ep / episodes, 1.0))

        with st.spinner("Training SARSA..."):
            st.session_state.room2_result = train_tabular(env, "sarsa", episodes, config, callback)
        st.success("SARSA training complete.")

    result = st.session_state.room2_result or load_saved("room2_training")
    if result:
        st.markdown("### 3) Learning curves")
        if show_notes:
            notes.note("How to read SARSA graphs", notes.ROOM2_AFTER)
        metrics = TrainingMetrics.from_dict(result["metrics"])
        st.plotly_chart(plot_learning_curves(metrics, "SARSA Learning Curves"), use_container_width=True)
        st.markdown("### 4) Replay an episode")
        replays = result.get("replay_episodes", [])
        if replays:
            choice = st.selectbox("Replay episode", [r["episode"] for r in replays], key="room2_replay")
            selected = next(r for r in replays if r["episode"] == choice)
            render_grid_replay(env, [tuple(p) for p in selected["trajectory"]], f"SARSA Episode {choice}")
    else:
        st.info("Press **Train SARSA** to start learning.")

with tab3:
    st.subheader("Room 3 — Q-Learning")
    if show_notes:
        notes.note("Room 3 — what is going on?", notes.ROOM3_INTRO)

    config, episodes = tabular_sidebar(default_alpha=0.15, key_prefix="room3")
    env = create_room3()

    st.markdown("### 1) Look at the room map first")
    render_room_map(env, title="Room 3 Map — Teleports + Trap + Enemy patrol")

    st.markdown("### 2) Train Q-Learning (off-policy)")
    if show_notes:
        notes.step(2, "Train", "Same unknown-model idea as Room 2, but update uses max Q(s',·).")
    if st.button("Train Q-Learning", type="primary", key="room3_train"):
        progress_bar = st.progress(0)

        def callback(ep, metrics):
            progress_bar.progress(min(ep / episodes, 1.0))

        with st.spinner("Training Q-Learning..."):
            st.session_state.room3_result = train_tabular(env, "q_learning", episodes, config, callback)
        st.success("Q-Learning training complete.")

    result = st.session_state.room3_result or load_saved("room3_training")
    if result:
        st.markdown("### 3) Learning curves")
        if show_notes:
            notes.note("How to read Q-Learning graphs", notes.ROOM3_AFTER)
        metrics = TrainingMetrics.from_dict(result["metrics"])
        st.plotly_chart(plot_learning_curves(metrics, "Q-Learning Learning Curves"), use_container_width=True)
        st.markdown("### 4) Replay an episode")
        replays = result.get("replay_episodes", [])
        if replays:
            choice = st.selectbox("Replay episode", [r["episode"] for r in replays], key="room3_replay")
            selected = next(r for r in replays if r["episode"] == choice)
            render_grid_replay(env, [tuple(p) for p in selected["trajectory"]], f"Q-Learning Episode {choice}")
    else:
        st.info("Press **Train Q-Learning** to start learning.")

with tab4:
    st.subheader("Room 4 — Continuous FA Q-Learning")
    if show_notes:
        notes.note("Room 4 — what is going on?", notes.ROOM4_INTRO)

    config, episodes = fa_sidebar(key_prefix="room4")
    env = create_room4()

    st.markdown("### 1) Look at the continuous room")
    render_continuous_map(env, title="Room 4 Map — continuous (x,y,vx,vy), green = goal zone")

    st.markdown("### 2) Train with tile coding + linear FA")
    if show_notes:
        notes.step(2, "Train", "No Q-table of cells — approximate Q(s,a) with tile features.")
    if st.button("Train Room 4", type="primary", key="room4_train"):
        progress_bar = st.progress(0)

        def callback(ep, metrics):
            progress_bar.progress(min(ep / episodes, 1.0))

        with st.spinner("Training function approximation agent..."):
            st.session_state.room4_result = train_function_approx(env, episodes, config, callback)
        st.success("Room 4 training complete.")

    result = st.session_state.room4_result or load_saved("room4_training")
    if result:
        st.markdown("### 3) Learning curves")
        if show_notes:
            notes.note("How to read Room 4 graphs", notes.ROOM4_AFTER)
        metrics = TrainingMetrics.from_dict(result["metrics"])
        st.plotly_chart(plot_learning_curves(metrics, "Room 4 Learning Curves"), use_container_width=True)
        st.markdown("### 4) Replay trajectory")
        replays = result.get("replay_episodes", [])
        if replays:
            choice = st.selectbox("Replay episode", [r["episode"] for r in replays], key="room4_replay")
            selected = next(r for r in replays if r["episode"] == choice)
            render_continuous_replay(
                [tuple(p) for p in selected["trajectory"]],
                title=f"Room 4 Episode {choice}",
            )
    else:
        st.info("Press **Train Room 4** to start learning.")

with tab5:
    st.subheader("Room 5 — Obstacles and Vision")
    if show_notes:
        notes.note("Room 5 — what is going on?", notes.ROOM5_INTRO)

    config, episodes, vision_range = room5_sidebar(key_prefix="room5")
    env = create_room5()
    env.obstacle_config.vision_range = vision_range

    st.markdown("### 1) Look at a sample obstacle layout")
    render_obstacle_map(env, title="Room 5 Map — obstacles + vision circle (sample spawn)")

    st.markdown("### 2) Train avoidance policy")
    if show_notes:
        notes.step(2, "Train", "Obstacles change each episode. Vision range limits what the agent observes.")
    if st.button("Train Room 5", type="primary", key="room5_train"):
        progress_bar = st.progress(0)

        def callback(ep, metrics):
            progress_bar.progress(min(ep / episodes, 1.0))

        with st.spinner("Training obstacle avoidance agent..."):
            st.session_state.room5_result = train_function_approx(env, episodes, config, callback)
        st.success("Room 5 training complete.")

    result = st.session_state.room5_result or load_saved("room5_training")
    if result:
        st.markdown("### 3) Learning curves")
        if show_notes:
            notes.note("How to read Room 5 graphs", notes.ROOM5_AFTER)
        metrics = TrainingMetrics.from_dict(result["metrics"])
        st.plotly_chart(plot_learning_curves(metrics, "Room 5 Learning Curves"), use_container_width=True)
        st.markdown("### 4) Replay + random-room test")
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
    else:
        st.info("Press **Train Room 5** to start learning.")

with tab_compare:
    st.subheader("SARSA vs Q-Learning")
    if show_notes:
        notes.note("Compare tab", notes.COMPARE_NOTES)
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

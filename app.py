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

ROOM_PAGES = {
    "room1": "Room 1 — DP",
    "room2": "Room 2 — SARSA",
    "room3": "Room 3 — Q-Learning",
    "room4": "Room 4 — Continuous FA",
    "room5": "Room 5 — Obstacles",
    "compare": "Compare",
}

if "page" not in st.session_state:
    st.session_state.page = "home"


def go_home() -> None:
    st.session_state.page = "home"


def go_to(page_id: str) -> None:
    st.session_state.page = page_id


# Sidebar: back home + study mode + (room params rendered later per page)
st.sidebar.title("RL Escape Room")
if st.session_state.page != "home":
    st.sidebar.button("← Back to Home", on_click=go_home, use_container_width=True, key="nav_home")
    st.sidebar.caption(f"Now in: **{ROOM_PAGES.get(st.session_state.page, st.session_state.page)}**")
else:
    st.sidebar.caption("Pick a room from the Home page.")
st.sidebar.markdown("---")

# TEMP STUDY: turn OFF later for a clean demo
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


page = st.session_state.page

# --- Home ---
if page == "home":
    st.markdown(
        """
        Welcome to the **RL Escape Room** project.

        Choose a room below. Each room uses a different RL algorithm.
        Hyperparameters for that room appear in the **left sidebar**.
        """
    )
    if show_notes:
        notes.note("How to use this app", notes.HOME_NOTES)
        notes.step(1, "Pick a room on this Home page", "Start with Room 1. Only that room's params appear in the sidebar.")
        notes.step(2, "Read the yellow TEMP STUDY boxes", "They explain what the algorithm does — remove later.")
        notes.step(3, "Solve / Train", "Use the sidebar hyperparameters, then press the main button.")
        notes.step(4, "Read graphs + replay", "Check if reward/success improves, then watch the path.")

    st.markdown("### Choose a room")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.button("Room 1 — Dynamic Programming", use_container_width=True, on_click=go_to, args=("room1",), key="home_r1")
        st.caption("Known model · slippery tiles · key")
    with c2:
        st.button("Room 2 — SARSA", use_container_width=True, on_click=go_to, args=("room2",), key="home_r2")
        st.caption("Unknown model · traps")
    with c3:
        st.button("Room 3 — Q-Learning", use_container_width=True, on_click=go_to, args=("room3",), key="home_r3")
        st.caption("Teleports · enemy patrol")

    c4, c5, c6 = st.columns(3)
    with c4:
        st.button("Room 4 — Continuous FA", use_container_width=True, on_click=go_to, args=("room4",), key="home_r4")
        st.caption("(x, y, vx, vy) · tile coding")
    with c5:
        st.button("Room 5 — Obstacles", use_container_width=True, on_click=go_to, args=("room5",), key="home_r5")
        st.caption("Dynamic obstacles · vision")
    with c6:
        st.button("Compare SARSA vs Q-Learning", use_container_width=True, on_click=go_to, args=("compare",), key="home_cmp")
        st.caption("Side-by-side learning curves")

    progress = {
        "Room 1": st.session_state.room1_result is not None or load_saved("room1_solution") is not None,
        "Room 2": st.session_state.room2_result is not None or load_saved("room2_training") is not None,
        "Room 3": st.session_state.room3_result is not None or load_saved("room3_training") is not None,
        "Room 4": st.session_state.room4_result is not None or load_saved("room4_training") is not None,
        "Room 5": st.session_state.room5_result is not None or load_saved("room5_training") is not None,
    }
    st.markdown("### Progress")
    st.progress(sum(progress.values()) / len(progress))
    for room, done in progress.items():
        st.write(f"- {room}: {'Done' if done else 'Not trained yet'}")

# --- Room 1 ---
elif page == "room1":
    st.subheader("Room 1 — Dynamic Programming")
    if show_notes:
        notes.note("Room 1 — what is going on?", notes.ROOM1_INTRO)

    params = room1_sidebar(key_prefix="room1")
    env = create_room1()
    # Preview map uses current sidebar dynamics (slippery / rewards applied on Solve too)
    env.config.slippery_prob = params["slippery_prob"]
    env.config.goal_bonus = params["goal_bonus"]
    env.config.step_penalty = params["step_penalty"]
    env.config.max_steps = params["max_steps"]

    st.markdown("### 1) Look at the room map first")
    if show_notes:
        notes.step(1, "Understand the map", "Find Start (A), Key (K), Slippery (S), Goal (G) before solving.")
    render_room_map(env, title="Room 1 Map — Ice corridor (must collect KEY before EXIT)")

    st.markdown("### 2) Solve with Dynamic Programming")
    if show_notes:
        notes.step(
            2,
            "Set ALL sidebar params, then Solve",
            "Method, gamma, theta, max iterations, slippery odds, rewards — then click Solve.",
        )
    if st.button("Solve Room 1", type="primary", key="room1_solve"):
        with st.spinner("Running dynamic programming..."):
            st.session_state.room1_result = solve_room1(env, **params)
        st.success("Room 1 solved.")

    result = st.session_state.room1_result
    if result:
        st.markdown("### 3) Final results (always shown)")
        if show_notes:
            notes.note("How to read Room 1 results", notes.ROOM1_AFTER)
        policy = np.array(result["policy"], dtype=int)
        values = np.array(result["values"], dtype=float)
        st.plotly_chart(plot_dp_history(result["history"], "DP Convergence"), use_container_width=True)
        render_policy_heatmap(env, values, policy)
        rollout = result["rollout"]
        st.write(
            f"Final greedy rollout reward: **{rollout['total_reward']:.2f}** | "
            f"steps: **{rollout['steps']}** | success: **{rollout['success']}**"
        )
        render_grid_replay(
            env,
            [tuple(p) for p in rollout["trajectory"]],
            "Final policy replay (after DP finished)",
        )

        st.markdown("### 4) Optional: explore all DP iterations")
        stages = result.get("stage_snapshots", [])
        st.caption(
            f"DP saved **{len(stages)}** iteration(s). "
            "Turn on Explore to inspect heatmap/arrows at each iteration."
        )
        explore = st.checkbox(
            "Explore all DP iterations",
            value=False,
            key="room1_explore_stages",
            help="Shows every saved iteration so you can see how the policy evolved.",
        )
        if explore:
            if not stages:
                st.warning("No stage snapshots found. Press Solve Room 1 again to regenerate.")
            else:
                if show_notes:
                    notes.step(
                        4,
                        "Explore mode",
                        "Pick any iteration. Compare heatmap/arrows to the final result above.",
                    )
                labels = [s.get("label", f"Iteration {s['iteration']}") for s in stages]
                choice = st.selectbox(
                    "DP iteration to inspect",
                    labels,
                    index=len(labels) - 1,
                    key="room1_stage_replay",
                )
                selected = next(
                    s for s in stages if s.get("label", f"Iteration {s['iteration']}") == choice
                )
                stage_policy = np.array(selected["policy"], dtype=int)
                stage_values = np.array(selected["values"], dtype=float)

                stage_rollout = env.apply_policy(stage_policy, seed=42)
                st.write(
                    f"Iteration **{selected['iteration']}** — "
                    f"reward **{stage_rollout['total_reward']:.2f}** | "
                    f"steps **{stage_rollout['steps']}** | "
                    f"success **{stage_rollout['success']}**"
                )
                hist_point = next(
                    (h for h in result["history"] if h["iteration"] == selected["iteration"]),
                    None,
                )
                if hist_point:
                    st.caption(f"Mean state value at this iteration: {hist_point['value_mean']:.4f}")

                render_policy_heatmap(env, stage_values, stage_policy)
    else:
        st.info("Press **Solve Room 1** to compute the optimal policy.")

# --- Room 2 ---
elif page == "room2":
    st.subheader("Room 2 — SARSA")
    if show_notes:
        notes.note("Room 2 — what is going on?", notes.ROOM2_INTRO)

    config, episodes = tabular_sidebar(
        default_alpha=0.12,
        key_prefix="room2",
        title="Room 2 — SARSA (Tabular RL)",
    )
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
            labels = [r.get("label", f"Episode {r['episode']}") for r in replays]
            choice = st.selectbox("Replay episode (early / mid / late stages)", labels, key="room2_replay")
            selected = next(r for r in replays if r.get("label", f"Episode {r['episode']}") == choice)
            render_grid_replay(env, [tuple(p) for p in selected["trajectory"]], f"SARSA — {choice}")
    else:
        st.info("Press **Train SARSA** to start learning.")

# --- Room 3 ---
elif page == "room3":
    st.subheader("Room 3 — Q-Learning")
    if show_notes:
        notes.note("Room 3 — what is going on?", notes.ROOM3_INTRO)

    config, episodes = tabular_sidebar(
        default_alpha=0.15,
        key_prefix="room3",
        title="Room 3 — Q-Learning (Tabular RL)",
    )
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
            labels = [r.get("label", f"Episode {r['episode']}") for r in replays]
            choice = st.selectbox("Replay episode (early / mid / late stages)", labels, key="room3_replay")
            selected = next(r for r in replays if r.get("label", f"Episode {r['episode']}") == choice)
            render_grid_replay(env, [tuple(p) for p in selected["trajectory"]], f"Q-Learning — {choice}")
    else:
        st.info("Press **Train Q-Learning** to start learning.")

# --- Room 4 ---
elif page == "room4":
    st.subheader("Room 4 — Continuous FA Q-Learning")
    if show_notes:
        notes.note("Room 4 — what is going on?", notes.ROOM4_INTRO)

    config, episodes = fa_sidebar(
        key_prefix="room4",
        title="Room 4 — Function Approximation",
    )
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
            labels = [r.get("label", f"Episode {r['episode']}") for r in replays]
            choice = st.selectbox("Replay episode (early / mid / late stages)", labels, key="room4_replay")
            selected = next(r for r in replays if r.get("label", f"Episode {r['episode']}") == choice)
            render_continuous_replay(
                [tuple(p) for p in selected["trajectory"]],
                title=f"Room 4 — {choice}",
            )
    else:
        st.info("Press **Train Room 4** to start learning.")

# --- Room 5 ---
elif page == "room5":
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
            labels = [r.get("label", f"Episode {r['episode']}") for r in replays]
            choice = st.selectbox("Replay episode (early / mid / late stages)", labels, key="room5_replay")
            selected = next(r for r in replays if r.get("label", f"Episode {r['episode']}") == choice)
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

# --- Compare ---
elif page == "compare":
    st.subheader("SARSA vs Q-Learning")
    st.sidebar.info("Compare has no training hyperparameters. Train Rooms 2 and 3 first.")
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

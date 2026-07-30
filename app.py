from __future__ import annotations

import numpy as np
import streamlit as st

from environments.room1_frozen_path import (
    DEFAULT_LAYOUT,
    create_room1,
    generate_random_room1_layout,
    strip_room1_keys,
)
from environments.room2_slippery_maze import (
    DEFAULT_LAYOUT as ROOM2_DEFAULT_LAYOUT,
    create_room2,
    generate_random_room2_layout,
)
from environments.room3_q_maze import (
    DEFAULT_LAYOUT as ROOM3_DEFAULT_LAYOUT,
    create_room3,
    generate_random_room3_layout,
)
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
from ui.plots import plot_benny_learning_dashboard, plot_dp_history, plot_learning_curves
from ui.replay import (
    as_enemy_trajectory,
    play_continuous_path,
    play_grid_path,
    play_obstacle_path,
    render_continuous_map,
    render_continuous_replay,
    render_grid_replay,
    render_obstacle_map,
    render_obstacle_replay,
    render_policy_heatmap,
    render_q_heatmap,
    render_rollout_summary,
    render_room_map,
)
from ui.sidebar import fa_sidebar, room1_sidebar, room5_sidebar, tabular_sidebar
from ui.theme import inject_theme, render_home_hero, render_home_rooms

st.set_page_config(
    page_title="RL Escape Room",
    page_icon="🚪",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"Get Help": None, "Report a bug": None, "About": None},
)

inject_theme()

ROOM_PAGES = {
    "room1": "Room 1 — Dynamic Programming",
    "room2": "Room 2 — SARSA",
    "room3": "Room 3 — Q-Learning",
    "room4": "Room 4 — Continuous FA",
    "room5": "Room 5 — Obstacles & Vision",
}

if "page" not in st.session_state:
    st.session_state.page = "home"


def go_home() -> None:
    st.session_state.page = "home"
    st.rerun()


def go_to(page_id: str) -> None:
    st.session_state.page = page_id
    st.rerun()


page = st.session_state.page

# Always keep the left sidebar visible (home + every room). Never hide it with CSS —
# stale `display: none` after home→room navigation was permanently removing Navigation.
st.markdown(
    """
    <style>
    section.main > div {max-width: 1100px; margin: 0 auto;}
    [data-testid="stSidebar"] {
      display: flex !important;
      visibility: visible !important;
      transform: none !important;
      min-width: 16rem;
    }
    [data-testid="stSidebar"][aria-expanded="false"] {
      display: flex !important;
      transform: none !important;
    }
    [data-testid="stSidebarCollapsedControl"] {
      display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Global left navigation — always present.
st.sidebar.title("Navigation")
if st.sidebar.button("Home", use_container_width=True, key="nav_home", type="primary" if page == "home" else "secondary"):
    go_home()
for room_id, room_label in ROOM_PAGES.items():
    short = room_label.split("—")[0].strip()
    if st.sidebar.button(
        short,
        use_container_width=True,
        key=f"nav_{room_id}",
        type="primary" if page == room_id else "secondary",
    ):
        go_to(room_id)
if page != "home":
    st.sidebar.markdown(f"**{ROOM_PAGES.get(page, '')}**")
st.sidebar.markdown("---")

if "room1_result" not in st.session_state:
    st.session_state.room1_result = None
if "room1_layout" not in st.session_state:
    st.session_state.room1_layout = list(DEFAULT_LAYOUT)
# Drop leftover keys from older sessions (Room 1 no longer uses a key).
_cleaned_room1 = strip_room1_keys(st.session_state.room1_layout)
if _cleaned_room1 != list(st.session_state.room1_layout):
    st.session_state.room1_layout = _cleaned_room1
    st.session_state.room1_result = None
if "room2_layout" not in st.session_state:
    st.session_state.room2_layout = list(ROOM2_DEFAULT_LAYOUT)
if "room2_result" not in st.session_state:
    st.session_state.room2_result = None
if "room3_layout" not in st.session_state:
    st.session_state.room3_layout = list(ROOM3_DEFAULT_LAYOUT)
if "room3_result" not in st.session_state:
    st.session_state.room3_result = None
if "room4_result" not in st.session_state:
    st.session_state.room4_result = None
if "room5_result" not in st.session_state:
    st.session_state.room5_result = None
if "room5_eval_result" not in st.session_state:
    st.session_state.room5_eval_result = None


def load_saved(room: str) -> dict | None:
    path = ASSETS_DIR / f"{room}.json"
    payload = None
    if path.exists():
        payload = load_json(path)
    else:
        alt = ASSETS_DIR / f"{room}_training.json"
        if alt.exists():
            payload = load_json(alt)
        else:
            alt2 = ASSETS_DIR / f"{room}_solution.json"
            if alt2.exists():
                payload = load_json(alt2)
    if payload is None:
        return None
    if "weights" not in payload:
        candidates = [
            ASSETS_DIR / f"{room}_weights.npz",
            ASSETS_DIR / f"{room.replace('_training', '')}_weights.npz",
        ]
        for weight_file in candidates:
            if weight_file.exists():
                payload["weights"] = np.load(weight_file)["weights"]
                break
    return payload


# --- Home ---
if page == "home":
    render_home_hero()
    render_home_rooms(go_to)

# --- Room 1 ---
elif page == "room1":
    st.markdown('<div class="room-page-head"></div>', unsafe_allow_html=True)
    st.subheader("Room 1 — Dynamic Programming")

    params = room1_sidebar(key_prefix="room1")
    env = create_room1(st.session_state.room1_layout)
    env.config.slippery_prob = params["slippery_prob"]
    env.config.goal_bonus = params["goal_bonus"]
    env.config.step_penalty = params["step_penalty"]
    env.config.max_steps = params["max_steps"]

    if st.button("Randomize map", key="room1_random_map"):
        st.session_state.room1_layout = generate_random_room1_layout()
        st.session_state.room1_result = None
        st.rerun()

    render_room_map(env, title="Room 1 — Dynamic Programming")

    if st.button("Solve DP", type="primary", key="room1_solve"):
        with st.spinner("Running dynamic programming..."):
            st.session_state.room1_result = solve_room1(env, **params)
        result_tmp = st.session_state.room1_result
        if result_tmp.get("converged"):
            st.success(f"Converged in {result_tmp.get('iterations_run')} iterations.")
        else:
            st.warning("Stopped at max iterations.")

    result = st.session_state.room1_result
    if result:
        policy = np.array(result["policy"], dtype=int)
        values = np.array(result["values"], dtype=float)
        conv_iter = int(result.get("iterations_run", len(result["history"])))
        method = result.get("method", params["method"])

        chart_title = (
            "Policy Iteration Convergence"
            if method == "policy_iteration"
            else "Value Iteration Convergence"
        )
        st.plotly_chart(
            plot_dp_history(
                result["history"],
                chart_title,
                converged_iteration=conv_iter,
            ),
            use_container_width=True,
            config={
                "displayModeBar": False,
                "staticPlot": False,
            },
        )
        render_policy_heatmap(env, values, policy)

        rollout = result["rollout"]
        render_rollout_summary(env, rollout, heading="Final policy rollout")
        render_grid_replay(env, [tuple(p) for p in rollout["trajectory"]], "Final path")

        stages = result.get("stage_snapshots", [])
        # Show PE sweeps / VI steps as Iteration 1, 2, … (hide raw "policy update" rows).
        if method == "policy_iteration":
            stages = [s for s in stages if s.get("kind") == "evaluation_sweep"] or stages
        if stages:
            st.markdown("### Explore by iteration")
            explore = st.checkbox(
                "Show iteration explorer",
                value=False,
                key="room1_explore",
                help="Browse V(s): Iteration X.Y = Policy Iteration X, evaluation sweep Y.",
            )
            if explore:
                labels = [s.get("label", f"Iteration {s.get('iteration', '?')}") for s in stages]
                if (
                    "room1_stage" not in st.session_state
                    or st.session_state.room1_stage not in labels
                ):
                    st.session_state.room1_stage = labels[-1]
                choice = st.selectbox("Iteration", labels, key="room1_stage")
                selected = next(
                    s
                    for s in stages
                    if s.get("label", f"Iteration {s.get('iteration', '?')}") == choice
                )
                stage_policy = np.array(selected["policy"], dtype=int)
                stage_values = np.array(selected["values"], dtype=float)
                heatmap_title = selected.get("label", "V(s) + policy")

                render_policy_heatmap(
                    env,
                    stage_values,
                    stage_policy,
                    title=heatmap_title,
                )
    else:
        st.info("Adjust the sidebar, then press **Solve DP**.")

# --- Room 2 ---
elif page == "room2":
    st.markdown('<div class="room-page-head"></div>', unsafe_allow_html=True)
    st.subheader("Room 2 — SARSA")

    config, episodes, env_params = tabular_sidebar(
        default_alpha=0.10,
        default_episodes=1000,
        default_slip=0.30,
        default_step_reward=0.0,
        default_goal_reward=15.0,
        default_trap_penalty=10.0,
        key_prefix="room2",
        title="Room 2 — SARSA",
        default_gamma=0.95,
        default_epsilon_end=0.01,
        default_epsilon_decay=0.998,
        default_exploring_starts=False,
        show_benny_training_options=True,
    )
    play_delay = env_params.get("play_delay", 0.15)
    env = create_room2(st.session_state.room2_layout)
    env.config.slippery_prob = env_params["slippery_prob"]
    env.config.step_penalty = env_params["step_penalty"]
    env.config.goal_bonus = env_params["goal_bonus"]
    env.config.trap_penalty = env_params["trap_penalty"]
    env.config.max_steps = env_params["max_steps"]

    st.markdown("### Map")
    if st.button("Randomize map", key="room2_random_map"):
        st.session_state.room2_layout = generate_random_room2_layout()
        st.session_state.room2_result = None
        st.rerun()
    render_room_map(env, title="Room 2 — SARSA maze")

    st.markdown("### Train")
    if st.button("Train Agent", type="primary", key="room2_train"):
        progress_bar = st.progress(0)

        def callback(ep, metrics):
            progress_bar.progress(min(ep / episodes, 1.0))

        with st.spinner("Training SARSA..."):
            st.session_state.room2_result = train_tabular(
                env, "sarsa", episodes, config, callback, env_overrides=env_params
            )
        st.success(f"Training finished — {episodes} episodes.")

    result = st.session_state.get("room2_result")
    if result:
        metrics = TrainingMetrics.from_dict(result["metrics"])
        n = len(metrics.episode_rewards)
        last_n = min(100, n) if n else 0
        if last_n:
            recent_success = sum(metrics.success_flags[-last_n:]) / last_n
            recent_reward = sum(metrics.episode_rewards[-last_n:]) / last_n
            st.markdown("### Training summary")
            c1, c2, c3 = st.columns(3)
            c1.metric("Episodes", n)
            c2.metric(f"Success (last {last_n})", f"{recent_success:.0%}")
            c3.metric(f"Avg reward (last {last_n})", f"{recent_reward:.1f}")

        st.markdown("### Learning graphs")
        for fig in plot_benny_learning_dashboard(metrics, "SARSA"):
            st.plotly_chart(fig, use_container_width=True)

        if "q_table" in result and "policy" in result:
            st.markdown("### Results — value table + policy")
            render_q_heatmap(
                env,
                np.array(result["q_table"], dtype=float),
                np.array(result["policy"], dtype=int),
                title="SARSA — max Q(s,a) + greedy policy",
                value_upper_bound=float(env.config.goal_bonus),
            )

            st.markdown("### Play from Start")
            greedy = result.get("greedy_rollout")
            if greedy is None:
                greedy = env.apply_policy(
                    np.array(result["policy"], dtype=int),
                    seed=0,
                    q_table=np.array(result["q_table"], dtype=float) if "q_table" in result else None,
                )
            g_traj = [tuple(p) for p in greedy["trajectory"]]
            st.write(
                f"reward **{greedy.get('total_reward', greedy.get('reward', 0)):.2f}** · "
                f"steps **{greedy.get('steps', len(g_traj) - 1)}**"
            )
            render_grid_replay(env, g_traj, "Greedy policy from Start")
            if st.button("Play from Start", key="room2_play_greedy"):
                play_grid_path(env, g_traj, delay=play_delay, title="SARSA greedy")

        st.markdown("### Episode replay")
        episode_log = result.get("episode_log") or []
        greedy = result.get("greedy_rollout")
        if greedy is None and "policy" in result:
            greedy = env.apply_policy(
                np.array(result["policy"], dtype=int),
                seed=0,
                q_table=np.array(result["q_table"], dtype=float) if "q_table" in result else None,
            )
        if episode_log:
            ep_num = st.number_input(
                "Episode number",
                min_value=1,
                max_value=len(episode_log),
                value=len(episode_log),
                step=1,
                key="room2_episode_num",
            )
            selected = episode_log[int(ep_num) - 1]
            is_last = int(ep_num) == len(episode_log)
            # Last episode → full greedy path from Start A (not a noisy / random-start run)
            if is_last and greedy is not None:
                traj = [tuple(p) for p in greedy["trajectory"]]
                reward = greedy.get("total_reward", greedy.get("reward", 0))
                steps = greedy.get("steps", len(traj) - 1)
            else:
                traj = [tuple(p) for p in selected.get("trajectory", [])]
                reward = selected.get("reward", 0)
                steps = selected.get("steps", max(0, len(traj) - 1))
                # If an old run used exploring starts, rebuild from Start with final policy
                if traj and traj[0] != env.start_pos and greedy is not None:
                    traj = [tuple(p) for p in greedy["trajectory"]]
                    reward = greedy.get("total_reward", greedy.get("reward", 0))
                    steps = greedy.get("steps", len(traj) - 1)
            st.write(
                f"Episode **{selected['episode']}** · "
                f"reward **{reward:.2f}** · "
                f"steps **{steps}**"
            )
            if traj:
                render_grid_replay(env, traj, f"Episode {selected['episode']}")
                if st.button("Play episode", key="room2_play_episode"):
                    play_grid_path(env, traj, delay=play_delay, title="SARSA episode")
        else:
            # Fallback for older saved runs: pick from metrics only
            if n > 0:
                ep_num = st.number_input(
                    "Episode number",
                    min_value=1,
                    max_value=n,
                    value=n,
                    step=1,
                    key="room2_episode_num_fallback",
                )
                idx = int(ep_num) - 1
                st.write(
                    f"Episode **{ep_num}** · "
                    f"reward **{metrics.episode_rewards[idx]:.2f}** · "
                    f"steps **{metrics.episode_steps[idx]}**"
                )
                if int(ep_num) == n and greedy is not None:
                    traj = [tuple(p) for p in greedy["trajectory"]]
                    render_grid_replay(env, traj, f"Episode {ep_num}")
    else:
        st.info("Adjust the sidebar, then press **Train Agent**.")

# --- Room 3 ---
elif page == "room3":
    st.markdown('<div class="room-page-head"></div>', unsafe_allow_html=True)
    st.subheader("Room 3 — Q-Learning")

    config, episodes, env_params = tabular_sidebar(
        default_alpha=0.15,
        default_episodes=1000,
        default_slip=0.40,
        default_step_reward=-0.20,
        default_goal_reward=20.0,
        default_trap_penalty=12.0,
        key_prefix="room3",
        title="Room 3 — Q-Learning",
        default_enemy_penalty=12.0,
    )
    play_delay = env_params.get("play_delay", 0.15)
    env = create_room3(st.session_state.room3_layout)
    env.config.slippery_prob = env_params["slippery_prob"]
    env.config.step_penalty = env_params["step_penalty"]
    env.config.goal_bonus = env_params["goal_bonus"]
    env.config.trap_penalty = env_params["trap_penalty"]
    env.config.enemy_penalty = env_params.get("enemy_penalty", env.config.enemy_penalty)
    env.config.max_steps = env_params["max_steps"]

    st.markdown("### Map")
    if st.button("Randomize map", key="room3_random_map"):
        st.session_state.room3_layout = generate_random_room3_layout()
        st.session_state.room3_result = None
        st.rerun()
    render_room_map(env, title="Room 3 — Q-Learning maze")

    st.markdown("### Train")
    if st.button("Train Agent", type="primary", key="room3_train"):
        progress_bar = st.progress(0)

        def callback(ep, metrics):
            progress_bar.progress(min(ep / episodes, 1.0))

        with st.spinner("Training Q-Learning..."):
            st.session_state.room3_result = train_tabular(
                env, "q_learning", episodes, config, callback, env_overrides=env_params
            )
        st.success(f"Training finished — {episodes} episodes.")

    result = st.session_state.get("room3_result")
    if result:
        metrics = TrainingMetrics.from_dict(result["metrics"])
        n = len(metrics.episode_rewards)
        last_n = min(100, n) if n else 0
        if last_n:
            recent_success = sum(metrics.success_flags[-last_n:]) / last_n
            recent_reward = sum(metrics.episode_rewards[-last_n:]) / last_n
            st.markdown("### Training summary")
            c1, c2, c3 = st.columns(3)
            c1.metric("Episodes", n)
            c2.metric(f"Success (last {last_n})", f"{recent_success:.0%}")
            c3.metric(f"Avg reward (last {last_n})", f"{recent_reward:.1f}")

        st.markdown("### Learning graphs")
        for fig in plot_benny_learning_dashboard(metrics, "Q-Learning"):
            st.plotly_chart(fig, use_container_width=True)

        if "q_table" in result and "policy" in result:
            st.markdown("### Learned Q-values + policy")
            render_q_heatmap(
                env,
                np.array(result["q_table"], dtype=float),
                np.array(result["policy"], dtype=int),
                title="Q-values (max) + greedy policy",
            )

            st.markdown("### Play from Start")
            greedy = result.get("greedy_rollout")
            if greedy is None:
                greedy = env.apply_policy(
                    np.array(result["policy"], dtype=int),
                    seed=0,
                    q_table=np.array(result["q_table"], dtype=float) if "q_table" in result else None,
                )
            g_traj = [tuple(p) for p in greedy["trajectory"]]
            g_enemy = as_enemy_trajectory(greedy.get("enemy_trajectory"))
            if g_enemy is None and env.has_enemy:
                fresh = env.apply_policy(
                    np.array(result["policy"], dtype=int),
                    seed=0,
                    q_table=np.array(result["q_table"], dtype=float),
                )
                g_traj = [tuple(p) for p in fresh["trajectory"]]
                g_enemy = as_enemy_trajectory(fresh.get("enemy_trajectory"))
                greedy = {**greedy, **fresh}
            st.write(
                f"reward **{greedy.get('total_reward', 0):.2f}** · "
                f"steps **{greedy.get('steps', len(g_traj) - 1)}**"
            )
            render_grid_replay(env, g_traj, "Greedy policy from Start", enemy_trajectory=g_enemy)
            if st.button("Play from Start", key="room3_play_greedy"):
                play_grid_path(
                    env,
                    g_traj,
                    delay=play_delay,
                    title="Q-Learning greedy",
                    enemy_trajectory=g_enemy,
                )

        st.markdown("### Episode replay")
        episode_log = result.get("episode_log") or []
        greedy = result.get("greedy_rollout")
        if greedy is None and "policy" in result:
            greedy = env.apply_policy(
                np.array(result["policy"], dtype=int),
                seed=0,
                q_table=np.array(result["q_table"], dtype=float) if "q_table" in result else None,
            )
        if episode_log:
            ep_num = st.number_input(
                "Episode number",
                min_value=1,
                max_value=len(episode_log),
                value=len(episode_log),
                step=1,
                key="room3_episode_num",
            )
            selected = episode_log[int(ep_num) - 1]
            is_last = int(ep_num) == len(episode_log)
            enemy_traj = None
            if is_last and greedy is not None:
                traj = [tuple(p) for p in greedy["trajectory"]]
                enemy_traj = as_enemy_trajectory(greedy.get("enemy_trajectory"))
                reward = greedy.get("total_reward", greedy.get("reward", 0))
                steps = greedy.get("steps", len(traj) - 1)
            else:
                traj = [tuple(p) for p in selected.get("trajectory", [])]
                enemy_traj = as_enemy_trajectory(selected.get("enemy_trajectory"))
                reward = selected.get("reward", 0)
                steps = selected.get("steps", max(0, len(traj) - 1))
                if traj and traj[0] != env.start_pos and greedy is not None:
                    traj = [tuple(p) for p in greedy["trajectory"]]
                    enemy_traj = as_enemy_trajectory(greedy.get("enemy_trajectory"))
                    reward = greedy.get("total_reward", greedy.get("reward", 0))
                    steps = greedy.get("steps", len(traj) - 1)
            if enemy_traj is None and env.has_enemy and greedy is not None:
                enemy_traj = as_enemy_trajectory(greedy.get("enemy_trajectory"))
                if enemy_traj is None and "policy" in result:
                    fresh = env.apply_policy(
                        np.array(result["policy"], dtype=int),
                        seed=0,
                        q_table=np.array(result["q_table"], dtype=float),
                    )
                    if is_last or (traj and traj[0] == env.start_pos and len(traj) == len(fresh["trajectory"])):
                        traj = [tuple(p) for p in fresh["trajectory"]]
                    enemy_traj = as_enemy_trajectory(fresh.get("enemy_trajectory"))
            st.write(
                f"Episode **{selected['episode']}** · "
                f"reward **{reward:.2f}** · "
                f"steps **{steps}**"
            )
            if traj:
                render_grid_replay(
                    env,
                    traj,
                    f"Episode {selected['episode']}",
                    enemy_trajectory=enemy_traj,
                )
                if st.button("Play episode", key="room3_play_episode"):
                    play_grid_path(
                        env,
                        traj,
                        delay=play_delay,
                        title="Q-Learning episode",
                        enemy_trajectory=enemy_traj,
                    )
        elif n > 0:
            ep_num = st.number_input(
                "Episode number",
                min_value=1,
                max_value=n,
                value=n,
                step=1,
                key="room3_episode_num_fallback",
            )
            idx = int(ep_num) - 1
            st.write(
                f"Episode **{ep_num}** · "
                f"reward **{metrics.episode_rewards[idx]:.2f}** · "
                f"steps **{metrics.episode_steps[idx]}**"
            )
            if int(ep_num) == n and greedy is not None:
                traj = [tuple(p) for p in greedy["trajectory"]]
                enemy_traj = as_enemy_trajectory(greedy.get("enemy_trajectory"))
                render_grid_replay(
                    env, traj, f"Episode {ep_num}", enemy_trajectory=enemy_traj
                )
    else:
        st.info("Adjust the sidebar, then press **Train Agent**.")

# --- Room 4 ---
elif page == "room4":
    st.markdown('<div class="room-page-head"></div>', unsafe_allow_html=True)
    st.subheader("Room 4 — Continuous FA")

    config, episodes, play = fa_sidebar(key_prefix="room4", title="Room 4 — Continuous FA")
    play_delay = play.get("play_delay", 0.10)
    env = create_room4()

    st.markdown("### Map")
    render_continuous_map(env, title="Room 4 — Continuous room")

    if st.button("Train Agent", type="primary", key="room4_train"):
        progress_bar = st.progress(0)

        def callback(ep, _metrics):
            progress_bar.progress(min(ep / episodes, 1.0))

        with st.spinner("Training linear FA Q-Learning (tile coding)..."):
            st.session_state.room4_result = train_function_approx(
                env, episodes, config, callback
            )
            st.session_state.room4_played_stage = None
            st.session_state.room4_played_greedy = False
        st.success("Done.")

    result = st.session_state.room4_result
    if result:
        metrics = TrainingMetrics.from_dict(result["metrics"])
        st.markdown("### Learning graph")
        st.plotly_chart(plot_learning_curves(metrics, "Room 4"), use_container_width=True)

        stages = result.get("stage_rollouts") or [
            r for r in result.get("replay_episodes", []) if r.get("kind") == "greedy"
        ]
        if stages:
            st.markdown("### Training stages (assignment)")
            st.caption("EARLY / MID / LATE = greedy policy snapshots during training.")
            labels = [r.get("label", f"Episode {r['episode']}") for r in stages]
            choice = st.selectbox("Stage", labels, key="room4_stage")
            selected = next(
                r for r in stages if r.get("label", f"Episode {r['episode']}") == choice
            )
            traj = [tuple(p) for p in selected["trajectory"]]
            play_clicked = st.button("Play stage", key="room4_play_stage")
            if play_clicked:
                st.session_state.room4_played_stage = choice
            if st.session_state.get("room4_played_stage") == choice:
                render_continuous_replay(traj, title=choice)
            if play_clicked:
                play_continuous_path(traj, delay=play_delay, title=choice)

        greedy = result.get("greedy_rollout")
        if greedy:
            st.markdown("### Play from Start")
            g_traj = [tuple(p) for p in greedy["trajectory"]]
            greedy_clicked = st.button("Play from Start", key="room4_play_greedy")
            if greedy_clicked:
                st.session_state.room4_played_greedy = True
            if st.session_state.get("room4_played_greedy"):
                render_continuous_replay(g_traj, title="Greedy policy from Start")
            if greedy_clicked:
                play_continuous_path(g_traj, delay=play_delay, title="Room 4 greedy")
    else:
        st.info("Adjust the sidebar, then press **Train Agent**.")

# --- Room 5 ---
elif page == "room5":
    st.markdown('<div class="room-page-head"></div>', unsafe_allow_html=True)
    st.subheader("Room 5 — Obstacles & Vision")

    config, episodes, vision_range, play = room5_sidebar(key_prefix="room5")
    play_delay = play.get("play_delay", 0.10)
    env = create_room5(vision_range=vision_range)

    st.markdown("### Map")
    render_obstacle_map(env, title="Room 5 — Obstacles & Vision")

    if st.button("Train Agent", type="primary", key="room5_train"):
        progress_bar = st.progress(0)

        def callback(ep, _metrics):
            progress_bar.progress(min(ep / episodes, 1.0))

        with st.spinner("Training FA agent on dynamic obstacle rooms..."):
            st.session_state.room5_result = train_function_approx(
                env, episodes, config, callback
            )
            st.session_state.room5_played_stage = None
            st.session_state.room5_played_greedy = False
        st.success("Done.")

    result = st.session_state.room5_result
    if result:
        metrics = TrainingMetrics.from_dict(result["metrics"])
        st.markdown("### Learning graph")
        st.plotly_chart(
            plot_learning_curves(metrics, "Room 5 — FA + Obstacles"),
            use_container_width=True,
        )

        stages = result.get("stage_rollouts") or [
            r for r in result.get("replay_episodes", []) if r.get("kind") == "greedy"
        ]
        if stages:
            st.markdown("### Training stages")
            labels = [r.get("label", f"Episode {r['episode']}") for r in stages]
            choice = st.selectbox("Stage", labels, key="room5_stage")
            selected = next(
                r for r in stages if r.get("label", f"Episode {r['episode']}") == choice
            )
            traj = [tuple(p) for p in selected["trajectory"]]
            obstacles = [tuple(o) for o in selected.get("obstacles", [])]
            vr = selected.get("vision_range", result.get("vision_range", vision_range))
            play_clicked = st.button("Play stage", key="room5_play_stage")
            if play_clicked:
                st.session_state.room5_played_stage = choice
            if st.session_state.get("room5_played_stage") == choice:
                render_obstacle_replay(
                    traj,
                    obstacles=obstacles,
                    vision_range=vr,
                    title=choice,
                )
            if play_clicked:
                play_obstacle_path(
                    traj,
                    obstacles=obstacles,
                    vision_range=vr,
                    delay=play_delay,
                    title=choice,
                )

        greedy = result.get("greedy_rollout")
        if greedy:
            st.markdown("### Play from Start")
            g_traj = [tuple(p) for p in greedy["trajectory"]]
            g_obs = [tuple(o) for o in greedy.get("obstacles", [])]
            g_vr = greedy.get("vision_range", result.get("vision_range", vision_range))
            greedy_clicked = st.button("Play from Start", key="room5_play_greedy")
            if greedy_clicked:
                st.session_state.room5_played_greedy = True
            if st.session_state.get("room5_played_greedy"):
                render_obstacle_replay(
                    g_traj,
                    obstacles=g_obs,
                    vision_range=g_vr,
                    title="Greedy policy from Start",
                )
            if greedy_clicked:
                play_obstacle_path(
                    g_traj,
                    obstacles=g_obs,
                    vision_range=g_vr,
                    delay=play_delay,
                    title="Room 5 greedy",
                )

        st.markdown("### Evaluate on random rooms")
        if st.button("Evaluate on random rooms", key="room5_eval_btn"):
            weights = result.get("weights")
            if weights is None:
                npz = ASSETS_DIR / "room5_weights.npz"
                if npz.exists():
                    weights = np.load(npz)["weights"]
            if weights is None:
                st.error("No trained weights found — train Room 5 first.")
            else:
                try:
                    st.session_state.room5_eval_result = evaluate_random_room(
                        env,
                        np.array(weights),
                        episodes=8,
                        fa_config=result.get("config"),
                    )
                    st.session_state.room5_eval_played = None
                except ValueError as exc:
                    st.error(str(exc))

        eval_result = st.session_state.get("room5_eval_result")
        if eval_result:
            st.success(
                f"Success rate: **{eval_result['success_rate']:.1%}** · "
                f"avg reward: **{eval_result['avg_reward']:.2f}** "
                f"({eval_result.get('episodes', len(eval_result.get('rollouts', [])))} random layouts)"
            )
            rollouts = eval_result.get("rollouts", [])
            if rollouts:
                labels = [r.get("label", f"Room {r.get('episode', i+1)}") for i, r in enumerate(rollouts)]
                choice = st.selectbox("Random room", labels, key="room5_eval_pick")
                selected = next(
                    r
                    for i, r in enumerate(rollouts)
                    if r.get("label", f"Room {r.get('episode', i+1)}") == choice
                )
                traj = [tuple(p) for p in selected["trajectory"]]
                obstacles = [tuple(o) for o in selected.get("obstacles", [])]
                vr = selected.get("vision_range", vision_range)
                eval_play_clicked = st.button("Play this random room", key="room5_eval_play")
                if eval_play_clicked:
                    st.session_state.room5_eval_played = choice
                if st.session_state.get("room5_eval_played") == choice:
                    render_obstacle_replay(
                        traj,
                        obstacles=obstacles,
                        vision_range=vr,
                        title=choice,
                    )
                if eval_play_clicked:
                    play_obstacle_path(
                        traj,
                        obstacles=obstacles,
                        vision_range=vr,
                        delay=play_delay,
                        title=choice,
                    )
    else:
        st.info("Adjust the sidebar, then press **Train Agent**.")

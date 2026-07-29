import numpy as np

from environments.room1_frozen_path import create_room1, generate_random_room1_layout
from environments.room2_slippery_maze import create_room2
from environments.room3_q_maze import create_room3
from environments.room4_continuous import create_room4
from environments.room5_obstacles import create_room5
from algorithms.dynamic_programming import policy_iteration, value_iteration
from algorithms.tabular_rl import QLearningAgent, SARSAAgent, TabularConfig
from training.trainer import solve_room1


def test_room1_dp_produces_policy():
    env = create_room1()
    transitions = env.build_transition_model()
    policy, values, history, snapshots, meta = policy_iteration(transitions, theta=1e-4)
    assert policy.shape[0] == env.dp_state_count()
    assert values.shape[0] == env.dp_state_count()
    assert len(history) >= 1
    assert len(snapshots) >= 1
    assert "delta" in history[0]
    assert "policy_changes" in history[0]
    assert meta["converged"] is True
    assert len(snapshots[0]["policy"]) == env.dp_state_count()


def test_room1_transition_probs_sum_to_one():
    env = create_room1()
    model = env.build_transition_model()
    for s in range(len(model)):
        for a in range(len(model[s])):
            total = sum(p for p, *_ in model[s][a])
            assert abs(total - 1.0) < 1e-8


def test_room1_reaching_goal_finishes():
    env = create_room1()
    env.reset(seed=0)
    env.agent_pos = env.goal_pos
    assert env._is_done(env.goal_pos) is True


def test_room1_no_key_required():
    env = create_room1()
    assert env.config.require_key is False
    assert env.key_pos is None
    assert env.dp_state_count() == env.n_states
    assert "K" not in "".join(env.config.layout)


def test_room1_slippery_split():
    from environments.grid_env import CellType

    env = create_room1()
    env.config.slippery_prob = 0.8
    slip_pos = next(pos for pos in env.valid_states if env.grid[pos] == CellType.SLIPPERY)
    idx = env.state_to_idx[slip_pos]
    s = env.encode_dp_state(idx, False)
    model = env.build_transition_model()
    probs = [p for p, *_ in model[s][0]]
    assert abs(sum(probs) - 1.0) < 1e-8
    assert max(probs) >= 0.8 - 1e-8


def test_room1_value_and_policy_iteration_similar_values():
    env = create_room1()
    T = env.build_transition_model()
    _, v_pi, _, _, meta_pi = policy_iteration(T, gamma=0.95, theta=1e-5)
    _, v_vi, _, _, meta_vi = value_iteration(T, gamma=0.95, theta=1e-5)
    assert meta_pi["converged"] and meta_vi["converged"]
    assert np.mean(np.abs(v_pi - v_vi)) < 0.5


def test_room1_vi_iteration1_only_one_step_from_goal():
    """Synchronous VI: after iter 1, only states with an immediate goal reward are > 0."""
    env = create_room1()
    T = env.build_transition_model()
    _, _, _, snapshots, _ = value_iteration(T, gamma=0.95, theta=1e-8, max_iterations=1)
    v1 = np.array(snapshots[0]["values"], dtype=float)

    # Expected: any state that can collect goal_bonus in one transition from V=0
    expected = np.zeros_like(v1)
    for s, actions in enumerate(T):
        best = 0.0
        for outcomes in actions:
            q = 0.0
            for prob, _ns, reward, _done in outcomes:
                q += prob * reward  # V_old = 0 everywhere
            best = max(best, q)
        expected[s] = best

    assert np.allclose(v1, expected, atol=1e-9)
    positive = np.where(v1 > 1e-6)[0]
    assert 1 <= len(positive) <= 12  # typically the few neighbors of G
    # Goal terminal itself stays 0
    goal_idx = env.state_to_idx[env.goal_pos]
    assert abs(v1[goal_idx]) < 1e-9


def test_room1_final_policy_succeeds_often():
    env = create_room1()
    result = solve_room1(env, method="value_iteration", gamma=0.95, theta=1e-4, eval_seeds=40)
    assert result["converged"] is True
    assert result["evaluation"]["success_rate"] >= 0.7


def test_room1_goal_terminal_value_is_zero():
    """Class convention: V(goal)=0; bonus is on the transition into the goal."""
    env = create_room1()
    transitions = env.build_transition_model()
    _, values, _, _, meta = policy_iteration(transitions, gamma=0.95, theta=1e-5)
    assert meta["converged"]
    goal_idx = env.state_to_idx[env.goal_pos]
    v_goal = values[goal_idx]
    assert abs(v_goal) < 1e-6


def _tiny_chain_mdp(gamma: float = 0.5):
    """3-state MDP where sync vs async PE differ on sweep 1.

    s0 --a0--> goal (reward 5, done)
    s1 --a0--> s0 (reward 0)
    s2 terminal absorbing
    """
    # actions: only action 0 matters; pad with same for action 1
    goal = [
        [(1.0, 2, 0.0, True)],
        [(1.0, 2, 0.0, True)],
    ]
    s0 = [
        [(1.0, 2, 5.0, True)],
        [(1.0, 2, 5.0, True)],
    ]
    s1 = [
        [(1.0, 0, 0.0, False)],
        [(1.0, 0, 0.0, False)],
    ]
    return [s0, s1, goal], gamma


def test_policy_evaluation_is_synchronous_from_v_old_only():
    from algorithms.dynamic_programming import evaluate_policy

    transitions, gamma = _tiny_chain_mdp()
    policy = np.array([0, 0, 0], dtype=int)
    # One synchronous sweep from zeros: V[0]=5, V[1]=0 (uses V_old[0]=0), V[2]=0
    # Async ascending would set V[1]=gamma*5 after updating V[0] first.
    values = evaluate_policy(policy, transitions, gamma=gamma, theta=1e-12, max_sweeps=1)
    assert abs(values[0] - 5.0) < 1e-9
    assert abs(values[1] - 0.0) < 1e-9
    assert abs(values[2] - 0.0) < 1e-9


def test_policy_evaluation_does_not_use_max_over_actions():
    from algorithms.dynamic_programming import evaluate_policy, _action_q_values

    # s0: a0 stays (0 reward), a1 goes to terminal with +10
    # Fixed policy picks a0 → V(s0) must stay 0, not the max-action value.
    transitions = [
        [
            [(1.0, 0, 0.0, False)],
            [(1.0, 1, 10.0, True)],
        ],
        [
            [(1.0, 1, 0.0, True)],
            [(1.0, 1, 0.0, True)],
        ],
    ]
    policy = np.array([0, 0], dtype=int)  # always a0
    values = evaluate_policy(policy, transitions, gamma=0.9, theta=1e-10)
    assert abs(values[0]) < 1e-8
    assert abs(values[1]) < 1e-8
    # Sanity: greedy backup would be positive
    q = _action_q_values(transitions[0], values, 0.9)
    assert float(np.max(q)) > 1.0


def test_policy_unchanged_during_evaluation_sweeps():
    env = create_room1()
    T = env.build_transition_model()
    _, _, _, snapshots, meta = policy_iteration(T, gamma=0.95, theta=1e-4)
    assert meta["converged"]
    # Within Policy Iteration 1, all evaluation sweeps share the same π
    pe = [s for s in snapshots if s.get("kind") == "evaluation_sweep" and s["policy_iteration"] == 1]
    assert len(pe) >= 1
    first_pi = np.array(pe[0]["policy"])
    for snap in pe:
        assert np.array_equal(np.array(snap["policy"]), first_pi)


def test_goal_reward_only_on_entering_not_while_staying():
    env = create_room1()
    T = env.build_transition_model()
    goal_idx = env.state_to_idx[env.goal_pos]
    # Terminal self-loop reward must be 0 (no repeated goal bonus)
    for a in range(len(T[goal_idx])):
        for prob, next_s, reward, done in T[goal_idx][a]:
            assert done is True
            assert next_s == goal_idx
            assert abs(reward) < 1e-12
            assert abs(prob - 1.0) < 1e-12


def test_policy_improvement_only_after_evaluation_converged():
    env = create_room1()
    T = env.build_transition_model()
    _, _, history, snapshots, meta = policy_iteration(T, gamma=0.95, theta=1e-4)
    assert meta["converged"]
    theta = meta["theta"]
    for h in history:
        # Last PE sweep for this outer iteration must have δ < θ
        pe = [
            s
            for s in snapshots
            if s.get("kind") == "evaluation_sweep"
            and s["policy_iteration"] == h["iteration"]
        ]
        assert pe
        assert pe[-1]["delta"] < theta
        improve = next(
            s
            for s in snapshots
            if s.get("kind") == "improvement" and s["policy_iteration"] == h["iteration"]
        )
        # Improvement snapshot appears after the last PE sweep in the list
        assert snapshots.index(improve) > snapshots.index(pe[-1])


def test_policy_iteration_stops_when_policy_stable():
    env = create_room1()
    T = env.build_transition_model()
    policy, _, history, snapshots, meta = policy_iteration(T, gamma=0.95, theta=1e-5)
    assert meta["converged"] is True
    assert meta["stop_reason"] == "policy_stable"
    assert history[-1]["policy_stable"] is True
    assert history[-1]["policy_changes"] == 0
    final_imp = [s for s in snapshots if s.get("kind") == "improvement"][-1]
    assert final_imp["policy_stable"] is True
    assert np.array_equal(policy, np.array(final_imp["policy"]))


def test_policy_iteration_snapshots_are_independent_copies():
    env = create_room1()
    T = env.build_transition_model()
    _, _, _, snapshots, _ = policy_iteration(T, gamma=0.95, theta=1e-4)
    assert len(snapshots) >= 2
    # Mutating one snapshot must not change another
    snap0_vals = snapshots[0]["values"]
    snap1_vals = snapshots[1]["values"]
    original1 = list(snap1_vals)
    snap0_vals[0] = 123456.789
    assert snapshots[1]["values"] == original1
    # Policy lists are also independent
    if "policy" in snapshots[0] and "policy" in snapshots[1]:
        p0 = snapshots[0]["policy"]
        original_p1 = list(snapshots[1]["policy"])
        p0[0] = 99
        assert snapshots[1]["policy"] == original_p1


def test_room1_off_board_stays_in_place():
    env = create_room1()
    env.reset(seed=0)
    env.agent_pos = (0, 0)
    before = env.agent_pos
    # UP from top-left corner goes off-board → stay
    env.step(0)
    assert env.agent_pos == before


def test_room1_random_layout_valid_and_no_full_border():
    from environments.room1_frozen_path import generate_random_room1_layout, validate_room1_layout

    layout = generate_random_room1_layout(seed=7)
    ok, err = validate_room1_layout(layout)
    assert ok, err
    assert "K" not in "".join(layout)
    # Not a solid outer ring of walls
    assert not all(ch == "#" for ch in layout[0])
    assert not all(row[0] == "#" for row in layout)


def test_room1_step_penalty_encourages_shorter_paths():
    env_low = create_room1()
    env_high = create_room1()
    low = solve_room1(env_low, step_penalty=0.1, goal_bonus=100, eval_seeds=20)
    high = solve_room1(env_high, step_penalty=5.0, goal_bonus=100, eval_seeds=20)
    assert high["evaluation"]["avg_steps"] <= low["evaluation"]["avg_steps"] + 5


def test_room2_step_returns_valid_state():
    env = create_room2()
    state = env.reset(seed=0)
    assert 0 <= state < env.observation_size
    result = env.step(0)
    assert 0 <= result.observation < env.observation_size


def test_room2_random_layout_valid():
    from environments.room2_slippery_maze import generate_random_room2_layout, validate_room2_layout

    layout = generate_random_room2_layout(seed=11)
    ok, err = validate_room2_layout(layout)
    assert ok, err
    env = create_room2(layout)
    assert env.start_pos is not None
    assert env.goal_pos is not None


def test_room2_potential_shaping_encourages_closer_moves():
    env = create_room2()
    env.reset(seed=0)
    goal = env.goal_pos
    far = (goal[0] - 3, goal[1])
    near = (goal[0] - 1, goal[1])
    assert env.goal_potential(goal) == 0.0
    # Moving closer should give positive shaping when raw reward is 0
    shaped = env.shaped_reward(0.0, far, near, gamma=0.95)
    assert shaped > 0


def test_room2_exploring_starts_changes_position():
    env = create_room2()
    env.reset(seed=1)
    starts = {env.randomize_start() for _ in range(30)}
    # Observation indices should vary when starts are randomized
    assert len(starts) > 1


def test_sarsa_update_matches_class_equation():
    agent = SARSAAgent(3, 2, TabularConfig(alpha=0.1, gamma=0.95))
    agent.q_table[0, 0] = 2.0
    agent.q_table[1, 1] = 5.0
    agent.update(0, 0, -0.15, 1, 1, done=False)
    # target = -0.15 + 0.95*5 = 4.6;  2.0 + 0.1*(4.6 - 2.0) = 2.26
    assert abs(agent.q_table[0, 0] - 2.26) < 1e-9


def test_edge_greedy_avoids_noop_bump():
    """On the top edge, UP is a no-op — greedy policy must not pick it if another move exists."""
    env = create_room2()
    # Start is on top row; force Q(UP) highest but still avoid noop
    start = env.start_pos
    assert start[0] == 0
    q = np.array([10.0, 1.0, 1.0, 1.0])  # UP best numerically
    action = env.best_action_avoiding_noop(start, q)
    assert action != 0  # not UP
    assert not env.action_is_noop(start, action)


def test_room3_observation_includes_enemy_phase():
    env = create_room3()
    assert not env.config.enemy_random_walk
    assert env.config.enemy_path
    assert env.config.enemy_period == 1
    assert env.observation_size == env.n_states * len(env.config.enemy_path)
    state = env.reset(seed=0)
    assert 0 <= state < env.observation_size
    before = env._enemy_pos()
    result = env.step(1)
    after = env._enemy_pos()
    assert 0 <= result.observation < env.observation_size
    assert "enemy_phase" in result.info
    assert "enemy_pos" in result.info
    # 1 adjacent patrol step per agent move
    assert before is not None and after is not None
    assert abs(before[0] - after[0]) + abs(before[1] - after[1]) == 1


def test_room3_random_layout_and_enemy_patrol_are_valid():
    from environments.room3_q_maze import generate_random_room3_layout, validate_room3_layout

    layout = generate_random_room3_layout(seed=13)
    ok, err = validate_room3_layout(layout)
    assert ok, err
    env = create_room3(layout)
    assert env.has_enemy
    assert not env.config.enemy_random_walk
    assert all(
        abs(r1 - r2) + abs(c1 - c2) == 1
        for (r1, c1), (r2, c2) in zip(env.config.enemy_path, env.config.enemy_path[1:])
    )


def test_room3_enemy_collision_penalty():
    env = create_room3()
    env.reset(seed=0)
    env.agent_pos = env.config.enemy_path[0]
    env.enemy_index = 0
    assert env._hit_enemy(env.agent_pos)
    reward = env._cell_reward(env.agent_pos, done=True)
    assert reward <= -env.config.step_penalty - env.config.enemy_penalty + 1e-9


def test_room4_dt_and_velocities():
    env = create_room4()
    assert env.config.dt == 0.02
    assert env.config.room_size == 10.0
    assert env.action_size == 9
    assert set(env.actions) == {
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1), (0, 0), (0, 1),
        (1, -1), (1, 0), (1, 1),
    }


def test_room5_obstacle_width_and_vision():
    env = create_room5()
    assert env.obstacle_config.obstacle_width == 0.5
    env.reset(seed=1)
    assert env.obstacle_config.min_obstacles <= len(env.obstacles) <= env.obstacle_config.max_obstacles
    for o in env.obstacles:
        assert o.width == 0.5
    obs = env._observation()
    assert obs.shape == (7,)
    # Normalized relative features stay in compact ranges for tile coding
    assert -1.0 - 1e-6 <= obs[4] <= 1.0 + 1e-6
    assert -1.0 - 1e-6 <= obs[5] <= 1.0 + 1e-6
    assert 0.0 - 1e-6 <= obs[6] <= 1.0 + 1e-6


def test_room5_obstacles_resampled_each_episode():
    env = create_room5(vision_range=3.0)
    env.reset(seed=1)
    layout_a = env.obstacle_snapshot()
    env.reset(seed=2)
    layout_b = env.obstacle_snapshot()
    # Different seeds should usually differ; at minimum both valid
    assert layout_a and layout_b
    assert all(abs(o[2] - 0.5) < 1e-9 for o in layout_a)
    assert layout_a != layout_b


def test_room5_collision_is_soft_and_penalized():
    from environments.room5_obstacles import Obstacle

    env = create_room5()
    env.reset(seed=0)
    env.obstacles = [Obstacle(x=env.x + 0.1, y=env.y, width=0.5)]
    # Move right into the obstacle
    right = env.actions.index((1, 0))
    before = (env.x, env.y)
    result = env.step(right)
    # Soft collision: bounced back, episode may continue
    assert abs(result.observation[0] - before[0]) < 1e-9
    assert abs(result.observation[1] - before[1]) < 1e-9
    assert result.info.get("collision") is True
    assert result.reward <= -env.obstacle_config.collision_penalty
    assert result.info.get("success") is False


def test_room5_observation_has_obstacle_features():
    env = create_room5()
    obs = env.reset(seed=3)
    assert obs.shape == (7,)


def test_room5_fa_learns_toward_goal():
    from algorithms.function_approx import FAConfig
    from training.trainer import train_function_approx

    env = create_room5(vision_range=3.0)
    cfg = FAConfig(alpha=0.1, gamma=0.95, epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.99)
    result = train_function_approx(env, episodes=300, config=cfg)
    greedy = result["greedy_rollout"]
    assert greedy["success"], (
        f"expected goal reach after training, got steps={greedy['steps']} "
        f"reward={greedy['reward']}"
    )


def test_sarsa_update_changes_q_table():
    agent = SARSAAgent(10, 4, TabularConfig())
    before = agent.q_table.copy()
    agent.update(0, 0, 1.0, 1, 1, False)
    assert not np.array_equal(before, agent.q_table)


def test_q_learning_greedy_policy_shape():
    agent = QLearningAgent(10, 4, TabularConfig())
    policy = agent.greedy_policy()
    assert policy.shape == (10,)


def test_room4_continuous_reset():
    env = create_room4()
    obs = env.reset(seed=0)
    assert obs.shape == (4,)
    assert env.x == env.config.start_state[0]


def test_room4_goal_shaping_increases_when_closer():
    env = create_room4()
    toward = env.shaped_reward(0.0, (5.0, 5.0), (6.0, 6.0), gamma=0.95)
    away = env.shaped_reward(0.0, (5.0, 5.0), (4.0, 4.0), gamma=0.95)
    assert toward > away


def test_room4_fa_learns_toward_goal():
    from algorithms.function_approx import FAConfig
    from training.trainer import train_function_approx

    env = create_room4()
    cfg = FAConfig(alpha=0.1, gamma=0.95, epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.98)
    result = train_function_approx(env, episodes=200, config=cfg)
    greedy = result["greedy_rollout"]
    assert greedy["success"], f"expected goal reach, got steps={greedy['steps']} reward={greedy['reward']}"
    stages = {s["stage"]: s for s in result["stage_rollouts"]}
    assert "early" in stages and "late" in stages
    early_end = stages["early"]["trajectory"][-1]
    late_end = stages["late"]["trajectory"][-1]
    early_dist = ((early_end[0] - 9.25) ** 2 + (early_end[1] - 9.25) ** 2) ** 0.5
    late_dist = ((late_end[0] - 9.25) ** 2 + (late_end[1] - 9.25) ** 2) ** 0.5
    assert stages["late"]["success"] or late_dist < early_dist

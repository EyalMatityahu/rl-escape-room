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


def test_room1_cannot_finish_without_key():
    env = create_room1()
    env.reset(seed=0)
    env.agent_pos = env.goal_pos
    env.has_key = False
    assert env._is_done(env.goal_pos) is False
    env.has_key = True
    assert env._is_done(env.goal_pos) is True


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
    assert 1 <= len(positive) <= 12  # typically the few neighbors of G (with key)
    # Goal terminal itself stays 0
    goal_idx = env.state_to_idx[env.goal_pos]
    assert abs(v1[env.encode_dp_state(goal_idx, True)]) < 1e-9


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
    v_goal = values[env.encode_dp_state(goal_idx, True)]
    assert abs(v_goal) < 1e-6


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
    # 2.0 + 0.1 * ((-0.15 + 0.95*5) - 2.0) = 2.0 + 0.1*(4.6) = 2.46
    assert abs(agent.q_table[0, 0] - 2.46) < 1e-9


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


def test_room5_observation_has_obstacle_features():
    env = create_room5()
    obs = env.reset(seed=3)
    assert obs.shape == (7,)

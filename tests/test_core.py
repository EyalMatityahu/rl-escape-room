import numpy as np

from environments.room1_frozen_path import create_room1
from environments.room2_slippery_maze import create_room2
from environments.room3_q_maze import create_room3
from environments.room4_continuous import create_room4
from environments.room5_obstacles import create_room5
from algorithms.dynamic_programming import policy_iteration
from algorithms.tabular_rl import QLearningAgent, SARSAAgent, TabularConfig


def test_room1_dp_produces_policy():
    env = create_room1()
    transitions = env.build_transition_model()
    policy, values, history, snapshots = policy_iteration(transitions)
    assert policy.shape[0] == env.dp_state_count()
    assert values.shape[0] == env.dp_state_count()
    assert len(history) >= 1
    assert len(snapshots) >= 1


def test_room2_step_returns_valid_state():
    env = create_room2()
    state = env.reset(seed=0)
    assert 0 <= state < env.n_states
    result = env.step(0)
    assert 0 <= result.observation < env.n_states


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
    obs = env.reset(seed=1)
    assert obs.shape == (4,)
    result = env.step(0)
    assert result.observation.shape == (4,)


def test_room5_observation_has_obstacle_features():
    env = create_room5()
    obs = env.reset(seed=3)
    assert obs.shape == (7,)

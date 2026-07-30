"""Room 2 SARSA reward + terminal-update contract.

Room 2 rewards must be mutually exclusive (a terminal reward replaces the step
reward) and terminal transitions must not bootstrap.
"""

import numpy as np

from algorithms.tabular_rl import SARSAAgent, TabularConfig
from environments.grid_env import ACTION_DELTAS, CellType
from environments.room2_slippery_maze import create_room2
from training.trainer import train_tabular


def _agent(env, alpha=1.0, gamma=0.95):
    return SARSAAgent(
        env.observation_size,
        env.action_size,
        TabularConfig(alpha=alpha, gamma=gamma, epsilon_start=0.0, epsilon_end=0.0),
    )


def _action_into(from_pos, to_pos):
    delta = (to_pos[0] - from_pos[0], to_pos[1] - from_pos[1])
    return ACTION_DELTAS.index(delta)


def _cell_next_to_goal(env):
    """A non-slippery, non-terminal cell whose move enters the goal deterministically."""
    for action, (dr, dc) in enumerate(ACTION_DELTAS):
        pos = (env.goal_pos[0] - dr, env.goal_pos[1] - dc)
        if pos not in env.state_to_idx:
            continue
        if env.grid[pos] in (CellType.WALL, CellType.SLIPPERY, CellType.TRAP, CellType.GOAL):
            continue
        return pos, action
    raise AssertionError("Room 2 map has no plain cell adjacent to the goal")


def test_direct_goal_entry_learns_exactly_goal_reward():
    env = create_room2()
    env.reset(seed=0)
    pos, action = _cell_next_to_goal(env)
    env.agent_pos = pos
    state = env.encode_observation(pos)

    agent = _agent(env, alpha=1.0)
    result = env.step(action)

    assert result.done is True
    assert result.reward == env.config.goal_bonus == 15.0

    agent.update(state, action, result.reward, result.observation, None, result.done)
    assert agent.q_table[state, action] == 15.0


def test_terminal_update_ignores_gamma_and_next_values():
    env = create_room2()
    agent = _agent(env, gamma=0.95)
    next_state = 3
    agent.q_table[next_state, :] = 1000.0

    target = agent.td_target(15.0, next_state, None, done=True)

    assert target == 15.0


def test_goal_reward_does_not_stack_with_step_reward():
    env = create_room2()
    env.config.step_penalty = 1.0
    env.reset(seed=0)
    pos, action = _cell_next_to_goal(env)
    env.agent_pos = pos

    result = env.step(action)

    assert result.reward == 15.0


def test_non_terminal_target_uses_reward_plus_discounted_next_q():
    env = create_room2()
    agent = _agent(env, gamma=0.9)
    agent.q_table[7, 2] = 4.0

    target = agent.td_target(-0.5, 7, 2, done=False)

    assert target == -0.5 + 0.9 * 4.0


def test_sarsa_uses_selected_next_action_not_max():
    env = create_room2()
    agent = _agent(env, gamma=1.0)
    agent.q_table[5, :] = [2.0, 8.0, 0.0, 0.0]

    target = agent.td_target(0.0, 5, 0, done=False)

    assert target == 2.0
    assert target != np.max(agent.q_table[5])


def test_trap_transition_uses_trap_penalty_without_bootstrap():
    env = create_room2()
    env.config.step_penalty = 1.0
    env.reset(seed=0)
    trap_pos = next(p for p in env.valid_states if env.grid[p] == CellType.TRAP)
    neighbour = next(
        (trap_pos[0] - dr, trap_pos[1] - dc)
        for dr, dc in ACTION_DELTAS
        if (trap_pos[0] - dr, trap_pos[1] - dc) in env.state_to_idx
        and env.grid[(trap_pos[0] - dr, trap_pos[1] - dc)]
        not in (CellType.WALL, CellType.SLIPPERY, CellType.TRAP, CellType.GOAL)
    )
    env.agent_pos = neighbour

    result = env.step(_action_into(neighbour, trap_pos))

    assert result.done is True
    assert result.reward == -env.config.trap_penalty == -10.0

    agent = _agent(env, alpha=1.0)
    state = env.encode_observation(neighbour)
    action = _action_into(neighbour, trap_pos)
    agent.update(state, action, result.reward, result.observation, None, result.done)
    assert agent.q_table[state, action] == -10.0


def test_goal_state_q_values_stay_zero_after_training():
    env = create_room2()
    config = TabularConfig(alpha=0.1, gamma=0.95, epsilon_start=1.0, epsilon_end=0.05)
    result = train_tabular(env, "sarsa", episodes=60, config=config)

    q = np.array(result["q_table"], dtype=float)
    goal_state = env.encode_observation(env.goal_pos)

    assert np.allclose(q[goal_state], 0.0)


def test_learned_values_never_exceed_goal_reward():
    env = create_room2()
    config = TabularConfig(alpha=0.15, gamma=0.95, epsilon_start=1.0, epsilon_end=0.05)
    result = train_tabular(env, "sarsa", episodes=200, config=config)

    q = np.array(result["q_table"], dtype=float)

    assert env.config.step_penalty >= 0.0
    assert q.max() <= env.config.goal_bonus + 1e-6


def test_goal_debug_records_terminal_transition():
    env = create_room2()
    config = TabularConfig(alpha=0.2, gamma=0.95, epsilon_start=1.0, epsilon_end=0.05)
    result = train_tabular(
        env, "sarsa", episodes=200, config=config, debug_goal_transitions=True
    )

    records = result["goal_debug"]
    assert records, "expected at least one goal transition to be logged"
    first = records[0]
    assert first["done"] is True
    assert first["bootstrap"] == 0.0
    assert first["final_reward"] == 15.0
    assert first["td_target"] == 15.0

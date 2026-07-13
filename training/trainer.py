from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from algorithms.dynamic_programming import policy_iteration, value_iteration
from algorithms.function_approx import FAConfig, LinearFAQLearner
from algorithms.tabular_rl import QLearningAgent, SARSAAgent, TabularConfig
from environments.grid_env import GridEnv
from environments.room4_continuous import ContinuousEnv
from environments.room5_obstacles import ObstacleEnv
from training.metrics import TrainingMetrics


ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def solve_room1(env: GridEnv, method: str = "policy_iteration", gamma: float = 0.99) -> dict:
    transitions = env.build_transition_model()
    if method == "value_iteration":
        policy, values, history = value_iteration(transitions, gamma=gamma)
    else:
        policy, values, history = policy_iteration(transitions, gamma=gamma)
    rollout = env.apply_policy(policy, seed=42)
    payload = {
        "policy": policy.tolist(),
        "values": values.tolist(),
        "history": history,
        "rollout": rollout,
        "method": method,
        "gamma": gamma,
    }
    save_json(ASSETS_DIR / "room1_solution.json", payload)
    return payload


def train_tabular(
    env: GridEnv,
    algorithm: str,
    episodes: int,
    config: TabularConfig,
    progress_callback: Callable[[int, TrainingMetrics], None] | None = None,
) -> dict:
    if algorithm == "sarsa":
        agent = SARSAAgent(env.n_states, env.action_size, config)
    else:
        agent = QLearningAgent(env.n_states, env.action_size, config)

    metrics = TrainingMetrics()
    replay_episodes: list[dict] = []

    for episode in range(episodes):
        state = env.reset(seed=episode)
        total_reward = 0.0
        trajectory = [env.agent_pos]
        done = False

        if algorithm == "sarsa":
            action = agent.select_action(state)
            while not done:
                result = env.step(action)
                next_state = result.observation
                total_reward += result.reward
                trajectory.append(env.agent_pos)
                if result.done:
                    next_action = action
                else:
                    next_action = agent.select_action(next_state)
                agent.update(state, action, result.reward, next_state, next_action, result.done)
                state, action = next_state, next_action
                done = result.done
        else:
            while not done:
                action = agent.select_action(state)
                result = env.step(action)
                total_reward += result.reward
                trajectory.append(env.agent_pos)
                agent.update(state, action, result.reward, result.observation, result.done)
                state = result.observation
                done = result.done

        agent.decay_epsilon()
        metrics.record(total_reward, env.steps, result.info.get("success", False), agent.epsilon)
        if episode % max(1, episodes // 5) == 0 or episode == episodes - 1:
            replay_episodes.append(
                {"episode": episode, "trajectory": trajectory, "reward": total_reward, "steps": env.steps}
            )
        if progress_callback:
            progress_callback(episode + 1, metrics)

    payload = {
        "q_table": agent.q_table.tolist(),
        "policy": agent.greedy_policy().tolist(),
        "metrics": metrics.to_dict(),
        "replay_episodes": replay_episodes,
        "config": config.__dict__,
        "algorithm": algorithm,
    }
    room_name = "room2" if algorithm == "sarsa" else "room3"
    save_json(ASSETS_DIR / f"{room_name}_training.json", payload)
    return payload


def train_function_approx(
    env: ContinuousEnv | ObstacleEnv,
    episodes: int,
    config: FAConfig,
    progress_callback: Callable[[int, TrainingMetrics], None] | None = None,
) -> dict:
    obs_dim = 7 if isinstance(env, ObstacleEnv) else 4
    dims = [(0, 10), (0, 10), (-1, 1), (-1, 1)]
    if obs_dim == 7:
        dims.extend([(-10, 10), (-10, 10), (0, 6)])
    agent = LinearFAQLearner(env.action_size, dims, config)
    metrics = TrainingMetrics()
    replay_episodes: list[dict] = []

    for episode in range(episodes):
        state = env.reset(seed=episode)
        total_reward = 0.0
        trajectory = [(float(state[0]), float(state[1]))]
        done = False
        while not done:
            action = agent.select_action(state)
            result = env.step(action)
            total_reward += result.reward
            trajectory.append((float(result.observation[0]), float(result.observation[1])))
            agent.update(state, action, result.reward, result.observation, result.done)
            state = result.observation
            done = result.done

        agent.decay_epsilon()
        metrics.record(total_reward, env.steps, result.info.get("success", False), agent.epsilon)
        if episode % max(1, episodes // 5) == 0 or episode == episodes - 1:
            replay_episodes.append(
                {"episode": episode, "trajectory": trajectory, "reward": total_reward, "steps": env.steps}
            )
        if progress_callback:
            progress_callback(episode + 1, metrics)

    payload = {
        "weights": agent.weights.tolist(),
        "metrics": metrics.to_dict(),
        "replay_episodes": replay_episodes,
        "config": config.__dict__,
    }
    room_name = "room5" if isinstance(env, ObstacleEnv) else "room4"
    save_json(ASSETS_DIR / f"{room_name}_training.json", payload)
    return payload


def evaluate_random_room(env: ObstacleEnv, weights: np.ndarray, episodes: int = 10) -> dict:
    config = FAConfig()
    agent = LinearFAQLearner(env.action_size, [(0, 10), (0, 10), (-1, 1), (-1, 1), (-10, 10), (-10, 10), (0, 6)], config)
    agent.weights = np.array(weights, dtype=float)
    successes = 0
    rewards = []
    for episode in range(episodes):
        state = env.reset(seed=1000 + episode)
        total_reward = 0.0
        done = False
        while not done:
            action = agent.select_action(state, greedy=True)
            result = env.step(action)
            total_reward += result.reward
            state = result.observation
            done = result.done
        rewards.append(total_reward)
        successes += int(result.info.get("success", False))
    return {"success_rate": successes / episodes, "avg_reward": float(np.mean(rewards)), "rewards": rewards}

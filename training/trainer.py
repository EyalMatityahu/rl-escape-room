from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Callable

import numpy as np

from algorithms.dynamic_programming import policy_iteration, value_iteration
from algorithms.function_approx import FAConfig, LinearFAQLearner
from algorithms.tabular_rl import QLearningAgent, SARSAAgent, TabularConfig
from environments.grid_env import ACTION_NAMES, GridEnv
from environments.room4_continuous import ContinuousEnv
from environments.room5_obstacles import ObstacleEnv
from training.metrics import TrainingMetrics


ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)

# Cap on stored goal-transition debug records so payloads stay small.
GOAL_DEBUG_LIMIT = 20


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_policy_seeds(
    env: GridEnv,
    policy: np.ndarray,
    n_seeds: int = 100,
    max_steps: int | None = None,
) -> dict:
    """Roll out a greedy policy over many RNG seeds (stochastic slippery dynamics)."""
    rewards: list[float] = []
    steps: list[int] = []
    successes = 0
    for seed in range(n_seeds):
        result = env.apply_policy(policy, seed=seed, max_steps=max_steps)
        rewards.append(float(result["total_reward"]))
        steps.append(int(result["steps"]))
        if result["success"]:
            successes += 1
    reward_arr = np.asarray(rewards, dtype=float)
    step_arr = np.asarray(steps, dtype=float)
    return {
        "n_seeds": n_seeds,
        "success_rate": successes / n_seeds,
        "avg_reward": float(reward_arr.mean()),
        "avg_steps": float(step_arr.mean()),
        "reward_std": float(reward_arr.std()),
        "step_std": float(step_arr.std()),
    }


def solve_room1(
    env: GridEnv,
    method: str = "policy_iteration",
    gamma: float = 0.95,
    theta: float = 1e-4,
    max_iterations: int = 1000,
    slippery_prob: float | None = None,
    goal_bonus: float | None = None,
    step_penalty: float | None = None,
    max_steps: int | None = None,
    eval_seeds: int = 100,
) -> dict:
    # Apply sidebar environment hyperparameters before building the known model
    if slippery_prob is not None:
        env.config.slippery_prob = slippery_prob
    if goal_bonus is not None:
        env.config.goal_bonus = goal_bonus
    if step_penalty is not None:
        env.config.step_penalty = step_penalty
    if max_steps is not None:
        env.config.max_steps = max_steps

    transitions = env.build_transition_model()
    if method == "value_iteration":
        policy, values, history, stage_snapshots, meta = value_iteration(
            transitions, gamma=gamma, theta=theta, max_iterations=max_iterations
        )
    else:
        policy, values, history, stage_snapshots, meta = policy_iteration(
            transitions, gamma=gamma, theta=theta, max_iterations=max_iterations
        )

    # Deterministic seed for comparable replays across iterations / Solve runs
    final_rollout = env.apply_policy(policy, seed=42)
    final_rollout = {
        **final_rollout,
        "trajectory": [list(p) for p in final_rollout["trajectory"]],
        "rewards": [float(r) for r in final_rollout.get("rewards", [])],
    }
    multi_seed = evaluate_policy_seeds(env, policy, n_seeds=eval_seeds)

    payload = {
        "policy": policy.tolist(),
        "values": values.tolist(),
        "history": history,
        "stage_snapshots": stage_snapshots,
        "rollout": final_rollout,
        "evaluation": multi_seed,
        "converged": meta["converged"],
        "stop_reason": meta["stop_reason"],
        "iterations_run": meta["iterations_run"],
        "final_delta": meta["final_delta"],
        "method": method,
        "gamma": gamma,
        "theta": theta,
        "max_iterations": max_iterations,
        "slippery_prob": env.config.slippery_prob,
        "goal_bonus": env.config.goal_bonus,
        "step_penalty": env.config.step_penalty,
    }
    save_json(ASSETS_DIR / "room1_solution.json", payload)
    return payload


def train_tabular(
    env: GridEnv,
    algorithm: str,
    episodes: int,
    config: TabularConfig,
    progress_callback: Callable[[int, TrainingMetrics], None] | None = None,
    env_overrides: dict | None = None,
    debug_goal_transitions: bool = False,
) -> dict:
    if env_overrides:
        if "slippery_prob" in env_overrides:
            env.config.slippery_prob = float(env_overrides["slippery_prob"])
        if "step_penalty" in env_overrides:
            env.config.step_penalty = float(env_overrides["step_penalty"])
        if "goal_bonus" in env_overrides:
            env.config.goal_bonus = float(env_overrides["goal_bonus"])
        if "trap_penalty" in env_overrides:
            env.config.trap_penalty = float(env_overrides["trap_penalty"])
        if "enemy_penalty" in env_overrides:
            env.config.enemy_penalty = float(env_overrides["enemy_penalty"])
        if "max_steps" in env_overrides:
            env.config.max_steps = int(env_overrides["max_steps"])

    potential_shaping = bool((env_overrides or {}).get("potential_shaping", False))
    exploring_starts = bool((env_overrides or {}).get("exploring_starts", False))

    n_obs = env.observation_size
    if algorithm == "sarsa":
        agent = SARSAAgent(n_obs, env.action_size, config)
    else:
        agent = QLearningAgent(n_obs, env.action_size, config)

    metrics = TrainingMetrics()
    episode_log: list[dict] = []
    replay_episodes: list[dict] = []
    goal_debug: list[dict] = []

    for episode in range(episodes):
        ep_t0 = time.perf_counter()
        state = env.reset(seed=episode)
        if exploring_starts:
            state = env.randomize_start()
        total_reward = 0.0
        exploratory = 0
        trajectory = [env.agent_pos]
        enemy_trajectory = [env._enemy_pos()]
        done = False

        if algorithm == "sarsa":
            action = agent.select_action(state, env=env)
            while not done:
                greedy = int(np.argmax(agent.q_table[state]))
                if action != greedy:
                    exploratory += 1
                prev_pos = env.agent_pos
                result = env.step(action)
                next_state = result.observation
                raw_r = float(result.reward)
                total_reward += raw_r
                trajectory.append(env.agent_pos)
                enemy_trajectory.append(env._enemy_pos())
                train_r = (
                    env.shaped_reward(raw_r, prev_pos, env.agent_pos, config.gamma)
                    if potential_shaping
                    else raw_r
                )
                # Terminal transitions have no next action and no bootstrap term.
                next_action = None if result.done else agent.select_action(next_state, env=env)
                log_this = (
                    debug_goal_transitions
                    and bool(result.info.get("success"))
                    and len(goal_debug) < GOAL_DEBUG_LIMIT
                )
                q_before = float(agent.q_table[state, action]) if log_this else 0.0
                agent.update(state, action, train_r, next_state, next_action, result.done)
                if log_this:
                    td_target = agent.td_target(train_r, next_state, next_action, result.done)
                    record = {
                        "episode": episode + 1,
                        "state": list(prev_pos),
                        "action": ACTION_NAMES[action],
                        "next_state": list(env.agent_pos),
                        "base_step_reward": -float(env.config.step_penalty),
                        "terminal_reward": float(env.config.goal_bonus),
                        "final_reward": raw_r,
                        "train_reward": float(train_r),
                        "done": True,
                        "bootstrap": 0.0,
                        "td_target": float(td_target),
                        "td_error": float(td_target - q_before),
                        "q_before": q_before,
                        "q_after": float(agent.q_table[state, action]),
                    }
                    goal_debug.append(record)
                    logger.debug("goal transition: %s", record)
                state, action = next_state, next_action
                done = result.done
        else:
            while not done:
                action = agent.select_action(state, env=env)
                greedy = int(np.argmax(agent.q_table[state]))
                if action != greedy:
                    exploratory += 1
                prev_pos = env.agent_pos
                result = env.step(action)
                raw_r = float(result.reward)
                total_reward += raw_r
                trajectory.append(env.agent_pos)
                enemy_trajectory.append(env._enemy_pos())
                train_r = (
                    env.shaped_reward(raw_r, prev_pos, env.agent_pos, config.gamma)
                    if potential_shaping
                    else raw_r
                )
                agent.update(state, action, train_r, result.observation, result.done)
                state = result.observation
                done = result.done

        agent.decay_epsilon()
        ep_ms = (time.perf_counter() - ep_t0) * 1000.0
        success = bool(result.info.get("success", False))
        metrics.record(
            total_reward,
            env.steps,
            success,
            agent.epsilon,
            exploratory_steps=exploratory,
            episode_time_ms=ep_ms,
        )
        episode_log.append(
            {
                "episode": episode + 1,
                "reward": total_reward,
                "steps": env.steps,
                "success": success,
                "trajectory": [list(p) for p in trajectory],
                "enemy_trajectory": [
                    list(p) if p is not None else None for p in enemy_trajectory
                ],
            }
        )
        # Keep a few labeled stage samples for older UI paths / FA compatibility
        if episode in {0, max(0, episodes // 3 - 1), max(0, (2 * episodes) // 3 - 1), episodes - 1}:
            frac = episode / max(1, episodes - 1)
            stage = "early" if frac < 0.34 else ("mid" if frac < 0.67 else "late")
            replay_episodes.append(
                {
                    "episode": episode + 1,
                    "stage": stage,
                    "label": f"{stage.upper()} · ep {episode + 1}",
                    "trajectory": trajectory,
                    "enemy_trajectory": enemy_trajectory,
                    "reward": total_reward,
                    "steps": env.steps,
                    "success": success,
                }
            )
        if progress_callback:
            progress_callback(episode + 1, metrics)

    policy = agent.greedy_policy(env)
    greedy_rollout = env.apply_policy(policy, seed=0, q_table=agent.q_table)
    greedy_rollout = {
        **greedy_rollout,
        "trajectory": [list(p) for p in greedy_rollout["trajectory"]],
        "enemy_trajectory": [
            list(p) if p is not None else None
            for p in greedy_rollout.get("enemy_trajectory", [])
        ],
    }

    payload = {
        "q_table": agent.q_table.tolist(),
        "policy": policy.tolist(),
        "metrics": metrics.to_dict(),
        "episode_log": episode_log,
        "replay_episodes": replay_episodes,
        "greedy_rollout": greedy_rollout,
        "config": config.__dict__,
        "algorithm": algorithm,
        "potential_shaping": potential_shaping,
        "exploring_starts": exploring_starts,
        "goal_debug": goal_debug,
        "env": {
            "slippery_prob": env.config.slippery_prob,
            "step_penalty": env.config.step_penalty,
            "goal_bonus": env.config.goal_bonus,
            "trap_penalty": env.config.trap_penalty,
            "max_steps": env.config.max_steps,
            "exclusive_terminal_reward": env.config.exclusive_terminal_reward,
        },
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
    # Compact dims: obstacle features are normalized into [-1,1] / [0,1]
    # (raw ±10m offsets explode the tile-coding table and prevent learning).
    dims = [(0, 10), (0, 10), (-1, 1), (-1, 1)]
    if obs_dim == 7:
        dims.extend([(-1, 1), (-1, 1), (0, 1)])
    agent = LinearFAQLearner(env.action_size, dims, config)
    agent.rng = np.random.default_rng(0)
    metrics = TrainingMetrics()
    replay_episodes: list[dict] = []
    stage_rollouts: list[dict] = []
    traj_stride = 5  # keep replays light

    def _thin(traj: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if len(traj) <= 2:
            return traj
        out = traj[::traj_stride]
        if out[-1] != traj[-1]:
            out.append(traj[-1])
        return out

    # Fast path works for Room 4 and Room 5 (ObstacleEnv overrides _apply_action).
    use_fast = True

    def greedy_rollout(seed: int = 0) -> dict:
        state = env.reset(seed=seed)
        trajectory = [(float(state[0]), float(state[1]))]
        obstacles = (
            env.obstacle_snapshot() if isinstance(env, ObstacleEnv) else []
        )
        vision = (
            float(env.obstacle_config.vision_range)
            if isinstance(env, ObstacleEnv)
            else None
        )
        total_reward = 0.0
        done = False
        success = False
        while not done:
            idx = agent.encoder.encode_indices(state)
            action = agent.select_action_from_indices(idx, greedy=True)
            raw_r, done, success = env._apply_action(action)
            next_state = env._observation().copy()
            total_reward += float(raw_r)
            trajectory.append((float(env.x), float(env.y)))
            state = next_state
        return {
            "trajectory": _thin(trajectory),
            "reward": total_reward,
            "steps": env.steps,
            "success": success,
            "obstacles": obstacles,
            "vision_range": vision,
        }

    early_ep = 0
    mid_ep = max(0, episodes // 2 - 1)
    late_ep = episodes - 1
    stage_at = {early_ep: "early", mid_ep: "mid", late_ep: "late"}
    record_early_train = True
    progress_every = max(1, episodes // 20)
    is_room5 = isinstance(env, ObstacleEnv)
    best_score = float("-inf")
    best_weights: np.ndarray | None = None
    best_rollout: dict | None = None
    checkpoint_every = max(1, episodes // 10) if is_room5 else None

    def _rollout_score(g: dict) -> float:
        # Prefer successful escapes; among them prefer higher reward / fewer steps.
        return (1000.0 if g.get("success") else 0.0) + float(g.get("reward", 0.0))

    def _maybe_checkpoint(g: dict) -> None:
        nonlocal best_score, best_weights, best_rollout
        score = _rollout_score(g)
        if score > best_score:
            best_score = score
            best_weights = np.array(agent.weights, copy=True)
            best_rollout = g

    for episode in range(episodes):
        state = env.reset(seed=episode)
        total_reward = 0.0
        keep_traj = record_early_train and episode == early_ep
        episode_obstacles = (
            env.obstacle_snapshot() if is_room5 else []
        )
        episode_vision = (
            float(env.obstacle_config.vision_range) if is_room5 else None
        )
        trajectory = [(float(state[0]), float(state[1]))] if keep_traj else []
        done = False
        success = False
        state_idx = agent.encoder.encode_indices(state)

        while not done:
            action = agent.select_action_from_indices(state_idx)
            prev_xy = (float(env.x), float(env.y))
            raw_r, done, success = env._apply_action(action)
            next_state = env._observation().copy()
            next_xy = (float(env.x), float(env.y))
            total_reward += raw_r
            if keep_traj:
                trajectory.append(next_xy)
            next_idx = agent.encoder.encode_indices(next_state)
            train_r = env.shaped_reward(raw_r, prev_xy, next_xy, config.gamma)
            agent.update(
                state,
                action,
                train_r,
                next_state,
                done,
                state_indices=state_idx,
                next_indices=next_idx,
            )
            state = next_state
            state_idx = next_idx

        agent.decay_epsilon()
        metrics.record(total_reward, env.steps, success, agent.epsilon)

        if episode in stage_at:
            stage = stage_at[episode]
            greedy = greedy_rollout(seed=0)
            if is_room5:
                _maybe_checkpoint(greedy)
            stage_rollouts.append(
                {
                    "episode": episode + 1,
                    "stage": stage,
                    "label": f"{stage.upper()} · greedy after ep {episode + 1}",
                    "trajectory": greedy["trajectory"],
                    "reward": greedy["reward"],
                    "steps": greedy["steps"],
                    "success": greedy["success"],
                    "kind": "greedy",
                    "obstacles": greedy.get("obstacles", []),
                    "vision_range": greedy.get("vision_range"),
                }
            )
            if stage == "early" and keep_traj:
                replay_episodes.append(
                    {
                        "episode": episode + 1,
                        "stage": "early",
                        "label": f"EARLY · training ep {episode + 1} (ε-greedy)",
                        "trajectory": _thin(trajectory),
                        "reward": total_reward,
                        "steps": env.steps,
                        "success": success,
                        "kind": "training",
                        "obstacles": episode_obstacles,
                        "vision_range": episode_vision,
                    }
                )
        elif checkpoint_every and episode % checkpoint_every == 0:
            _maybe_checkpoint(greedy_rollout(seed=0))

        if progress_callback and (episode % progress_every == 0 or episode == episodes - 1):
            progress_callback(episode + 1, metrics)

    # Room 5: restore the best greedy policy seen in training (late updates can overwrite).
    if is_room5 and best_weights is not None:
        agent.weights = best_weights
        final_greedy = best_rollout if best_rollout is not None else greedy_rollout(seed=0)
        # Refresh LATE stage so the UI shows a successful policy when we found one.
        for item in stage_rollouts:
            if item.get("stage") == "late":
                item["trajectory"] = final_greedy["trajectory"]
                item["reward"] = final_greedy["reward"]
                item["steps"] = final_greedy["steps"]
                item["success"] = final_greedy["success"]
                item["obstacles"] = final_greedy.get("obstacles", [])
                item["vision_range"] = final_greedy.get("vision_range")
                item["label"] = "LATE · best greedy policy"
                break
    else:
        final_greedy = greedy_rollout(seed=0)

    by_stage = {item["stage"]: item for item in stage_rollouts}
    ordered_stages = [by_stage[s] for s in ("early", "mid", "late") if s in by_stage]

    payload = {
        "weights": agent.weights,
        "metrics": metrics.to_dict(),
        "replay_episodes": replay_episodes + ordered_stages,
        "stage_rollouts": ordered_stages,
        "greedy_rollout": {
            **final_greedy,
            "trajectory": [list(p) for p in final_greedy["trajectory"]],
            "obstacles": [list(o) for o in final_greedy.get("obstacles", [])],
        },
        "config": config.__dict__,
    }
    if isinstance(env, ObstacleEnv):
        payload["vision_range"] = float(env.obstacle_config.vision_range)
        payload["obstacle_width"] = float(env.obstacle_config.obstacle_width)
    room_name = "room5" if isinstance(env, ObstacleEnv) else "room4"
    for item in payload["replay_episodes"]:
        item["trajectory"] = [list(p) for p in item["trajectory"]]
        if item.get("obstacles"):
            item["obstacles"] = [list(o) for o in item["obstacles"]]
    for item in payload["stage_rollouts"]:
        item["trajectory"] = [list(p) for p in item["trajectory"]]
        if item.get("obstacles"):
            item["obstacles"] = [list(o) for o in item["obstacles"]]
    # Persist compactly: NPZ weights + JSON metadata (avoid huge nested-list JSON)
    disk = {k: v for k, v in payload.items() if k != "weights"}
    save_json(ASSETS_DIR / f"{room_name}_training.json", disk)
    np.savez_compressed(ASSETS_DIR / f"{room_name}_weights.npz", weights=agent.weights)
    return payload


def evaluate_random_room(
    env: ObstacleEnv,
    weights: np.ndarray,
    episodes: int = 10,
    fa_config: FAConfig | dict | None = None,
    traj_stride: int = 5,
) -> dict:
    """Evaluate a trained FA policy on freshly sampled obstacle layouts.

    Returns aggregate stats plus per-episode trajectories for visual replay.
    """
    if isinstance(fa_config, dict):
        cfg = FAConfig(**{k: fa_config[k] for k in FAConfig.__dataclass_fields__ if k in fa_config})
    elif isinstance(fa_config, FAConfig):
        cfg = fa_config
    else:
        cfg = FAConfig()
    dims = [(0, 10), (0, 10), (-1, 1), (-1, 1), (-1, 1), (-1, 1), (0, 1)]
    agent = LinearFAQLearner(env.action_size, dims, cfg)
    weight_arr = np.array(weights, dtype=float)
    if weight_arr.shape != agent.weights.shape:
        raise ValueError(
            f"Weight shape {weight_arr.shape} does not match expected {agent.weights.shape} "
            f"for FAConfig={cfg}. Re-train Room 5 after changing tilings/tile width."
        )
    agent.weights = weight_arr

    def _thin(traj: list[tuple[float, float]]) -> list[tuple[float, float]]:
        if len(traj) <= 2:
            return traj
        out = traj[:: max(1, traj_stride)]
        if out[-1] != traj[-1]:
            out.append(traj[-1])
        return out

    successes = 0
    rewards: list[float] = []
    rollouts: list[dict] = []
    vision = float(env.obstacle_config.vision_range)

    for episode in range(episodes):
        seed = 1000 + episode
        state = env.reset(seed=seed)
        obstacles = env.obstacle_snapshot()
        trajectory = [(float(state[0]), float(state[1]))]
        total_reward = 0.0
        done = False
        success = False
        while not done:
            action = agent.select_action(state, greedy=True)
            result = env.step(action)
            total_reward += float(result.reward)
            trajectory.append((float(env.x), float(env.y)))
            state = result.observation
            done = result.done
            success = bool(result.info.get("success", False))
        rewards.append(total_reward)
        successes += int(success)
        thin = _thin(trajectory)
        rollouts.append(
            {
                "episode": episode + 1,
                "seed": seed,
                "label": (
                    f"Room {episode + 1} · "
                    f"{'success' if success else 'fail'} · "
                    f"{env.steps} steps"
                ),
                "trajectory": [list(p) for p in thin],
                "obstacles": [list(o) for o in obstacles],
                "vision_range": vision,
                "reward": total_reward,
                "steps": int(env.steps),
                "success": success,
            }
        )

    return {
        "success_rate": successes / episodes,
        "avg_reward": float(np.mean(rewards)),
        "rewards": rewards,
        "rollouts": rollouts,
        "episodes": episodes,
    }

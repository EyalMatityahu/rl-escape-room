from __future__ import annotations

import numpy as np


def _greedy_policy_from_values(transitions, values: np.ndarray, gamma: float) -> np.ndarray:
    n_states = len(transitions)
    n_actions = len(transitions[0])
    policy = np.zeros(n_states, dtype=int)
    for s in range(n_states):
        q_sa = np.zeros(n_actions, dtype=float)
        for a in range(n_actions):
            for prob, next_s, reward, done in transitions[s][a]:
                q_sa[a] += prob * (reward + (0 if done else gamma * values[next_s]))
        policy[s] = int(np.argmax(q_sa))
    return policy


def evaluate_policy(policy: np.ndarray, transitions, gamma: float) -> np.ndarray:
    n_states = len(transitions)
    values = np.zeros(n_states, dtype=float)
    for _ in range(1000):
        delta = 0.0
        for s in range(n_states):
            action = int(policy[s])
            v = 0.0
            for prob, next_s, reward, done in transitions[s][action]:
                v += prob * (reward + (0 if done else gamma * values[next_s]))
            delta = max(delta, abs(v - values[s]))
            values[s] = v
        if delta < 1e-8:
            break
    return values


def policy_iteration(
    transitions,
    gamma: float = 0.99,
    theta: float = 1e-8,
    max_iterations: int = 1000,
) -> tuple[np.ndarray, np.ndarray, list[dict], list[dict]]:
    n_states = len(transitions)
    n_actions = len(transitions[0])
    policy = np.zeros(n_states, dtype=int)
    values = np.zeros(n_states, dtype=float)
    history: list[dict] = []
    stage_snapshots: list[dict] = []

    for iteration in range(max_iterations):
        while True:
            delta = 0.0
            for s in range(n_states):
                v = 0.0
                action = int(policy[s])
                for prob, next_s, reward, done in transitions[s][action]:
                    v += prob * (reward + (0 if done else gamma * values[next_s]))
                delta = max(delta, abs(v - values[s]))
                values[s] = v
            if delta < theta:
                break

        policy_stable = True
        for s in range(n_states):
            q_sa = np.zeros(n_actions, dtype=float)
            for a in range(n_actions):
                for prob, next_s, reward, done in transitions[s][a]:
                    q_sa[a] += prob * (reward + (0 if done else gamma * values[next_s]))
            best_action = int(np.argmax(q_sa))
            if best_action != policy[s]:
                policy_stable = False
                policy[s] = best_action

        it = iteration + 1
        history.append({"iteration": it, "value_mean": float(values.mean())})
        # Save EVERY outer iteration so Explore mode can show the full path
        stage_snapshots.append(
            {
                "iteration": it,
                "label": f"Iteration {it}" + (" (final)" if policy_stable else ""),
                "policy": policy.copy().tolist(),
                "values": values.copy().tolist(),
            }
        )
        if policy_stable:
            break

    return policy, values, history, stage_snapshots


def value_iteration(
    transitions,
    gamma: float = 0.99,
    theta: float = 1e-8,
    max_iterations: int = 1000,
) -> tuple[np.ndarray, np.ndarray, list[dict], list[dict]]:
    n_states = len(transitions)
    n_actions = len(transitions[0])
    values = np.zeros(n_states, dtype=float)
    history: list[dict] = []
    stage_snapshots: list[dict] = []

    for iteration in range(max_iterations):
        delta = 0.0
        for s in range(n_states):
            q_sa = np.zeros(n_actions, dtype=float)
            for a in range(n_actions):
                for prob, next_s, reward, done in transitions[s][a]:
                    q_sa[a] += prob * (reward + (0 if done else gamma * values[next_s]))
            best = float(np.max(q_sa))
            delta = max(delta, abs(best - values[s]))
            values[s] = best

        it = iteration + 1
        history.append({"iteration": it, "value_mean": float(values.mean())})
        done_iter = delta < theta
        policy_now = _greedy_policy_from_values(transitions, values, gamma)
        stage_snapshots.append(
            {
                "iteration": it,
                "label": f"Iteration {it}" + (" (final)" if done_iter else ""),
                "policy": policy_now.tolist(),
                "values": values.copy().tolist(),
            }
        )
        if done_iter:
            break

    policy = _greedy_policy_from_values(transitions, values, gamma)
    return policy, values, history, stage_snapshots

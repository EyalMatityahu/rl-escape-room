from __future__ import annotations

import numpy as np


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
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    n_states = len(transitions)
    n_actions = len(transitions[0])
    policy = np.zeros(n_states, dtype=int)
    values = np.zeros(n_states, dtype=float)
    history: list[dict] = []

    for iteration in range(max_iterations):
        # Policy evaluation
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

        history.append({"iteration": iteration + 1, "value_mean": float(values.mean())})
        if policy_stable:
            break

    return policy, values, history


def value_iteration(
    transitions,
    gamma: float = 0.99,
    theta: float = 1e-8,
    max_iterations: int = 1000,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    n_states = len(transitions)
    n_actions = len(transitions[0])
    values = np.zeros(n_states, dtype=float)
    history: list[dict] = []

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
        history.append({"iteration": iteration + 1, "value_mean": float(values.mean())})
        if delta < theta:
            break

    policy = np.zeros(n_states, dtype=int)
    for s in range(n_states):
        q_sa = np.zeros(n_actions, dtype=float)
        for a in range(n_actions):
            for prob, next_s, reward, done in transitions[s][a]:
                q_sa[a] += prob * (reward + (0 if done else gamma * values[next_s]))
        policy[s] = int(np.argmax(q_sa))

    return policy, values, history

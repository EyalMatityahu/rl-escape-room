from __future__ import annotations

import numpy as np


def _action_q_values(transitions_s, values: np.ndarray, gamma: float) -> np.ndarray:
    n_actions = len(transitions_s)
    q_sa = np.zeros(n_actions, dtype=float)
    for a in range(n_actions):
        for prob, next_s, reward, done in transitions_s[a]:
            q_sa[a] += prob * (reward + (0 if done else gamma * values[next_s]))
    return q_sa


def _greedy_action(transitions_s, values: np.ndarray, gamma: float, state_idx: int) -> int:
    """Pick greedy action; on ties prefer moves that leave the state (not wall/edge bumps)."""
    q_sa = _action_q_values(transitions_s, values, gamma)
    best = float(np.max(q_sa))
    candidates = [a for a, q in enumerate(q_sa) if q >= best - 1e-12]
    if len(candidates) == 1:
        return candidates[0]

    def leave_prob(action: int) -> float:
        return float(sum(p for p, next_s, _r, _d in transitions_s[action] if next_s != state_idx))

    # Higher leave probability first; then smaller action index for stability
    candidates.sort(key=lambda a: (-leave_prob(a), a))
    return int(candidates[0])


def _greedy_policy_from_values(transitions, values: np.ndarray, gamma: float) -> np.ndarray:
    n_states = len(transitions)
    policy = np.zeros(n_states, dtype=int)
    for s in range(n_states):
        policy[s] = _greedy_action(transitions[s], values, gamma, s)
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
) -> tuple[np.ndarray, np.ndarray, list[dict], list[dict], dict]:
    n_states = len(transitions)
    # Start from a greedy policy (tie-break prefers real moves) so early
    # iteration rollouts are walks — not "UP into the wall forever".
    values = np.zeros(n_states, dtype=float)
    policy = _greedy_policy_from_values(transitions, values, gamma)
    history: list[dict] = []
    stage_snapshots: list[dict] = []
    converged = False
    final_delta = float("inf")

    for iteration in range(max_iterations):
        # Snapshot the policy that is about to be evaluated (keeps V and π aligned)
        evaluated_policy = policy.copy()
        evaluation_sweeps = 0

        while True:
            evaluation_sweeps += 1
            delta = 0.0
            for s in range(n_states):
                v = 0.0
                action = int(evaluated_policy[s])
                for prob, next_s, reward, done in transitions[s][action]:
                    v += prob * (reward + (0 if done else gamma * values[next_s]))
                delta = max(delta, abs(v - values[s]))
                values[s] = v
            if delta < theta:
                break
            if evaluation_sweeps >= 10_000:
                break

        final_delta = float(delta)
        it = iteration + 1

        # Save AFTER evaluation, BEFORE improvement — values match this policy
        stage_snapshots.append(
            {
                "iteration": it,
                "label": f"Iteration {it}",
                "policy": evaluated_policy.tolist(),
                "values": values.copy().tolist(),
            }
        )

        # Policy improvement toward next iteration
        policy_changes = 0
        policy_stable = True
        for s in range(n_states):
            best_action = _greedy_action(transitions[s], values, gamma, s)
            if best_action != evaluated_policy[s]:
                policy_stable = False
                policy_changes += 1
            policy[s] = best_action

        history.append(
            {
                "iteration": it,
                "value_mean": float(values.mean()),
                "delta": final_delta,
                "policy_changes": policy_changes,
                "evaluation_sweeps": evaluation_sweeps,
                "policy_stable": policy_stable,
            }
        )

        if policy_stable:
            converged = True
            stage_snapshots[-1]["label"] = f"Iteration {it} (final)"
            break

    meta = {
        "converged": converged,
        "stop_reason": "policy_stable" if converged else "max_iterations",
        "iterations_run": len(history),
        "final_delta": final_delta if history else None,
        "theta": theta,
        "method": "policy_iteration",
    }
    return policy, values, history, stage_snapshots, meta


def value_iteration(
    transitions,
    gamma: float = 0.99,
    theta: float = 1e-8,
    max_iterations: int = 1000,
) -> tuple[np.ndarray, np.ndarray, list[dict], list[dict], dict]:
    """Synchronous (Jacobi) value iteration — class / Benny style.

    Each outer iteration computes a full new V' from the previous V only, so
    after iteration 1 only states that can reach a terminal reward in one step
    become nonzero; the value wave then spreads one ring per iteration.
    """
    n_states = len(transitions)
    values = np.zeros(n_states, dtype=float)
    history: list[dict] = []
    stage_snapshots: list[dict] = []
    converged = False
    final_delta = float("inf")

    for iteration in range(max_iterations):
        new_values = np.zeros(n_states, dtype=float)
        delta = 0.0
        for s in range(n_states):
            # Backup uses the previous iteration's values only (not in-place).
            q_sa = _action_q_values(transitions[s], values, gamma)
            best = float(np.max(q_sa))
            new_values[s] = best
            delta = max(delta, abs(best - values[s]))
        values = new_values

        final_delta = float(delta)
        it = iteration + 1
        done_iter = delta < theta
        policy_now = _greedy_policy_from_values(transitions, values, gamma)

        history.append(
            {
                "iteration": it,
                "value_mean": float(values.mean()),
                "delta": final_delta,
            }
        )
        stage_snapshots.append(
            {
                "iteration": it,
                "label": f"Iteration {it}" + (" (final)" if done_iter else ""),
                "policy": policy_now.tolist(),
                "values": values.copy().tolist(),
            }
        )
        if done_iter:
            converged = True
            break

    policy = _greedy_policy_from_values(transitions, values, gamma)
    meta = {
        "converged": converged,
        "stop_reason": "theta_reached" if converged else "max_iterations",
        "iterations_run": len(history),
        "final_delta": final_delta if history else None,
        "theta": theta,
        "method": "value_iteration",
    }
    return policy, values, history, stage_snapshots, meta

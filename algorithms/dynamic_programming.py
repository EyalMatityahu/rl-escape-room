from __future__ import annotations

import numpy as np


def _action_q_values(transitions_s, values: np.ndarray, gamma: float) -> np.ndarray:
    n_actions = len(transitions_s)
    q_sa = np.zeros(n_actions, dtype=float)
    for a in range(n_actions):
        for prob, next_s, reward, done in transitions_s[a]:
            q_sa[a] += prob * (reward + (0.0 if done else gamma * values[next_s]))
    return q_sa


def _is_terminal_state(transitions_s, state_idx: int) -> bool:
    """True if the state is absorbing (self-loop with done=True on every outcome)."""
    if not transitions_s:
        return False
    for outcomes in transitions_s:
        if not outcomes:
            return False
        for _prob, next_s, _reward, done in outcomes:
            if (not done) or next_s != state_idx:
                return False
    return True


def _greedy_action(transitions_s, values: np.ndarray, gamma: float, state_idx: int) -> int:
    """Pick greedy action; on ties prefer moves that leave the state (not wall/edge bumps)."""
    q_sa = _action_q_values(transitions_s, values, gamma)
    best = float(np.max(q_sa))
    candidates = [a for a, q in enumerate(q_sa) if q >= best - 1e-12]
    if len(candidates) == 1:
        return candidates[0]

    def leave_prob(action: int) -> float:
        return float(sum(p for p, next_s, _r, _d in transitions_s[action] if next_s != state_idx))

    candidates.sort(key=lambda a: (-leave_prob(a), a))
    return int(candidates[0])


def _greedy_policy_from_values(transitions, values: np.ndarray, gamma: float) -> np.ndarray:
    n_states = len(transitions)
    policy = np.zeros(n_states, dtype=int)
    for s in range(n_states):
        if _is_terminal_state(transitions[s], s):
            continue
        policy[s] = _greedy_action(transitions[s], values, gamma, s)
    return policy


def _policy_backup_value(
    transitions_s,
    action: int,
    values: np.ndarray,
    gamma: float,
) -> float:
    """Expected return for a *fixed* action under V (no max over actions)."""
    v = 0.0
    for prob, next_s, reward, done in transitions_s[action]:
        v += prob * (reward + (0.0 if done else gamma * values[next_s]))
    return v


def evaluate_policy(
    policy: np.ndarray,
    transitions,
    gamma: float,
    theta: float = 1e-8,
    max_sweeps: int = 10_000,
) -> np.ndarray:
    """Synchronous policy evaluation for a fixed policy π (Jacobi / textbook)."""
    n_states = len(transitions)
    values = np.zeros(n_states, dtype=float)
    terminals = [_is_terminal_state(transitions[s], s) for s in range(n_states)]

    for _ in range(max_sweeps):
        v_old = values.copy()
        v_new = v_old.copy()
        delta = 0.0
        for s in range(n_states):
            if terminals[s]:
                v_new[s] = 0.0
                continue
            action = int(policy[s])
            v = _policy_backup_value(transitions[s], action, v_old, gamma)
            v_new[s] = v
            delta = max(delta, abs(v - v_old[s]))
        values = v_new
        if delta < theta:
            break
    return values


def policy_iteration(
    transitions,
    gamma: float = 0.99,
    theta: float = 1e-8,
    max_iterations: int = 1000,
) -> tuple[np.ndarray, np.ndarray, list[dict], list[dict], dict]:
    """Textbook Policy Iteration with synchronous policy evaluation.

    One *Policy Iteration* = full PE until δ < θ, then one improvement step.
    """
    n_states = len(transitions)
    n_actions = len(transitions[0]) if n_states else 0
    terminals = [_is_terminal_state(transitions[s], s) for s in range(n_states)]

    values = np.zeros(n_states, dtype=float)
    # Valid initial policy (uniform random); fixed during each PE phase.
    rng = np.random.default_rng(0)
    policy = np.zeros(n_states, dtype=int)
    for s in range(n_states):
        if not terminals[s]:
            policy[s] = int(rng.integers(0, n_actions))

    history: list[dict] = []
    stage_snapshots: list[dict] = []
    converged = False
    final_delta = float("inf")

    for iteration in range(max_iterations):
        pi_num = iteration + 1
        evaluated_policy = policy.copy()
        evaluation_sweeps = 0

        # --- Policy Evaluation (fixed π, synchronous sweeps) ---
        while True:
            evaluation_sweeps += 1
            v_old = values.copy()
            v_new = v_old.copy()
            delta = 0.0
            for s in range(n_states):
                if terminals[s]:
                    v_new[s] = 0.0
                    continue
                action = int(evaluated_policy[s])
                v = _policy_backup_value(transitions[s], action, v_old, gamma)
                v_new[s] = v
                delta = max(delta, abs(v - v_old[s]))
            values = v_new
            final_delta = float(delta)

            stage_snapshots.append(
                {
                    "kind": "evaluation_sweep",
                    "policy_iteration": pi_num,
                    "sweep": evaluation_sweeps,
                    "iteration": pi_num,
                    "label": f"Iteration {pi_num}.{evaluation_sweeps}",
                    "policy": evaluated_policy.copy().tolist(),
                    "values": values.copy().tolist(),
                    "delta": final_delta,
                    "policy_changes": 0,
                    "policy_stable": False,
                }
            )

            if delta < theta or evaluation_sweeps >= 10_000:
                break

        # --- Policy Improvement (argmax over actions using converged V) ---
        policy_before = evaluated_policy.copy()
        policy_changes = 0
        policy_stable = True
        for s in range(n_states):
            if terminals[s]:
                continue
            best_action = _greedy_action(transitions[s], values, gamma, s)
            if best_action != policy_before[s]:
                policy_stable = False
                policy_changes += 1
            policy[s] = best_action

        # Kept for tests / history; explorer shows evaluation sweeps only.
        improve_label = f"Iteration {pi_num} (policy update)"
        if policy_stable:
            improve_label = f"Iteration {pi_num} (final)"

        stage_snapshots.append(
            {
                "kind": "improvement",
                "policy_iteration": pi_num,
                "sweep": evaluation_sweeps,
                "iteration": pi_num,
                "label": improve_label,
                "policy": policy.copy().tolist(),
                "policy_before": policy_before.copy().tolist(),
                "values": values.copy().tolist(),
                "delta": final_delta,
                "policy_changes": policy_changes,
                "policy_stable": policy_stable,
            }
        )

        history.append(
            {
                "iteration": pi_num,
                "value_mean": float(values.mean()),
                "delta": final_delta,
                "policy_changes": policy_changes,
                "evaluation_sweeps": evaluation_sweeps,
                "policy_stable": policy_stable,
            }
        )

        if policy_stable:
            converged = True
            break

    meta = {
        "converged": converged,
        "stop_reason": "policy_stable" if converged else "max_iterations",
        "iterations_run": len(history),
        "final_delta": final_delta if history else None,
        "theta": theta,
        "method": "policy_iteration",
    }
    return policy.copy(), values.copy(), history, stage_snapshots, meta


def value_iteration(
    transitions,
    gamma: float = 0.99,
    theta: float = 1e-8,
    max_iterations: int = 1000,
) -> tuple[np.ndarray, np.ndarray, list[dict], list[dict], dict]:
    """Synchronous (Jacobi) value iteration — optional alternate DP method.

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
            if _is_terminal_state(transitions[s], s):
                new_values[s] = 0.0
                continue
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
                "kind": "value_iteration",
                "iteration": it,
                "label": f"Iteration {it}" + (" (final)" if done_iter else ""),
                "policy": policy_now.copy().tolist(),
                "values": values.copy().tolist(),
                "delta": final_delta,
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
    return policy.copy(), values.copy(), history, stage_snapshots, meta

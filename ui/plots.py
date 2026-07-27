from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from training.metrics import TrainingMetrics


def _rolling_mean(values: list[float], window: int = 20) -> list[float]:
    if not values:
        return []
    out: list[float] = []
    for i in range(len(values)):
        lo = max(0, i + 1 - window)
        chunk = values[lo : i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def _style_axes(fig: go.Figure, row: int, col: int, x_title: str, y_title: str) -> None:
    fig.update_xaxes(title_text=x_title, row=row, col=col, showgrid=True, gridcolor="rgba(128,128,128,0.25)")
    fig.update_yaxes(title_text=y_title, row=row, col=col, showgrid=True, gridcolor="rgba(128,128,128,0.25)")


def plot_training_progress(metrics: TrainingMetrics, algo_name: str = "SARSA") -> go.Figure:
    """Benny-style: Reward per Episode + Episode Length."""
    n = len(metrics.episode_rewards)
    episodes = list(range(1, n + 1))

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Reward per Episode", "Episode Length"),
    )

    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=metrics.episode_rewards,
            mode="lines",
            line=dict(width=1, color="rgba(70,130,220,0.25)"),
            name="Reward (raw)",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=_rolling_mean(metrics.episode_rewards),
            mode="lines",
            line=dict(width=2.5, color="#3b82f6"),
            name="Reward (avg)",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=metrics.episode_steps,
            mode="lines",
            line=dict(width=1, color="rgba(220,70,70,0.25)"),
            name="Steps (raw)",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=_rolling_mean([float(v) for v in metrics.episode_steps]),
            mode="lines",
            line=dict(width=2.5, color="#ef4444"),
            name="Steps (avg)",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    _style_axes(fig, 1, 1, "Episode", "Total Reward")
    _style_axes(fig, 1, 2, "Episode", "Steps")
    fig.update_layout(
        height=360,
        title_text=f"{algo_name} — Training Progress",
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def plot_training_time(metrics: TrainingMetrics, algo_name: str = "SARSA") -> go.Figure:
    """Benny row 2: Time per Episode (ms) + Cumulative Training Time (s)."""
    times = metrics.episode_times_ms
    if not times:
        # Fallback so old saved runs still render something
        times = [0.0] * len(metrics.episode_rewards)
    episodes = list(range(1, len(times) + 1))
    cumulative_s = []
    total = 0.0
    for ms in times:
        total += ms / 1000.0
        cumulative_s.append(total)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Time per Episode (ms)", "Cumulative Training Time (s)"),
    )
    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=times,
            mode="lines",
            line=dict(width=1, color="rgba(140,90,200,0.3)"),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=_rolling_mean(times),
            mode="lines",
            line=dict(width=2.5, color="#7c3aed"),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=cumulative_s,
            mode="lines",
            fill="tozeroy",
            line=dict(width=2.5, color="#14b8a6"),
            fillcolor="rgba(20,184,166,0.15)",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    _style_axes(fig, 1, 1, "Episode", "Time (ms)")
    _style_axes(fig, 1, 2, "Episode", "Time (s)")
    fig.update_layout(
        height=340,
        title_text=f"{algo_name} — Training Time Analysis",
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def plot_epsilon_decay(metrics: TrainingMetrics, algo_name: str = "SARSA") -> go.Figure:
    """Benny row 3: Exploration Rate Decay (ε)."""
    eps = metrics.epsilon_history
    episodes = list(range(1, len(eps) + 1))
    fig = go.Figure()
    if eps:
        fig.add_trace(
            go.Scatter(
                x=episodes,
                y=eps,
                mode="lines",
                fill="tozeroy",
                line=dict(width=2.5, color="#f59e0b"),
                fillcolor="rgba(245,158,11,0.18)",
                name="ε",
            )
        )
    fig.update_layout(
        height=320,
        title_text=f"{algo_name} — Exploration Rate Decay",
        xaxis_title="Episode",
        yaxis_title="Epsilon (ε)",
        yaxis=dict(range=[0, 1.05], showgrid=True, gridcolor="rgba(128,128,128,0.25)"),
        xaxis=dict(showgrid=True, gridcolor="rgba(128,128,128,0.25)"),
        margin=dict(l=40, r=20, t=60, b=40),
        showlegend=False,
    )
    return fig


def plot_benny_learning_dashboard(metrics: TrainingMetrics, algo_name: str = "SARSA") -> list[go.Figure]:
    """Training Progress (2) + Training Time (2) + Epsilon decay (1)."""
    return [
        plot_training_progress(metrics, algo_name),
        plot_training_time(metrics, algo_name),
        plot_epsilon_decay(metrics, algo_name),
    ]


def plot_learning_curves(metrics: TrainingMetrics, title: str = "Learning Progress"):
    """Compatibility wrapper — Rooms 4/5 still call this. Prefer dashboard for tabular."""
    algo = "SARSA" if "SARSA" in title.upper() else ("Q-Learning" if "Q" in title.upper() else title)
    # Return the progress row only for old call sites that expect one figure.
    # Room 2/3 should call plot_benny_learning_dashboard instead.
    if metrics.episode_times_ms or metrics.exploratory_steps:
        return plot_training_progress(metrics, algo)
    episodes = list(range(1, len(metrics.episode_rewards) + 1))
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Episode Reward", "Steps to Termination", "Epsilon (exploration)"),
    )
    fig.add_trace(go.Scatter(x=episodes, y=metrics.episode_rewards, mode="lines", name="Reward"), row=1, col=1)
    fig.add_trace(go.Scatter(x=episodes, y=metrics.episode_steps, mode="lines", name="Steps"), row=1, col=2)
    if metrics.epsilon_history:
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(metrics.epsilon_history) + 1)),
                y=metrics.epsilon_history,
                mode="lines",
                name="Epsilon",
            ),
            row=1,
            col=3,
        )
    fig.update_xaxes(title_text="Episode", row=1, col=1)
    fig.update_yaxes(title_text="Total reward", row=1, col=1)
    fig.update_xaxes(title_text="Episode", row=1, col=2)
    fig.update_yaxes(title_text="Steps", row=1, col=2)
    fig.update_xaxes(title_text="Episode", row=1, col=3)
    fig.update_yaxes(title_text="ε (exploration)", row=1, col=3)
    fig.update_layout(height=380, title_text=title, showlegend=False)
    return fig


def plot_dp_history(
    history: list[dict],
    title: str = "Dynamic Programming Convergence",
    theta: float | None = None,
    converged_iteration: int | None = None,
):
    """Mean V(s) vs iteration — easy to see when values settle (convergence)."""
    del theta  # kept for call-site compatibility; not used on this chart
    if not history:
        fig = go.Figure()
        fig.update_layout(title=title)
        return fig

    iterations = [item["iteration"] for item in history]
    means = [item["value_mean"] for item in history]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=iterations, y=means, mode="lines+markers", name="Mean V"))

    stop_iter = converged_iteration if converged_iteration is not None else iterations[-1]
    fig.add_vline(
        x=stop_iter,
        line_dash="dash",
        line_color="red",
        annotation_text=f"converged @ iter {stop_iter}",
        annotation_position="top",
    )
    fig.update_layout(
        title=title,
        xaxis_title="Iteration",
        yaxis_title="Mean State Value V(s)",
        showlegend=False,
    )
    return fig

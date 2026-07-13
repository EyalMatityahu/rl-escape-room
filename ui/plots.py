from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from training.metrics import TrainingMetrics


def plot_learning_curves(metrics: TrainingMetrics, title: str = "Learning Progress"):
    episodes = list(range(1, len(metrics.episode_rewards) + 1))
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("Episode Reward", "Steps to Termination", "Success Rate", "Epsilon"),
    )
    fig.add_trace(go.Scatter(x=episodes, y=metrics.episode_rewards, mode="lines", name="Reward"), row=1, col=1)
    fig.add_trace(go.Scatter(x=episodes, y=metrics.episode_steps, mode="lines", name="Steps"), row=1, col=2)

    rolling = []
    window = 20
    for i in range(len(metrics.success_flags)):
        start = max(0, i - window + 1)
        chunk = metrics.success_flags[start : i + 1]
        rolling.append(sum(chunk) / len(chunk))
    fig.add_trace(go.Scatter(x=episodes, y=rolling, mode="lines", name="Success"), row=2, col=1)
    if metrics.epsilon_history:
        fig.add_trace(
            go.Scatter(x=list(range(1, len(metrics.epsilon_history) + 1)), y=metrics.epsilon_history, mode="lines", name="Epsilon"),
            row=2,
            col=2,
        )
    fig.update_layout(height=600, title_text=title, showlegend=False)
    return fig


def plot_dp_history(history: list[dict], title: str = "Dynamic Programming Convergence"):
    iterations = [item["iteration"] for item in history]
    values = [item["value_mean"] for item in history]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=iterations, y=values, mode="lines+markers", name="Mean Value"))
    fig.update_layout(title=title, xaxis_title="Iteration", yaxis_title="Mean State Value")
    return fig

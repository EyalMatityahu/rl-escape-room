from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StepResult:
    observation: Any
    reward: float
    done: bool
    info: dict = field(default_factory=dict)


class BaseEnv(ABC):
    """Minimal environment interface shared by all escape rooms."""

    @abstractmethod
    def reset(self, seed: int | None = None) -> Any:
        raise NotImplementedError

    @abstractmethod
    def step(self, action: int) -> StepResult:
        raise NotImplementedError

    @abstractmethod
    def render_array(self) -> Any:
        raise NotImplementedError

    @property
    @abstractmethod
    def action_size(self) -> int:
        raise NotImplementedError

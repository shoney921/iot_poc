from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Action(str, Enum):
    ON = "on"
    OFF = "off"
    UP = "up"
    DOWN = "down"
    SET = "set"

    @classmethod
    def from_str(cls, s: str) -> Action | None:
        try:
            return cls(s.lower())
        except ValueError:
            return None


@dataclass
class CommandResult:
    """Unified output from any engine."""

    device_id: str | None
    action: str | None
    params: dict = field(default_factory=dict)
    confidence: float = 0.0
    engine_name: str = ""
    latency_ms: float = 0.0

    @property
    def is_valid(self) -> bool:
        return self.device_id is not None and self.action is not None


@dataclass
class ExecutionResult:
    """Result of executing a command on a device."""

    success: bool
    device_id: str
    action: str
    params: dict = field(default_factory=dict)
    message: str = ""
    previous_state: dict = field(default_factory=dict)
    new_state: dict = field(default_factory=dict)

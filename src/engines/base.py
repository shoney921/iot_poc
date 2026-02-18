from __future__ import annotations

from abc import ABC, abstractmethod

from src.core.device_registry import DeviceRegistry
from src.core.models import CommandResult


class BaseEngine(ABC):
    """Abstract base class for all command parsing engines."""

    def __init__(self, registry: DeviceRegistry) -> None:
        self._registry = registry

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable engine name."""
        ...

    @abstractmethod
    def parse(self, text: str) -> CommandResult:
        """Parse user text into a device command.

        Args:
            text: Raw user text (from STT).

        Returns:
            CommandResult with device_id, action, params, confidence.
        """
        ...

    def initialize(self) -> None:
        """Optional initialization (model loading, index building, etc.)."""

    def shutdown(self) -> None:
        """Optional cleanup."""

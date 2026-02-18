"""Hybrid engine: Rule-Based first, Vector Similarity fallback."""

from __future__ import annotations

import logging

from src.core.device_registry import DeviceRegistry
from src.core.models import CommandResult
from src.engines.base import BaseEngine
from src.engines.rule_engine import RuleEngine
from src.engines.vector_engine import VectorEngine

logger = logging.getLogger(__name__)


class HybridEngine(BaseEngine):
    """Rule first → Vector fallback when confidence is low."""

    def __init__(
        self,
        registry: DeviceRegistry,
        rule_confidence_threshold: float = 0.5,
        vector_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        vector_threshold: float = 0.3,
    ) -> None:
        super().__init__(registry)
        self._threshold = rule_confidence_threshold
        self._rule = RuleEngine(registry)
        self._vector = VectorEngine(
            registry,
            model_name=vector_model_name,
            threshold=vector_threshold,
        )

    @property
    def name(self) -> str:
        return "Hybrid(Rule+Vector)"

    def initialize(self) -> None:
        self._rule.initialize()
        self._vector.initialize()

    def parse(self, text: str) -> CommandResult:
        # Try rule engine first
        rule_result = self._rule.parse(text)

        if rule_result.is_valid and rule_result.confidence >= self._threshold:
            rule_result.engine_name = f"{self.name}[Rule]"
            return rule_result

        # Fallback to vector
        logger.debug(
            "Rule confidence %.2f < %.2f, falling back to Vector",
            rule_result.confidence,
            self._threshold,
        )
        vector_result = self._vector.parse(text)
        vector_result.engine_name = f"{self.name}[Vector]"

        # If vector also fails, return the better result
        if not vector_result.is_valid:
            if rule_result.confidence > vector_result.confidence:
                rule_result.engine_name = f"{self.name}[Rule-low]"
                return rule_result
            return vector_result

        return vector_result

    def shutdown(self) -> None:
        self._rule.shutdown()
        self._vector.shutdown()

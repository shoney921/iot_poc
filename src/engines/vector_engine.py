"""Vector Similarity engine: embedding model + FAISS index for device matching."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from src.core.device_registry import Device, DeviceRegistry
from src.core.models import CommandResult
from src.engines.base import BaseEngine
from src.engines.rule_engine import ACTION_KEYWORDS, CONTEXT_HINTS
from src.utils.korean_tokenizer import KoreanTokenizer

logger = logging.getLogger(__name__)


class VectorEngine(BaseEngine):
    """Device matching via sentence embeddings + cosine similarity."""

    def __init__(
        self,
        registry: DeviceRegistry,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        threshold: float = 0.3,
    ) -> None:
        super().__init__(registry)
        self._model_name = model_name
        self._threshold = threshold
        self._tokenizer = KoreanTokenizer()
        self._model: Any = None
        self._index: Any = None
        self._device_list: list[Device] = []
        self._device_texts: list[str] = []

    @property
    def name(self) -> str:
        return "Vector-Similarity"

    def initialize(self) -> None:
        """Load embedding model and build FAISS index."""
        try:
            from sentence_transformers import SentenceTransformer
            import faiss
        except ImportError as e:
            raise ImportError(
                "Vector engine requires: pip install sentence-transformers faiss-cpu"
            ) from e

        logger.info("Loading embedding model: %s", self._model_name)
        self._model = SentenceTransformer(self._model_name)

        # Build device text corpus
        self._device_list = self._registry.list_devices()
        self._device_texts = []
        for device in self._device_list:
            # Create multiple text representations per device
            texts = [device.name, device.description]
            texts.extend(device.aliases)
            # Add location + type combos
            texts.append(f"{device.location} {device.device_type}")
            # Join all into a single rich representation
            self._device_texts.append(" ".join(texts))

        # Encode all device texts
        logger.info("Encoding %d device descriptions...", len(self._device_texts))
        embeddings = self._model.encode(
            self._device_texts, normalize_embeddings=True, show_progress_bar=False
        )
        embeddings = np.array(embeddings, dtype=np.float32)

        # Build FAISS index (brute-force is fine for <100 devices)
        dim = embeddings.shape[1]
        self._index = faiss.IndexFlatIP(dim)  # inner product = cosine sim (normalized)
        self._index.add(embeddings)
        logger.info("FAISS index built: %d vectors, dim=%d", len(self._device_texts), dim)

    def parse(self, text: str) -> CommandResult:
        if not text or not text.strip():
            return CommandResult(
                device_id=None, action=None, confidence=0.0, engine_name=self.name
            )

        if self._model is None or self._index is None:
            raise RuntimeError("VectorEngine not initialized. Call initialize() first.")

        text = text.strip()

        # Encode input text
        query_emb = self._model.encode(
            [text], normalize_embeddings=True, show_progress_bar=False
        )
        query_emb = np.array(query_emb, dtype=np.float32)

        # Search top-3
        scores, indices = self._index.search(query_emb, min(3, len(self._device_list)))
        scores = scores[0]
        indices = indices[0]

        # Filter by threshold
        best_idx = indices[0]
        best_score = float(scores[0])

        if best_score < self._threshold:
            return CommandResult(
                device_id=None, action=None, confidence=best_score, engine_name=self.name
            )

        device = self._device_list[best_idx]

        # Extract action using rule-based keywords (reuse from RuleEngine)
        action = self._extract_action(text, device)
        params = self._extract_params(text, device)

        return CommandResult(
            device_id=device.device_id,
            action=action,
            params=params,
            confidence=best_score,
            engine_name=self.name,
        )

    def _extract_action(self, text: str, device: Device) -> str | None:
        """Extract action from text using keyword matching."""
        # Check action keywords
        sorted_keys = sorted(ACTION_KEYWORDS.keys(), key=len, reverse=True)
        for kw in sorted_keys:
            if kw in text:
                action, _ = ACTION_KEYWORDS[kw]
                # Remap for device compatibility
                return self._remap_action(action, device)

        # Check context hints for implicit actions
        for hint_kw, (dtype, action) in CONTEXT_HINTS.items():
            if hint_kw in text:
                return self._remap_action(action, device)

        # Default: if no action found, guess "on" for most devices
        return "on" if "on" in device.actions else device.actions[0] if device.actions else None

    def _remap_action(self, action: str, device: Device) -> str:
        """Ensure action is valid for the given device."""
        if action in device.actions:
            return action
        # Common remaps
        remaps = {
            "start": "on",
            "stop": "off",
            "on": "start",
            "off": "stop",
            "unlock": "on",
            "lock": "off",
        }
        alt = remaps.get(action)
        if alt and alt in device.actions:
            return alt
        return device.actions[0] if device.actions else action

    def _extract_params(self, text: str, device: Device) -> dict:
        """Extract numeric parameters."""
        numbers = self._tokenizer.extract_numbers(text)
        if not numbers:
            return {}

        value = numbers[0]
        type_param_map = {
            "thermostat": "temperature",
            "ac": "temperature",
            "fan": "speed",
            "light": "brightness",
            "speaker": "volume",
            "tv": "volume",
            "humidifier": "humidity",
        }

        if "도" in text:
            return {"temperature": value}
        if device.device_type in type_param_map:
            return {type_param_map[device.device_type]: value}
        return {}

    def shutdown(self) -> None:
        self._model = None
        self._index = None

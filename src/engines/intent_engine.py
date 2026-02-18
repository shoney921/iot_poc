"""Intent Classification engine: lightweight classifier + slot filling.

This engine uses a pretrained DistilBERT/BERT model fine-tuned for intent
classification and slot (entity) extraction. For the PoC, we provide a
rule-based fallback that mimics intent classification using keyword patterns,
allowing benchmarking without requiring a trained model.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from src.core.device_registry import DeviceRegistry
from src.core.models import CommandResult
from src.engines.base import BaseEngine
from src.utils.korean_tokenizer import KoreanTokenizer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Intent / Slot definitions
# ---------------------------------------------------------------------------

INTENTS = [
    "LIGHT_ON",
    "LIGHT_OFF",
    "LIGHT_UP",
    "LIGHT_DOWN",
    "LIGHT_SET",
    "AC_ON",
    "AC_OFF",
    "AC_UP",
    "AC_DOWN",
    "AC_SET",
    "TV_ON",
    "TV_OFF",
    "TV_UP",
    "TV_DOWN",
    "TV_SET",
    "HEATER_ON",
    "HEATER_OFF",
    "HEATER_UP",
    "HEATER_DOWN",
    "HEATER_SET",
    "FAN_ON",
    "FAN_OFF",
    "FAN_UP",
    "FAN_DOWN",
    "CURTAIN_OPEN",
    "CURTAIN_CLOSE",
    "SPEAKER_ON",
    "SPEAKER_OFF",
    "SPEAKER_UP",
    "SPEAKER_DOWN",
    "SPEAKER_SET",
    "VACUUM_START",
    "VACUUM_STOP",
    "HUMIDIFIER_ON",
    "HUMIDIFIER_OFF",
    "HUMIDIFIER_UP",
    "HUMIDIFIER_DOWN",
    "HUMIDIFIER_SET",
    "LOCK",
    "UNLOCK",
    "UNKNOWN",
]

SLOT_TYPES = ["location", "device_type", "value"]

# Intent → (device_type, action)
INTENT_TO_COMMAND: dict[str, tuple[str, str]] = {
    "LIGHT_ON": ("light", "on"),
    "LIGHT_OFF": ("light", "off"),
    "LIGHT_UP": ("light", "up"),
    "LIGHT_DOWN": ("light", "down"),
    "LIGHT_SET": ("light", "set"),
    "AC_ON": ("ac", "on"),
    "AC_OFF": ("ac", "off"),
    "AC_UP": ("ac", "up"),
    "AC_DOWN": ("ac", "down"),
    "AC_SET": ("ac", "set"),
    "TV_ON": ("tv", "on"),
    "TV_OFF": ("tv", "off"),
    "TV_UP": ("tv", "up"),
    "TV_DOWN": ("tv", "down"),
    "TV_SET": ("tv", "set"),
    "HEATER_ON": ("thermostat", "on"),
    "HEATER_OFF": ("thermostat", "off"),
    "HEATER_UP": ("thermostat", "up"),
    "HEATER_DOWN": ("thermostat", "down"),
    "HEATER_SET": ("thermostat", "set"),
    "FAN_ON": ("fan", "on"),
    "FAN_OFF": ("fan", "off"),
    "FAN_UP": ("fan", "up"),
    "FAN_DOWN": ("fan", "down"),
    "CURTAIN_OPEN": ("curtain", "on"),
    "CURTAIN_CLOSE": ("curtain", "off"),
    "SPEAKER_ON": ("speaker", "on"),
    "SPEAKER_OFF": ("speaker", "off"),
    "SPEAKER_UP": ("speaker", "up"),
    "SPEAKER_DOWN": ("speaker", "down"),
    "SPEAKER_SET": ("speaker", "set"),
    "VACUUM_START": ("robot_vacuum", "start"),
    "VACUUM_STOP": ("robot_vacuum", "stop"),
    "HUMIDIFIER_ON": ("humidifier", "on"),
    "HUMIDIFIER_OFF": ("humidifier", "off"),
    "HUMIDIFIER_UP": ("humidifier", "up"),
    "HUMIDIFIER_DOWN": ("humidifier", "down"),
    "HUMIDIFIER_SET": ("humidifier", "set"),
    "LOCK": ("door_lock", "lock"),
    "UNLOCK": ("door_lock", "unlock"),
}


# ---------------------------------------------------------------------------
# Keyword-based Intent Classifier (PoC fallback, no model needed)
# ---------------------------------------------------------------------------

# device_type keywords
DEVICE_TYPE_KEYWORDS: dict[str, list[str]] = {
    "light": ["불", "조명", "등", "라이트", "전등", "밝", "어두"],
    "ac": ["에어컨", "냉방", "에어콘", "시원", "덥", "더워"],
    "thermostat": ["보일러", "난방", "히터", "온도", "춥", "추워", "따뜻"],
    "tv": ["TV", "tv", "티비", "텔레비전", "시끄럽", "시끄러"],
    "fan": ["선풍기", "팬", "바람"],
    "speaker": ["스피커", "블루투스", "음악", "노래", "볼륨"],
    "curtain": ["커튼", "블라인드", "환기"],
    "humidifier": ["가습기", "건조"],
    "robot_vacuum": ["청소기", "로봇", "먼지", "바닥", "치워"],
    "door_lock": ["도어락", "현관문", "잠금", "외출", "문"],
}

# action keywords
ON_KEYWORDS = ["켜", "틀어", "틀", "시작", "돌려", "돌리", "밝혀"]
OFF_KEYWORDS = ["꺼", "끄", "닫아", "닫", "멈춰", "멈추", "정지"]
UP_KEYWORDS = ["올려", "올리", "높여", "높이", "크게", "키워", "세게", "밝게"]
DOWN_KEYWORDS = ["낮춰", "낮추", "줄여", "줄이", "내려", "내리", "작게", "어둡게"]
SET_KEYWORDS = ["설정", "맞춰", "맞추"]
LOCK_KEYWORDS = ["잠가", "잠그", "잠궈", "잠갔"]
UNLOCK_KEYWORDS = ["풀어"]
OPEN_KEYWORDS = ["열어", "열"]
CLOSE_KEYWORDS = ["닫아", "닫"]

# Context hints (no explicit device or action) → intent
CONTEXT_INTENTS: dict[str, str] = {
    "어두": "LIGHT_ON",
    "어둡": "LIGHT_ON",
    "춥": "HEATER_ON",
    "추워": "HEATER_ON",
    "덥": "AC_ON",
    "더워": "AC_ON",
    "시원": "AC_ON",
    "따뜻": "HEATER_ON",
    "시끄럽": "TV_DOWN",
    "시끄러": "TV_DOWN",
    "건조": "HUMIDIFIER_ON",
    "먼지": "VACUUM_START",
    "분위기": "LIGHT_ON",
    "무드": "LIGHT_ON",
    "노래": "SPEAKER_ON",
    "음악": "SPEAKER_ON",
    "소리": "SPEAKER_DOWN",
    "바람": "FAN_ON",
    "세게": "FAN_UP",
    "외출": "LOCK",
    "잠갔": "LOCK",
    "볼": "TV_ON",
    "습도": "HUMIDIFIER_SET",
}

LOCATION_ALIASES: dict[str, str] = {
    "거실": "거실",
    "안방": "침실",
    "침실": "침실",
    "주방": "주방",
    "부엌": "주방",
    "화장실": "화장실",
    "욕실": "화장실",
    "현관": "현관",
}


class KeywordIntentClassifier:
    """Simple keyword-based intent + slot classifier for PoC."""

    def __init__(self) -> None:
        self._tokenizer = KoreanTokenizer()

    def classify(self, text: str) -> tuple[str, dict[str, Any]]:
        """Classify text into (intent, slots).

        Returns:
            (intent_label, {"location": str|None, "device_type": str|None, "value": int|None})
        """
        if not text or not text.strip():
            return "UNKNOWN", {}

        text = text.strip()
        slots: dict[str, Any] = {}

        # Extract location
        for kw, loc in LOCATION_ALIASES.items():
            if kw in text:
                slots["location"] = loc
                break

        # Extract device type (check more specific device keywords first)
        detected_type = None
        # Priority order: specific devices first, then general keywords
        priority_order = [
            "ac", "tv", "fan", "speaker", "curtain", "humidifier",
            "robot_vacuum", "door_lock", "light", "thermostat",
        ]
        for dtype in priority_order:
            keywords = DEVICE_TYPE_KEYWORDS.get(dtype, [])
            for kw in keywords:
                if kw in text:
                    detected_type = dtype
                    slots["device_type"] = dtype
                    break
            if detected_type:
                break

        # Extract value
        numbers = self._tokenizer.extract_numbers(text)
        if numbers:
            slots["value"] = numbers[0]

        # Determine action
        action_type = None
        if any(kw in text for kw in SET_KEYWORDS) or (numbers and detected_type) or ("으로" in text and numbers):
            action_type = "set"
        elif any(kw in text for kw in LOCK_KEYWORDS):
            action_type = "lock"
        elif any(kw in text for kw in UNLOCK_KEYWORDS):
            action_type = "unlock"
        elif detected_type == "door_lock" and any(kw in text for kw in OPEN_KEYWORDS):
            action_type = "unlock"
        elif detected_type == "curtain" and any(kw in text for kw in OPEN_KEYWORDS):
            action_type = "open"
        elif detected_type == "curtain" and any(kw in text for kw in CLOSE_KEYWORDS):
            action_type = "close"
        elif any(kw in text for kw in UP_KEYWORDS):
            action_type = "up"
        elif any(kw in text for kw in DOWN_KEYWORDS):
            action_type = "down"
        elif any(kw in text for kw in ON_KEYWORDS):
            action_type = "on"
        elif any(kw in text for kw in OFF_KEYWORDS):
            action_type = "off"
        elif any(kw in text for kw in OPEN_KEYWORDS):
            action_type = "on"

        # Context override: "너무 밝아" → down not up
        if detected_type == "light" and "밝" in text and "너무" in text:
            if not any(kw in text for kw in ["밝게", "밝혀"]):
                action_type = "down"

        # "어둡게", "어둡" → light down
        if detected_type == "light" and ("어둡게" in text or "어둡" in text):
            action_type = "down"

        # "시끄러" → volume down
        if detected_type == "tv" and any(kw in text for kw in ["시끄럽", "시끄러"]):
            action_type = "down"

        # "따뜻하게" → thermostat up
        if detected_type == "thermostat" and "따뜻" in text:
            action_type = "up"

        # "TV 소리 크게" → tv up
        if detected_type == "tv" and "크게" in text:
            action_type = "up"

        # "소리" + up/down keywords
        if "소리" in text:
            if any(kw in text for kw in UP_KEYWORDS):
                action_type = "up"
            elif any(kw in text for kw in DOWN_KEYWORDS):
                action_type = "down"

        # "바람이 너무 세" → fan down
        if detected_type == "fan" and "너무" in text and "세" in text:
            action_type = "down"

        # "냉방 세게" → AC down (stronger = lower temp)
        if detected_type == "ac" and ("세게" in text or ("세" in text and "강" in text)):
            action_type = "down"

        # Build intent string
        if detected_type and action_type:
            intent = self._build_intent(detected_type, action_type)
        elif action_type and not detected_type:
            # Try context hints first
            ctx_intent = self._try_context(text, action_type)
            if ctx_intent != "UNKNOWN":
                intent = ctx_intent
            else:
                # "다 꺼줘" → default to light
                if action_type in ("off", "on") and "다" in text:
                    intent = self._build_intent("light", action_type)
                else:
                    intent = "UNKNOWN"
        elif detected_type and not action_type:
            # Context-based action guessing
            intent = self._try_context(text, None)
            if intent == "UNKNOWN":
                # Default to ON for the detected type
                intent = self._build_intent(detected_type, "on")
        else:
            intent = self._try_context(text, None)

        return intent, slots

    def _build_intent(self, device_type: str, action: str) -> str:
        """Build intent label from device_type + action."""
        type_map = {
            "light": "LIGHT",
            "ac": "AC",
            "thermostat": "HEATER",
            "tv": "TV",
            "fan": "FAN",
            "speaker": "SPEAKER",
            "curtain": "CURTAIN",
            "humidifier": "HUMIDIFIER",
            "robot_vacuum": "VACUUM",
            "door_lock": "",
        }
        action_map = {
            "on": "ON",
            "off": "OFF",
            "up": "UP",
            "down": "DOWN",
            "set": "SET",
            "start": "START",
            "stop": "STOP",
            "lock": "LOCK",
            "unlock": "UNLOCK",
            "open": "OPEN",
            "close": "CLOSE",
        }

        prefix = type_map.get(device_type, device_type.upper())
        suffix = action_map.get(action, action.upper())

        if device_type == "door_lock":
            return suffix  # LOCK / UNLOCK
        if device_type == "curtain":
            if action in ("on", "open"):
                return "CURTAIN_OPEN"
            return "CURTAIN_CLOSE"
        if device_type == "robot_vacuum":
            if action in ("on", "start"):
                return "VACUUM_START"
            return "VACUUM_STOP"

        candidate = f"{prefix}_{suffix}"
        if candidate in INTENTS:
            return candidate
        # Fallback
        return f"{prefix}_ON" if f"{prefix}_ON" in INTENTS else "UNKNOWN"

    def _try_context(self, text: str, action_type: str | None) -> str:
        for kw, intent in CONTEXT_INTENTS.items():
            if kw in text:
                return intent
        return "UNKNOWN"


class IntentEngine(BaseEngine):
    """Intent classification engine.

    Uses a keyword-based classifier by default (no model required).
    Can optionally load a trained ONNX model for production use.
    """

    def __init__(
        self,
        registry: DeviceRegistry,
        model_path: str | Path | None = None,
    ) -> None:
        super().__init__(registry)
        self._model_path = Path(model_path) if model_path else None
        self._classifier = KeywordIntentClassifier()
        self._onnx_session: Any = None

    @property
    def name(self) -> str:
        return "Intent-Classification"

    def initialize(self) -> None:
        if self._model_path and self._model_path.exists():
            try:
                import onnxruntime as ort

                self._onnx_session = ort.InferenceSession(str(self._model_path))
                logger.info("Loaded ONNX intent model from %s", self._model_path)
            except Exception as e:
                logger.warning("Failed to load ONNX model: %s. Using keyword classifier.", e)

    def parse(self, text: str) -> CommandResult:
        if not text or not text.strip():
            return CommandResult(
                device_id=None, action=None, confidence=0.0, engine_name=self.name
            )

        text = text.strip()

        # Classify intent + extract slots
        intent, slots = self._classifier.classify(text)

        if intent == "UNKNOWN":
            return CommandResult(
                device_id=None, action=None, confidence=0.0, engine_name=self.name
            )

        # Map intent → (device_type, action)
        if intent not in INTENT_TO_COMMAND:
            return CommandResult(
                device_id=None, action=None, confidence=0.1, engine_name=self.name
            )

        device_type, action = INTENT_TO_COMMAND[intent]

        # Find device by type + location
        location = slots.get("location")
        device = self._find_device(device_type, location, text)

        if device is None:
            return CommandResult(
                device_id=None,
                action=action,
                confidence=0.3,
                engine_name=self.name,
            )

        # Validate action
        if action not in device.actions:
            action = self._remap_action(action, device)

        # Build params
        params = {}
        if "value" in slots and action == "set":
            type_param = {
                "thermostat": "temperature",
                "ac": "temperature",
                "fan": "speed",
                "light": "brightness",
                "speaker": "volume",
                "tv": "volume",
                "humidifier": "humidity",
            }
            key = type_param.get(device_type, "value")
            params[key] = slots["value"]

        return CommandResult(
            device_id=device.device_id,
            action=action,
            params=params,
            confidence=0.8,
            engine_name=self.name,
        )

    def _find_device(self, device_type: str, location: str | None, text: str) -> Any:
        """Find the best matching device given type and location."""
        candidates = self._registry.find_by_type(device_type)

        if not candidates:
            return None

        # If "분위기" or "무드" in text, prefer mood light
        if device_type == "light" and ("분위기" in text or "무드" in text):
            for c in candidates:
                if "무드" in c.name or any("무드" in a for a in c.aliases):
                    return c

        if location:
            for c in candidates:
                if c.location == location:
                    return c

        return candidates[0]

    def _remap_action(self, action: str, device: Any) -> str:
        remaps = {
            "start": "on", "stop": "off",
            "on": "start", "off": "stop",
            "lock": "off", "unlock": "on",
        }
        alt = remaps.get(action)
        if alt and alt in device.actions:
            return alt
        return device.actions[0] if device.actions else action

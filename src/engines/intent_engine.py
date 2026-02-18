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
    "FAN_SET",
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
    "FAN_SET": ("fan", "set"),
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
    "ac": ["에어컨", "냉방", "에어콘", "냉방기", "시원", "덥", "더워", "쾌적", "땀"],
    "thermostat": ["보일러", "난방", "히터", "온도", "춥", "추워", "추운", "따뜻"],
    "tv": ["TV", "tv", "티비", "텔레비전", "시끄럽", "시끄러", "채널", "조용"],
    "fan": ["선풍기", "팬", "바람"],
    "speaker": ["스피커", "블루투스", "음악", "노래", "볼륨", "배경음"],
    "curtain": ["커튼", "블라인드", "환기", "숨이", "냄새"],
    "humidifier": ["가습기", "건조", "코가", "칼칼"],
    "robot_vacuum": ["청소기", "로봇", "먼지", "바닥", "치워", "청소"],
    "door_lock": ["도어락", "현관문", "잠금", "외출", "문"],
}

# action keywords
ON_KEYWORDS = ["켜", "틀어", "틀", "시작", "밝혀", "가동"]
START_KEYWORDS = ["돌려", "돌리"]
OFF_KEYWORDS = ["꺼", "끄", "닫아", "닫", "멈춰", "멈추", "정지", "오프", "끄기"]
UP_KEYWORDS = ["올려", "올리", "높여", "높이", "크게", "키워", "세게", "밝게", "따뜻하게", "따뜻", "강풍", "최대"]
DOWN_KEYWORDS = ["낮춰", "낮추", "줄여", "줄이", "내려", "내리", "작게", "어둡게", "반으로"]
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
    "소리": "TV_UP",
    "바람": "FAN_ON",
    "세게": "FAN_UP",
    "외출": "LOCK",
    "잠갔": "LOCK",
    "나가": "LOCK",
    "볼": "TV_ON",
    "습도": "HUMIDIFIER_SET",
    "부셔": "LIGHT_DOWN",
    "눈부": "LIGHT_DOWN",
    "땀": "AC_ON",
    "쾌적": "AC_ON",
    "코가": "HUMIDIFIER_ON",
    "칼칼": "HUMIDIFIER_ON",
    "숨이": "CURTAIN_OPEN",
    "냄새": "CURTAIN_OPEN",
    "조용": "TV_DOWN",
    "청소": "VACUUM_START",
    "배경음": "SPEAKER_ON",
    "강풍": "AC_UP",
    "최대": "SPEAKER_UP",
    "반으로": "LIGHT_DOWN",
    "채널": "TV_UP",
    "추운": "HEATER_ON",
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
    "방": "침실",
}

LOCATION_FALSE_POSITIVES: dict[str, list[str]] = {
    "방": ["냉방", "난방"],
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

        # Handle correction pattern: "X 아니 Y" → keep device from X, action from Y
        correction_idx = text.find("아니")
        original_text = text
        corrected_part = None
        if correction_idx > 0:
            corrected_part = text[correction_idx + 2:].strip()
            if not corrected_part:
                return "UNKNOWN", {}

        # Extract location
        for kw, loc in LOCATION_ALIASES.items():
            if kw in text:
                # Check for false positives (e.g. "방" inside "냉방")
                if kw in LOCATION_FALSE_POSITIVES:
                    if any(fp in text for fp in LOCATION_FALSE_POSITIVES[kw]):
                        continue
                slots["location"] = loc
                break

        # Detect unknown locations (e.g. "2층", "3층") → mark as unknown
        if "location" not in slots and re.search(r"\d+층", text):
            slots["location"] = "__unknown__"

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

        # Extract value (exclude floor numbers like "2층")
        numbers = self._tokenizer.extract_numbers(text)
        if numbers and re.search(r"\d+층", text):
            # Don't treat floor numbers as values
            numbers = []
        if numbers:
            slots["value"] = numbers[0]

        # Determine action (use corrected_part for action if correction pattern detected)
        action_text = corrected_part if corrected_part else text
        action_type = None
        if any(kw in action_text for kw in SET_KEYWORDS) or (numbers and detected_type) or ("으로" in action_text and numbers) or re.search(r"\d+\s*도", action_text):
            action_type = "set"
        elif any(kw in action_text for kw in LOCK_KEYWORDS):
            action_type = "lock"
        elif any(kw in action_text for kw in UNLOCK_KEYWORDS):
            action_type = "unlock"
        elif detected_type == "door_lock" and any(kw in action_text for kw in OPEN_KEYWORDS):
            action_type = "unlock"
        elif detected_type == "curtain" and any(kw in action_text for kw in OPEN_KEYWORDS):
            action_type = "open"
        elif detected_type == "curtain" and any(kw in action_text for kw in CLOSE_KEYWORDS):
            action_type = "close"
        elif any(kw in action_text for kw in UP_KEYWORDS):
            action_type = "up"
        elif any(kw in action_text for kw in DOWN_KEYWORDS):
            action_type = "down"
        elif any(kw in action_text for kw in ON_KEYWORDS):
            action_type = "on"
        elif any(kw in action_text for kw in START_KEYWORDS):
            # "돌려" → start for vacuum, up for TV (channel), on for others
            if detected_type == "robot_vacuum":
                action_type = "start"
            elif detected_type == "tv":
                action_type = "up"
            else:
                action_type = "on"
        elif any(kw in action_text for kw in OFF_KEYWORDS):
            action_type = "off"
        elif any(kw in action_text for kw in OPEN_KEYWORDS):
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

        # "추운데 온도 좀" → thermostat up (not down)
        # But only override if there's an explicit "온도" reference (not just "춥다" alone)
        if detected_type == "thermostat" and any(k in text for k in ["추", "추운", "춥"]):
            if "온도" in text and action_type in (None, "down"):
                action_type = "up"
            elif action_type is None:
                action_type = "on"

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

        # Handle "온도 좀" → down (implied lower), unless "추" → up
        if detected_type in ("ac", "thermostat") and action_type is None:
            if "온도" in text and "좀" in text:
                if any(kw in text for kw in ["추", "추운", "춥"]):
                    action_type = "up"
                else:
                    action_type = "down"

        # Build intent string
        if detected_type and action_type:
            intent = self._build_intent(detected_type, action_type)
        elif action_type and not detected_type:
            # Try context hints to find device type, but keep our action_type
            ctx_intent = self._try_context(text, action_type)
            if ctx_intent != "UNKNOWN" and ctx_intent in INTENT_TO_COMMAND:
                ctx_dtype, ctx_action = INTENT_TO_COMMAND[ctx_intent]
                # Use context's device type but preserve our keyword-determined action
                intent = self._build_intent(ctx_dtype, action_type)
            elif ctx_intent != "UNKNOWN":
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

        # Edge case: single word with no action → not actionable
        if len(text.split()) <= 1 and len(text) <= 2:
            return CommandResult(
                device_id=None, action=None, confidence=0.0, engine_name=self.name
            )

        # Edge case: pronoun only references ("그거 꺼줘") → suppress
        pronouns = ["그거", "이거", "저거", "그것", "이것", "저것"]
        if any(p in text for p in pronouns):
            return CommandResult(
                device_id=None, action=None, confidence=0.0, engine_name=self.name
            )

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
            # If location was specified but no device found → location mismatch,
            # suppress entirely (user asked for a device that doesn't exist there)
            if location:
                return CommandResult(
                    device_id=None, action=None, confidence=0.0, engine_name=self.name
                )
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
            # Centralized device: if only one exists, return it regardless of location
            # (e.g., thermostat controls entire house)
            if len(candidates) == 1:
                return candidates[0]
            # Location specified but no device at that location → not found
            return None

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

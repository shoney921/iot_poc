"""Rule-Based engine: Kiwi morpheme analysis + keyword dictionary + matching pipeline."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.core.device_registry import Device, DeviceRegistry
from src.core.models import CommandResult
from src.engines.base import BaseEngine
from src.utils.korean_tokenizer import KoreanTokenizer


# ---------------------------------------------------------------------------
# Action keyword tables
# ---------------------------------------------------------------------------

# Maps Korean verb stems / keywords → (action, params_hint)
ACTION_KEYWORDS: dict[str, tuple[str, dict]] = {
    # on
    "켜": ("on", {}),
    "틀어": ("on", {}),
    "틀": ("on", {}),
    "시작": ("start", {}),
    "돌려": ("start", {}),
    "돌리": ("start", {}),
    "열어": ("on", {}),
    "열": ("on", {}),
    "밝혀": ("on", {}),
    "밝히": ("on", {}),
    # off
    "꺼": ("off", {}),
    "끄": ("off", {}),
    "멈춰": ("stop", {}),
    "멈추": ("stop", {}),
    "정지": ("stop", {}),
    "닫아": ("off", {}),
    "닫": ("off", {}),
    # up
    "올려": ("up", {}),
    "올리": ("up", {}),
    "높여": ("up", {}),
    "높이": ("up", {}),
    "크게": ("up", {}),
    "키워": ("up", {}),
    "키우": ("up", {}),
    "세게": ("up", {}),
    "밝게": ("up", {}),
    # down
    "낮춰": ("down", {}),
    "낮추": ("down", {}),
    "줄여": ("down", {}),
    "줄이": ("down", {}),
    "내려": ("down", {}),
    "내리": ("down", {}),
    "작게": ("down", {}),
    "어둡게": ("down", {}),
    # set
    "설정": ("set", {}),
    "맞춰": ("set", {}),
    "맞추": ("set", {}),
    # lock
    "잠가": ("lock", {}),
    "잠그": ("lock", {}),
    "잠갔": ("lock", {}),
    "잠궈": ("lock", {}),
    # shorthand / loanwords
    "오프": ("off", {}),
    "가동": ("on", {}),
    # implicit adjustments
    "따뜻하게": ("up", {}),
    "따뜻": ("up", {}),
    "시원하게": ("on", {}),
    # more shorthand
    "강풍": ("up", {}),
    "최대": ("up", {}),
    "반으로": ("down", {}),
    "채널": ("up", {}),
    # unlock  (door_lock context handled separately)
}

# Contextual keywords that hint at a device type without naming it directly
CONTEXT_HINTS: dict[str, tuple[str, str]] = {
    # keyword → (device_type, action)
    "어두": ("light", "on"),
    "어둡": ("light", "on"),
    "밝": ("light", "up"),  # "너무 밝아" → light down handled separately
    "춥": ("thermostat", "on"),
    "추워": ("thermostat", "on"),
    "추운": ("thermostat", "on"),
    "덥": ("ac", "on"),
    "더워": ("ac", "on"),
    "시원": ("ac", "on"),
    "따뜻": ("thermostat", "up"),
    "시끄럽": ("tv", "down"),
    "시끄러": ("tv", "down"),
    "건조": ("humidifier", "on"),
    "먼지": ("robot_vacuum", "start"),
    "치워": ("robot_vacuum", "start"),
    "바닥": ("robot_vacuum", "start"),
    "환기": ("curtain", "on"),
    "분위기": ("light", "on"),  # mood light
    "무드": ("light", "on"),
    "노래": ("speaker", "on"),
    "음악": ("speaker", "on"),
    "소리": ("tv", "up"),         # "소리" hints TV (most common audio device)
    "볼륨": ("speaker", "up"),   # "볼륨" hints speaker
    "바람": ("fan", "on"),
    "세게": ("fan", "up"),  # "더 세게 틀어줘"
    "외출": ("door_lock", "lock"),
    "잠갔": ("door_lock", "lock"),
    "나가": ("door_lock", "lock"),
    "볼": ("tv", "on"),
    "습도": ("humidifier", "set"),
    # v2 implicit hints
    "부셔": ("light", "down"),
    "눈부": ("light", "down"),
    "땀": ("ac", "on"),
    "더워": ("ac", "on"),
    "쾌적": ("ac", "on"),
    "코가": ("humidifier", "on"),
    "칼칼": ("humidifier", "on"),
    "숨이": ("curtain", "on"),
    "냄새": ("curtain", "on"),
    "조용": ("tv", "down"),
    "청소": ("robot_vacuum", "start"),
    "배경음": ("speaker", "on"),
    "강풍": ("ac", "up"),
    "최대": ("speaker", "up"),
    "반으로": ("light", "down"),
    "때줘": ("thermostat", "on"),
    "채널": ("tv", "up"),
}

# Location aliases → canonical location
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

# Short location aliases that can appear as substrings of other words
# e.g. "방" inside "냉방", "난방" — should not be treated as location "침실"
LOCATION_FALSE_POSITIVES: dict[str, list[str]] = {
    "방": ["냉방", "난방"],
}


@dataclass
class _MatchCandidate:
    device: Device
    score: float = 0.0
    match_type: str = ""


class RuleEngine(BaseEngine):
    """Rule-based command parser using Kiwi morpheme analysis."""

    def __init__(self, registry: DeviceRegistry) -> None:
        super().__init__(registry)
        self._tokenizer = KoreanTokenizer()
        # Build inverted index: keyword → list of devices
        self._alias_index: dict[str, Device] = {}
        self._type_keyword_index: dict[str, list[Device]] = {}
        self._build_index()

    @property
    def name(self) -> str:
        return "Rule-Based"

    def _build_index(self) -> None:
        for device in self._registry.list_devices():
            # Index by aliases
            for alias in device.aliases:
                self._alias_index[alias] = device
            # Also index by name
            self._alias_index[device.name] = device

            # Index by device_type keywords
            type_keywords = self._device_type_keywords(device.device_type)
            for kw in type_keywords:
                self._type_keyword_index.setdefault(kw, []).append(device)

    def _device_type_keywords(self, dtype: str) -> list[str]:
        """Map device type to Korean keywords users might say."""
        mapping = {
            "light": ["불", "조명", "등", "라이트", "전등"],
            "ac": ["에어컨", "냉방", "에어콘", "냉방기"],
            "thermostat": ["보일러", "난방", "히터", "온도"],
            "tv": ["TV", "티비", "텔레비전", "tv"],
            "fan": ["선풍기", "팬"],
            "speaker": ["스피커", "블루투스", "볼륨"],
            "curtain": ["커튼", "블라인드"],
            "humidifier": ["가습기", "습도"],
            "robot_vacuum": ["청소기", "로봇"],
            "door_lock": ["도어락", "현관문", "잠금", "문"],
        }
        return mapping.get(dtype, [])

    def parse(self, text: str) -> CommandResult:
        if not text or not text.strip():
            return CommandResult(
                device_id=None, action=None, confidence=0.0, engine_name=self.name
            )

        text = text.strip()

        # Step 1: Try exact alias match (longest match first)
        device, alias_confidence = self._match_device(text)

        # Step 2: Extract action
        action, action_params = self._match_action(text, device)

        # Step 3: If no device found, try context hints
        if device is None:
            prev_action = action
            device, ctx_action, action_params = self._context_match(text)
            # Only use context action if we didn't already find one from keywords
            if prev_action is not None:
                action = prev_action
            else:
                action = ctx_action

        # Step 3b: If still no device but have action, try "다 꺼줘" → default light
        if device is None and action in ("off", "on"):
            if "다" in text or "전부" in text:
                lights = self._registry.find_by_type("light")
                if lights:
                    device = lights[0]  # default to main light
            # "자기 전" context → off all (default to light)
            if device is None and action == "off" and "자기" in text:
                lights = self._registry.find_by_type("light")
                if lights:
                    device = lights[0]

        # Step 4: If device found via context and is "분위기", prefer mood light
        if device and device.device_type == "light":
            if "분위기" in text or "무드" in text:
                mood = self._find_mood_light()
                if mood:
                    device = mood

        # Step 5: Handle "너무 밝아" → light down (override)
        # But NOT when "밝혀" (turn on/brighten) is used explicitly
        if device and device.device_type == "light":
            if "밝" in text and not any(k in text for k in ["밝혀", "밝히", "밝게"]):
                if any(w in text for w in ["너무"]):
                    action = "down"
            # "어둡게" with location → down
            if "어둡게" in text:
                action = "down"

        # Step 6: Handle door_lock "열어줘" → unlock
        if device and device.device_type == "door_lock":
            if any(k in text for k in ["열어", "열"]):
                action = "unlock"
            elif any(k in text for k in ["잠가", "잠그", "잠궈"]):
                action = "lock"

        # Step 7: Extract numeric params
        params = self._extract_params(text, device, action_params)

        # Step 6b: Handle "바람이 너무 세" → fan down (too strong)
        if device and device.device_type == "fan":
            if "너무" in text and ("세" in text or "강" in text):
                action = "down"

        # Step 6c: Handle "냉방 좀 세게" → AC down (stronger cooling = lower temp)
        if device and device.device_type == "ac":
            if "세게" in text or "세" in text and "강" in text:
                action = "down"

        # Step 8: Validate action against device capabilities
        if device and action:
            # Map start/stop to on/off if device doesn't support start/stop
            if action == "start" and "start" not in device.actions:
                action = "on"
            if action == "stop" and "stop" not in device.actions:
                action = "off"
            if action == "on" and "on" not in device.actions and "start" in device.actions:
                action = "start"
            if action == "off" and "off" not in device.actions and "stop" in device.actions:
                action = "stop"
            if action == "unlock" and "unlock" not in device.actions:
                action = "on"
            if action == "lock" and "lock" not in device.actions:
                action = "off"

        # Step 9: Suppress results that are too ambiguous
        # Single word with no action → not actionable
        if device and action is None and len(text.split()) <= 1:
            device = None
        # If location was explicitly mentioned but device not found → suppress entirely
        location_check = self._extract_location(text)
        if device is None and location_check is not None:
            action = None
        # Pronoun references without device → suppress action too
        if device is None and action is not None:
            pronouns = ["그거", "이거", "저거", "그것", "이것", "저것"]
            if any(p in text for p in pronouns):
                action = None

        # Calculate confidence
        confidence = self._calc_confidence(device, action, alias_confidence)

        return CommandResult(
            device_id=device.device_id if device else None,
            action=action,
            params=params,
            confidence=confidence,
            engine_name=self.name,
        )

    def _match_device(self, text: str) -> tuple[Device | None, float]:
        """Match device by alias/name, longest match first."""
        best_device = None
        best_len = 0
        confidence = 0.0

        # Sort aliases by length (longest first) for greedy matching
        sorted_aliases = sorted(self._alias_index.keys(), key=len, reverse=True)
        for alias in sorted_aliases:
            if alias in text:
                if len(alias) > best_len:
                    best_device = self._alias_index[alias]
                    best_len = len(alias)
                    confidence = min(1.0, len(alias) / max(len(text), 1) + 0.5)

        # Verify location consistency: if a location is mentioned but device
        # is at a different location, the match is invalid
        location = self._extract_location(text)
        if location == "__unknown__":
            return None, 0.0
        if best_device and location and best_device.location != location:
            # Check if there's a device of the same type at the specified location
            same_type = self._registry.find_by_type(best_device.device_type)
            if len(same_type) == 1:
                # Centralized device (e.g., thermostat) — keep it regardless
                pass
            else:
                found = False
                for d in same_type:
                    if d.location == location:
                        best_device = d
                        found = True
                        break
                if not found:
                    # Location exists but no device of this type there
                    return None, 0.0

        # Also try matching location + device_type keyword combos
        if best_device is None:
            dtype_device = self._match_by_type_keyword(text, location)
            if dtype_device:
                best_device = dtype_device
                confidence = 0.7

        return best_device, confidence

    def _extract_location(self, text: str) -> str | None:
        for alias, canonical in LOCATION_ALIASES.items():
            if alias in text:
                # Check for false positives (e.g. "방" inside "냉방")
                if alias in LOCATION_FALSE_POSITIVES:
                    if any(fp in text for fp in LOCATION_FALSE_POSITIVES[alias]):
                        continue
                return canonical
        # Detect unknown locations (e.g. "2층", "3층")
        if re.search(r"\d+층", text):
            return "__unknown__"
        return None

    def _match_by_type_keyword(self, text: str, location: str | None) -> Device | None:
        """Match device by type keyword + optional location."""
        for kw, devices in self._type_keyword_index.items():
            if kw in text:
                if location:
                    for d in devices:
                        if d.location == location:
                            return d
                    # Centralized device: if only one exists, return it regardless
                    # (e.g., thermostat controls the whole house)
                    if len(devices) == 1:
                        return devices[0]
                    # Location specified but no device at that location → not found
                    return None
                # No location specified → return first (default)
                if devices:
                    return devices[0]
        return None

    def _match_action(
        self, text: str, device: Device | None
    ) -> tuple[str | None, dict]:
        """Extract action from text using keyword table."""
        tokens = self._tokenizer.tokenize(text)
        token_forms = [t.form for t in tokens]

        # Handle correction pattern: "X 아니 Y" → use Y
        correction_idx = text.find("아니")
        if correction_idx > 0:
            corrected = text[correction_idx:]
            sorted_keys = sorted(ACTION_KEYWORDS.keys(), key=len, reverse=True)
            for kw in sorted_keys:
                if kw in corrected:
                    action, params = ACTION_KEYWORDS[kw]
                    return action, params

        # False-positive exclusions: short keywords that appear inside other words
        # e.g. "끄" in "시끄러워", "틀" in "틀리다"
        false_positive_contexts = {
            "끄": ["시끄"],
            "열": ["열심"],
            "틀": ["틀리", "틀린"],
        }

        # Collect ALL matching action keywords
        matches: list[tuple[str, str, dict]] = []
        sorted_keys = sorted(ACTION_KEYWORDS.keys(), key=len, reverse=True)
        for kw in sorted_keys:
            if kw in text:
                # Check for false positives
                if kw in false_positive_contexts:
                    if any(fp in text for fp in false_positive_contexts[kw]):
                        continue
                action, params = ACTION_KEYWORDS[kw]
                matches.append((kw, action, params))

        if matches:
            # Prioritize: up/down/set > on/off (more specific intents)
            priority = {"set": 4, "up": 3, "down": 3, "lock": 2, "unlock": 2,
                        "start": 1, "stop": 1, "on": 0, "off": 0}
            matches.sort(key=lambda m: priority.get(m[1], 0), reverse=True)
            _, action, params = matches[0]
            return action, params

        # Check token forms
        for form in token_forms:
            if form in ACTION_KEYWORDS:
                action, params = ACTION_KEYWORDS[form]
                return action, params

        # Check for "~도" or "~으로" pattern indicating set
        if re.search(r"\d+\s*도", text):
            return "set", {}
        if re.search(r"\d+\s*으로", text):
            return "set", {}

        # Shorthand loanwords: "온"/"오프" (but NOT inside "온도")
        words = text.split()
        for w in words:
            if w == "온" and "온도" not in text:
                return "on", {}

        # "온도 좀" — context dependent:
        # if "추" in text → up (too cold, raise temp)
        # otherwise → down (implied "lower it")
        if "온도" in text and "좀" in text:
            if any(kw in text for kw in ["추", "추운", "춥"]):
                return "up", {}
            return "down", {}

        # If we have a device but no action, "좀" implies "on" (e.g., "거실 전등 좀")
        if device is not None and "좀" in text:
            return "on", {}

        return None, {}

    def _context_match(
        self, text: str
    ) -> tuple[Device | None, str | None, dict]:
        """Match device by contextual hints when no explicit device mention."""
        for hint_kw, (dtype, action) in CONTEXT_HINTS.items():
            if hint_kw in text:
                location = self._extract_location(text)
                # Find device by type + location
                candidates = self._registry.find_by_type(dtype)
                if location:
                    for c in candidates:
                        if c.location == location:
                            return c, action, {}
                # Default: first device of that type
                if candidates:
                    # For mood light context
                    if hint_kw in ("분위기", "무드"):
                        mood = self._find_mood_light()
                        if mood:
                            return mood, action, {}
                    return candidates[0], action, {}
        return None, None, {}

    def _find_mood_light(self) -> Device | None:
        for d in self._registry.list_devices():
            if "무드" in d.name or "무드" in " ".join(d.aliases):
                return d
        return None

    def _extract_params(
        self, text: str, device: Device | None, base_params: dict
    ) -> dict:
        """Extract numeric parameters from text."""
        params = dict(base_params)
        numbers = self._tokenizer.extract_numbers(text)
        if not numbers or device is None:
            return params

        value = numbers[0]

        # Determine which parameter to set based on device type
        type_param_map = {
            "thermostat": "temperature",
            "ac": "temperature",
            "fan": "speed",
            "light": "brightness",
            "speaker": "volume",
            "tv": "volume",
            "humidifier": "humidity",
        }

        # Check for explicit unit hints
        if "도" in text:
            params["temperature"] = value
        elif "%" in text:
            param_key = type_param_map.get(device.device_type, "value")
            params[param_key] = value
        elif device.device_type in type_param_map:
            params[type_param_map[device.device_type]] = value

        return params

    def _calc_confidence(
        self, device: Device | None, action: str | None, alias_conf: float
    ) -> float:
        if device is None and action is None:
            return 0.0
        if device is None or action is None:
            return 0.2
        return max(alias_conf, 0.6)

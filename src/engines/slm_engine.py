"""SLM engine: Small Language Model based intent extraction via structured prompts."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from src.core.device_registry import DeviceRegistry
from src.core.models import CommandResult
from src.engines.base import BaseEngine

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_TEMPLATE = """\
당신은 스마트홈 디바이스 제어 시스템입니다.
사용자의 음성 명령을 분석하여 실행할 디바이스와 액션을 JSON으로 반환하세요.

## 등록된 디바이스 목록:
{device_list}

## 가능한 액션:
- on: 켜기
- off: 끄기
- up: 올리기 (밝기, 온도, 볼륨 등)
- down: 내리기
- set: 특정 값 설정
- start: 시작 (청소기 등)
- stop: 정지
- lock: 잠금
- unlock: 잠금 해제

## 응답 형식 (반드시 JSON만 반환):
{{"device_id": "장치ID", "action": "액션", "params": {{}}}}

매칭되는 장치가 없으면:
{{"device_id": null, "action": null, "params": {{}}}}
"""

USER_PROMPT_TEMPLATE = "사용자 명령: {text}\n\nJSON 응답:"


class SLMEngine(BaseEngine):
    """SLM-based command parser using llama.cpp for local inference."""

    def __init__(
        self,
        registry: DeviceRegistry,
        model_path: str | Path | None = None,
        n_ctx: int = 512,
        n_threads: int = 4,
        max_tokens: int = 128,
        temperature: float = 0.0,
    ) -> None:
        super().__init__(registry)
        self._model_path = Path(model_path) if model_path else None
        self._n_ctx = n_ctx
        self._n_threads = n_threads
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._llm: Any = None
        self._system_prompt: str = ""

    @property
    def name(self) -> str:
        return "SLM"

    def initialize(self) -> None:
        """Load the GGUF model via llama-cpp-python."""
        # Build device list for system prompt
        device_list_str = self._build_device_list()
        self._system_prompt = SYSTEM_PROMPT_TEMPLATE.format(device_list=device_list_str)

        if self._model_path is None:
            logger.warning("No model path specified. SLM engine will use mock mode.")
            return

        model_file = Path(self._model_path)
        if not model_file.exists():
            logger.warning(
                "Model file not found: %s. SLM engine will use mock mode.",
                model_file,
            )
            return

        try:
            from llama_cpp import Llama

            logger.info("Loading SLM model: %s", model_file)
            self._llm = Llama(
                model_path=str(model_file),
                n_ctx=self._n_ctx,
                n_threads=self._n_threads,
                verbose=False,
            )
            logger.info("SLM model loaded successfully")
        except ImportError:
            logger.warning(
                "llama-cpp-python not installed. Install with: pip install llama-cpp-python"
            )
        except Exception as e:
            logger.error("Failed to load SLM model: %s", e)

    def _build_device_list(self) -> str:
        lines = []
        for device in self._registry.list_devices():
            aliases_str = ", ".join(device.aliases)
            actions_str = ", ".join(device.actions)
            lines.append(
                f"- {device.device_id}: {device.name} (별칭: {aliases_str}) "
                f"[위치: {device.location}] 액션: [{actions_str}]"
            )
        return "\n".join(lines)

    def parse(self, text: str) -> CommandResult:
        if not text or not text.strip():
            return CommandResult(
                device_id=None, action=None, confidence=0.0, engine_name=self.name
            )

        text = text.strip()

        if self._llm is None:
            # Mock mode: return empty result
            logger.debug("SLM mock mode: no model loaded")
            return CommandResult(
                device_id=None,
                action=None,
                confidence=0.0,
                engine_name=f"{self.name}[mock]",
            )

        prompt = self._build_prompt(text)

        try:
            output = self._llm(
                prompt,
                max_tokens=self._max_tokens,
                temperature=self._temperature,
                stop=["\n\n", "사용자"],
            )
            response_text = output["choices"][0]["text"].strip()
            return self._parse_response(response_text)
        except Exception as e:
            logger.error("SLM inference failed: %s", e)
            return CommandResult(
                device_id=None, action=None, confidence=0.0, engine_name=self.name
            )

    def _build_prompt(self, text: str) -> str:
        user_prompt = USER_PROMPT_TEMPLATE.format(text=text)
        return f"{self._system_prompt}\n\n{user_prompt}"

    def _parse_response(self, response: str) -> CommandResult:
        """Parse JSON from SLM output."""
        # Try to extract JSON from response
        json_match = re.search(r"\{[^{}]*\}", response)
        if not json_match:
            return CommandResult(
                device_id=None, action=None, confidence=0.1, engine_name=self.name
            )

        try:
            data = json.loads(json_match.group())
        except json.JSONDecodeError:
            return CommandResult(
                device_id=None, action=None, confidence=0.1, engine_name=self.name
            )

        device_id = data.get("device_id")
        action = data.get("action")
        params = data.get("params", {})

        # Validate device exists
        if device_id and self._registry.get_device(device_id) is None:
            device_id = None

        # Validate action
        if device_id and action:
            device = self._registry.get_device(device_id)
            if device and action not in device.actions:
                action = self._remap_action(action, device)

        confidence = 0.7 if device_id and action else 0.2

        return CommandResult(
            device_id=device_id,
            action=action,
            params=params if isinstance(params, dict) else {},
            confidence=confidence,
            engine_name=self.name,
        )

    def _remap_action(self, action: str, device: Any) -> str:
        remaps = {"start": "on", "stop": "off", "on": "start", "off": "stop"}
        alt = remaps.get(action)
        if alt and alt in device.actions:
            return alt
        return device.actions[0] if device.actions else action

    def shutdown(self) -> None:
        self._llm = None

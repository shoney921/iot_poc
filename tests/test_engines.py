"""Tests for engine implementations."""

import pytest

from src.core.device_registry import DeviceRegistry
from src.core.models import CommandResult
from src.engines.rule_engine import RuleEngine
from src.engines.intent_engine import IntentEngine


class TestRuleEngine:
    @pytest.fixture
    def engine(self, registry) -> RuleEngine:
        return RuleEngine(registry)

    def test_simple_on(self, engine):
        result = engine.parse("거실 불 켜줘")
        assert result.device_id == "living_room_light"
        assert result.action == "on"
        assert result.confidence > 0.5

    def test_simple_off(self, engine):
        result = engine.parse("거실 불 꺼줘")
        assert result.device_id == "living_room_light"
        assert result.action == "off"

    def test_alias_match(self, engine):
        result = engine.parse("안방 불 켜줘")
        assert result.device_id == "bedroom_light"
        assert result.action == "on"

    def test_ac_on(self, engine):
        result = engine.parse("에어컨 켜줘")
        assert result.device_id == "living_room_ac"
        assert result.action == "on"

    def test_set_temperature(self, engine):
        result = engine.parse("에어컨 온도 24도로 설정해줘")
        assert result.device_id == "living_room_ac"
        assert result.action == "set"
        assert result.params.get("temperature") == 24

    def test_boiler_on(self, engine):
        result = engine.parse("보일러 켜줘")
        assert result.device_id == "thermostat"
        assert result.action == "on"

    def test_tv_on(self, engine):
        result = engine.parse("TV 켜줘")
        assert result.device_id == "living_room_tv"
        assert result.action == "on"

    def test_vacuum_start(self, engine):
        result = engine.parse("청소기 돌려줘")
        assert result.device_id == "robot_vacuum"
        assert result.action == "start"

    def test_door_lock(self, engine):
        result = engine.parse("현관문 잠가줘")
        assert result.device_id == "front_door_lock"
        assert result.action == "lock"

    def test_door_unlock(self, engine):
        result = engine.parse("도어락 열어줘")
        assert result.device_id == "front_door_lock"
        assert result.action == "unlock"

    def test_context_cold(self, engine):
        result = engine.parse("좀 춥다")
        assert result.device_id == "thermostat"
        assert result.action == "on"

    def test_context_hot(self, engine):
        result = engine.parse("너무 덥다")
        assert result.device_id == "living_room_ac"
        assert result.action == "on"

    def test_context_dark(self, engine):
        result = engine.parse("좀 어두운데")
        assert result.device_id == "living_room_light"
        assert result.action == "on"

    def test_empty_input(self, engine):
        result = engine.parse("")
        assert not result.is_valid
        assert result.confidence == 0.0

    def test_whitespace_input(self, engine):
        result = engine.parse("   ")
        assert not result.is_valid

    def test_nonsense_input(self, engine):
        result = engine.parse("ㅋㅋㅋ")
        assert result.confidence < 0.5


class TestIntentEngine:
    @pytest.fixture
    def engine(self, registry) -> IntentEngine:
        e = IntentEngine(registry)
        e.initialize()
        return e

    def test_light_on(self, engine):
        result = engine.parse("거실 불 켜줘")
        assert result.device_id == "living_room_light"
        assert result.action == "on"

    def test_light_off(self, engine):
        result = engine.parse("거실 불 꺼줘")
        assert result.device_id == "living_room_light"
        assert result.action == "off"

    def test_ac_set(self, engine):
        result = engine.parse("에어컨 온도 24도로 설정해줘")
        assert result.device_id == "living_room_ac"
        assert result.action == "set"

    def test_context_cold(self, engine):
        result = engine.parse("좀 춥다")
        assert result.device_id == "thermostat"

    def test_empty(self, engine):
        result = engine.parse("")
        assert not result.is_valid

    def test_unknown_command(self, engine):
        result = engine.parse("오늘 날씨 어때")
        assert not result.is_valid or result.confidence < 0.5

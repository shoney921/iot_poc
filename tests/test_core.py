"""Tests for core module: DeviceRegistry, DeviceManager, models."""

import json
import tempfile
from pathlib import Path

import pytest

from src.core.device_registry import Device, DeviceRegistry
from src.core.device_manager import DeviceManager
from src.core.models import CommandResult, ExecutionResult


class TestDevice:
    def test_from_dict(self):
        d = Device.from_dict({
            "device_id": "test",
            "name": "테스트",
            "aliases": ["별칭1"],
            "location": "거실",
            "device_type": "light",
            "actions": ["on", "off"],
            "description": "설명",
        })
        assert d.device_id == "test"
        assert d.name == "테스트"
        assert "별칭1" in d.aliases

    def test_to_dict_roundtrip(self):
        d = Device(
            device_id="test", name="테스트", aliases=["a"],
            location="거실", device_type="light", actions=["on"],
        )
        d2 = Device.from_dict(d.to_dict())
        assert d.device_id == d2.device_id
        assert d.aliases == d2.aliases


class TestDeviceRegistry:
    def test_register_and_get(self, registry):
        d = registry.get_device("living_room_light")
        assert d is not None
        assert d.name == "거실 조명"

    def test_get_nonexistent(self, registry):
        assert registry.get_device("nonexistent") is None

    def test_list_devices(self, registry):
        devices = registry.list_devices()
        assert len(devices) == 7

    def test_find_by_type(self, registry):
        lights = registry.find_by_type("light")
        assert len(lights) == 2

    def test_find_by_location(self, registry):
        living = registry.find_by_location("거실")
        assert len(living) >= 3

    def test_json_roundtrip(self, registry):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            path = Path(f.name)
        try:
            registry.to_json(path)
            loaded = DeviceRegistry.from_json(path)
            assert len(loaded.list_devices()) == len(registry.list_devices())
        finally:
            path.unlink()


class TestDeviceManager:
    def test_execute_on(self, device_manager):
        result = device_manager.execute("living_room_light", "on")
        assert result.success
        assert device_manager.get_state("living_room_light")["power"] == "on"

    def test_execute_off(self, device_manager):
        device_manager.execute("living_room_light", "on")
        result = device_manager.execute("living_room_light", "off")
        assert result.success
        assert device_manager.get_state("living_room_light")["power"] == "off"

    def test_execute_set(self, device_manager):
        result = device_manager.execute(
            "living_room_ac", "set", {"temperature": 26}
        )
        assert result.success
        assert device_manager.get_state("living_room_ac")["temperature"] == 26

    def test_execute_unknown_device(self, device_manager):
        result = device_manager.execute("nonexistent", "on")
        assert not result.success

    def test_execute_invalid_action(self, device_manager):
        result = device_manager.execute("robot_vacuum", "on")
        assert not result.success  # robot_vacuum only has start/stop

    def test_state_tracking(self, device_manager):
        state1 = device_manager.get_state("living_room_light")
        assert state1["power"] == "off"
        device_manager.execute("living_room_light", "on")
        state2 = device_manager.get_state("living_room_light")
        assert state2["power"] == "on"


class TestCommandResult:
    def test_is_valid(self):
        r = CommandResult(device_id="test", action="on")
        assert r.is_valid

    def test_is_invalid(self):
        r = CommandResult(device_id=None, action=None)
        assert not r.is_valid

    def test_partial_invalid(self):
        r = CommandResult(device_id="test", action=None)
        assert not r.is_valid

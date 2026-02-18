import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.device_registry import Device, DeviceRegistry
from src.core.device_manager import DeviceManager


@pytest.fixture
def sample_devices() -> list[Device]:
    return [
        Device(
            device_id="living_room_light",
            name="거실 조명",
            aliases=["거실 불", "거실 라이트"],
            location="거실",
            device_type="light",
            actions=["on", "off", "up", "down", "set"],
            description="거실 천장 조명",
        ),
        Device(
            device_id="bedroom_light",
            name="침실 조명",
            aliases=["침실 불", "안방 불"],
            location="침실",
            device_type="light",
            actions=["on", "off", "up", "down", "set"],
            description="침실 조명",
        ),
        Device(
            device_id="living_room_ac",
            name="거실 에어컨",
            aliases=["에어컨"],
            location="거실",
            device_type="ac",
            actions=["on", "off", "up", "down", "set"],
            description="거실 에어컨",
        ),
        Device(
            device_id="thermostat",
            name="온도조절기",
            aliases=["보일러", "난방", "히터"],
            location="거실",
            device_type="thermostat",
            actions=["on", "off", "up", "down", "set"],
            description="난방 온도조절기",
        ),
        Device(
            device_id="living_room_tv",
            name="거실 TV",
            aliases=["TV", "티비", "텔레비전"],
            location="거실",
            device_type="tv",
            actions=["on", "off", "up", "down", "set"],
            description="거실 TV",
        ),
        Device(
            device_id="robot_vacuum",
            name="로봇청소기",
            aliases=["청소기", "로봇"],
            location="거실",
            device_type="robot_vacuum",
            actions=["start", "stop"],
            description="로봇청소기",
        ),
        Device(
            device_id="front_door_lock",
            name="현관 도어락",
            aliases=["도어락", "현관문"],
            location="현관",
            device_type="door_lock",
            actions=["lock", "unlock"],
            description="현관 도어락",
        ),
    ]


@pytest.fixture
def registry(sample_devices: list[Device]) -> DeviceRegistry:
    reg = DeviceRegistry()
    for d in sample_devices:
        reg.register(d)
    return reg


@pytest.fixture
def device_manager(registry: DeviceRegistry) -> DeviceManager:
    return DeviceManager(registry)

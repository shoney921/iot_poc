from __future__ import annotations

import logging
from copy import deepcopy

from .device_registry import Device, DeviceRegistry
from .models import ExecutionResult

logger = logging.getLogger(__name__)


class DeviceManager:
    """Mock Device Manager that simulates device execution."""

    def __init__(self, registry: DeviceRegistry) -> None:
        self._registry = registry
        # device_id -> current state dict
        self._states: dict[str, dict] = {}
        self._init_states()

    def _init_states(self) -> None:
        """Initialize default states for all registered devices."""
        for device in self._registry.list_devices():
            self._states[device.device_id] = self._default_state(device)

    def _default_state(self, device: Device) -> dict:
        """Generate a default state based on device type."""
        base = {"power": "off"}
        type_defaults = {
            "light": {"power": "off", "brightness": 100},
            "thermostat": {"power": "off", "temperature": 22, "mode": "auto"},
            "ac": {"power": "off", "temperature": 24, "mode": "cool"},
            "fan": {"power": "off", "speed": 1},
            "tv": {"power": "off", "channel": 1, "volume": 10},
            "speaker": {"power": "off", "volume": 5},
            "curtain": {"power": "off", "position": 0},
            "humidifier": {"power": "off", "humidity": 50},
            "robot_vacuum": {"power": "off", "mode": "auto"},
            "door_lock": {"locked": True},
        }
        return type_defaults.get(device.device_type, base)

    def register(self, device: Device) -> None:
        self._registry.register(device)
        self._states[device.device_id] = self._default_state(device)

    def get_device(self, device_id: str) -> Device | None:
        return self._registry.get_device(device_id)

    def list_devices(self) -> list[Device]:
        return self._registry.list_devices()

    def get_state(self, device_id: str) -> dict | None:
        return deepcopy(self._states.get(device_id))

    def execute(
        self, device_id: str, action: str, params: dict | None = None
    ) -> ExecutionResult:
        params = params or {}
        device = self._registry.get_device(device_id)

        if device is None:
            return ExecutionResult(
                success=False,
                device_id=device_id,
                action=action,
                params=params,
                message=f"Device '{device_id}' not found",
            )

        if action not in device.actions:
            return ExecutionResult(
                success=False,
                device_id=device_id,
                action=action,
                params=params,
                message=f"Action '{action}' not supported by '{device_id}'. "
                f"Available: {device.actions}",
            )

        prev_state = deepcopy(self._states.get(device_id, {}))
        new_state = deepcopy(prev_state)

        # Simulate state changes
        if action == "on":
            new_state["power"] = "on"
        elif action == "off":
            new_state["power"] = "off"
        elif action == "set":
            for k, v in params.items():
                if k in new_state:
                    new_state[k] = v
        elif action == "up":
            key = params.get("key", self._default_adjustable_key(device))
            if key and key in new_state and isinstance(new_state[key], (int, float)):
                step = params.get("step", 1)
                new_state[key] = new_state[key] + step
        elif action == "down":
            key = params.get("key", self._default_adjustable_key(device))
            if key and key in new_state and isinstance(new_state[key], (int, float)):
                step = params.get("step", 1)
                new_state[key] = new_state[key] - step
        # Special actions
        elif action == "lock":
            new_state["locked"] = True
        elif action == "unlock":
            new_state["locked"] = False
        elif action == "start":
            new_state["power"] = "on"
        elif action == "stop":
            new_state["power"] = "off"

        self._states[device_id] = new_state

        msg = (
            f"[MOCK] {device.name}({device_id}): {action} "
            f"| params={params} | {prev_state} → {new_state}"
        )
        logger.info(msg)

        return ExecutionResult(
            success=True,
            device_id=device_id,
            action=action,
            params=params,
            message=msg,
            previous_state=prev_state,
            new_state=new_state,
        )

    def _default_adjustable_key(self, device: Device) -> str | None:
        type_keys = {
            "light": "brightness",
            "thermostat": "temperature",
            "ac": "temperature",
            "fan": "speed",
            "tv": "volume",
            "speaker": "volume",
            "humidifier": "humidity",
        }
        return type_keys.get(device.device_type)

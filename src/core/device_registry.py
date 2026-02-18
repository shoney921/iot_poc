from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Device:
    device_id: str          # e.g. "living_room_light"
    name: str               # e.g. "거실 조명"
    aliases: list[str]      # e.g. ["거실 불", "거실 라이트"]
    location: str           # e.g. "거실"
    device_type: str        # e.g. "light"
    actions: list[str]      # e.g. ["on", "off", "dim"]
    description: str = ""   # e.g. "거실 천장 조명, 밝기 조절 가능"

    @classmethod
    def from_dict(cls, d: dict) -> Device:
        return cls(
            device_id=d["device_id"],
            name=d["name"],
            aliases=d.get("aliases", []),
            location=d.get("location", ""),
            device_type=d.get("device_type", ""),
            actions=d.get("actions", []),
            description=d.get("description", ""),
        )

    def to_dict(self) -> dict:
        return {
            "device_id": self.device_id,
            "name": self.name,
            "aliases": self.aliases,
            "location": self.location,
            "device_type": self.device_type,
            "actions": self.actions,
            "description": self.description,
        }


class DeviceRegistry:
    """In-memory registry of all known devices."""

    def __init__(self) -> None:
        self._devices: dict[str, Device] = {}

    def register(self, device: Device) -> None:
        self._devices[device.device_id] = device

    def get_device(self, device_id: str) -> Device | None:
        return self._devices.get(device_id)

    def list_devices(self) -> list[Device]:
        return list(self._devices.values())

    def find_by_type(self, device_type: str) -> list[Device]:
        return [d for d in self._devices.values() if d.device_type == device_type]

    def find_by_location(self, location: str) -> list[Device]:
        return [d for d in self._devices.values() if d.location == location]

    @classmethod
    def from_json(cls, path: str | Path) -> DeviceRegistry:
        path = Path(path)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        registry = cls()
        devices = data if isinstance(data, list) else data.get("devices", [])
        for item in devices:
            registry.register(Device.from_dict(item))
        return registry

    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        data = {"devices": [d.to_dict() for d in self._devices.values()]}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

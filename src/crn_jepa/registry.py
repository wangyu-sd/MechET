"""Small registries for executors and dataset adapters."""

from __future__ import annotations

from typing import Any


class Registry:
    def __init__(self, name: str) -> None:
        self.name = name
        self._items: dict[str, Any] = {}

    def register(self, key: str, value: Any) -> None:
        key = str(key).strip()
        if not key:
            raise ValueError("registry key must be non-empty")
        if key in self._items and self._items[key] is not value:
            raise KeyError(f"{self.name} key already registered: {key}")
        self._items[key] = value

    def get(self, key: str) -> Any:
        try:
            return self._items[key]
        except KeyError as exc:
            known = ", ".join(sorted(self._items)) or "<none>"
            raise KeyError(f"unknown {self.name} {key}; known: {known}") from exc

    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._items))


EXECUTORS = Registry("executor")
SOURCE_ADAPTERS = Registry("source adapter")

"""Explicit plugin loading for domain-specific executors/proposers."""

from __future__ import annotations

import importlib
from typing import Any


def load_object(spec: str) -> Any:
    """Load module:attribute without implicit discovery."""
    if ":" not in spec:
        raise ValueError("plugin spec must be module:attribute")
    module_name, attribute = spec.split(":", 1)
    module = importlib.import_module(module_name)
    try:
        return getattr(module, attribute)
    except AttributeError as exc:
        raise AttributeError(
            f"plugin attribute not found: {module_name}:{attribute}"
        ) from exc


def instantiate(spec: str, **kwargs: Any) -> Any:
    value = load_object(spec)
    if isinstance(value, type):
        return value(**kwargs)
    if callable(value) and kwargs:
        return value(**kwargs)
    return value

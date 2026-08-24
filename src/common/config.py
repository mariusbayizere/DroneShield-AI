"""YAML-based configuration loader shared by every module.

Usage:
    from src.common.config import load_config
    cfg = load_config()               # loads configs/default.yaml
    cfg = load_config("configs/foo.yaml")

Config values are accessed as attributes or dict-style keys via `Config`,
a thin wrapper around a nested dict.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


class Config:
    """Read-only nested-dict wrapper allowing attribute or item access."""

    def __init__(self, data: dict[str, Any]):
        self._data = data

    def __getattr__(self, name: str) -> Any:
        try:
            value = self._data[name]
        except KeyError as exc:
            raise AttributeError(f"No config key '{name}'") from exc
        if isinstance(value, dict):
            return Config(value)
        return value

    def __getitem__(self, key: str) -> Any:
        return self.__getattr__(key)

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def to_dict(self) -> dict[str, Any]:
        return self._data

    def __repr__(self) -> str:
        return f"Config({self._data!r})"


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Config:
    """Load a YAML config file into a `Config` object."""
    path = Path(path)
    if not path.is_absolute():
        # Resolve relative to repo root so this works regardless of CWD.
        repo_root = Path(__file__).resolve().parents[2]
        candidate = repo_root / path
        path = candidate if candidate.exists() else path
    with open(path) as f:
        data = yaml.safe_load(f)
    return Config(data)

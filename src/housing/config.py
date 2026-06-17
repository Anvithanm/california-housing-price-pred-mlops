"""Configuration loading.

Loads ``config/config.yaml`` into a nested dict and exposes a small helper so
the rest of the package never hard-codes paths or hyperparameters.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import yaml

# Project root = two levels up from this file (src/housing/config.py -> repo root)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_CONFIG_PATH = os.path.join(ROOT_DIR, "config", "config.yaml")


@lru_cache(maxsize=None)
def load_config(path: str | None = None) -> dict[str, Any]:
    """Load and cache the YAML config.

    The ``CONFIG_PATH`` env var overrides the default location, which is handy
    for tests and alternate environments.
    """
    path = path or os.environ.get("CONFIG_PATH", DEFAULT_CONFIG_PATH)
    with open(path, "r") as fh:
        return yaml.safe_load(fh)


def abs_path(relative: str) -> str:
    """Resolve a config-relative path against the project root."""
    return relative if os.path.isabs(relative) else os.path.join(ROOT_DIR, relative)

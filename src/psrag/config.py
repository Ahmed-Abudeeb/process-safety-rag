"""Configuration loading.

All tunables (model names, paths, retrieval knobs) live in ``config.yaml`` at the
repository root so experiments are reproducible and nothing is hard-coded in the
pipeline modules.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

#: Repository root (``src/psrag/config.py`` -> two levels up from ``src``).
ROOT: Path = Path(__file__).resolve().parents[2]


class Config(dict):
    """A dict with attribute access and path helpers.

    ``cfg.paths.raw_dir`` and ``cfg["paths"]["raw_dir"]`` are equivalent.
    """

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as exc:  # pragma: no cover - mirrors normal attribute errors
            raise AttributeError(key) from exc
        return Config(value) if isinstance(value, dict) else value

    def path(self, key: str) -> Path:
        """Return ``paths.<key>`` resolved against the repository root."""
        p = Path(self["paths"][key])
        return p if p.is_absolute() else ROOT / p


@lru_cache(maxsize=4)
def load_config(path: str | None = None) -> Config:
    """Load ``config.yaml`` (or ``$PSRAG_CONFIG`` / an explicit path)."""
    cfg_path = Path(path or os.environ.get("PSRAG_CONFIG", ROOT / "config.yaml"))
    with open(cfg_path, encoding="utf-8") as fh:
        return Config(yaml.safe_load(fh))

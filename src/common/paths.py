"""Read data and output locations from .env, so no personal path is ever hard-coded.

Usage:
    from src.common.paths import NIH_ROOT, DATA_ROOT, OUTPUT_ROOT
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _get(name: str) -> Path:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env and fill in the paths.")
    return Path(value).expanduser()


NIH_ROOT = _get("NIH_ROOT")
DATA_ROOT = _get("DATA_ROOT")
OUTPUT_ROOT = _get("OUTPUT_ROOT")

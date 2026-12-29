"""Load a run config (YAML) and resolve ${run_name} placeholders.

Usage:
    from src.common.config import load_config
    cfg = load_config("configs/resnet50_p50_s1.yaml")
    cfg["training"]["lr"]
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _resolve(value: Any, run_name: str) -> Any:
    if isinstance(value, str):
        return value.replace("${run_name}", run_name)
    if isinstance(value, dict):
        return {k: _resolve(v, run_name) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v, run_name) for v in value]
    return value


def load_config(path: str | Path) -> dict:
    path = Path(path)
    with path.open() as f:
        cfg = yaml.safe_load(f)
    run_name = cfg.get("run_name") or path.stem
    if run_name != path.stem:
        raise ValueError(
            f"run_name '{run_name}' does not match the file name '{path.stem}'. "
            "Keep them identical so outputs can be traced to their config."
        )
    return _resolve(cfg, run_name)

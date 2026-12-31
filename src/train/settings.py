import hashlib
import json
import os
import platform
import random
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv

from src.common.config import load_config
from src.common.seed import set_seed

TRAINING_DEFAULTS = {
    "weight_decay": 0.05,
    "max_epochs": 10,
    "warmup_epochs": 1,
    "early_stopping_metric": "val_auroc_clean",
    "early_stopping_patience": 3,
    "num_workers": 4,
    "mixed_precision": True,
    "grad_clip_norm": 1.0,
    "freeze_backbone": False,
}
REQUIRED = {
    "model": ["name"],
    "data": ["task", "shortcut_level", "image_size"],
    "training": ["seed", "lr", "batch_size"],
    "output": ["checkpoint_dir", "predictions_file"],
}
SMOKE_LIMITS = {"train": 140, "val": 20, "test": 40}
LIBRARIES = [
    "torch", "torchvision", "timm", "transformers", "captum",
    "scikit-learn", "pandas", "numpy", "pillow", "pyyaml",
]


def root_folder(name):
    load_dotenv()
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name} is not set. Add it to .env or the environment")
    return Path(value).expanduser()


def load_run_config(path):
    config = load_config(path)
    for section, keys in REQUIRED.items():
        missing = [key for key in keys if key not in config.get(section, {})]
        if missing:
            raise ValueError(f"{path}: section {section} is missing {missing}")
    training = config["training"]
    unknown = set(training) - set(TRAINING_DEFAULTS) - set(REQUIRED["training"])
    if unknown:
        raise ValueError(f"{path}: unknown training settings {sorted(unknown)}")
    config["training"] = {**TRAINING_DEFAULTS, **training}
    for key in ("lr", "weight_decay"):
        config["training"][key] = float(config["training"][key])
    if config["training"]["early_stopping_metric"] != "val_auroc_clean":
        raise ValueError("early_stopping_metric must be val_auroc_clean")
    if config["data"]["task"] != "cardiomegaly" or config["data"]["image_size"] != 224:
        raise ValueError("Only task cardiomegaly at image_size 224 is supported")
    return config


def apply_smoke(config):
    old_name = config["run_name"]
    new_name = f"{old_name}_smoke"
    return {
        **config,
        "run_name": new_name,
        "training": {**config["training"], "max_epochs": 1, "warmup_epochs": 0.5},
        "output": {k: v.replace(old_name, new_name) for k, v in config["output"].items()},
        "smoke_limits": dict(SMOKE_LIMITS),
    }


def split_file_hash():
    path = root_folder("DATA_ROOT") / "splits" / "cardiomegaly_split.csv"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_folder(config):
    return root_folder("OUTPUT_ROOT") / config["output"]["checkpoint_dir"]


def prediction_paths(config):
    test_path = root_folder("OUTPUT_ROOT") / config["output"]["predictions_file"]
    return test_path, test_path.with_name(f"{test_path.stem}_val{test_path.suffix}")


def enable_determinism():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def seed_epoch(seed, epoch):
    combined = seed * 1000 + epoch
    set_seed(combined)
    return combined


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return f"{device.type} ({platform.platform()})"


def git_state():
    project = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=project, capture_output=True, text=True
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=project, capture_output=True, text=True
        )
    except FileNotFoundError:
        return {"commit": None, "uncommitted_changes": None}
    if commit.returncode != 0:
        return {"commit": None, "uncommitted_changes": None}
    return {"commit": commit.stdout.strip(), "uncommitted_changes": bool(status.stdout.strip())}


def library_versions():
    versions = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def save_json(data, path):
    temporary = Path(f"{path}.tmp")
    temporary.write_text(json.dumps(data, indent=2))
    os.replace(temporary, path)


def save_checkpoint(state, path):
    temporary = Path(f"{path}.tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)

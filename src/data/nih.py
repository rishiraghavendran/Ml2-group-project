"""Read the raw NIH ChestX-ray14 download: label table and image locations.

Works with both the Kaggle mirror (images_001/images/*.png ... images_012/images/*.png,
Data_Entry_2017.csv) and the official NIH layout (images_*/ or a flat images/ folder,
Data_Entry_2017_v2020.csv).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

TASK_LABEL = "Cardiomegaly"


def find_label_csv(nih_root: Path) -> Path:
    candidates = sorted(nih_root.rglob("Data_Entry_2017*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No Data_Entry_2017*.csv found under {nih_root}. "
            "Check NIH_ROOT in your .env and that the download finished."
        )
    return candidates[0]


def load_metadata(nih_root: Path) -> pd.DataFrame:
    """One row per image: image_id, patient_id, label (0/1 for Cardiomegaly), view."""
    raw = pd.read_csv(find_label_csv(nih_root))
    df = pd.DataFrame(
        {
            "image_id": raw["Image Index"].astype(str),
            "patient_id": raw["Patient ID"].astype(int),
            "label": raw["Finding Labels"]
            .astype(str)
            .str.split("|")
            .apply(lambda labels: int(TASK_LABEL in labels)),
            "view": raw["View Position"].astype(str).str.upper(),
        }
    )
    if df["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs in the label table.")
    return df


def index_image_paths(nih_root: Path) -> dict[str, Path]:
    """Map image_id -> full path for every PNG under nih_root (takes ~1 min for 112k files)."""
    paths = {p.name: p for p in nih_root.rglob("*.png")}
    if not paths:
        raise FileNotFoundError(f"No PNG images found under {nih_root}. Has the download been unzipped?")
    return paths

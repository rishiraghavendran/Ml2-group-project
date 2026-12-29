"""Step 6: the PyTorch Dataset everyone uses for training, prediction and explanations.

Examples:
    from src.data.dataset import CXRDataset, normalization_for

    # Training with the tag on 50% of positive training images, with augmentation
    train = CXRDataset("train", shortcut_level=50, augment=True, **normalization_for("resnet50"))

    # Clean validation (never tagged)
    val = CXRDataset("val", **normalization_for("resnet50"))

    # Counterfactual test versions for Stage A
    test_tag = CXRDataset("test", version="tag", **normalization_for("deit_s"))

    # Only the 300 fixed explanation images, tagged
    expl = CXRDataset("test", version="tag", subset="explain", **normalization_for("dinov2_b"))

Order of operations for every image:
    load 224x224 grayscale -> augmentation (train only) -> tag / control at its FIXED position
    -> [0, 1] tensor -> 3 channels -> per-model normalisation.
The tag is added AFTER augmentation, so it never moves, rotates or changes brightness.

Each item is a dict: image (3x224x224 float tensor), label (float tensor), image_id, patient_id.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from src.data.tags import apply_version

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalization_for(model_name: str) -> dict:
    """Mean/std per model. RAD-DINO: read the values from its own image processor."""
    if model_name in {"resnet50", "deit_s", "dinov2_b"}:
        return {"mean": IMAGENET_MEAN, "std": IMAGENET_STD}
    if model_name == "rad_dino":
        from transformers import AutoImageProcessor

        proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino")
        return {"mean": tuple(proc.image_mean), "std": tuple(proc.image_std)}
    raise ValueError(f"Unknown model '{model_name}'.")


def _augmentation() -> transforms.Compose:
    # Small, anatomy-preserving changes; NO horizontal flip (the heart is on one side).
    return transforms.Compose([
        transforms.RandomAffine(degrees=5, translate=(0.03, 0.03), fill=0),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
    ])


class CXRDataset(Dataset):
    def __init__(self, split: str, shortcut_level: int = 0, version: str = "original",
                 subset: str | None = None, augment: bool = False,
                 mean=IMAGENET_MEAN, std=IMAGENET_STD,
                 data_root: str | Path | None = None):
        """
        split:          "train" | "val" | "test"
        shortcut_level: 0 | 50 | 100 (train only): which positives carry the tag
        version:        "original" | "tag" | "control" (val/test only): applied to EVERY image
        subset:         None | "explain" (300 images) | "occlusion" (100 images); test only
        augment:        True for training only
        """
        if data_root is None:
            from src.common.paths import DATA_ROOT
            data_root = DATA_ROOT
        self.root = Path(data_root)
        df = pd.read_csv(self.root / "splits" / "cardiomegaly_split.csv")
        df = df[df["split"] == split]

        if split == "train":
            if version != "original":
                raise ValueError("For training, use shortcut_level; version is for val/test.")
            if shortcut_level not in (0, 50, 100):
                raise ValueError("shortcut_level must be 0, 50 or 100.")
            self.tagged = (df[f"tag_p{shortcut_level}"] if shortcut_level else
                           pd.Series(False, index=df.index)).to_numpy()
        else:
            if shortcut_level != 0:
                raise ValueError("Val/test are never tagged by shortcut_level; use version='tag'.")
            self.tagged = None

        if subset == "explain":
            df = df[df["in_explain_set"]]
        elif subset == "occlusion":
            df = df[df["in_occlusion_set"]]
        elif subset is not None:
            raise ValueError("subset must be None, 'explain' or 'occlusion'.")
        if self.tagged is not None and subset is not None:
            raise ValueError("Subsets are for the test split only.")

        self.df = df.reset_index(drop=True)
        self.version = version
        self.augment = _augmentation() if augment else None
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean, std)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        row = self.df.iloc[i]
        img = Image.open(self.root / "images_224" / row["image_id"]).convert("L")
        if self.augment is not None:
            img = self.augment(img)
        arr = np.asarray(img, dtype=np.uint8)

        if self.tagged is not None:           # training: tag chosen per image by the split file
            if self.tagged[i]:
                arr = apply_version(arr, "tag")
        else:                                 # val/test: same version for every image
            arr = apply_version(arr, self.version)

        x = self.to_tensor(Image.fromarray(arr))  # 1x224x224 in [0, 1]
        x = self.normalize(x.repeat(3, 1, 1))
        return {
            "image": x,
            "label": torch.tensor(float(row["label"])),
            "image_id": row["image_id"],
            "patient_id": int(row["patient_id"]),
        }

    def pos_weight(self) -> torch.Tensor:
        """For BCEWithLogitsLoss(pos_weight=...): negatives / positives."""
        n_pos = int(self.df["label"].sum())
        return torch.tensor((len(self.df) - n_pos) / max(n_pos, 1))

"""Step 7: final check before the pull request. Run it and paste the output into the PR.

Run:
    python -m src.data.check_data
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image

from src.data.tags import control_mask, tag_mask, text_mask


def main() -> None:
    from src.common.paths import DATA_ROOT

    problems = []
    split = pd.read_csv(DATA_ROOT / "splits" / "cardiomegaly_split.csv")

    # Split
    if (split.groupby("patient_id")["split"].nunique() > 1).any():
        problems.append("patient in more than one split")
    for s in ["train", "val", "test"]:
        part = split[split["split"] == s]
        ratio = (part["label"] == 0).sum() / max(part["label"].sum(), 1)
        print(f"{s:5s}: {len(part):6d} images, {int(part['label'].sum()):5d} positives, neg:pos = {ratio:.2f}")
    if ((split["tag_p50"] | split["tag_p100"]) & ((split["split"] != "train") | (split["label"] == 0))).any():
        problems.append("tag assigned outside training positives")

    # Images
    img_dir = DATA_ROOT / "images_224"
    missing = [i for i in split["image_id"] if not (img_dir / i).exists()]
    if missing:
        problems.append(f"{len(missing)} resized images missing")
    else:
        sample = Image.open(img_dir / split["image_id"].iloc[0])
        print(f"Resized images: {len(split)} present, e.g. size {sample.size}, mode {sample.mode}")

    # Masks
    for name, fn in [("tag_mask.npy", tag_mask), ("text_mask.npy", text_mask), ("control_mask.npy", control_mask)]:
        saved = np.load(DATA_ROOT / "masks" / name)
        if not np.array_equal(saved, fn()):
            problems.append(f"{name} differs from the code (tag changed after freezing?)")

    # Test sets
    test_ids = split.loc[split["split"] == "test", "image_id"]
    for v in ["original", "tag", "control"]:
        n = sum((DATA_ROOT / "test_sets" / v / i).exists() for i in test_ids)
        print(f"test_sets/{v}: {n} of {len(test_ids)}")
        if n != len(test_ids):
            problems.append(f"test_sets/{v} incomplete")

    print("\nALL CHECKS PASSED" if not problems else "\nPROBLEMS:\n- " + "\n- ".join(problems))


if __name__ == "__main__":
    main()

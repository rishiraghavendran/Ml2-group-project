"""Step 5: write the counterfactual test sets and the group sets.

Run (after tags.py):
    python -m src.data.make_test_sets

Writes, for every test image:
    DATA_ROOT/test_sets/original/<image_id>
    DATA_ROOT/test_sets/tag/<image_id>
    DATA_ROOT/test_sets/control/<image_id>
and DATA_ROOT/test_sets/groups.csv with the version each image takes in the
aligned set (positives tagged, negatives original) and the conflicting set
(positives original, negatives tagged).

The same versions can also be produced on the fly with src.data.dataset.CXRDataset
(version="tag" etc.); the files here are for anyone who prefers plain images.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.data.tags import apply_version, control_mask, tag_mask

VERSIONS = ("original", "tag", "control")


def main() -> None:
    from src.common.paths import DATA_ROOT

    split = pd.read_csv(DATA_ROOT / "splits" / "cardiomegaly_split.csv")
    test = split[split["split"] == "test"].reset_index(drop=True)
    out_root = DATA_ROOT / "test_sets"
    for v in VERSIONS:
        (out_root / v).mkdir(parents=True, exist_ok=True)

    t_mask, c_mask = tag_mask(), control_mask()
    for image_id in tqdm(test["image_id"], desc="test images"):
        img = np.asarray(Image.open(DATA_ROOT / "images_224" / image_id).convert("L"))
        for v in VERSIONS:
            out = apply_version(img, v)
            # Safety checks: only the intended pixels may change.
            changed = out != img
            if v == "tag":
                assert not (changed & ~t_mask).any(), f"tag changed pixels outside the mask: {image_id}"
            if v == "control":
                assert not (changed & ~c_mask).any(), f"control changed pixels outside the box: {image_id}"
            Image.fromarray(out).save(out_root / v / image_id)

    groups = test[["image_id", "patient_id", "label", "in_explain_set", "in_occlusion_set"]].copy()
    groups["aligned_version"] = np.where(groups["label"] == 1, "tag", "original")
    groups["conflicting_version"] = np.where(groups["label"] == 1, "original", "tag")
    groups.to_csv(out_root / "groups.csv", index=False)
    print(f"Wrote {len(test)} test images x {len(VERSIONS)} versions and groups.csv to {out_root}")


if __name__ == "__main__":
    main()

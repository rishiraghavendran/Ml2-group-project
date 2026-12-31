import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.make_split import build_split
from src.data.tags import tag_mask, text_mask


def make_fake_data(root, n_patients=200):
    root = Path(root)
    rng = np.random.default_rng(0)
    rows = []
    for patient in range(1, n_patients + 1):
        for scan in range(2):
            rows.append({
                "image_id": f"{patient:08d}_{scan:03d}.png",
                "patient_id": patient,
                "label": int(patient % 4 == 0),
                "view": "PA",
            })
    split = build_split(pd.DataFrame(rows), "PA", 3, 42, 5, 2)
    (root / "splits").mkdir(parents=True, exist_ok=True)
    (root / "images_224").mkdir(exist_ok=True)
    (root / "masks").mkdir(exist_ok=True)
    np.save(root / "masks" / "tag_mask.npy", tag_mask())
    np.save(root / "masks" / "text_mask.npy", text_mask())
    for row in split.itertuples():
        coarse = Image.fromarray(rng.integers(50, 150, (14, 14), dtype=np.uint8))
        image = np.array(coarse.resize((224, 224), Image.BILINEAR))
        if row.label == 1:
            image[100:170, 70:160] += 50
        Image.fromarray(image).save(root / "images_224" / row.image_id)
    split.to_csv(root / "splits" / "cardiomegaly_split.csv", index=False)
    return root


if __name__ == "__main__":
    print(make_fake_data(sys.argv[1]))

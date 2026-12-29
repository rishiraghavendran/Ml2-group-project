"""Step 3: resize the images in the split to 224x224 grayscale PNGs, once.

Run:
    python -m src.data.resize              # uses all CPU cores
    python -m src.data.resize --workers 4

Reads DATA_ROOT/splits/cardiomegaly_split.csv, writes DATA_ROOT/images_224/<image_id>.
Images that already exist are skipped, so it is safe to stop and restart.
"""
from __future__ import annotations

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.data.nih import index_image_paths

IMAGE_SIZE = 224


def _resize_one(job: tuple[Path, Path]) -> str | None:
    src, dst = job
    if dst.exists():
        return None
    try:
        with Image.open(src) as img:
            img = img.convert("L")  # a few NIH images are stored as RGBA
            img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
            img.save(dst)
    except Exception as e:  # report and continue; check the list at the end
        return f"{src.name}: {e}"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    from src.common.paths import DATA_ROOT, NIH_ROOT

    split = pd.read_csv(DATA_ROOT / "splits" / "cardiomegaly_split.csv")
    print("Indexing raw images (about a minute)...")
    paths = index_image_paths(NIH_ROOT)
    missing = [i for i in split["image_id"] if i not in paths]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images from the split are missing, e.g. {missing[:3]}")

    out_dir = DATA_ROOT / "images_224"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(paths[i], out_dir / i) for i in split["image_id"]]

    with Pool(args.workers) as pool:
        errors = [e for e in tqdm(pool.imap_unordered(_resize_one, jobs, chunksize=32), total=len(jobs)) if e]

    if errors:
        print(f"\n{len(errors)} images failed:")
        print("\n".join(errors[:20]))
    else:
        print(f"\nDone: {len(jobs)} images in {out_dir}")


if __name__ == "__main__":
    main()

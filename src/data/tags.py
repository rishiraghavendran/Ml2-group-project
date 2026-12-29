"""Step 4: the planted tag and the neutral control patch. FROZEN after 21 Dec (see docs/decisions.md).

The tag follows Sun, Koch & Baumgartner (MICCAI 2023, data/contaminate_data.py): the text
"CXR-ROOM1" in black, FreeMonoBold size 18 at (x=20, y=280) on a 320x320 image. We work at
224x224, so position and font size are scaled by 224/320: size 13 at (14, 196).

The tag is applied as a fixed binary mask (pixels set to 0), so it is identical on every image.
The control patch covers the tag's bounding box with one uniform grey value equal to the mean
intensity of that box in the TAGGED image: same size, position and mean intensity, no text.

Run (after resize.py):
    python -m src.data.tags
Writes DATA_ROOT/masks/tag_mask.npy, control_mask.npy and DATA_ROOT/previews/tag_preview.png.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

IMAGE_SIZE = 224
TAG_TEXT = "CXR-ROOM1"
_SCALE = IMAGE_SIZE / 320
FONT_SIZE = int(round(18 * _SCALE))                              # 13
TAG_POSITION = (int(round(20 * _SCALE)), int(round(280 * _SCALE)))  # (14, 196)
FONT_PATH = Path(__file__).resolve().parents[2] / "assets" / "fonts" / "FreeMonoBold.ttf"


@lru_cache(maxsize=1)
def tag_mask() -> np.ndarray:
    """Boolean (224, 224) mask: True where the tag text is."""
    if not FONT_PATH.exists():
        raise FileNotFoundError(f"Font not found: {FONT_PATH}. It must be in the repo (assets/fonts).")
    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    font = ImageFont.truetype(str(FONT_PATH), FONT_SIZE)
    ImageDraw.Draw(canvas).text(TAG_POSITION, TAG_TEXT, font=font, fill=255)
    mask = np.asarray(canvas) >= 128
    assert mask.any(), "Tag mask is empty."
    return mask


@lru_cache(maxsize=1)
def control_mask() -> np.ndarray:
    """Boolean (224, 224) mask: the tag's bounding box."""
    m = tag_mask()
    rows, cols = np.where(m)
    box = np.zeros_like(m)
    box[rows.min(): rows.max() + 1, cols.min(): cols.max() + 1] = True
    return box


def apply_tag(img: np.ndarray) -> np.ndarray:
    """img: uint8 (224, 224) grayscale. Returns a copy with the tag drawn in black."""
    _check(img)
    out = img.copy()
    out[tag_mask()] = 0
    return out


def apply_control(img: np.ndarray) -> np.ndarray:
    """img: uint8 (224, 224) grayscale. Returns a copy with the neutral control patch."""
    _check(img)
    box = control_mask()
    mean_tagged = apply_tag(img)[box].mean()
    out = img.copy()
    out[box] = np.uint8(round(float(mean_tagged)))
    return out


def apply_version(img: np.ndarray, version: str) -> np.ndarray:
    if version == "original":
        return img
    if version == "tag":
        return apply_tag(img)
    if version == "control":
        return apply_control(img)
    raise ValueError(f"Unknown version '{version}' (use original / tag / control).")


def _check(img: np.ndarray) -> None:
    if img.dtype != np.uint8 or img.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Expected uint8 ({IMAGE_SIZE}, {IMAGE_SIZE}), got {img.dtype} {img.shape}.")


def main() -> None:
    import pandas as pd

    from src.common.paths import DATA_ROOT

    mask_dir = DATA_ROOT / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    np.save(mask_dir / "tag_mask.npy", tag_mask())
    np.save(mask_dir / "control_mask.npy", control_mask())
    print(f"Tag: {int(tag_mask().sum())} pixels; control box: {int(control_mask().sum())} pixels "
          f"({control_mask().mean():.2%} of the image). Saved to {mask_dir}")

    # Preview: 3 test images x (original | tag | control), enlarged 2x, for a visual check.
    split = pd.read_csv(DATA_ROOT / "splits" / "cardiomegaly_split.csv")
    ids = split.loc[split["split"] == "test", "image_id"].head(3).tolist()
    tiles = []
    for image_id in ids:
        img = np.asarray(Image.open(DATA_ROOT / "images_224" / image_id).convert("L"))
        row = np.concatenate([img, apply_tag(img), apply_control(img)], axis=1)
        tiles.append(row)
    sheet = Image.fromarray(np.concatenate(tiles, axis=0)).resize(
        (IMAGE_SIZE * 3 * 2, IMAGE_SIZE * len(ids) * 2), Image.NEAREST)
    prev_dir = DATA_ROOT / "previews"
    prev_dir.mkdir(parents=True, exist_ok=True)
    sheet.save(prev_dir / "tag_preview.png")
    print(f"Preview (columns: original | tag | control): {prev_dir / 'tag_preview.png'}")


if __name__ == "__main__":
    main()

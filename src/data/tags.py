"""Step 4: the planted tag and the neutral control patch. FROZEN once the data PR is merged.

The tag text follows Sun, Koch & Baumgartner (MICCAI 2023, data/contaminate_data.py): "CXR-ROOM1",
FreeMonoBold size 18 at (x=20, y=280) on a 320x320 image. We work at 224x224, so position and font
size are scaled by 224/320: size 13 at (14, 196).

Deviation from Sun et al. (see docs/decisions.md): the black text is drawn on a small WHITE label
box, like a real hospital label. Plain black text is invisible where the X-ray corner is already
black, which would make the tag's visibility, and therefore its effect, depend on the image.

- tag_mask():     the label box (white box + text). This is the "tag region".
- text_mask():    the text pixels inside the box.
- control_mask(): the same box; the control patch fills it with ONE grey value equal to the mean
                  intensity of the box in the tagged image (same size, position, mean intensity,
                  no text pattern).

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
FONT_SIZE = int(round(18 * _SCALE))                                 # 13
TAG_POSITION = (int(round(20 * _SCALE)), int(round(280 * _SCALE)))  # (14, 196)
LABEL_PADDING = 2                                                   # white margin around the text, px
FONT_PATH = Path(__file__).resolve().parents[2] / "assets" / "fonts" / "FreeMonoBold.ttf"


@lru_cache(maxsize=1)
def text_mask() -> np.ndarray:
    """Boolean (224, 224) mask: True on the text pixels."""
    if not FONT_PATH.exists():
        raise FileNotFoundError(f"Font not found: {FONT_PATH}. It must be in the repo (assets/fonts).")
    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    font = ImageFont.truetype(str(FONT_PATH), FONT_SIZE)
    ImageDraw.Draw(canvas).text(TAG_POSITION, TAG_TEXT, font=font, fill=255)
    mask = np.asarray(canvas) >= 128
    assert mask.any(), "Text mask is empty."
    return mask


@lru_cache(maxsize=1)
def tag_mask() -> np.ndarray:
    """Boolean (224, 224) mask: the whole label (text bounding box + padding)."""
    rows, cols = np.where(text_mask())
    p = LABEL_PADDING
    box = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
    box[max(rows.min() - p, 0): min(rows.max() + p + 1, IMAGE_SIZE),
        max(cols.min() - p, 0): min(cols.max() + p + 1, IMAGE_SIZE)] = True
    return box


@lru_cache(maxsize=1)
def control_mask() -> np.ndarray:
    """Boolean (224, 224) mask: same box as the tag."""
    return tag_mask().copy()


def apply_tag(img: np.ndarray) -> np.ndarray:
    """img: uint8 (224, 224) grayscale. Returns a copy with the label: white box, black text."""
    _check(img)
    out = img.copy()
    out[tag_mask()] = 255
    out[text_mask()] = 0
    return out


def apply_control(img: np.ndarray) -> np.ndarray:
    """img: uint8 (224, 224) grayscale. Returns a copy with the neutral control patch."""
    _check(img)
    box = control_mask()
    out = img.copy()
    out[box] = np.uint8(round(float(apply_tag(img)[box].mean())))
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
    np.save(mask_dir / "text_mask.npy", text_mask())
    np.save(mask_dir / "control_mask.npy", control_mask())
    print(f"Label box: {int(tag_mask().sum())} pixels ({tag_mask().mean():.2%} of the image); "
          f"text: {int(text_mask().sum())} pixels. Saved to {mask_dir}")

    # Preview: 4 test images (incl. dark and bright corners) x (original | tag | control), enlarged 2x.
    split = pd.read_csv(DATA_ROOT / "splits" / "cardiomegaly_split.csv")
    ids = split.loc[split["split"] == "test", "image_id"].head(4).tolist()
    rows = []
    for image_id in ids:
        img = np.asarray(Image.open(DATA_ROOT / "images_224" / image_id).convert("L"))
        rows.append(np.concatenate([img, apply_tag(img), apply_control(img)], axis=1))
    sheet = Image.fromarray(np.concatenate(rows, axis=0)).resize(
        (IMAGE_SIZE * 3 * 2, IMAGE_SIZE * len(ids) * 2), Image.NEAREST)
    prev_dir = DATA_ROOT / "previews"
    prev_dir.mkdir(parents=True, exist_ok=True)
    sheet.save(prev_dir / "tag_preview.png")
    print(f"Preview (columns: original | tag | control): {prev_dir / 'tag_preview.png'}")


if __name__ == "__main__":
    main()

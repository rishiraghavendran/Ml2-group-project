# Shared file formats

Owner: Sakshi (agree with everyone by **18 Dec**). Change this file only in a pull request that the whole group sees.

All large files live under `OUTPUT_ROOT` or `DATA_ROOT` (set in `.env`), never in git.

## 1. Split file — `DATA_ROOT/splits/cardiomegaly_split.csv` (Rishi)

| Column | Type | Example | Notes |
| --- | --- | --- | --- |
| `image_id` | str | `00000013_005.png` | NIH file name |
| `patient_id` | int | `13` | needed for patient-level bootstrapping |
| `label` | int | `1` | 1 = Cardiomegaly, 0 = not |
| `split` | str | `train` | `train` / `val` / `test` |
| `view` | str | `PA` | X-ray view (`PA` or `AP`) |
| `tag_p50` | bool | `True` | train positives tagged at p = 50% (exactly half) |
| `tag_p100` | bool | `True` | train positives tagged at p = 100% (all) |
| `in_explain_set` | bool | `True` | one of the fixed 300 test images |
| `in_occlusion_set` | bool | `False` | one of the 100-image occlusion subset |

## 2. Prediction files — `OUTPUT_ROOT/predictions/<run_name>.csv` (Nived, Kavisha)

One row per test image per version.

| Column | Type | Example | Notes |
| --- | --- | --- | --- |
| `run_name` | str | `resnet50_p50_s1` | same as the config name |
| `model` | str | `resnet50` | `resnet50` / `deit_s` / `dinov2_b` / `rad_dino` |
| `shortcut_level` | int | `50` | 0 / 50 / 100 |
| `seed` | int | `1` | |
| `image_id` | str | `00000013_005.png` | |
| `patient_id` | int | `13` | |
| `label` | int | `1` | |
| `version` | str | `tag` | `original` / `tag` / `control` |
| `logit` | float | `1.734` | raw logit for Cardiomegaly, before sigmoid |

## 3. Attribution maps — `OUTPUT_ROOT/attributions/<run_name>/<method>/<image_id>.npy` (Nived, Kavisha)

- Computed on the **tag** version of the image, for the Cardiomegaly output.
- `float32` array of shape `(224, 224)`, raw values (no normalisation, no clipping). Stage B does the normalisation.
- Maps produced at patch resolution (e.g. 14x14 for DeiT-S, 16x16 for DINO models) are upsampled bilinearly to 224x224 before saving.
- `method` is one of: `gradcam`, `ig`, `lrp`, `rollout`, `occlusion`.

## 4. Tag masks and test sets (Rishi)

- `DATA_ROOT/masks/tag_mask.npy`: `bool (224, 224)`, `True` on the tag's text pixels.
- `DATA_ROOT/masks/control_mask.npy`: `bool (224, 224)`, `True` on the tag's bounding box (the control patch). Stage B can use the text pixels or this box as the "tag region"; the box suits coarse heatmaps (Lisanne fixes the choice in the analysis plan).
- The tag is always at the same position, so one mask serves all images. Code: `src/data/tags.py`.
- `DATA_ROOT/test_sets/{original,tag,control}/<image_id>`: 224x224 grayscale PNGs for every test image.
- `DATA_ROOT/test_sets/groups.csv`: `image_id, patient_id, label, in_explain_set, in_occlusion_set, aligned_version, conflicting_version`.
- Easiest for everyone: load images with `src.data.dataset.CXRDataset`, which applies the right version and normalisation.

## 5. Result tables — `results/*.csv` (Sakshi, Lisanne)

Small summary tables only (one row per model x level x method), safe to commit.

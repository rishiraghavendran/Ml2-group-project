# src/data — Rishi (review: Kavisha)

Run these in order, from the repository root, with your `.env` filled in.

| Step | Command | Does | Output |
| --- | --- | --- | --- |
| 1 | (download) | NIH ChestX-ray14 into `NIH_ROOT` (see `data/README.md`) | raw images + `Data_Entry_2017.csv` |
| 2 | `python -m src.data.make_split` | Cardiomegaly labels; PA views (default); patient-level 70/10/20 split; all positives + negatives 1:3; tag assignment for p = 50/100; 300-image explanation set and 100-image occlusion subset | `DATA_ROOT/splits/cardiomegaly_split.csv` |
| 3 | `python -m src.data.resize` | Resize the selected images to 224x224 grayscale | `DATA_ROOT/images_224/` |
| 4 | `python -m src.data.tags` | Tag mask ("CXR-ROOM1", as in Sun et al.) and control-patch mask; preview sheet | `DATA_ROOT/masks/`, `DATA_ROOT/previews/tag_preview.png` |
| 5 | `python -m src.data.make_test_sets` | original / tag / control version of every test image; aligned and conflicting groups | `DATA_ROOT/test_sets/` |
| 6 | (used by everyone) | `src.data.dataset.CXRDataset`: loads any split/version with augmentation and per-model normalisation | — |
| 7 | `python -m src.data.check_data` | Final checks; paste the output into the pull request | — |

## Design choices (recorded in docs/decisions.md)

- **Tag**: text "CXR-ROOM1", black, FreeMonoBold, scaled from Sun et al.'s 320 px settings to 224 px (size 13 at x=14, y=196), drawn on a small white label box so it is visible on dark and bright corners alike. The font file is in `assets/fonts/`.
- **Control patch**: the label box filled with one grey value equal to the mean of that box in the tagged image.
- **Tag added after augmentation**, so it never moves, rotates or changes brightness.
- **Exact shares**: p = 50% tags exactly half of the training positives (fixed seed), not "each with probability 0.5".
- **Validation is never tagged**, so early stopping uses clean validation AUROC.
- **Views**: PA only by default (`--views all` for PA + AP); final choice is a group decision.

## Files

`nih.py` (reads the raw download), `make_split.py`, `resize.py`, `tags.py`, `make_test_sets.py`, `dataset.py`, `check_data.py`.

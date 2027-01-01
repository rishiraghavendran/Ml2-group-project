# src/train — Nived (ResNet-50, DeiT-S) and Kavisha (DINOv2, RAD-DINO)

| File to create | Does | Owner | Due |
| --- | --- | --- | --- |
| `models.py` | `build_model(name)` returning a binary classifier for `resnet50` (timm `resnet50.a1_in1k`), `deit_s` (timm `deit_small_patch16_224.fb_in1k`), `dinov2_b` (`facebook/dinov2-base`), `rad_dino` (`microsoft/rad-dino`), all at 224 px | Nived (timm), Kavisha (HF) | 18 Dec |
| `train.py` | `python -m src.train.train --config configs/<run>.yaml`: AdamW, cosine schedule with warm-up, class-weighted BCE, early stopping on clean validation AUROC, saves checkpoint to `OUTPUT_ROOT` | Nived (with Kavisha) | 18 Dec |
| `predict.py` | Writes the prediction CSV (logits for `original`, `tag`, `control` of every test image) | Nived | 21 Dec |

## Run plan (28 runs)

| | p = 0% | p = 50% | p = 100% |
| --- | --- | --- | --- |
| Each of the 4 models | 3 learning rates (best one kept as the p = 0% model) | seeds 1, 2, 3 | seed 1 |

Each pair has 14 runs (3 learning rates + p = 50% and 100% + 2 extra seeds). Learning-rate grids and a runtime benchmark by **21 Dec**; all remaining runs queued by **22 Dec**. Save every checkpoint to the shared `OUTPUT_ROOT`.

The two optional Pneumothorax models for the drain check are trained by **Rishi** with this same script (see `src/drain_check/`).

Config names: `<model>_p<level>_s<seed>.yaml`; for the grid use `<model>_p0_s1_lr<value>.yaml`.

Commands and design choices: `docs/training_and_explanations.md`.

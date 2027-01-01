# Training DINOv2 and RAD-DINO: guide for Kavisha

Everything runs from one Kaggle notebook, `notebooks/02b_dino_runs.ipynb`. It contains all the code, so you don't need to
upload the other files. They are in this repository so you can read them.

## What is where

| You asked for | File |
|---|---|
| Shared training script | `src/train/train.py` (models in `src/train/models.py`) |
| Config template | `configs/template.yaml` |
| Your learning rates and list of runs | `configs/plans/domain_adaptation.yaml` |
| Nived's learning rates and list of runs | `configs/plans/architecture.yaml` |

You don't write the config of each run by hand. The queue creates them from your plan file.

## Learning rates

| Model | Rates tried at p = 0% | Chosen | Best clean validation AUROC |
|---|---|---|---|
| ResNet-50 | 1e-4, 3e-4, 1e-3, 3e-3 | **1e-3** | 0.9505 |
| DeiT-S | 1e-5, 3e-5, 1e-4 | **3e-5** | 0.9467 |
| DINOv2-B | 1e-5, 3e-5, 1e-4 (suggested) | your grid decides | |
| RAD-DINO | 1e-5, 3e-5, 1e-4 (suggested) | your grid decides | |

The DINO rates are a suggestion, copied from the DeiT-S grid. To change them, edit `learning_rates` in the notebook cell
that starts with `%%writefile configs/plans/domain_adaptation.yaml`. Use the same grid for both models, so the pair stays
comparable. Keep the other settings as they are: they are the same for all four models.

## Your 14 runs

- **Grid, 6 runs:** 3 rates x 2 models at p = 0%, seed 1. The best run per model is also its p = 0% model.
- **Remaining, 8 runs:** per model p = 50% with seeds 1, 2 and 3, and p = 100% with seed 1.

## Run it on Kaggle

1. Import `02b_dino_runs.ipynb` (File, Import Notebook).
2. Add Input: `ml2-cardiomegaly-data`.
3. Turn on Internet and choose GPU T4 x2.
4. In the first cell, set `stage = "grid"`.
5. Save Version, Save & Run All (Commit). It runs in the background.
6. Open the finished version and look at the table and at the lines starting with `dinov2_b: best is` and
   `rad_dino: best is`.
7. Back in the editor, Add Input: the output of your own finished notebook. Set `stage = "all"` and save a second
   version. The finished grid runs are skipped and the 8 remaining runs start.

Two versions are safer than one, because a Kaggle session has a time limit.

**If a model says PAUSED:** its best rate is the lowest or highest one tried. Add one more rate on that side to
`learning_rates`, attach your earlier output and run again. To keep the edge rate instead, use for example
`accept_edge = ["rad_dino"]` in the first cell.

**If a version stops early:** when its output was saved, attach it and run again. Finished runs are skipped and
interrupted ones resume.

## Where things are saved

This happens automatically. On Kaggle, `OUTPUT_ROOT` is `/kaggle/working/outputs`, shown under the version's Output tab.

| Path under `OUTPUT_ROOT` | Content |
|---|---|
| `checkpoints/<run_name>/best.pt` | The trained model: best epoch by clean validation AUROC |
| `checkpoints/<run_name>/log.csv` | Loss and AUROC per epoch |
| `checkpoints/<run_name>/run_summary.json`, `config.yaml` | Settings, versions, time, best score |
| `logs/<run_name>.txt` | Full printed output |
| `predictions/<run_name>.csv` | Test logits for original, tag and control images |
| `predictions/<run_name>_val.csv` | Clean validation logits |
| `runs_overview.csv`, `selected_lr.json` | All runs, and the chosen rates |

Run names look like `rad_dino_p50_s2`; grid runs like `rad_dino_p0_s1_lr3e-5`. Don't rename the folders, because
the explanation scripts look them up by name. The finished runs take about 5 GB. `last.pt`, needed only for
resuming, is deleted when a run finishes.

Don't commit checkpoints, predictions or images to GitHub.

## DeiT-S checkpoints for the explanations

All five are trained. They are in the output of Nived's Kaggle notebook; attach it under Add Input once Nived has
shared it with your Kaggle account.

| Shortcut level | Seed | Run name |
|---|---|---|
| 0% | 1 | `deit_s_p0_s1_lr3e-5` |
| 50% | 1, 2, 3 | `deit_s_p50_s1`, `deit_s_p50_s2`, `deit_s_p50_s3` |
| 100% | 1 | `deit_s_p100_s1` |

With `OUTPUT_ROOT` pointing to the `outputs` folder that contains `checkpoints/`:

```python
from src.train.predict import load_run
model, config = load_run("deit_s_p50_s1", "cuda")
```

The model returns one Cardiomegaly logit per image, before the sigmoid. Images must come from `CXRDataset` with
`normalization_for("deit_s")`. To add relevance propagation or rollout to the shared runner, see "Adding another
method" in `docs/training_and_explanations.md`.

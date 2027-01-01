# Training, Grad-CAM and occlusion

How to use `src/train/`, `src/explain/` and `scripts/`. Kavisha's DINO runs have their own guide: `docs/dino_runs.md`.

The notebooks in `notebooks/` are for Kaggle. Each one contains the project files it needs and writes them again when
it runs, so a change in `src/`, `scripts/`, `configs/plans/` or `tests/` must also be made in the notebooks. To rehearse one
on your own computer, copy it to the project folder first and run it there.

## Notebook 1: check the setup

**Own computer:** copy the notebook to the project folder, choose the `.venv` kernel, Run All. It uses the
real data if it is in `data/ml2-data/`, otherwise small generated images in `data/fake/`.

**Kaggle:**

1. Create a notebook from Rishi's dataset page (Code, New Notebook), so the data is attached.
2. File, Import Notebook, and choose `01_shared_training.ipynb`. This can detach the dataset; add it
   again under Input, Add Input.
3. In the settings, turn on Internet and choose the GPU T4 x2 accelerator.
4. Run All.

With the real data the table should show train 4,388, val 652 and test 1,212 images. On Kaggle the
last table should show a Tesla T4 and `mixed_precision` True.

**The notebook writes the files in `src/train/`, `tests/` and the `check_*` configs.** Running it
overwrites them.

## Real runs belong on Kaggle

The font spacing depends on the machine: the tag is 73 px wide in Rishi's data but 75 px on Nived's Mac.
Training draws the tag live, so a real run stops if the drawn tag differs from the saved masks. Smoke
runs only warn. The notebook must print `tag matches data: True` before any real run.

## Notebook 2: learning rates and all runs

`02_learning_rates_and_runs.ipynb` holds everything it needs, so notebook 1 does not have to run first.

**Kaggle:**

1. Import the notebook, add the dataset under Input, turn on Internet, choose GPU T4 x2.
2. Save Version, Save & Run All (Commit). It runs in the background, one model per GPU.
3. Open the finished version. The table shows every run; the files are under Output.

**What it does:** trains the 7 grid runs at p = 0%, picks the best rate per model by clean validation
AUROC, marks that run as the p = 0% model, then trains the 8 remaining runs with that rate.

**Paused model:** if the best rate is the lowest or highest one tried, that model's remaining runs do
not start. Either add a rate to `learning_rates` in the `configs/plans/architecture.yaml` cell, or
accept the edge with `accept_edge = ["resnet50"]` in the first cell. Then continue as below.

**Continue in a new session:** under Input, Add Input, also attach the earlier version's notebook output.
Finished runs are restored and skipped, interrupted ones resume. `stage` in the first cell can be
`"all"`, `"grid"` or `"remaining"`.

**Mac:** the notebook only rehearses the queue on generated images (`configs/plans/rehearsal.yaml`).
Those scores mean nothing.

| Output, under `OUTPUT_ROOT` | Content |
|---|---|
| `runs_overview.csv` | Every run with status, minutes and best clean validation AUROC |
| `selected_lr.json` | Chosen rate and p = 0% model per model, with all grid scores |
| `logs/<run_name>.txt` | Full output of each run |

The same steps as commands:

```bash
python -m scripts.make_configs --plan configs/plans/architecture.yaml
```
```bash
python -m scripts.run_queue --plan configs/plans/architecture.yaml
```
```bash
python -m scripts.select_best_lr --plan configs/plans/architecture.yaml
```

## Notebook 3: Grad-CAM

**Kaggle:** import `03_gradcam.ipynb`, attach the dataset **and** the notebook with the 15 finished runs,
turn on Internet and a GPU, then Save Version, Save & Run All (Commit). One GPU is enough.

It makes maps for the 10 final models (p = 0% with the chosen rate, p = 50% with three seeds, p = 100%) on
the 300 explanation images, all with the tag. Grid runs that were not chosen are left out.

| Output of the version | Content |
|---|---|
| `gradcam_maps.zip` | `attributions/<run_name>/gradcam/<image_id>.npy`; unpack it inside `OUTPUT_ROOT` |
| `gradcam_summary.csv` | One row per run: number of maps, share in the tag, layer, grid |
| `figures/overlays/` | 8 images per run, tag outlined in cyan |

**Reading the maps (Sakshi, Lisanne):** `float32`, 224x224, raw. **Negative values are kept**, because the
shared format says no clipping. Standard Grad-CAM keeps only positive evidence, so use
`np.maximum(map, 0)` before scoring. `mean_positive_share_in_tag` in the summary is only a sanity check, to be
compared with `tag_share_of_image`; it is not a Stage B score.

**The method:** weight each channel by its mean gradient of the Cardiomegaly logit, sum the channels,
upsample bilinearly to 224x224.

| Model | Layer | Tokens dropped | Grid |
|---|---|---|---|
| ResNet-50 | output of `layer4` | none | 7x7 |
| DeiT-S | first LayerNorm of the last block | 1 (CLS) | 14x14 |
| DINOv2-B, RAD-DINO | first LayerNorm of the last block | 1 (CLS), no register tokens | 16x16 |

The transformers use the input side of the last block because the classifier reads only the CLS token: at the
block's output, the patch tokens have zero gradient. Grid and token counts are read from the model. The raw
DeiT-S maps were compared with the `pytorch_grad_cam` library and are identical. That library is not used here because it
clips and rescales each map.

**Adding another method (Rishi, Kavisha):** create the module listed in `METHODS` in
`src/explain/run_explanations.py`, with two functions: `explain(model, images)` returning a tensor of
shape (batch, 224, 224), and `describe(model, images)` returning a dictionary with the settings. An optional
`make_options(config, ...)` returns extra settings that are passed to both, as in `occlusion.py`. The runner loads the
model and tagged images, skips maps that exist and refuses to mix checkpoints or settings. It also stops if the
logits differ from the predictions file.

```bash
python -m src.explain.run_explanations --methods gradcam
```
```bash
python -m src.explain.run_explanations --methods gradcam --runs <run_name> --images explain
```
```bash
python -m src.explain.overlay --runs <run_name>
```

## Notebook 4: occlusion (for Rishi)

Occlusion covers one window at a time and records how much the Cardiomegaly logit falls. A positive value means that
the area raised the logit. The team uses it as a reference, not as a ranked method.

**Kaggle:**

1. Import `04_occlusion.ipynb`.
2. Under Input, attach the dataset and the notebook with the trained models. Several run notebooks can be
   attached at once, such as Nived's and Kavisha's; their runs are combined. The owner must first share a private
   notebook with your Kaggle account.
3. Turn on Internet and a GPU, then Save Version, Save & Run All (Commit).

The first cell can stay as it is. `runs = []` means every final model; otherwise list run names.
`occlusion_options` takes the command options below, such as `["--baseline", "black"]`.

| Output of the version | Content |
|---|---|
| `occlusion_maps.zip` | `attributions/<run_name>/occlusion/<image_id>.npy`; unpack it inside `OUTPUT_ROOT` |
| `occlusion_summary.csv` | One row per run, with the settings used |
| `occlusion_comparison/comparison.md` | Mean or black fill, standard or aligned grid, on 8 images per run |
| `figures/overlays/` | 8 images per run, tag outlined in cyan |

**As commands:**

```bash
python -m src.explain.occlusion --run <run_name> --images occlusion
```
```bash
python -m src.explain.occlusion --run <run_name> --align-to-tag --folder occlusion_aligned
```
```bash
python -m src.explain.compare_occlusion --runs <run_name>
```

| Option | Default | Meaning |
|---|---|---|
| `--images` | `occlusion` | the 100-image subset, `explain` (300), a text file with one id per line, or a CSV with `image_id` |
| `--window`, `--stride` | 16, 16 | in pixels; with a smaller stride, overlapping windows are averaged |
| `--baseline` | `mean` | `mean`: average of that image. `black`: pixel value 0 |
| `--offset` | 0 0 | moves the grid down and right, in pixels |
| `--align-to-tag` | off | starts a window at the tag's top-left corner |
| `--folder` | `occlusion` | output folder; use another name for any other settings |
| `--windows-per-batch` | 128 | lower it if the GPU runs out of memory |

- **Use one setting for all models.** The team default is mean fill on the standard grid.
- The tag is about 73x12 px, so it touches 12 standard windows but only 5 aligned ones. The aligned grid gives
  sharper maps of the tag, but it uses knowledge of where the shortcut is, which a real user would not have. It
  belongs in a side comparison.
- Finished maps are skipped. A folder with other settings or another checkpoint is refused; `--overwrite` deletes
  its maps first.
- Values are raw and signed, as for Grad-CAM.
- With the same settings, the result matches Captum's `Occlusion` (tested). Captum has no grid offset, which is why the script does
  not use it.

## Commands

`DATA_ROOT` and `OUTPUT_ROOT` must be set in `.env` or the environment.

```bash
python -m src.train.train --config configs/resnet50_p50_s1.yaml --smoke
```
```bash
python -m src.train.train --config configs/<run_name>.yaml
```
```bash
python -m src.train.predict --run <run_name>
```
```bash
python -m pytest
```

- `--smoke`: one epoch on 140 images, predictions for 20 validation and 40 test images, saved under
  `<run_name>_smoke` so it never touches a real run.
- Running the same command again resumes from the last finished epoch, or skips a finished run.
  Changed settings or a changed split file are refused. `--overwrite` deletes the run and restarts.

## Config

Same layout as `configs/template.yaml`; the file name must equal `run_name`. Four optional
`training` settings were added, with these defaults: `num_workers: 4`, `mixed_precision: true`,
`grad_clip_norm: 1.0` (0 turns it off) and `freeze_backbone: false`. The learning rates in the
`check_*` configs that notebook 1 writes are placeholders.

## Output, under `OUTPUT_ROOT`

| Path | Content |
|---|---|
| `checkpoints/<run_name>/` | `config.yaml`, `best.pt`, `last.pt`, `log.csv`, `run_summary.json` |
| `predictions/<run_name>.csv` | Test logits, one row per image per version, as in `docs/file_formats.md` |
| `predictions/<run_name>_val.csv` | Clean validation logits, same columns, version `original` |

The `_val.csv` file is not in the shared format yet and needs the group's agreement. Sakshi needs it
for the flip-rate threshold. The format is set in `write_predictions` in `src/train/predict.py`.

A run takes about 0.35 GB for ResNet-50 and DeiT-S, and 1.4 GB for the DINO models.

## For teammates

- **Kavisha:** `docs/dino_runs.md` explains `02b_dino_runs.ipynb`, which runs `configs/plans/domain_adaptation.yaml` with
  `--drop-last`: that deletes `last.pt` of finished runs, otherwise 14 runs need about 20 GB. The classifier is one
  linear layer on the final, layer-normalised CLS token.
- **Rishi, Lisanne:** `load_run(run_name, device)` in `src/train/predict.py` returns a trained model
  and its config. Models expect images normalised by `CXRDataset` with `normalization_for(name)`.

## Design choices

- **Learning rates:** ResNet-50 1e-4, 3e-4, 1e-3, 3e-3; DeiT-S 1e-5, 3e-5, 1e-4. Each step is about 3x.
  The first grid stopped at 1e-3 for ResNet-50. That was its best rate and the edge of the grid, so 3e-3 was added.
  DeiT-S gets smaller rates because large steps can wipe out a transformer's pretrained features. The
  rate is fixed per model after the grid, so differences between levels come only from the data. On a
  tie the lower rate wins.

- **Loss:** `BCEWithLogitsLoss` with `pos_weight = n_neg / n_pos` from the training split, also used
  for the validation loss.
- **Schedule:** linear warm-up, then cosine decay to 0 over `max_epochs`, stepped per batch.
- **AdamW:** the same weight decay for all trainable parameters.
- **Checkpoint choice:** best AUROC on clean validation images. This may favour checkpoints that
  rely less on the shortcut, which belongs in the report's limitations.
- **Last partial batch** of each training epoch is dropped, so batch norm never sees a tiny batch.
- **Mixed precision** is used only for training on CUDA. Predictions use full precision.

## Reproducibility

Python, NumPy, PyTorch, CUDA and data-loader workers are seeded, and each epoch has its own seed, so
a resumed run sees the same data order as an uninterrupted one. Results can still differ slightly:

- some CUDA operations have no deterministic version, such as the backward pass of the DINO
  position-embedding resizing (PyTorch prints a warning);
- on another GPU type or with other library versions;
- with another `num_workers`, which changes the random augmentation.

Each `run_summary.json` records the library versions that were used.

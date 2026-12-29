# Data (not stored in git)

Nothing in this folder except this file is committed. Set the real locations in your `.env`.

## NIH ChestX-ray14

- Official: https://nihcc.app.box.com/v/ChestXray-NIHCC
- Kaggle mirror (easiest): https://www.kaggle.com/datasets/nih-chest-xrays/data
  ```bash
  kaggle datasets download nih-chest-xrays/data -p "$NIH_ROOT" --unzip
  ```
- About 45 GB. Needed files: all `images_*/` folders and `Data_Entry_2017.csv` (labels and patient IDs).
- Terms: link to the NIH download site and cite Wang et al. (CVPR 2017) in the report.

## Sun et al. confounder code (tag generator)

- https://github.com/ss-sun/right-for-the-wrong-reason

## NEATX chest-drain labels (optional drain check only)

- https://zenodo.org/records/14944064

## After preprocessing (Rishi), `DATA_ROOT` contains

```
DATA_ROOT/
  images_224/                 resized images
  splits/cardiomegaly_split.csv
  train_sets/p0/  p50/  p100/ tagged training images (or an index of which are tagged)
  test_sets/original/ tag/ control/
  masks/tag_mask.npy  control_mask.npy
```

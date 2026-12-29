# src/drain_check — Rishi (review: Kavisha) — OPTIONAL

Runs only if the core study (Stage A and B) is complete by **10 January**. Architecture pair only.

| File to create | Does | Due |
| --- | --- | --- |
| `make_split.py` | Pneumothorax vs no-Pneumothorax split (same patient-level rules as the main split), with NEATX drain labels added for the positives | from 12 Jan |
| configs | `configs/resnet50_ptx_s1.yaml`, `configs/deit_s_ptx_s1.yaml`, trained with the shared `src/train/train.py` (clean data, no planted tag) | from 12 Jan |
| `drain_auroc.py` | AUROC on with-drain positives vs without-drain positives, against the same negatives; patient-level bootstrap CIs | from 12 Jan |

Claims are correlational only: no counterfactual, no faithfulness scores. Explanations are inspected qualitatively. Write-up: report section 5.6.

NEATX labels: https://zenodo.org/records/14944064

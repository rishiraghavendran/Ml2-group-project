# Analysis plan

Owners: Sakshi and Lisanne. **To be completed and frozen on 21 December, before any Stage A or Stage B results exist.** After that date it is changed only by group agreement, recorded in `docs/decisions.md`.

Status: DRAFT

## 1. Fixed thresholds

| Item | Value | Reason |
| --- | --- | --- |
| Negligible effect for the clean-model baseline (absolute ACE) | 0.25 logit (to confirm) | |
| "Real" tag effect for detection AUROC (delta_i) | 1.0 logit (to confirm) | |
| Decision threshold for flip rate | Youden index on clean validation set | |

## 2. Primary outcomes

- Stage A: ACE per model and shortcut level, absolute and relative to the matched p = 0% model.
- Stage B: within-level Spearman correlation between tag attribution score and delta_i, at p = 50% and p = 100%, per model and method.

## 3. Secondary outcomes

- Flip rate, group AUROC gap, clean AUROC.
- Pooled faithfulness correlation over all levels.
- Detection AUROC, false-alarm rate on p = 0% models.
- Confounder Sensitivity and Explanation NCC (Sun et al., 2023).
- Occlusion: reported as a reference only, not ranked.

## 4. Statistics

- Patient-level bootstrap, 1,000 resamples; the same resampled patients for every model, level and seed.
- 95% percentile confidence intervals.
- Paired comparisons only within a pair (ResNet-50 vs DeiT-S; DINOv2 vs RAD-DINO).
- Seeds: mean and standard deviation over 3 seeds at p = 50%.

## 5. Sanity checks

- Model-parameter randomisation test on one model per pair; methods that fail are reported and excluded from the ranking.

## 6. What we will not do

- Change the tag or control patch after seeing results.
- Compare models across pairs.
- Choose thresholds after seeing results.

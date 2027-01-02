# Analysis plan

Owners: Sakshi. **Frozen on 31 December.** After that date it is changed only by group agreement, recorded in `docs/decisions.md`.

Status: FROZEN

Transparency: before the freeze, Nived had seen early Grad-CAM and occlusion checks on his models, including how much the score drops when the tag is covered. Both thresholds below were already in the draft on 29 December, before those models were trained.

## 1. Fixed thresholds

| Item | Value | Reason |
| --- | --- | --- |
| Negligible effect for the clean-model baseline (absolute ACE) | 0.25 logit | Judgement call: a small shift (at most about 6 percentage points in probability) |
| "Real" tag effect for detection AUROC (delta_i) | 1.0 logit | Judgement call: a clear shift (for example from 50% to 73% probability) |
| Decision threshold for flip rate | Youden index on clean validation set | Set without using test images |

## 2. Primary outcomes

- delta_i = (logit with tag - original logit) - (logit with control - original logit).
- Stage A: ACE is the mean of delta_i over test images, reported separately for label 0 and label 1, per model and shortcut level, absolute and relative to the matched p = 0% model.
- Stage B: within-level Spearman correlation between tag attribution score and delta_i, at p = 50% and p = 100%, per model and method.

## 3. Secondary outcomes

- Flip rate, group AUROC gap, clean AUROC.
- Pooled faithfulness correlation over all levels.
- Detection AUROC (images with delta_i above 1.0 versus the rest), false-alarm rate on p = 0% models. If all images or no images are above 1.0, detection AUROC is reported as "not defined", with the number of images in each group. The threshold is not changed.
- Confounder Sensitivity (Sun et al., 2023).
- Explanation NCC is removed: it needs extra attribution maps of untagged images, which are not planned.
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

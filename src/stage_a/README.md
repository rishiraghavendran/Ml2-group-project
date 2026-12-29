# src/stage_a — Sakshi (review: Nived)

Input: prediction CSVs (`docs/file_formats.md` section 2). No attribution maps are used here.

| File to create | Does | Due |
| --- | --- | --- |
| `reliance.py` | Per image: tag effect = logit(tag) - logit(original); control effect = logit(control) - logit(original); specific effect delta_i = tag effect - control effect. Per run: ACE (negatives and positives separately), flip rate (tag minus control), group AUROC gap, clean AUROC; ACE relative to the matched p = 0% model | 4 Jan |
| `run_stage_a.py` | Runs `reliance.py` for all runs; writes `results/stage_a_summary.csv` and `OUTPUT_ROOT/stage_a/delta_per_image.csv` (used by Stage B) | 9 Jan |

Thresholds come from `docs/analysis_plan.md` (frozen 21 Dec).

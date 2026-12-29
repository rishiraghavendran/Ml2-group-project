# src/stage_b — Lisanne (review: Sakshi)

Input: attribution maps (`docs/file_formats.md` section 3), tag mask, and `delta_per_image.csv` from Stage A.

| File to create | Does | Due |
| --- | --- | --- |
| `faithfulness.py` | Tag attribution score a_i: positive part of the map, normalised to sum 1, share inside the tag mask divided by the tag's area share. Within-level Spearman(a_i, delta_i) at p = 50% and 100% (**main**); pooled over levels (secondary); detection AUROC; false-alarm rate on p = 0% models; Confounder Sensitivity and Explanation NCC (Sun et al., 2023) | 4 Jan |
| `run_stage_b.py` | Runs all models x methods x levels; writes `results/stage_b_summary.csv`; ranks the independent methods per model and lists occlusion separately as a reference | 9 Jan |

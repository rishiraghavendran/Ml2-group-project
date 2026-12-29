# src/stats — Sakshi (review: Nived)

| File to create | Does | Due |
| --- | --- | --- |
| `bootstrap.py` | Patient-level bootstrap (1,000 resamples): resample **patients** with all their images; draw the resampled patient lists **once** and reuse them for every model, level and seed so comparisons stay paired; 95% percentile CIs | 18 Jan |
| `tests.py` | Paired comparisons within each pair only (ResNet-50 vs DeiT-S; DINOv2 vs RAD-DINO); seed mean and SD at p = 50% | 18 Jan |

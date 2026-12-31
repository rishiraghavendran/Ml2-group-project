# Decision log

Record every decision that changes the plan, a frozen item or a shared format. Newest first.

| Date | Decision | Why | Agreed by |
| --- | --- | --- | --- |
| 2026-12-29 | Views: PA only by default (`make_split --views PA`). TO CONFIRM by the group | AP images (often bedridden patients) make the heart look larger and could act as a second, unplanned shortcut for Cardiomegaly | Proposed by Rishi |
| 2026-12-29 | Tag drawn as black text on a small white label box (2 px padding), instead of Sun et al.'s plain black text | Plain black text was invisible where the X-ray corner is black (seen in the real-data preview), so the tag's visibility and effect would depend on the image | Proposed by Rishi |
| 2026-12-29 | Tag = "CXR-ROOM1", black, FreeMonoBold, size 13 at (14, 196) on 224x224; scaled from Sun et al. (2023), who use size 18 at (20, 280) on 320x320 | Keeps the planted shortcut comparable with the paper we extend | Proposed by Rishi; freezes once the data PR is merged |
| 2026-12-29 | Control patch = tag bounding box filled with the mean intensity of that box in the tagged image | Same size, position and mean intensity as the tag, without the text pattern | Proposed by Rishi |
| 2026-12-29 | Tag applied after augmentation; p = 50% tags exactly half of training positives; validation never tagged | Tag position fixed for counterfactuals; exact shares; clean early stopping | Proposed by Rishi |
| 2026-12-17 | Repository created; plan = revised proposal (17 Dec) | Start of implementation | Whole group |


## 31 December: analysis plan frozen

- Owner is now Sakshi only (Lisanne left the course).
- Thresholds confirmed: 0.25 logit (absolute ACE) and 1.0 logit (delta_i), with reasons added.
- ACE defined as in the proposal: mean of delta_i, separately for label 0 and label 1.
- Detection AUROC is "not defined" if all or no images are above 1.0.
- Explanation NCC removed: it needs extra maps of untagged images that are not planned.
- Nived had seen early Grad-CAM and occlusion checks before the freeze. Both thresholds were in the draft on 29 December, before those models were trained.

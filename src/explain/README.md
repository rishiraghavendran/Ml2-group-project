# src/explain — Nived, Kavisha and Rishi

All methods explain the Cardiomegaly output on the **tag** version of the 300 fixed test images (occlusion: the 100-image subset), and save maps as in `docs/file_formats.md` section 3.

| Method | File to create | Models | Owner | Notes |
| --- | --- | --- | --- | --- |
| Grad-CAM | `gradcam.py` | all four | Nived | `pytorch_grad_cam`; ViTs need a token-reshape function |
| Occlusion | `occlusion.py` | all four | Nived writes it (by 4 Jan); Rishi runs it | Captum; 16x16 window, stride 16, mean-value fill; 100-image subset. **Reference only, not ranked** |
| Integrated Gradients | `integrated_gradients.py` | all four | Rishi (review: Kavisha) | Captum; 32 steps, black baseline; by 4 Jan |
| Relevance propagation | `lrp.py` | DeiT-S, DINOv2, RAD-DINO | Kavisha | adapt Chefer et al.'s code; cite the repo in the file header |
| Attention rollout | `rollout.py` | DeiT-S, DINOv2, RAD-DINO | Kavisha | Abnar & Zuidema (2020) |
| Runner | `run_explanations.py` | — | Nived | loops over runs and methods, skips maps that already exist; used by everyone to run their methods |

**Runtime benchmark by 21 Dec (Nived):** time Grad-CAM, occlusion and Integrated Gradients (a quick Captum call is enough; Rishi writes the full IG script later) on 20 images of the first trained model and project the total for about 16,200 maps; post the numbers in the group chat and in `docs/decisions.md`.

All checkpoints must be saved to the shared `OUTPUT_ROOT`, so Rishi can run IG and occlusion on every model.

Commands and design choices: `docs/training_and_explanations.md`.

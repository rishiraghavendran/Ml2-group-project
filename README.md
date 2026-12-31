# Do Explanations Catch Shortcuts? CNNs vs Vision Transformers on Chest X-rays

ML II (Advanced Machine Learning) group project, University of Twente, 2026-1B.
Team: Rishi, Nived, Kavisha, Sakshi, Lisanne.

## The project in five lines

1. We plant a hospital-style **tag** on Cardiomegaly X-rays (NIH ChestX-ray14) at p = 0%, 50% or 100% of positive training images.
2. We fine-tune four models in two controlled pairs: **ResNet-50 vs DeiT-S** (architecture) and **DINOv2 vs RAD-DINO** (medical-domain adaptation).
3. **Stage A (reliance):** we add the tag, or a neutral control patch, to the same test image and measure how much the prediction changes. No explanations involved.
4. **Stage B (faithfulness):** we score explanation methods (Grad-CAM, Integrated Gradients, relevance propagation, attention rollout; occlusion as reference) by how well they track the reliance measured in Stage A.
5. Statistics use **patient-level bootstrapping**, and thresholds are fixed in advance in `docs/analysis_plan.md`.

The full design is in the revised proposal; the task split is in the task-division document.

## Repository layout

```
configs/            one YAML file per training run (see configs/template.yaml)
data/               NOT in git: only a README on where to download the data
docs/               analysis plan, shared file formats, decisions
notebooks/          exploration only; nothing the results depend on
results/            small CSVs and figures only (no checkpoints, no attribution maps)
src/common/         shared helpers: config loading, seeding, paths
src/data/           Rishi: split, resize, tag + control patch, counterfactual test sets, drain-check data
src/train/          Nived + Kavisha: shared training script
src/explain/        Nived (Grad-CAM, occlusion script), Kavisha (LRP, rollout), Rishi (IG, runs occlusion)
src/stage_a/        Sakshi: reliance metrics
src/stage_b/        Lisanne: faithfulness metrics
src/stats/          Sakshi: patient-level bootstrap and tests
src/drain_check/    Rishi: optional chest-drain check (Pneumothorax)
```

| Folder | Owner | Review partner |
| --- | --- | --- |
| `src/data/` | Rishi | Kavisha |
| `src/train/` (CNN/DeiT parts) | Nived | Sakshi |
| `src/train/` (DINO parts) | Kavisha | Rishi |
| `src/explain/` Grad-CAM, occlusion script | Nived | Sakshi |
| `src/explain/` relevance propagation, rollout | Kavisha | Rishi |
| `src/explain/` Integrated Gradients; running occlusion | Rishi | Kavisha |
| `src/drain_check/` (optional) | Rishi | Kavisha |
| `src/stage_a/`, `src/stats/` | Sakshi | Nived |
| `src/stage_b/` | Lisanne | Sakshi |

How to train, predict and make Grad-CAM or occlusion maps: `docs/training_and_explanations.md`.

## Setup (everyone, once)

```bash
git clone https://github.com/<owner>/ml2-shortcut-xai.git
cd ml2-shortcut-xai
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then edit the paths in .env
```

`.env` tells the code where the large files live on your machine or GPU platform. It is personal and never committed.

## How we work

Read `CONTRIBUTING.md` before your first change. In short:

1. Never push to `main`. Make a branch: `yourname/short-task-name`.
2. Open a pull request; your pair partner reviews it.
3. Large files (data, checkpoints, attribution maps) never go into git.
4. Every training run is defined by a committed config file in `configs/`.
5. Outputs follow the formats in `docs/file_formats.md`.

## Key dates

| Date | Milestone |
| --- | --- |
| 18 Dec | Data split ready; shared file formats agreed; training script ready |
| 21 Dec | Test sets, tag and control patch frozen; learning-rate grids and runtime benchmark done; analysis plan fixed |
| 22 Dec | All training runs queued |
| 4 Jan | All models trained; Stage A and B scripts tested |
| 9 Jan | Core results and poster ready |
| 15 Jan | Poster session |
| End of module | Final report |

## Data

See `data/README.md`. NIH ChestX-ray14 requires a link to the NIH download site and a citation of Wang et al. (CVPR 2017) in the report.

# How we work together

## Pairs and reviews

| Member | Review partner |
| --- | --- |
| Rishi | Kavisha |
| Kavisha | Rishi |
| Nived | Sakshi |
| Sakshi | Nived |
| Lisanne | Sakshi |

Every pull request needs one approval from your review partner before it is merged into `main`.

## The everyday workflow

```bash
# 1. Start from the latest main
git checkout main
git pull

# 2. Make a branch for one task
git checkout -b rishi/tag-generator

# 3. Work, then save your changes
git add src/data/tags.py
git commit -m "Add tag and control-patch generator"

# 4. Send the branch to GitHub
git push -u origin rishi/tag-generator
```

Then on GitHub: **Compare & pull request** → fill in the template → add your partner as reviewer → after approval, **Squash and merge** → delete the branch.

## Rules

1. **Never commit large files**: no images, no checkpoints (`.pt`, `.pth`, `.safetensors`), no attribution maps (`.npy`). The `.gitignore` blocks the common ones; check `git status` before committing anyway.
2. **Never commit `.env`** or any password, token or API key.
3. **One task per branch**, small pull requests. Several small PRs are easier to review than one big one.
4. **Every training run has a config** in `configs/`, named `<model>_p<level>_s<seed>.yaml`, e.g. `resnet50_p50_s1.yaml`.
5. **Outputs follow `docs/file_formats.md`.** If you need to change a format, change the document in the same PR and tell the group.
6. **Do not change frozen items** after their freeze date: the tag and control patch (21 Dec) and `docs/analysis_plan.md` (21 Dec). Any later change must be agreed by the whole group and written down in `docs/decisions.md`.
7. **Notebooks are for exploration.** Anything a result depends on lives in `src/`.

## Commit messages

Short and in the imperative: "Add patient-level bootstrap", "Fix tag position for 224 px".

## If something goes wrong

- Merge conflict you cannot solve: ask your pair partner before forcing anything.
- Pushed a large file or a secret by mistake: tell the group immediately; do not just delete it in a new commit, because it stays in the history.

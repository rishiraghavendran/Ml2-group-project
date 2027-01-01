import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.explain import occlusion
from src.explain.overlay import example_images
from src.explain.run_explanations import tagged_images
from src.train.predict import load_run
from src.train.settings import get_device, root_folder

SETTINGS = {
    "mean, standard grid": {"baseline": "mean"},
    "mean, aligned to tag": {"baseline": "mean", "align_to_tag": True},
    "black, standard grid": {"baseline": "black"},
    "black, aligned to tag": {"baseline": "black", "align_to_tag": True},
}
NOTE = """# Occlusion settings compared

{n_images} tagged images per run ({n_positive} with cardiomegaly), window 16, stride 16.

- **Mean fill** replaces a window with the average of that image, so it stays close to normal brightness.
- **Black fill** uses pixel value 0. On dark lung or background it changes little, and on bright areas it adds a
  strong artificial edge.
- **Standard grid** starts at the image corner. The tag then touches {standard_windows} windows.
- **Aligned grid** starts a window at the tag's top-left corner. The tag then touches {aligned_windows} windows.

Columns: `share_in_tag` is the part of the positive map inside the tag (the tag covers {tag_share:.3f} of the
image). `largest_drop_in_tag` is the largest fall of the logit from one window touching the tag.
`drop_whole_tag_covered` is the fall when exactly the tag is filled. `correlation_with_first` compares each map
with the first setting. All values are means over the images.

{table}
"""


def windows_on_tag(tag, options):
    masks = occlusion.window_masks(*tag.shape, options["window"], options["stride"], options["offset"])
    return int((masks & tag).any(dim=(1, 2)).sum())


def compare_run(run_name, per_label=4, device=None):
    device = device or get_device()
    model, config = load_run(run_name, device)
    model.requires_grad_(False)
    dataset = tagged_images(config, "occlusion")
    chosen = example_images(per_label)["image_id"]
    dataset.df = dataset.df[dataset.df["image_id"].isin(chosen)].reset_index(drop=True)
    images = next(iter(DataLoader(dataset, batch_size=len(dataset))))["image"].to(device)
    tag = torch.from_numpy(np.load(root_folder("DATA_ROOT") / "masks" / "tag_mask.npy"))

    rows, first_maps = [], None
    for name, choices in SETTINGS.items():
        options = occlusion.make_options(config, **choices)
        maps = occlusion.explain(model, images, **options).float().cpu().numpy()
        first_maps = maps if first_maps is None else first_maps
        whole_tag = [
            occlusion.logit_drops(
                model, image, tag[None].to(device),
                occlusion.fill_value(image, options["baseline"], options["black_value"]), 1,
            ).item()
            for image in images
        ]
        positive = np.maximum(maps, 0)
        totals = positive.sum(axis=(1, 2))
        shares = positive[:, tag.numpy()].sum(axis=1)[totals > 0] / totals[totals > 0]
        rows.append({
            "run_name": run_name,
            "setting": name,
            "share_in_tag": shares.mean() if len(shares) else np.nan,
            "largest_drop_in_tag": maps[:, tag.numpy()].max(axis=1).mean(),
            "drop_whole_tag_covered": np.mean(whole_tag),
            "correlation_with_first": np.mean([
                np.corrcoef(a.ravel(), b.ravel())[0, 1] for a, b in zip(first_maps, maps)
            ]),
            "windows_on_tag": windows_on_tag(tag, options),
        })
    return pd.DataFrame(rows), int(dataset.df["label"].sum()), len(dataset), float(tag.float().mean())


def markdown_table(table):
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    for row in table.itertuples(index=False):
        cells = [f"{value:.3f}" if isinstance(value, float) else str(value) for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def compare_runs(run_names, per_label=4, device=None):
    results = [compare_run(run_name, per_label, device) for run_name in run_names]
    table = pd.concat([result[0] for result in results], ignore_index=True)
    windows = dict(zip(table["setting"], table["windows_on_tag"]))
    folder = root_folder("OUTPUT_ROOT") / "occlusion_comparison"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "comparison.csv", index=False)
    _, n_positive, n_images, tag_share = results[0]
    (folder / "comparison.md").write_text(NOTE.format(
        n_images=n_images, n_positive=n_positive, tag_share=tag_share,
        standard_windows=windows["mean, standard grid"],
        aligned_windows=windows["mean, aligned to tag"],
        table=markdown_table(table.drop(columns="windows_on_tag")),
    ))
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--per-label", type=int, default=4)
    arguments = parser.parse_args()
    print(compare_runs(arguments.runs, arguments.per_label).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

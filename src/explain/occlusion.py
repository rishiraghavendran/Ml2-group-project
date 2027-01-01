import argparse

import numpy as np
import torch

from src.data.dataset import normalization_for
from src.explain.run_explanations import explain_run
from src.train.settings import root_folder

BASELINES = ("mean", "black")


def tag_corner():
    rows, columns = np.nonzero(np.load(root_folder("DATA_ROOT") / "masks" / "tag_mask.npy"))
    return int(rows.min()), int(columns.min())


def make_options(
    config, window=16, stride=16, baseline="mean", offset=(0, 0), align_to_tag=False,
    windows_per_batch=128,
):
    if baseline not in BASELINES:
        raise ValueError(f"baseline must be one of {BASELINES}")
    if not 0 < stride <= window:
        raise ValueError("stride must be between 1 and the window size, or some pixels are never covered")
    if align_to_tag:
        offset = tag_corner()
    normalization = normalization_for(config["model"]["name"])
    return {
        "window": window,
        "stride": stride,
        "baseline": baseline,
        "offset": [offset[0] % stride, offset[1] % stride],
        "black_value": [-mean / std for mean, std in zip(normalization["mean"], normalization["std"])],
        "windows_per_batch": windows_per_batch,
    }


def window_starts(size, window, stride, offset):
    starts = [offset - stride if offset > 0 else 0]
    while starts[-1] + window < size:
        starts.append(starts[-1] + stride)
    return [start for start in starts if start + window > 0]


def window_masks(height, width, window, stride, offset):
    masks = []
    for top in window_starts(height, window, stride, offset[0]):
        for left in window_starts(width, window, stride, offset[1]):
            mask = torch.zeros(height, width, dtype=torch.bool)
            mask[max(top, 0):top + window, max(left, 0):left + window] = True
            masks.append(mask)
    return torch.stack(masks)


def fill_value(image, baseline, black_value):
    if baseline == "mean":
        return image.mean(dim=(1, 2)).reshape(1, 3, 1, 1)
    return torch.tensor(black_value, device=image.device, dtype=image.dtype).reshape(1, 3, 1, 1)


@torch.no_grad()
def logit_drops(model, image, masks, fill, windows_per_batch):
    original = model(image[None]).squeeze()
    drops = []
    for part in masks.split(windows_per_batch):
        covered = torch.where(part[:, None], fill, image[None])
        drops.append(original - model(covered).squeeze(1))
    return torch.cat(drops)


def explain(model, images, window, stride, baseline, offset, black_value, windows_per_batch):
    masks = window_masks(*images.shape[2:], window, stride, offset).to(images.device)
    times_covered = masks.sum(dim=0)
    maps = []
    for image in images:
        fill = fill_value(image, baseline, black_value)
        drops = logit_drops(model, image, masks, fill, windows_per_batch)
        maps.append((drops[:, None, None] * masks).sum(dim=0) / times_covered)
    return torch.stack(maps)


def describe(model, images, window, stride, baseline, offset, black_value, windows_per_batch):
    masks = window_masks(*images.shape[2:], window, stride, offset)
    return {
        "target": "Cardiomegaly logit",
        "score": "original logit minus logit with the window covered",
        "window": window,
        "stride": stride,
        "offset": list(offset),
        "baseline": baseline,
        "windows_per_image": len(masks),
        "negative_values_kept": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", nargs="+", required=True)
    parser.add_argument("--images", default="occlusion")
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--baseline", choices=BASELINES, default="mean")
    parser.add_argument("--offset", type=int, nargs=2, default=(0, 0), metavar=("ROWS", "COLUMNS"))
    parser.add_argument("--align-to-tag", action="store_true")
    parser.add_argument("--windows-per-batch", type=int, default=128)
    parser.add_argument("--folder", default="occlusion")
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args()
    options = {
        "window": arguments.window,
        "stride": arguments.stride,
        "baseline": arguments.baseline,
        "offset": arguments.offset,
        "align_to_tag": arguments.align_to_tag,
        "windows_per_batch": arguments.windows_per_batch,
    }
    for run_name in arguments.run:
        explain_run(
            run_name, "occlusion", arguments.images, overwrite=arguments.overwrite,
            options=options, folder_name=arguments.folder,
        )


if __name__ == "__main__":
    main()

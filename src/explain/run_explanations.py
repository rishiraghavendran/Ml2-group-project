import argparse
import hashlib
import importlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from src.data.dataset import CXRDataset, normalization_for
from src.train.loaders import check_tag
from src.train.predict import load_run
from src.train.settings import device_name, get_device, library_versions, root_folder, save_json

METHODS = {
    "gradcam": "src.explain.gradcam",
    "ig": "src.explain.integrated_gradients",
    "lrp": "src.explain.lrp",
    "rollout": "src.explain.rollout",
    "occlusion": "src.explain.occlusion",
}
SUBSETS = ("explain", "occlusion")
DEFAULT_IMAGES = {"occlusion": "occlusion"}
LOGIT_TOLERANCE = 0.01


def final_runs():
    table = pd.read_csv(root_folder("OUTPUT_ROOT") / "runs_overview.csv")
    is_final = table["is_p0_model"] | (table["shortcut_level"] > 0)
    unfinished = table.loc[is_final & (table["status"] != "finished"), "run_name"].tolist()
    if unfinished:
        print(f"skipping unfinished runs: {unfinished}")
    return table.loc[is_final & (table["status"] == "finished"), "run_name"].tolist()


def map_folder(run_name, folder_name):
    return root_folder("OUTPUT_ROOT") / "attributions" / run_name / folder_name


def summary_path(run_name, folder_name):
    return map_folder(run_name, folder_name).with_suffix(".json")


def checkpoint_hash(run_name):
    path = root_folder("OUTPUT_ROOT") / "checkpoints" / run_name / "best.pt"
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_image_list(path):
    if Path(path).suffix == ".csv":
        return pd.read_csv(path)["image_id"].tolist()
    return Path(path).read_text().split()


def tagged_images(config, images):
    check_tag(is_smoke="smoke_limits" in config)
    dataset = CXRDataset(
        "test", version="tag", subset=images if images in SUBSETS else None,
        data_root=root_folder("DATA_ROOT"), **normalization_for(config["model"]["name"]),
    )
    if images not in SUBSETS:
        wanted = read_image_list(images)
        unknown = set(wanted) - set(dataset.df["image_id"])
        if unknown or not wanted:
            raise ValueError(f"{images}: empty, or not in the test set: {sorted(unknown)[:5]}")
        dataset.df = dataset.df[dataset.df["image_id"].isin(wanted)].reset_index(drop=True)
    return dataset


def saved_tag_logits(run_name):
    path = root_folder("OUTPUT_ROOT") / "predictions" / f"{run_name}.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    table = table[table["version"] == "tag"]
    return dict(zip(table["image_id"], table["logit"]))


def check_logits(run_name, image_ids, logits, expected):
    for image_id, logit in zip(image_ids, logits):
        if image_id in expected and abs(expected[image_id] - logit) > LOGIT_TOLERANCE:
            raise RuntimeError(
                f"{run_name}: logit of {image_id} is {logit:.4f}, but the predictions file has "
                f"{expected[image_id]:.4f}"
            )


def save_map(path, array):
    if array.shape != (224, 224) or not np.isfinite(array).all():
        raise ValueError(f"{path}: map has shape {array.shape} or values that are not finite")
    temporary = path.with_suffix(".tmp")
    with open(temporary, "wb") as file:
        np.save(file, array.astype(np.float32))
    temporary.replace(path)


def summarise_maps(folder, image_ids):
    tag = np.load(root_folder("DATA_ROOT") / "masks" / "tag_mask.npy")
    tag_shares = []
    for image_id in image_ids:
        positive = np.maximum(np.load(folder / f"{image_id}.npy"), 0)
        if positive.sum() > 0:
            tag_shares.append(positive[tag].sum() / positive.sum())
    return {
        "maps": len(image_ids),
        "maps_without_positive_values": len(image_ids) - len(tag_shares),
        "mean_positive_share_in_tag": float(np.mean(tag_shares)) if tag_shares else None,
        "tag_share_of_image": float(tag.mean()),
    }


def explain_run(
    run_name, method, images=None, batch_size=16, overwrite=False, device=None, options=None,
    folder_name=None,
):
    module = importlib.import_module(METHODS[method])
    device = device or get_device()
    image_choice = str(images or DEFAULT_IMAGES.get(method, "explain"))
    folder_name = folder_name or method
    folder = map_folder(run_name, folder_name)
    folder.mkdir(parents=True, exist_ok=True)

    model, config = load_run(run_name, device)
    model.requires_grad_(False)
    options = options or {}
    if hasattr(module, "make_options"):
        options = module.make_options(config, **options)
    dataset = tagged_images(config, image_choice)
    image_ids = dataset.df["image_id"].tolist()

    summary_file = summary_path(run_name, folder_name)
    previous = json.loads(summary_file.read_text()) if summary_file.exists() else None
    current_hash = checkpoint_hash(run_name)
    settings = module.describe(model, dataset[0]["image"][None].to(device), **options)
    if overwrite:
        for path in folder.glob("*.npy"):
            path.unlink()
    elif previous and previous["checkpoint_sha256"] != current_hash:
        raise RuntimeError(f"{run_name}: maps come from another checkpoint. Use --overwrite")
    elif previous and previous["settings"] != settings:
        raise RuntimeError(f"{run_name}: maps were made with other settings. Use --overwrite")

    summary = {
        "run_name": run_name,
        "method": method,
        "image_version": "tag",
        "checkpoint_sha256": current_hash,
        "settings": settings,
        "device": device_name(device),
        "libraries": library_versions(),
    }
    save_json(summary, summary_file)

    missing = [
        index for index, image_id in enumerate(image_ids)
        if not (folder / f"{image_id}.npy").exists()
    ]
    expected = saved_tag_logits(run_name)
    seconds = 0.0
    for batch in DataLoader(Subset(dataset, missing), batch_size=batch_size):
        images = batch["image"].to(device)
        with torch.no_grad():
            logits = model(images).squeeze(1).float().cpu().tolist()
        check_logits(run_name, batch["image_id"], logits, expected)
        started = time.perf_counter()
        maps = module.explain(model, images, **options).float().cpu().numpy()
        seconds += time.perf_counter() - started
        for image_id, array in zip(batch["image_id"], maps):
            save_map(folder / f"{image_id}.npy", array)

    summary.update(summarise_maps(folder, image_ids))
    summary["images"] = image_choice
    summary["new_maps"] = len(missing)
    summary["seconds_for_new_maps"] = round(seconds, 2)
    save_json(summary, summary_file)
    print(f"{run_name} {folder_name}: {len(missing)} new maps, {len(image_ids) - len(missing)} already there")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+")
    parser.add_argument("--methods", nargs="+", choices=list(METHODS), default=["gradcam"])
    parser.add_argument("--images")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args()
    for run_name in arguments.runs or final_runs():
        for method in arguments.methods:
            explain_run(
                run_name, method, arguments.images, arguments.batch_size, arguments.overwrite
            )


if __name__ == "__main__":
    main()

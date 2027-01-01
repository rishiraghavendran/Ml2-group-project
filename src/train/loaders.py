import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data.dataset import CXRDataset, normalization_for
from src.data.tags import tag_mask, text_mask
from src.train.settings import root_folder, seed_worker


def smoke_indices(labels, limit):
    labels = np.asarray(labels)
    if len(labels) <= limit:
        return list(range(len(labels)))
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    n_positive = max(2, round(limit * len(positives) / len(labels)))
    chosen = np.concatenate([positives[:n_positive], negatives[:limit - n_positive]])
    return sorted(chosen.tolist())


def tag_matches_data():
    folder = root_folder("DATA_ROOT") / "masks"
    return bool(
        np.array_equal(np.load(folder / "tag_mask.npy"), tag_mask())
        and np.array_equal(np.load(folder / "text_mask.npy"), text_mask())
    )


def check_tag(is_smoke):
    if tag_matches_data():
        return
    message = "The tag drawn on this machine differs from the saved masks in DATA_ROOT"
    if not is_smoke:
        raise RuntimeError(message)
    warnings.warn(message)


def load_split(config, split, version="original"):
    check_tag(is_smoke="smoke_limits" in config)
    is_train = split == "train"
    dataset = CXRDataset(
        split,
        shortcut_level=config["data"]["shortcut_level"] if is_train else 0,
        version=version,
        augment=is_train,
        data_root=root_folder("DATA_ROOT"),
        **normalization_for(config["model"]["name"]),
    )
    table = dataset.df
    limits = config.get("smoke_limits")
    if limits:
        indices = smoke_indices(table["label"], limits[split])
        return Subset(dataset, indices), table.iloc[indices].reset_index(drop=True)
    return dataset, table


def make_train_loader(dataset, training, seed):
    return DataLoader(
        dataset,
        batch_size=training["batch_size"],
        shuffle=True,
        drop_last=True,
        num_workers=training["num_workers"],
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
    )


def make_eval_loader(dataset, training):
    return DataLoader(
        dataset,
        batch_size=training["batch_size"] * 2,
        shuffle=False,
        num_workers=training["num_workers"],
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
    )

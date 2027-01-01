import argparse

import numpy as np
import pandas as pd
import torch
import yaml

from src.train.loaders import load_split, make_eval_loader
from src.train.models import build_model
from src.train.settings import get_device, prediction_paths, root_folder

VERSIONS = ("original", "tag", "control")
COLUMNS = [
    "run_name", "model", "shortcut_level", "seed",
    "image_id", "patient_id", "label", "version", "logit",
]


@torch.no_grad()
def predict_logits(model, loader, device):
    model.eval()
    logits, labels, image_ids = [], [], []
    for batch in loader:
        logits.append(model(batch["image"].to(device)).squeeze(1).float().cpu())
        labels.append(batch["label"])
        image_ids.extend(batch["image_id"])
    return torch.cat(logits).numpy(), torch.cat(labels).numpy(), image_ids


def predict_table(model, config, split, versions, device):
    parts = []
    for version in versions:
        dataset, records = load_split(config, split, version)
        loader = make_eval_loader(dataset, config["training"])
        logits, labels, image_ids = predict_logits(model, loader, device)
        if image_ids != records["image_id"].tolist():
            raise ValueError(f"{split}/{version}: image order differs from the split file")
        if not np.array_equal(labels, records["label"].to_numpy()):
            raise ValueError(f"{split}/{version}: labels differ from the split file")
        if not np.isfinite(logits).all():
            raise ValueError(f"{split}/{version}: some logits are not finite")
        part = records[["image_id", "patient_id", "label"]].copy()
        part["version"] = version
        part["logit"] = logits
        parts.append(part)
    table = pd.concat(parts, ignore_index=True)
    table["run_name"] = config["run_name"]
    table["model"] = config["model"]["name"]
    table["shortcut_level"] = config["data"]["shortcut_level"]
    table["seed"] = config["training"]["seed"]
    return table


def write_predictions(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    table[COLUMNS].to_csv(path, index=False)


def save_predictions(model, config, device):
    test_path, val_path = prediction_paths(config)
    write_predictions(predict_table(model, config, "test", VERSIONS, device), test_path)
    write_predictions(predict_table(model, config, "val", ("original",), device), val_path)
    return test_path, val_path


def load_run(run_name, device):
    folder = root_folder("OUTPUT_ROOT") / "checkpoints" / run_name
    config = yaml.safe_load((folder / "config.yaml").read_text())
    model = build_model(config["model"]["name"], pretrained=False)
    checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    arguments = parser.parse_args()
    device = get_device()
    model, config = load_run(arguments.run, device)
    for path in save_predictions(model, config, device):
        print(path)


if __name__ == "__main__":
    main()

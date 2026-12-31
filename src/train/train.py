import argparse
import math
import shutil
import time

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from src.common.seed import set_seed
from src.data.dataset import normalization_for
from src.train.loaders import load_split, make_eval_loader, make_train_loader
from src.train.models import build_model, describe_model, freeze_backbone, set_train_mode
from src.train.predict import predict_logits, save_predictions
from src.train.settings import (
    apply_smoke, checkpoint_folder, device_name, enable_determinism, get_device, git_state,
    library_versions, load_run_config, prediction_paths, save_checkpoint, save_json, seed_epoch,
    split_file_hash,
)


def lr_factor(step, warmup_steps, total_steps):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def make_scheduler(optimizer, steps_per_epoch, training):
    warmup_steps = round(training["warmup_epochs"] * steps_per_epoch)
    total_steps = training["max_epochs"] * steps_per_epoch
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, warmup_steps, total_steps)
    )


def positive_weight(labels):
    n_positive = int((labels == 1).sum())
    n_negative = int((labels == 0).sum())
    if n_positive == 0 or n_negative == 0:
        raise ValueError("The training split needs both positive and negative images")
    return n_negative / n_positive


def train_one_epoch(model, loader, loss_function, optimizer, scheduler, scaler, training, device):
    set_train_mode(model, training["freeze_backbone"])
    use_amp = scaler.is_enabled()
    trainable = [p for p in model.parameters() if p.requires_grad]
    total_loss, n_images = 0.0, 0
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            loss = loss_function(model(images).squeeze(1), labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Training loss is not finite. Lower lr or disable mixed_precision")
        scaler.scale(loss).backward()
        if training["grad_clip_norm"]:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(trainable, training["grad_clip_norm"])
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += loss.item() * len(labels)
        n_images += len(labels)
    return total_loss / n_images


def validate(model, loader, pos_weight, device):
    logits, labels, _ = predict_logits(model, loader, device)
    loss = F.binary_cross_entropy_with_logits(
        torch.from_numpy(logits), torch.from_numpy(labels), pos_weight=torch.tensor(pos_weight)
    )
    return {
        "val_loss": float(loss),
        "val_auroc_clean": float(roc_auc_score(labels, logits)),
        "val_auprc_clean": float(average_precision_score(labels, logits)),
    }


def settings_that_matter(config):
    settings = {key: value for key, value in config.items() if key != "output"}
    settings["training"] = {k: v for k, v in config["training"].items() if k != "num_workers"}
    return settings


def check_same_settings(folder, config):
    saved = settings_that_matter(yaml.safe_load((folder / "config.yaml").read_text()))
    current = settings_that_matter(config)
    changed = [key for key in {**saved, **current} if saved.get(key) != current.get(key)]
    if changed:
        raise ValueError(f"{folder} was started with different settings in: {sorted(changed)}")


def should_stop(state, training):
    finished = state["epoch"] >= training["max_epochs"]
    stalled = state["epochs_without_improvement"] >= training["early_stopping_patience"]
    return finished or stalled


def run_training(config, overwrite=False, stop_after_epoch=None, pretrained=True):
    config = {**config, "split_sha256": split_file_hash()}
    training = config["training"]
    name = config["model"]["name"]
    run_name = config["run_name"]
    folder = checkpoint_folder(config)
    if overwrite:
        shutil.rmtree(folder, ignore_errors=True)
        for path in prediction_paths(config):
            path.unlink(missing_ok=True)
    if (folder / "run_summary.json").exists():
        check_same_settings(folder, config)
        print(f"{run_name}: already finished")
        return folder

    session_start = time.perf_counter()
    enable_determinism()
    device = get_device()
    use_amp = bool(training["mixed_precision"]) and device.type == "cuda"

    train_set, train_table = load_split(config, "train")
    val_set, val_table = load_split(config, "val")
    if set(train_table["patient_id"]) & set(val_table["patient_id"]):
        raise ValueError("A patient appears in both train and val")
    val_loader = make_eval_loader(val_set, training)
    pos_weight = positive_weight(train_table["label"])

    set_seed(training["seed"])
    model = build_model(name, pretrained)
    if training["freeze_backbone"]:
        freeze_backbone(model)
    model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=training["lr"], weight_decay=training["weight_decay"]
    )
    steps_per_epoch = len(train_set) // training["batch_size"]
    if steps_per_epoch == 0:
        raise ValueError("batch_size is larger than the training set")
    scheduler = make_scheduler(optimizer, steps_per_epoch, training)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))

    state = {
        "epoch": 0, "best_epoch": 0, "best_val_auroc_clean": -1.0,
        "epochs_without_improvement": 0, "seconds": 0.0, "sessions": 1, "history": [],
    }
    if (folder / "last.pt").exists():
        check_same_settings(folder, config)
        checkpoint = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        state = checkpoint["state"]
        state["sessions"] += 1
        print(f"{run_name}: resuming after epoch {state['epoch']}", flush=True)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    previous_seconds = state["seconds"]

    while not should_stop(state, training):
        epoch = state["epoch"] + 1
        epoch_start = time.perf_counter()
        train_loader = make_train_loader(train_set, training, seed_epoch(training["seed"], epoch))
        train_loss = train_one_epoch(
            model, train_loader, loss_function, optimizer, scheduler, scaler, training, device
        )
        metrics = validate(model, val_loader, pos_weight, device)
        auroc = metrics["val_auroc_clean"]
        state["epoch"] = epoch
        state["history"].append({
            "epoch": epoch,
            "train_loss": train_loss,
            **metrics,
            "lr": scheduler.get_last_lr()[0],
            "epoch_seconds": time.perf_counter() - epoch_start,
        })
        if auroc > state["best_val_auroc_clean"]:
            state["best_val_auroc_clean"] = auroc
            state["best_epoch"] = epoch
            state["epochs_without_improvement"] = 0
            save_checkpoint({"model": model.state_dict(), "epoch": epoch}, folder / "best.pt")
        else:
            state["epochs_without_improvement"] += 1
        state["seconds"] = previous_seconds + time.perf_counter() - session_start
        save_checkpoint({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "state": state,
        }, folder / "last.pt")
        pd.DataFrame(state["history"]).to_csv(folder / "log.csv", index=False)
        print(
            f"{run_name}: epoch {epoch} train_loss {train_loss:.4f} "
            f"val_loss {metrics['val_loss']:.4f} val_auroc {auroc:.4f} "
            f"val_auprc {metrics['val_auprc_clean']:.4f}", flush=True
        )
        if stop_after_epoch == epoch:
            return folder

    best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best["model"])
    paths = save_predictions(model, config, device)
    normalisation = normalization_for(name)

    save_json({
        "run_name": run_name,
        "config": config,
        "git": git_state(),
        "library_versions": library_versions(),
        "gpu_name": device_name(device),
        "mixed_precision_used": use_amp,
        "total_seconds": previous_seconds + time.perf_counter() - session_start,
        "sessions": state["sessions"],
        "epochs_run": state["epoch"],
        "best_epoch": state["best_epoch"],
        "best_val_auroc_clean": state["best_val_auroc_clean"],
        "pos_weight": pos_weight,
        "n_train_images": len(train_set),
        "n_val_images": len(val_set),
        "normalisation": {key: list(value) for key, value in normalisation.items()},
        "model": describe_model(name, model),
        "prediction_files": [path.name for path in paths],
    }, folder / "run_summary.json")
    print(f"{run_name}: finished, best val AUROC {state['best_val_auroc_clean']:.4f}")
    return folder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args()
    config = load_run_config(arguments.config)
    if arguments.smoke:
        config = apply_smoke(config)
    run_training(config, overwrite=arguments.overwrite)


if __name__ == "__main__":
    main()

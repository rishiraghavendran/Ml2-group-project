import json
from pathlib import Path

import pandas as pd
import yaml

from src.train.settings import root_folder, save_json

STAGES = ("grid", "remaining")
SELECTION_FILE = "selected_lr.json"
OVERVIEW_FILE = "runs_overview.csv"


def load_plan(path):
    plan = yaml.safe_load(Path(path).read_text())
    for model, rates in plan["learning_rates"].items():
        plan["learning_rates"][model] = sorted(float(rate) for rate in rates)
    return plan


def lr_label(lr):
    number, exponent = f"{lr:.2e}".split("e")
    return f"{number.rstrip('0').rstrip('.')}e{int(exponent)}"


def grid_run_name(plan, model, lr):
    grid = plan["grid"]
    return f"{model}_p{grid['shortcut_level']}_s{grid['seed']}_lr{lr_label(lr)}"


def planned_runs(plan, stage, model):
    if stage == "grid":
        return [
            {"run_name": grid_run_name(plan, model, lr), "model": model, "lr": lr, **plan["grid"]}
            for lr in plan["learning_rates"][model]
        ]
    return [
        {"run_name": f"{model}_p{run['shortcut_level']}_s{run['seed']}", "model": model, **run}
        for run in plan["remaining"]
    ]


def config_path(plan, run_name):
    return Path(plan["config_folder"]) / f"{run_name}.yaml"


def write_config(plan, run, lr):
    config = {
        "run_name": run["run_name"],
        "model": {"name": run["model"], "pair": plan["pair"]},
        "data": {"shortcut_level": run["shortcut_level"], **plan["data"]},
        "training": {"seed": run["seed"], "lr": lr, **plan["training"]},
        "output": {
            "checkpoint_dir": "checkpoints/${run_name}",
            "predictions_file": "predictions/${run_name}.csv",
        },
    }
    path = config_path(plan, run["run_name"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def read_summary(run_name):
    path = root_folder("OUTPUT_ROOT") / "checkpoints" / run_name / "run_summary.json"
    return json.loads(path.read_text()) if path.exists() else None


def read_selection():
    path = root_folder("OUTPUT_ROOT") / SELECTION_FILE
    return json.loads(path.read_text()) if path.exists() else {}


def save_selection(selection):
    save_json(selection, root_folder("OUTPUT_ROOT") / SELECTION_FILE)


def overview_row(run, selection):
    chosen = selection.get(run["model"], {})
    lr = run.get("lr", chosen.get("lr"))
    row = {
        "run_name": run["run_name"],
        "model": run["model"],
        "shortcut_level": run["shortcut_level"],
        "seed": run["seed"],
        "lr": lr,
        "status": "waiting for learning rate" if lr is None else "not started",
        "epochs_run": None,
        "best_epoch": None,
        "best_val_auroc_clean": None,
        "minutes": None,
        "is_p0_model": run["run_name"] == chosen.get("run_name"),
    }
    summary = read_summary(run["run_name"])
    if summary:
        row.update({
            "status": "finished",
            "epochs_run": summary["epochs_run"],
            "best_epoch": summary["best_epoch"],
            "best_val_auroc_clean": round(summary["best_val_auroc_clean"], 4),
            "minutes": round(summary["total_seconds"] / 60, 1),
        })
        return row
    folder = root_folder("OUTPUT_ROOT") / "checkpoints" / run["run_name"]
    if (folder / "log.csv").exists():
        log = pd.read_csv(folder / "log.csv")
        row.update({
            "epochs_run": len(log),
            "best_epoch": int(log.loc[log["val_auroc_clean"].idxmax(), "epoch"]),
            "best_val_auroc_clean": round(log["val_auroc_clean"].max(), 4),
            "minutes": round(log["epoch_seconds"].sum() / 60, 1),
        })
    if folder.exists():
        row["status"] = "unfinished"
    return row


def update_overview(plan):
    selection = read_selection()
    rows = [
        overview_row(run, selection)
        for stage in STAGES
        for model in plan["learning_rates"]
        for run in planned_runs(plan, stage, model)
    ]
    table = pd.DataFrame(rows).astype({"epochs_run": "Int64", "best_epoch": "Int64"})
    path = root_folder("OUTPUT_ROOT") / OVERVIEW_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        saved = pd.read_csv(path).astype({"epochs_run": "Int64", "best_epoch": "Int64"})
        others = saved[~saved["run_name"].isin(table["run_name"])]
        if len(others):
            table = pd.concat([others, table], ignore_index=True)
    temporary = path.with_suffix(".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(path)
    return table

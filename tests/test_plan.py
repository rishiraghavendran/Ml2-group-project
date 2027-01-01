import json

import pandas as pd
import pytest

import scripts.run_queue as run_queue
from scripts.make_configs import make_grid_configs
from scripts.select_best_lr import select_learning_rates
from src.train.plan import load_plan, lr_label, planned_runs, update_overview
from src.train.settings import load_run_config, root_folder

PLAN = "configs/plans/architecture.yaml"
RATES = {"resnet50": [1e-4, 3e-4, 1e-3], "deit_s": [1e-5, 3e-5, 1e-4]}


@pytest.fixture
def plan(tmp_path):
    return {**load_plan(PLAN), "learning_rates": RATES, "config_folder": str(tmp_path / "configs")}


def finish_grid(plan, model, scores):
    for run, score in zip(planned_runs(plan, "grid", model), scores):
        folder = root_folder("OUTPUT_ROOT") / "checkpoints" / run["run_name"]
        folder.mkdir(parents=True)
        summary = {
            "best_val_auroc_clean": score, "epochs_run": 5, "best_epoch": 3, "total_seconds": 120,
        }
        (folder / "run_summary.json").write_text(json.dumps(summary))


def test_lr_labels():
    assert [lr_label(lr) for lr in (1e-4, 3e-4, 1e-3, 1.5e-5)] == ["1e-4", "3e-4", "1e-3", "1.5e-5"]


def test_six_grid_configs(plan):
    configs = [load_run_config(path) for path in make_grid_configs(plan)]
    assert len(configs) == 6
    assert all(config["data"]["shortcut_level"] == 0 for config in configs)
    assert {config["training"]["seed"] for config in configs} == {1}
    assert configs[0]["run_name"] == "resnet50_p0_s1_lr1e-4"


def test_eight_remaining_configs_use_the_best_lr(plan, tmp_path):
    finish_grid(plan, "resnet50", [0.80, 0.90, 0.85])
    finish_grid(plan, "deit_s", [0.80, 0.90, 0.90])
    assert select_learning_rates(plan) == ["resnet50", "deit_s"]
    paths = sorted((tmp_path / "configs").glob("*.yaml"))
    configs = [load_run_config(path) for path in paths]
    assert [path.stem for path in paths] == [
        f"{model}_{run}" for model in ("deit_s", "resnet50")
        for run in ("p100_s1", "p50_s1", "p50_s2", "p50_s3")
    ]
    rates = {"resnet50": 3e-4, "deit_s": 3e-5}
    assert all(c["training"]["lr"] == rates[c["model"]["name"]] for c in configs)
    table = update_overview(plan)
    assert len(table) == 14
    assert table.loc[table["is_p0_model"], "run_name"].tolist() == [
        "resnet50_p0_s1_lr3e-4", "deit_s_p0_s1_lr3e-5"
    ]


def test_edge_pauses_only_that_model_until_accepted(plan, tmp_path):
    finish_grid(plan, "resnet50", [0.80, 0.85, 0.90])
    finish_grid(plan, "deit_s", [0.80, 0.90, 0.85])
    assert select_learning_rates(plan) == ["deit_s"]
    assert len(list((tmp_path / "configs").glob("*.yaml"))) == 4
    assert select_learning_rates(plan, ["resnet50"]) == ["resnet50", "deit_s"]


def test_unfinished_grid_selects_nothing(plan):
    finish_grid(plan, "resnet50", [0.80, 0.90])
    assert select_learning_rates(plan) == []


def test_overview_keeps_rows_of_other_plans(plan):
    path = root_folder("OUTPUT_ROOT") / "runs_overview.csv"
    update_overview(plan)
    table = pd.read_csv(path)
    table.loc[0, "run_name"] = "dinov2_b_p50_s1"
    table.to_csv(path, index=False)
    names = update_overview(plan)["run_name"]
    assert len(names) == 15 and "dinov2_b_p50_s1" in set(names)


def test_queue_continues_after_a_failed_run(plan, monkeypatch):
    make_grid_configs(plan)
    monkeypatch.setattr(run_queue, "update_overview", lambda plan: None)
    monkeypatch.setattr(run_queue.sys, "executable", "false")
    assert len(run_queue.run_stage(plan, "grid", ["resnet50"], jobs=2)) == 3

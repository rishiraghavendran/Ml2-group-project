import pandas as pd
import pytest
import torch
import torch.nn.functional as F

import src.train.train as train
from src.common.seed import set_seed
from src.train.fake_data import make_fake_data
from src.train.loaders import load_split, make_train_loader
from src.train.models import build_model
from src.train.predict import COLUMNS
from src.train.settings import TRAINING_DEFAULTS, apply_smoke, prediction_paths


def make_config(run_name="resnet50_p50_s1", **training):
    return {
        "run_name": run_name,
        "model": {"name": "resnet50", "pair": "architecture"},
        "data": {"task": "cardiomegaly", "shortcut_level": 50, "image_size": 224},
        "training": {
            **TRAINING_DEFAULTS, "seed": 1, "lr": 1e-3, "batch_size": 8,
            "max_epochs": 2, "num_workers": 0, **training,
        },
        "output": {
            "checkpoint_dir": f"checkpoints/{run_name}",
            "predictions_file": f"predictions/{run_name}.csv",
        },
        "smoke_limits": {"train": 16, "val": 8, "test": 8},
    }


def test_warmup_then_cosine():
    factors = [train.lr_factor(step, 10, 100) for step in range(101)]
    assert factors[0] == pytest.approx(0.1)
    assert factors[9] == pytest.approx(1.0)
    assert factors[:10] == sorted(factors[:10])
    assert factors[10:] == sorted(factors[10:], reverse=True)
    assert factors[100] == pytest.approx(0.0)


def test_smoke_never_uses_the_real_run_name():
    config = apply_smoke(make_config())
    assert config["run_name"] == "resnet50_p50_s1_smoke"
    assert config["output"]["checkpoint_dir"] == "checkpoints/resnet50_p50_s1_smoke"
    assert config["output"]["predictions_file"] == "predictions/resnet50_p50_s1_smoke.csv"


def first_batch_loss(seed):
    config = make_config(seed=seed)
    dataset, _ = load_split(config, "train")
    set_seed(seed)
    model = build_model("resnet50", pretrained=False)
    batch = next(iter(make_train_loader(dataset, config["training"], seed)))
    return F.binary_cross_entropy_with_logits(model(batch["image"]).squeeze(1), batch["label"])


def test_same_seed_gives_same_first_batch_loss():
    assert first_batch_loss(3) == first_batch_loss(3)
    assert first_batch_loss(3) != first_batch_loss(4)


def test_interrupted_run_matches_uninterrupted_run(tmp_path, monkeypatch):
    config = make_config()
    monkeypatch.setenv("OUTPUT_ROOT", str(tmp_path / "full"))
    train.run_training(config, pretrained=False)
    full = [pd.read_csv(path) for path in prediction_paths(config)]

    monkeypatch.setenv("OUTPUT_ROOT", str(tmp_path / "resumed"))
    folder = train.run_training(config, stop_after_epoch=1, pretrained=False)
    assert not (folder / "run_summary.json").exists()
    train.run_training(config, pretrained=False)
    resumed = [pd.read_csv(path) for path in prediction_paths(config)]
    for first, second in zip(full, resumed):
        pd.testing.assert_frame_equal(first, second, rtol=1e-5)

    test_table, val_table = full
    assert test_table.columns.tolist() == COLUMNS
    assert val_table.columns.tolist() == COLUMNS
    assert test_table["version"].value_counts().to_dict() == {"original": 8, "tag": 8, "control": 8}
    assert set(val_table["version"]) == {"original"}
    assert not test_table.isna().any().any()
    for name in ("config.yaml", "best.pt", "last.pt", "log.csv", "run_summary.json"):
        assert (folder / name).exists()

    changed = make_config(lr=1e-2)
    with pytest.raises(ValueError, match="different settings"):
        train.run_training(changed, pretrained=False)

    monkeypatch.setenv("DATA_ROOT", str(make_fake_data(tmp_path / "other", n_patients=120)))
    with pytest.raises(ValueError, match="split_sha256"):
        train.run_training(config, pretrained=False)

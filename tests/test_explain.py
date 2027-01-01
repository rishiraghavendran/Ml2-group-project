import numpy as np
import pandas as pd
import pytest
import torch
import yaml

import src.explain.gradcam as gradcam
import src.explain.run_explanations as runner
from src.explain.overlay import blend, save_overlays
from src.train.models import MODELS, build_model
from src.train.settings import root_folder

CPU = torch.device("cpu")
EXPECTED_LAYOUT = {"resnet50": (0, [7, 7]), "deit_s": (1, [14, 14]), "dinov2_b": (1, [16, 16]), "rad_dino": (1, [16, 16])}


@pytest.mark.parametrize("name", list(MODELS))
def test_maps_for_every_model(name):
    torch.manual_seed(0)
    model = build_model(name, pretrained=False).eval().requires_grad_(False)
    images = torch.randn(3, 3, 224, 224)
    maps = gradcam.explain(model, images)
    assert maps.shape == (3, 224, 224) and maps.dtype == torch.float32
    assert torch.isfinite(maps).all()
    assert (maps.flatten(1).std(dim=1) > 0).all()
    single = gradcam.explain(model, images[1:2])
    assert torch.allclose(single[0], maps[1], rtol=1e-2, atol=float(maps.abs().max()) * 1e-3)
    settings = gradcam.describe(model, images)
    assert (settings["prefix_tokens_dropped"], settings["grid_size"]) == EXPECTED_LAYOUT[name]
    with torch.no_grad():
        before = model(images)
    gradcam.explain(model, images)
    with torch.no_grad():
        assert torch.equal(before, model(images))


def test_resnet_matches_class_activation_map():
    torch.manual_seed(0)
    model = build_model("resnet50", pretrained=False).eval()
    images = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        features = model.forward_features(images)
    expected = torch.einsum("k,bkij->bij", model.fc.weight[0], features) / 49
    assert torch.allclose(gradcam.coarse_maps(model, images), expected, rtol=1e-3, atol=1e-6)


def test_tokens_keep_their_position():
    tokens = torch.arange(1 + 14 * 14).float().reshape(1, -1, 1)
    grid = gradcam.tokens_to_grid(tokens, 1, (14, 14))
    assert grid[0, 0, 0, 0] == 1 and grid[0, 0, 2, 5] == 1 + 2 * 14 + 5
    with pytest.raises(ValueError):
        gradcam.tokens_to_grid(tokens, 5, (14, 14))


def test_xray_stays_visible_under_the_heatmap():
    image = np.full((224, 224), 200, dtype=np.uint8)
    heat = np.zeros((224, 224), dtype=np.float32)
    heat[:112] = 1
    blended = blend(image, heat)
    assert np.allclose(blended[112:], 200 / 255)
    assert not np.allclose(blended[:112], 200 / 255)


@pytest.fixture
def saved_run():
    torch.manual_seed(0)
    model = build_model("deit_s", pretrained=False)
    folder = root_folder("OUTPUT_ROOT") / "checkpoints" / "deit_s_p50_s1"
    folder.mkdir(parents=True)
    torch.save({"model": model.state_dict()}, folder / "best.pt")
    config = {"run_name": folder.name, "model": {"name": "deit_s"}}
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    return folder


def test_runner_saves_skips_and_checks(saved_run):
    run_name = saved_run.name
    split = pd.read_csv(root_folder("DATA_ROOT") / "splits" / "cardiomegaly_split.csv")
    expected = set(split.loc[split["in_explain_set"], "image_id"])
    summary = runner.explain_run(run_name, "gradcam", device=CPU)
    folder = runner.map_folder(run_name, "gradcam")
    assert {path.name for path in folder.iterdir()} == {f"{image_id}.npy" for image_id in expected}
    saved = np.load(next(folder.iterdir()))
    assert saved.shape == (224, 224) and saved.dtype == np.float32
    assert summary["new_maps"] == len(expected)

    next(folder.iterdir()).unlink()
    assert runner.explain_run(run_name, "gradcam", device=CPU)["new_maps"] == 1
    assert save_overlays(run_name).exists()

    checkpoint = torch.load(saved_run / "best.pt")
    checkpoint["model"]["head.bias"] += 1
    torch.save(checkpoint, saved_run / "best.pt")
    with pytest.raises(RuntimeError, match="another checkpoint"):
        runner.explain_run(run_name, "gradcam", device=CPU)


def test_runner_stops_when_logits_differ_from_predictions(saved_run):
    split = pd.read_csv(root_folder("DATA_ROOT") / "splits" / "cardiomegaly_split.csv")
    image_id = split.loc[split["in_explain_set"], "image_id"].iloc[0]
    folder = root_folder("OUTPUT_ROOT") / "predictions"
    folder.mkdir(parents=True)
    pd.DataFrame([{"image_id": image_id, "version": "tag", "logit": 99.0}]).to_csv(
        folder / f"{saved_run.name}.csv", index=False
    )
    with pytest.raises(RuntimeError, match="predictions file"):
        runner.explain_run(saved_run.name, "gradcam", device=CPU)

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

import src.explain.run_explanations as runner
from src.data.dataset import normalization_for
from src.explain import compare_occlusion, occlusion
from src.explain.compare_occlusion import compare_runs, windows_on_tag
from src.train.models import MODELS, build_model
from src.train.settings import root_folder

CPU = torch.device("cpu")


def options_for(name="deit_s", **choices):
    return occlusion.make_options({"model": {"name": name}}, **choices)


class RegionSum(torch.nn.Module):
    def forward(self, images):
        return images[:, :, 32:48, 64:80].sum(dim=(1, 2, 3)).reshape(-1, 1)


@pytest.mark.parametrize("name", list(MODELS))
def test_every_model(name):
    torch.manual_seed(0)
    model = build_model(name, pretrained=False).eval()
    images = torch.randn(2, 3, 224, 224)
    maps = occlusion.explain(model, images, **options_for(name, window=56, stride=56))
    assert maps.shape == (2, 224, 224) and torch.isfinite(maps).all()
    assert (maps.flatten(1).std(dim=1) > 0).all()


@pytest.mark.parametrize("window, stride", [(16, 16), (32, 16), (30, 20)])
@pytest.mark.parametrize("baseline", occlusion.BASELINES)
def test_matches_captum(window, stride, baseline):
    captum_attr = pytest.importorskip("captum.attr")
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 16, 16), torch.nn.Tanh(), torch.nn.Flatten(), torch.nn.Linear(784, 1)
    ).eval()
    images = torch.randn(2, 3, 224, 224)
    options = options_for(window=window, stride=stride, baseline=baseline)
    mine = occlusion.explain(model, images, **options)
    fills = torch.cat([
        occlusion.fill_value(image, baseline, options["black_value"]) for image in images
    ]).expand_as(images)
    theirs = captum_attr.Occlusion(model).attribute(
        images, sliding_window_shapes=(3, window, window), strides=(3, stride, stride),
        baselines=fills, target=0,
    )[:, 0]
    assert torch.allclose(mine, theirs.float(), atol=1e-5)


def test_only_the_important_window_gets_a_score():
    images = torch.randn(1, 3, 224, 224) + 5
    maps = occlusion.explain(RegionSum(), images, **options_for(baseline="black"))[0]
    outside = maps.clone()
    outside[32:48, 64:80] = 0
    assert (maps[32:48, 64:80] > 0).all() and outside.abs().max() == 0


def test_black_fill_is_pixel_value_zero():
    for name in MODELS:
        values = normalization_for(name)
        black = torch.tensor(options_for(name)["black_value"])
        pixels = black * torch.tensor(values["std"]) + torch.tensor(values["mean"])
        assert torch.allclose(pixels, torch.zeros(3), atol=1e-6)


def test_aligned_grid_starts_at_the_tag_and_covers_the_image():
    tag = torch.from_numpy(np.load(root_folder("DATA_ROOT") / "masks" / "tag_mask.npy"))
    aligned = options_for(align_to_tag=True)
    masks = occlusion.window_masks(224, 224, 16, 16, aligned["offset"])
    assert (masks.sum(dim=0) == 1).all()
    row, column = occlusion.tag_corner()
    corner_window = masks[masks[:, row, column]][0]
    rows, columns = torch.nonzero(corner_window, as_tuple=True)
    assert (rows.min(), columns.min()) == (row, column)
    assert windows_on_tag(tag, aligned) == 5
    assert windows_on_tag(tag, options_for()) == 12


def test_stride_larger_than_window_is_refused():
    with pytest.raises(ValueError):
        options_for(window=16, stride=32)


@pytest.fixture
def saved_run():
    torch.manual_seed(0)
    folder = root_folder("OUTPUT_ROOT") / "checkpoints" / "deit_s_p50_s1"
    folder.mkdir(parents=True)
    torch.save({"model": build_model("deit_s", pretrained=False).state_dict()}, folder / "best.pt")
    config = {"run_name": folder.name, "model": {"name": "deit_s"}}
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    return folder.name


def test_runner_with_subset_and_image_list(saved_run, tmp_path):
    split = pd.read_csv(root_folder("DATA_ROOT") / "splits" / "cardiomegaly_split.csv")
    expected = split.loc[split["in_occlusion_set"], "image_id"].tolist()
    coarse = {"window": 112, "stride": 112}
    summary = runner.explain_run(saved_run, "occlusion", device=CPU, options=coarse)
    folder = runner.map_folder(saved_run, "occlusion")
    assert {path.stem for path in folder.iterdir()} == set(expected)
    assert summary["settings"]["windows_per_image"] == 4

    with pytest.raises(RuntimeError, match="other settings"):
        runner.explain_run(saved_run, "occlusion", device=CPU, options={**coarse, "baseline": "black"})

    image_list = tmp_path / "images.txt"
    image_list.write_text("\n".join(expected[:2]))
    runner.explain_run(
        saved_run, "occlusion", image_list, device=CPU, options=coarse, folder_name="occlusion_test"
    )
    assert len(list(runner.map_folder(saved_run, "occlusion_test").iterdir())) == 2
    image_list.write_text("missing.png")
    with pytest.raises(ValueError, match="not in the test set"):
        runner.explain_run(saved_run, "occlusion", image_list, device=CPU, options=coarse)


def test_comparison_note(saved_run, monkeypatch):
    settings = {
        name: {**choices, "window": 56, "stride": 56}
        for name, choices in compare_occlusion.SETTINGS.items()
    }
    monkeypatch.setattr(compare_occlusion, "SETTINGS", settings)
    table = compare_runs([saved_run], per_label=1, device=CPU)
    assert table["setting"].tolist() == list(settings)
    assert table["correlation_with_first"].iloc[0] == pytest.approx(1)
    assert (root_folder("OUTPUT_ROOT") / "occlusion_comparison" / "comparison.md").exists()

import numpy as np
import pytest
import torch

from src.data.dataset import CXRDataset
from src.data.tags import apply_tag, tag_mask
from src.train.fake_data import make_fake_data
from src.train.loaders import check_tag

RAW = {"mean": (0, 0, 0), "std": (1, 1, 1)}
MASK = torch.from_numpy(tag_mask())
TAG = torch.from_numpy(apply_tag(np.zeros((224, 224), np.uint8))).float() / 255


@pytest.mark.parametrize("level", [0, 50, 100])
def test_tag_is_fixed_and_only_on_the_right_images(data_root, level):
    dataset = CXRDataset("train", shortcut_level=level, augment=True, data_root=data_root, **RAW)
    n_tagged = 0
    for index in range(len(dataset)):
        item = dataset[index]
        has_tag = torch.allclose(item["image"][0][MASK], TAG[MASK], atol=1e-6)
        assert has_tag == bool(dataset.tagged[index])
        assert not (has_tag and item["label"] == 0)
        n_tagged += has_tag
    assert n_tagged == round(dataset.df["label"].sum() * level / 100)


def test_versions_differ_only_inside_the_tag(data_root):
    images = {
        version: CXRDataset("test", version=version, data_root=data_root, **RAW)[0]["image"][0]
        for version in ("original", "tag", "control")
    }
    assert torch.equal(images["original"][~MASK], images["tag"][~MASK])
    assert torch.equal(images["original"][~MASK], images["control"][~MASK])
    tag_mean = float(images["tag"][MASK].mean())
    assert tag_mean == pytest.approx(float(images["control"][MASK].mean()), abs=0.003)


def test_real_runs_stop_when_the_tag_differs(tmp_path, monkeypatch):
    check_tag(is_smoke=False)
    root = make_fake_data(tmp_path, n_patients=80)
    np.save(root / "masks" / "text_mask.npy", np.zeros((224, 224), dtype=bool))
    monkeypatch.setenv("DATA_ROOT", str(root))
    with pytest.raises(RuntimeError, match="differs"):
        check_tag(is_smoke=False)
    with pytest.warns(UserWarning, match="differs"):
        check_tag(is_smoke=True)

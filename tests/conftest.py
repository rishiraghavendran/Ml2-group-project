import pytest
import torch

import src.train.train as train
from src.train.fake_data import make_fake_data


@pytest.fixture(scope="session")
def data_root(tmp_path_factory):
    return make_fake_data(tmp_path_factory.mktemp("data"))


@pytest.fixture(autouse=True)
def environment(monkeypatch, tmp_path, data_root):
    monkeypatch.setenv("DATA_ROOT", str(data_root))
    monkeypatch.setenv("OUTPUT_ROOT", str(tmp_path / "outputs"))
    monkeypatch.setattr(train, "get_device", lambda: torch.device("cpu"))

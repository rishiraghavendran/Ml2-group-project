import pytest
import timm
import torch
from transformers import AutoImageProcessor

from src.data.dataset import normalization_for
from src.train.models import MODELS, build_model, freeze_backbone, set_train_mode


@pytest.mark.parametrize("name", list(MODELS))
def test_one_logit_and_all_layers_trainable(name):
    model = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.rand(2, 3, 224, 224)).shape == (2, 1)
    assert all(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize("name", list(MODELS))
def test_loader_uses_the_models_own_normalisation(name):
    weights = MODELS[name]["weights"]
    if MODELS[name]["library"] == "timm":
        expected = timm.data.resolve_data_config(timm.get_pretrained_cfg(weights).to_dict())
        mean, std = expected["mean"], expected["std"]
    else:
        processor = AutoImageProcessor.from_pretrained(weights)
        mean, std = processor.image_mean, processor.image_std
    used = normalization_for(name)
    assert used["mean"] == pytest.approx(tuple(mean))
    assert used["std"] == pytest.approx(tuple(std))


@pytest.mark.parametrize("name", ["resnet50", "dinov2_b"])
def test_freeze_backbone(name):
    model = build_model(name, pretrained=False)
    freeze_backbone(model)
    set_train_mode(model, backbone_frozen=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) == 2
    before = {key: value.clone() for key, value in model.named_buffers()}
    model(torch.rand(2, 3, 224, 224)).sum().backward()
    assert all(torch.equal(before[key], value) for key, value in model.named_buffers())
    assert all(p.grad is not None for p in trainable)

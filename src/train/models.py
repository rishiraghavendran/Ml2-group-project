import timm
from huggingface_hub import try_to_load_from_cache
from torch import nn
from transformers import AutoConfig, AutoModel

MODELS = {
    "resnet50": {"library": "timm", "weights": "resnet50.a1_in1k"},
    "deit_s": {"library": "timm", "weights": "deit_small_patch16_224.fb_in1k"},
    "dinov2_b": {"library": "hf", "weights": "facebook/dinov2-base"},
    "rad_dino": {"library": "hf", "weights": "microsoft/rad-dino"},
}


class ClsTokenClassifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.config.hidden_size, 1)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, images):
        tokens = self.encoder(pixel_values=images).last_hidden_state
        return self.head(tokens[:, 0])


def build_model(name, pretrained=True):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}. Choose from {list(MODELS)}")
    weights = MODELS[name]["weights"]
    if MODELS[name]["library"] == "timm":
        return timm.create_model(weights, pretrained=pretrained, num_classes=1)
    if pretrained:
        encoder = AutoModel.from_pretrained(weights).float()
    else:
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(weights))
    return ClsTokenClassifier(encoder)


def classifier_head(model):
    return model.head if isinstance(model, ClsTokenClassifier) else model.get_classifier()


def freeze_backbone(model):
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in classifier_head(model).parameters():
        parameter.requires_grad = True


def set_train_mode(model, backbone_frozen):
    model.train(not backbone_frozen)
    classifier_head(model).train()


def weights_revision(name):
    weights = MODELS[name]["weights"]
    repository = f"timm/{weights}" if MODELS[name]["library"] == "timm" else weights
    path = try_to_load_from_cache(repository, "model.safetensors")
    if not isinstance(path, str):
        return None
    parts = path.replace("\\", "/").split("/")
    return parts[parts.index("snapshots") + 1]


def describe_model(name, model):
    return {
        "name": name,
        "weights": MODELS[name]["weights"],
        "weights_revision": weights_revision(name),
        "parameters_total": sum(p.numel() for p in model.parameters()),
        "parameters_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }

import torch
from torch.nn import functional as F

from src.train.models import ClsTokenClassifier


def target_layer(model):
    if hasattr(model, "layer4"):
        return "layer4", model.layer4
    first_norms = [(name, module) for name, module in model.named_modules() if name.endswith("norm1")]
    return first_norms[-1]


def token_layout(model):
    if isinstance(model, ClsTokenClassifier):
        config = model.encoder.config
        prefix_tokens = 1 + getattr(config, "num_register_tokens", 0)
        return prefix_tokens, config.patch_size
    return model.num_prefix_tokens, model.patch_embed.patch_size[0]


def tokens_to_grid(tokens, prefix_tokens, grid_size):
    patches = tokens[:, prefix_tokens:]
    rows, columns = grid_size
    if patches.shape[1] != rows * columns:
        raise ValueError(
            f"{tokens.shape[1]} tokens do not fit {prefix_tokens} prefix tokens and a {rows}x{columns} grid"
        )
    return patches.transpose(1, 2).reshape(len(tokens), -1, rows, columns)


def activations_and_gradients(model, images):
    saved = {}

    def keep_activation(module, inputs, output):
        saved["activation"] = output.detach().requires_grad_()
        return saved["activation"]

    layer = target_layer(model)[1]
    handle = layer.register_forward_hook(keep_activation)
    try:
        with torch.enable_grad():
            logits = model(images).squeeze(1)
            gradients = torch.autograd.grad(logits.sum(), saved["activation"])[0]
    finally:
        handle.remove()
    return saved["activation"].detach(), gradients


def coarse_maps(model, images):
    activations, gradients = activations_and_gradients(model, images)
    if activations.ndim == 3:
        prefix_tokens, patch_size = token_layout(model)
        grid_size = (images.shape[2] // patch_size, images.shape[3] // patch_size)
        activations = tokens_to_grid(activations, prefix_tokens, grid_size)
        gradients = tokens_to_grid(gradients, prefix_tokens, grid_size)
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    return (weights * activations).sum(dim=1)


def explain(model, images):
    maps = coarse_maps(model, images)
    size = images.shape[2:]
    return F.interpolate(maps[:, None], size=size, mode="bilinear", align_corners=False)[:, 0]


def describe(model, images):
    is_transformer = not hasattr(model, "layer4")
    return {
        "target": "Cardiomegaly logit",
        "layer": target_layer(model)[0],
        "prefix_tokens_dropped": token_layout(model)[0] if is_transformer else 0,
        "grid_size": list(coarse_maps(model, images[:1]).shape[1:]),
        "upsampling": "bilinear",
        "negative_values_kept": True,
    }

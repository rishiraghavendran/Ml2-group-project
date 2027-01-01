# Attention Rollout — Abnar & Zuidema (2020)
# https://arxiv.org/abs/2005.00928

import torch
import torch.nn.functional as F


def extract_attentions(model, images):
    # Hugging Face: DINOv2 and RAD-DINO
    if hasattr(model, "encoder"):
        encoder = model.encoder
        previous = encoder.config._attn_implementation

        try:
            encoder.set_attn_implementation("eager")

            outputs = encoder(
                pixel_values=images,
                output_attentions=True
            )

            if outputs.attentions is None:
                raise RuntimeError("Attention weights unavailable")

            return list(outputs.attentions)

        finally:
            encoder.set_attn_implementation(previous)

    # Timm: DeiT-S
    attentions = []
    hooks = []
    previous = []

    def capture(module, inputs, output):
        attentions.append(output.detach())

    try:
        for block in model.blocks:
            previous.append(block.attn.fused_attn)
            block.attn.fused_attn = False

            hooks.append(
                block.attn.attn_drop.register_forward_hook(capture)
            )

        model(images)

    finally:
        for hook in hooks:
            hook.remove()

        for block, value in zip(model.blocks, previous):
            block.attn.fused_attn = value

    return attentions


@torch.no_grad()
def explain(model, images):
    model.eval()
    attentions = extract_attentions(model, images)

    if not attentions:
        raise RuntimeError("No attention matrices captured")

    batch_size, _, tokens, _ = attentions[0].shape

    identity = torch.eye(
        tokens,
        device=images.device,
        dtype=torch.float32
    ).unsqueeze(0).expand(batch_size, -1, -1)

    joint = identity.clone()

    for attention in attentions:
        # Average attention across heads
        attention = attention.float().mean(dim=1)

        # Include residual connections
        attention = attention + identity

        # Row normalisation required by rollout
        attention = attention / attention.sum(
            dim=-1, keepdim=True
        )

        joint = attention @ joint

    # Extract CLS-to-patch attention
    if hasattr(model, "encoder"):
        patch_size = model.encoder.config.patch_size
        grid_h = images.shape[-2] // patch_size
        grid_w = images.shape[-1] // patch_size
    else:
        grid_h, grid_w = model.patch_embed.grid_size

    num_patches = grid_h * grid_w
    prefix_tokens = tokens - num_patches

    maps = joint[:, 0, prefix_tokens:]
    maps = maps.reshape(batch_size, 1, grid_h, grid_w)

    maps = F.interpolate(
        maps,
        size=(224, 224),
        mode="bilinear",
        align_corners=False
    )

    return maps.squeeze(1).float()


def describe(model, images):
    return {
        "method": "rollout",
        "head_fusion": "mean",
        "residual_connections": True,
        "class_specific": False,
        "upsampling": "bilinear",
        "output_size": [224, 224],
        "output_normalisation": None
    }

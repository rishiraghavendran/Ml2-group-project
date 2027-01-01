"""DINOv2 and RAD-DINO adaptation of Chefer et al. (2021)."""

import torch
import torch.nn.functional as F

from src.explain.lrp import (
    safe_divide,
    linear_relprop,
    residual_relprop,
    merge_relprop
)


def explain_dino(model, images):

    encoder = model.encoder

    blocks = [
        m for m in encoder.modules()
        if type(m).__name__ == "Dinov2Layer"
    ]

    assert len(blocks) > 0, "No DINO transformer blocks found"

    records = [{} for _ in blocks]
    head_record = {}
    hooks = []

    previous = encoder.config._attn_implementation

    def capture(record, key, module):
        def hook(module, inputs, output):
            record[key + "_in"] = inputs[0]
            record[key + "_out"] = output

        hooks.append(
            module.register_forward_hook(hook)
        )

    model.eval()

    try:

        encoder.set_attn_implementation("eager")

        for block, record in zip(blocks, records):

            capture(record, "block", block)

            capture(record, "attention", block.attention)

            capture(record, "q", block.attention.q_proj)
            capture(record, "k", block.attention.k_proj)
            capture(record, "v", block.attention.v_proj)

            capture(record, "projection", block.attention.o_proj)

            capture(record, "scale1", block.layer_scale1)
            capture(record, "scale2", block.layer_scale2)

            capture(record, "norm2", block.norm2)

            capture(record, "fc1", block.mlp.fc1)
            capture(record, "fc2", block.mlp.fc2)

        capture(head_record, "head", model.head)

        with torch.inference_mode(False), torch.enable_grad():

            x = images.detach().clone().requires_grad_(True)

            logits = model(x)

            attentions = [
                record["attention_out"][1]
                for record in records
            ]

            gradients = torch.autograd.grad(
                logits.sum(),
                attentions
            )

        with torch.no_grad():

            head_x = head_record["head_in"]

            r_cls = linear_relprop(
                head_x,
                model.head.weight,
                torch.ones_like(logits)
            )

            relevance = torch.zeros_like(
                records[-1]["block_out"]
            )

            relevance[:, 0] = head_x * safe_divide(
                r_cls, head_x
            )

            layer_maps = []

            for block, record, grad in reversed(
                list(zip(blocks, records, gradients))
            ):

                # MLP residual branch
                x1 = record["norm2_in"]

                r_skip, r_mlp = residual_relprop(
                    x1,
                    record["scale2_out"],
                    relevance
                )

                # LayerScale: elementwise relevance passthrough

                r_mlp = linear_relprop(
                    record["fc2_in"],
                    block.mlp.fc2.weight,
                    r_mlp
                )

                r_mlp = linear_relprop(
                    record["fc1_in"],
                    block.mlp.fc1.weight,
                    r_mlp
                )

                relevance = merge_relprop(
                    x1, r_skip, r_mlp
                )

                # Attention residual branch
                x0 = record["block_in"]

                r_skip, r_attn = residual_relprop(
                    x0,
                    record["scale1_out"],
                    relevance
                )

                r_attn = linear_relprop(
                    record["projection_in"],
                    block.attention.o_proj.weight,
                    r_attn
                )

                a = record["attention_out"][1]

                B, H, N, _ = a.shape

                q, k, v = [
                    record[key + "_out"].reshape(
                        B, N, H, -1
                    ).transpose(1, 2)
                    for key in ("q", "k", "v")
                ]

                r_attn = r_attn.reshape(
                    B, N, H, -1
                ).transpose(1, 2)

                # Relevance through attention × value
                s = safe_divide(r_attn, a @ v)

                r_a = 0.5 * a * (s @ v.transpose(-2, -1))

                r_v = 0.5 * v * (
                    a.transpose(-2, -1) @ s
                )

                layer_maps.append(
                    (grad * r_a).clamp(min=0).mean(dim=1)
                )

                # Relevance through query × key
                s = safe_divide(
                    r_a,
                    q @ k.transpose(-2, -1)
                )

                r_q = 0.5 * q * (s @ k)

                r_k = 0.5 * k * (
                    s.transpose(-2, -1) @ q
                )

                # Separate Q, K and V projections
                r_attn = torch.zeros_like(record["q_in"])

                for key, r in (
                    ("q", r_q),
                    ("k", r_k),
                    ("v", r_v)
                ):

                    r = r.transpose(1, 2).reshape(B, N, -1)

                    projection = getattr(
                        block.attention,
                        key + "_proj"
                    )

                    r_attn += linear_relprop(
                        record[key + "_in"],
                        projection.weight,
                        r
                    )

                relevance = merge_relprop(
                    x0, r_skip, r_attn
                )

            # Aggregate relevance across transformer layers
            layer_maps.reverse()

            identity = torch.eye(
                N, device=images.device
            ).unsqueeze(0).expand(B, -1, -1)

            joint = identity.clone()

            for layer_map in layer_maps:
                joint = (layer_map + identity) @ joint

            patch = encoder.config.patch_size

            gh = images.shape[-2] // patch
            gw = images.shape[-1] // patch

            prefix = N - gh * gw

            maps = joint[:, 0, prefix:].reshape(
                B, 1, gh, gw
            )

            maps = F.interpolate(
                maps,
                size=(224, 224),
                mode="bilinear",
                align_corners=False
            )

            return maps.squeeze(1).float()

    finally:

        for hook in hooks:
            hook.remove()

        encoder.set_attn_implementation(previous)

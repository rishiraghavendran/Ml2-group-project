"""
Transformer relevance propagation adapted from:

Chefer, Gur and Wolf (2021).
Transformer Interpretability Beyond Attention Visualization.
https://github.com/hila-chefer/Transformer-Explainability
"""

import torch
import torch.nn.functional as F


def safe_divide(a, b):
    denominator = b + 1e-9

    denominator = torch.where(
        denominator == 0,
        torch.full_like(denominator, 1e-9),
        denominator
    )

    return (a / denominator) * (b != 0)


def linear_relprop(x, weight, relevance):
    """Alpha-beta LRP with alpha=1 and beta=0."""

    xp = x.clamp(min=0)
    xn = x.clamp(max=0)

    wp = weight.clamp(min=0)
    wn = weight.clamp(max=0)

    z = F.linear(xp, wp) + F.linear(xn, wn)

    s = safe_divide(relevance, z)

    return (
        xp * F.linear(s, wp.T)
        + xn * F.linear(s, wn.T)
    )


def residual_relprop(a, b, relevance):
    """Distribute relevance across residual branches."""

    s = safe_divide(relevance, a + b)

    ra = a * s
    rb = b * s

    dims = tuple(range(1, ra.ndim))

    sa = ra.sum(dim=dims, keepdim=True)
    sb = rb.sum(dim=dims, keepdim=True)
    sr = relevance.sum(dim=dims, keepdim=True)

    total = sa.abs() + sb.abs()

    fa = safe_divide(sa.abs(), total) * sr
    fb = safe_divide(sb.abs(), total) * sr

    return (
        ra * safe_divide(fa, sa),
        rb * safe_divide(fb, sb)
    )


def merge_relprop(x, a, b):
    return x * (
        safe_divide(a, x) + safe_divide(b, x)
    )


def explain(model, images):

    if hasattr(model, "encoder"):
        from src.explain.lrp_dino import explain_dino
        return explain_dino(model, images)

    if not hasattr(model, "blocks"):
        raise NotImplementedError(
            "DINO relevance adapter will be added next."
        )

    records = [{} for _ in model.blocks]
    head_record = {}
    hooks = []
    fused_states = []

    def capture(record, key, module):
        def hook(module, inputs, output):
            record[key + "_in"] = inputs[0]
            record[key + "_out"] = output

        hooks.append(
            module.register_forward_hook(hook)
        )

    model.eval()

    try:
        for block, record in zip(model.blocks, records):

            fused_states.append(block.attn.fused_attn)
            block.attn.fused_attn = False

            capture(record, "block", block)
            capture(record, "qkv", block.attn.qkv)
            capture(record, "attention", block.attn.attn_drop)
            capture(record, "projection", block.attn.proj)

            capture(record, "residual1", block.drop_path1)
            capture(record, "residual2", block.drop_path2)

            capture(record, "norm2", block.norm2)
            capture(record, "fc1", block.mlp.fc1)
            capture(record, "fc2", block.mlp.fc2)

        capture(head_record, "head", model.head)

        with torch.inference_mode(False), torch.enable_grad():

            x = images.detach().clone().requires_grad_(True)

            logits = model(x)

            attentions = [
                record["attention_out"]
                for record in records
            ]

            gradients = torch.autograd.grad(
                logits.sum(),
                attentions
            )

        with torch.no_grad():

            # Seed relevance at the Cardiomegaly output.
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
                list(zip(model.blocks, records, gradients))
            ):

                # MLP residual branch
                x1 = record["norm2_in"]

                r_skip, r_mlp = residual_relprop(
                    x1,
                    record["residual2_out"],
                    relevance
                )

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
                    record["residual1_out"],
                    relevance
                )

                r_attn = linear_relprop(
                    record["projection_in"],
                    block.attn.proj.weight,
                    r_attn
                )

                a = record["attention_out"]

                B, H, N, _ = a.shape

                qkv = record["qkv_out"].reshape(
                    B, N, 3, H, -1
                ).permute(2, 0, 3, 1, 4)

                q, k, v = qkv.unbind(0)

                r_attn = r_attn.reshape(
                    B, N, H, -1
                ).transpose(1, 2)

                # Relevance through attention × value
                s = safe_divide(r_attn, a @ v)

                r_a = 0.5 * a * (s @ v.transpose(-2, -1))

                r_v = 0.5 * v * (a.transpose(-2, -1) @ s)

                # Chefer gradient-weighted attention relevance
                layer_map = (
                    grad * r_a
                ).clamp(min=0).mean(dim=1)

                layer_maps.append(layer_map)

                # Relevance through query × key
                s = safe_divide(
                    r_a,
                    q @ k.transpose(-2, -1)
                )

                r_q = 0.5 * q * (s @ k)
                r_k = 0.5 * k * (s.transpose(-2, -1) @ q)

                r_qkv = torch.cat([
                    t.transpose(1, 2).reshape(B, N, -1)
                    for t in (r_q, r_k, r_v)
                ], dim=-1)

                r_attn = linear_relprop(
                    record["qkv_in"],
                    block.attn.qkv.weight,
                    r_qkv
                )

                relevance = merge_relprop(
                    x0, r_skip, r_attn
                )

            # Aggregate relevance across transformer layers.
            layer_maps.reverse()

            identity = torch.eye(
                N, device=images.device
            ).unsqueeze(0).expand(B, -1, -1)

            joint = identity.clone()

            for layer_map in layer_maps:
                joint = (layer_map + identity) @ joint

            gh, gw = model.patch_embed.grid_size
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

        for block, state in zip(model.blocks, fused_states):
            block.attn.fused_attn = state


def describe(model, images):
    return {
        "method": "lrp",
        "reference": "Chefer et al. (2021)",
        "alpha": 1,
        "beta": 0,
        "target": "Cardiomegaly logit",
        "class_specific": True,
        "upsampling": "bilinear",
        "output_size": [224, 224],
        "output_normalisation": None
    }

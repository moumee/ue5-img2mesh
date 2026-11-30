# Modified for integration freeze: apply EXP06 T1 environment TV correction in the objective.
"""Image and regularization terms for Eqs. (21)–(24)."""

import torch

from rendering.environment import linear_to_srgb
from rendering.rasterizer import sample_material
from training.optimization import ssim, tv


def projected_tv(projected, mask):
    vertical = mask[1:] & mask[:-1]
    horizontal = mask[:, 1:] & mask[:, :-1]
    channels = projected.shape[-1]
    dy = (projected[1:] - projected[:-1])[vertical].abs().sum()
    dx = (projected[:, 1:] - projected[:, :-1])[horizontal].abs().sum()
    return dy / (vertical.sum() * channels).clamp_min(1) + dx / (horizontal.sum() * channels).clamp_min(1)


def chroma(environment):
    rgb = environment.mean(dim=(0, 1))
    return (rgb - rgb.mean()).square().sum()


def indirect_weight(step):
    return min(step / 1000, 1.)


def chroma_weight(step, iterations):
    return .1 * max(1 - step / max(iterations - 1, 1), 0.)


def losses(prediction, reference, mask, surface, maps, step, iterations, regularizer="all"):
    log_l1 = (prediction[mask].log1p() - reference[mask].log1p()).abs().mean()
    prediction = torch.where(mask[..., None], prediction, 0)
    reference = torch.where(mask[..., None], reference, 0)
    d_ssim = (1 - ssim(linear_to_srgb(prediction), linear_to_srgb(reference), mask)) / 2
    material = {
        key: projected_tv(sample_material(surface, maps[key]), mask)
        for key in ("albedo", "roughness", "normal") if key in maps
    }
    material_tv = sum(material.values())
    environment_tv = tv(maps["environment"])
    global_chroma = chroma(maps["environment"])
    total = (log_l1 + .2 * d_ssim + .1 * (regularizer != "no_material") * material_tv
             + .1 * (regularizer != "no_environment") * environment_tv
             + chroma_weight(step, iterations) * (regularizer != "no_chroma") * global_chroma)
    # Same coefficient correction as EXP06 regularization/execute.py adjusted_loss(T1).
    total = total + (.2 - .1) * environment_tv
    return total, dict(log_l1=log_l1, d_ssim=d_ssim, material_tv=material_tv,
                       environment_tv=environment_tv, chroma=global_chroma,
                       **{f"projected_tv_{key}": value for key, value in material.items()})

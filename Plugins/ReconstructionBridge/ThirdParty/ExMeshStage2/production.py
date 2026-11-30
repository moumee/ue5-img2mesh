"""Frozen EXP06 T1 preset. No user-supplied hyperparameters."""

from copy import deepcopy

_PRESET = dict(
    preset="EXP06-T1-v1.0.0", mode="direct", iterations=1000,
    height=768, width=1024, patch_size=24, texture_size=2048,
    environment_size=[256, 512], direct_samples=32, eval_samples=512,
    material_lr=.00125, environment_lr=.0075, regularizer="all",
    regularization_weights=dict(material_tv=.1, environment_tv=.2, initial_chroma=.1),
    chroma_horizon=10000, initial_roughness=.5, initial_environment=.5,
    metallic=0, normal_optimization=False, visibility=False, indirect_lighting=False,
    seed=20261110, direct_seed=20261111, indirect_seed=20261112,
    eval_seed=98765, eval_indirect_seed=98766, eval_split="held_out",
    train_count=45, held_out_count=4, log_every=1, checkpoint_updates=[500, 1000],
    secondary_rays=16, secondary_lights=4, relight=None,
    roughness_bounds=[.08, 1], exposure=1,
    tone_mapping="sRGB OETF and display clipping", optimizer="Adam",
    adam_betas=[.9, .999], adam_eps=1e-8, weight_decay=0,
    lr_schedule="constant", ssim_weight=.2, image_loss="masked log1p L1",
    initialization="sRGB texture to linear, area resize; constant roughness/environment",
    light_sampling="solid angle importance CDF, 1 percent uniform mixture",
    near=.1, far=10., resolution=[768, 1024], ray_backend=None,
)


def production_config():
    return deepcopy(_PRESET)

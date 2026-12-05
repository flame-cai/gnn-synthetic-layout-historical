"""The CRAFT fine-tuning recipe the app runs.

``RUNTIME_CRAFT_RECIPE`` names it. The name is written to every checkpoint's
detection sidecar, training report, registry record and job telemetry; it
identifies the configuration in stored state and recorded results.

Training (``train.py``): correction-aware self-distillation of the full model,
Adam 1e-4 (backbone 1e-5) for 150 steps with frozen BatchNorm, distillation
over active pixels, a kept-node term, and equivariance augmentation over the
full circle (half of each batch rotated by up to +-180 degrees and shifted by up
to +-8 px). Targets (``targets.py``): a drawn character box is a gold label; a
deleted node the user re-boxed contributes nothing.

Detection: once promoted, a fine-tuned checkpoint detects each new page alone
(its nodes and its region score), at the same peak window as the base detector.
"""

from __future__ import annotations

from .targets import TargetConfig
from .train import RecipeConfig

RUNTIME_CRAFT_RECIPE = "craft_recipe_4"

# The detection settings each checkpoint's sidecar records: no fusion with the base detector.
SIDECAR_FUSION = {
    "enabled": False,
    "geometry": True,
    "del_pitch": 1.5,
    "add_pitch": 0.6,
    "editor_tta_shift": 0,
    "map_mode": "orig",
    "add_min_frac": 1.0,
    "add_base_max": 0.4,
    "zone_tau": 0.0,
    "add_valley_max": 1.0,
    "zone_needs_boxes": False,
}


def recipe_config() -> RecipeConfig:
    """A fresh copy of the production recipe."""
    return RecipeConfig(
        steps=150,
        batch_size=4,
        crop_px=768,
        edit_crop_prob=0.75,
        lr=1e-4,
        backbone_lr=1e-5,
        weight_decay=0.0,
        warmup_steps=20,
        distill_weight=1.0,
        active_floor=0.05,
        keep_weight=1.0,
        color_jitter=0.15,
        aug_prob=0.5,
        aug_rot_deg=180.0,
        aug_shift_px=8.0,
        amp=True,
        seed=1111,
        target=TargetConfig(
            basin_floor=0.05,
            blob_threshold=0.45,
            gaussian_truncate=3.0,
            suppress_dilation_px=1,
            min_sigma_px=1.5,
            keep_floor=0.2,
            box_sigma_divisor=4.0,
            move_radius_frac=0.5,
        ),
    )

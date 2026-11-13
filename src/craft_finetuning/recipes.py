"""Named CRAFT fine-tuning recipes (the CRAFT analogue of OCR_RECIPE_REVISIONS).

Each revision is a set of overrides on ``RecipeConfig`` / ``TargetConfig``
defaults. Accepted revisions are appended, never edited, so results stay
reproducible by name. Only accepted revisions live here. Rejected candidates and
the decision log are in ``experiments/craft_recipe_iterations/README.md``, and
their definitions are frozen in that folder's ``expA/code_snapshot*`` copies.
"""

from __future__ import annotations

from dataclasses import fields

from .targets import TargetConfig
from .train import RecipeConfig

CRAFT_RECIPE_REVISIONS: dict[str, dict] = {
    # Accepted 2026-11-11 by the pre-registered rule (experiments/craft_recipe_iterations/
    # README.md), under its search name "craft_recipe_s150_safe":
    # - CRAFT-only TextEdit guard over the 5 Experiment A manuscripts: tied with the
    #   decoder-only candidate within 0.002;
    # - full-pipeline (CRAFT+GNN+OCR) confirmation on circular_layout: mean TextEdit
    #   over depths 1-3 is 0.3657, against 0.3941 for GNN+OCR without CRAFT fine-tuning.
    # It is correction-aware self-distillation: the full model, Adam 1e-4 (backbone 1e-5)
    # for 150 steps, frozen BatchNorm, distillation over active pixels, a kept-node term,
    # and peak-window-aware addition targets.
    # Known trade-off: slightly worse than GNN+OCR on dense_layout (+0.013 mean TextEdit)
    # and moderate_layout (+0.001) when the GNN is fine-tuned too.
    "craft_recipe_1": {
        "trainable": "full",
        "lr": 1e-4,
        "backbone_lr": 1e-5,
        "distill_mode": "active",
        "distill_weight": 1.0,
        "steps": 150,
        "keep_weight": 1.0,
        "nms_aware": True,
    },
}

# The recipe the GUI's CRAFT active learning runs (override with the
# CRAFT_RUNTIME_RECIPE_REVISION environment variable).
RUNTIME_CRAFT_RECIPE = "craft_recipe_1"


def recipe_config(name: str) -> RecipeConfig:
    if name not in CRAFT_RECIPE_REVISIONS:
        raise KeyError(f"unknown CRAFT recipe {name!r}; known: {sorted(CRAFT_RECIPE_REVISIONS)}")
    cfg = RecipeConfig()
    target_fields = {f.name for f in fields(TargetConfig)}
    for key, value in CRAFT_RECIPE_REVISIONS[name].items():
        if key.startswith("target.") or key in target_fields:
            setattr(cfg.target, key.removeprefix("target."), value)
        else:
            setattr(cfg, key, value)
    return cfg

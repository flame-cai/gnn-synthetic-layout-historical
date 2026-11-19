"""Named CRAFT fine-tuning recipes (the CRAFT analogue of OCR_RECIPE_REVISIONS).

Each revision is a set of overrides on ``RecipeConfig`` / ``TargetConfig``
defaults. Accepted revisions are appended, never edited, so results stay
reproducible by name. Only accepted revisions live here, plus provisional ones
marked as such. Rejected candidates and the decision log are in
``experiments/craft_recipe_iterations/README.md``, and their definitions are
frozen in that folder's ``expA/code_snapshot*`` and ``it6/code_snapshot`` copies.

A revision may also say how its checkpoints are used at detection time
(``CRAFT_RECIPE_FUSION``, read with ``fusion_config``). Without an entry, a
fine-tuned checkpoint replaces the base detector, as ``craft_recipe_1`` does.
With ``enabled``, it is used for anchored detection (``fusion.py``): the base
CRAFT still detects every page, and the fine-tuned model only deletes and adds
nodes, with scales from the manuscript's layout geometry (character pitch),
which training stores next to each checkpoint.
"""

from __future__ import annotations

from dataclasses import fields

from .fusion import FusionConfig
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

# The runtime recipe since 2026-11-14 (user decision). Iteration 6
# (experiments/craft_recipe_iterations/it6/README.md):
# - training: craft_recipe_1 plus "moves" (a deleted peak with an added node
#   within half the peak window is one re-positioned detection, not a negative
#   plus a positive; search name c6_move);
# - detection: anchored with the fixed rules (CRAFT_RECIPE_FUSION below): the
#   base CRAFT detects, the fine-tuned model only deletes base peaks its score
#   rejects (<= the 0.4 peak threshold) and adds peaks a full peak window away
#   from every base peak where the base score is <= 0.4.
# Paired results (search name fuse_move; same GNN_k / OCR_k as the baseline run;
# mean TextEdit over 1-3 pages, 3 CRAFT seeds): dense 0.2494 against 0.2620 for
# craft_recipe_1 and 0.2517 without CRAFT fine-tuning; circular 0.3657 against
# 0.3643; moderate, mahavakyartha and dvadasha tie within 0.001. Pooled over the
# five manuscripts: -0.0007 / -0.0004 / +0.0002 TextEdit at 1 / 2 / 3 pages,
# Page CER -0.0015 / -0.0019 / -0.0012. Its pre-registered rule (a) "no higher at
# any depth" missed by 0.0002 at depth 3 (inside seed noise); the user adopted it
# on 2026-11-14 for removing craft_recipe_1's dense_layout regression. The
# geometry-aware rules and a phase-averaged editor were screened and gave no gain,
# so they are off.
CRAFT_RECIPE_REVISIONS["craft_recipe_2"] = {
    **CRAFT_RECIPE_REVISIONS["craft_recipe_1"],
    "target.move_radius_frac": 0.5,
}

# Detection-time settings per revision (FusionConfig fields). No entry: the
# fine-tuned checkpoint replaces the base detector.
CRAFT_RECIPE_FUSION: dict[str, dict] = {
    "craft_recipe_2": {
        "enabled": True,
        "geometry": False,
        "del_pitch": 1.5,
        "add_pitch": 0.6,
        "editor_tta_shift": 0,
        "map_mode": "orig",
    },
}

# Provisional research candidates of the autonomous Experiment C recipe search
# (2026-11-16; experiments/downstream_ocr/EXPERIMENT_C.md, decision log). Opt-in by
# name only (``experiment_c.py --craft-recipe NAME``); RUNTIME_CRAFT_RECIPE below is
# unchanged. Each is craft_recipe_2 plus one change; a candidate that is not kept is
# removed again (its definition stays frozen in its run's code snapshot).
# Rejected and removed (2026-11-18; definitions frozen in each run's code snapshot under
# app/tests/logs/expC_<candidate>/_queue/code, results in the decision log): expc_craft_union
# (fusion map_mode "union"), expc_craft_inkcov (targets cover_mode "ink" + union),
# expc_craft_rot_p75 (aug_prob 0.75) and expc_craft_rot_decbal (train edit_norm "decision").
# Their opt-in code paths stay, off by default.
# - expc_craft_rot (kept; round-1 winner, part of the incumbent): equivariance augmentation
#   over the full circle (half of each batch rotated by up to +-180 degrees and shifted by up
#   to +-8 px; the student must output the equally transformed target of the un-augmented
#   crop), detection as craft_recipe_2. Iteration 6 tried +-15 degrees (c6_equiv,
#   fuse_move_equiv: within noise) in Experiment A; this tests the full rotation range
#   circular text needs, inside Experiment C.
CRAFT_RECIPE_REVISIONS["expc_craft_rot"] = {
    **CRAFT_RECIPE_REVISIONS["craft_recipe_2"],
    "aug_prob": 0.5,
    "aug_rot_deg": 180.0,
    "aug_shift_px": 8.0,
}
CRAFT_RECIPE_FUSION["expc_craft_rot"] = dict(CRAFT_RECIPE_FUSION["craft_recipe_2"])

# craft_recipe_3 (the GUI's recipe since 2026-11-18, user decision; production adoption of the
# Experiment C search): expc_craft_rot's training plus box-aware moves (targets.resolve_box_moves).
# A deleted node and a box drawn within the move radius train as a negative and a positive when
# the box marks ink the base CRAFT missed; when the box re-centres the same blob, the deleted node
# is ignored and the box is a positive capped below its peak. Detection as craft_recipe_2. The
# rotation training was validated in Experiment C (it is in `ink_rot` and `rot_topo`); the box rule
# awaits a dataset with drawn-box node annotations.
CRAFT_RECIPE_REVISIONS["craft_recipe_3"] = {**CRAFT_RECIPE_REVISIONS["expc_craft_rot"], "target.box_moves": True}
CRAFT_RECIPE_FUSION["craft_recipe_3"] = dict(CRAFT_RECIPE_FUSION["craft_recipe_2"])

# Experiment D (2026-11-19; experiments/downstream_ocr/EXPERIMENT_D.md): provisional research
# candidates, opt-in by name (RUNTIME_CRAFT_RECIPE below is unchanged). Each is expc_craft_rot's
# training with drawn boxes as gold labels (target.box_mode "replace"; a no-op on click-only pages)
# plus a detection rule that lets the fine-tuned model's learned peaks through near base peaks, which
# the anchored rules refuse (an addition needs a full window from every base peak and a base score
# <= 0.4):
# - expd_box_zone: local replacement (fusion zone_tau 0.2): where the model's map changed, its peaks
#   and map replace the base's;
# - expd_box_add: additions at half the peak window (10 px at min_distance 20), base-score veto lifted;
# - expd_box_kept_zone: expd_box_zone plus target.kept_mode "box" (every character of a line with a
#   drawn box is taught as one box-shaped blob).
CRAFT_RECIPE_REVISIONS["expd_box_zone"] = {**CRAFT_RECIPE_REVISIONS["expc_craft_rot"], "target.box_mode": "replace"}
CRAFT_RECIPE_FUSION["expd_box_zone"] = {**CRAFT_RECIPE_FUSION["expc_craft_rot"], "zone_tau": 0.2}
CRAFT_RECIPE_REVISIONS["expd_box_add"] = {**CRAFT_RECIPE_REVISIONS["expc_craft_rot"], "target.box_mode": "replace"}
CRAFT_RECIPE_FUSION["expd_box_add"] = {**CRAFT_RECIPE_FUSION["expc_craft_rot"], "add_min_frac": 0.5, "add_base_max": 1.0}
CRAFT_RECIPE_REVISIONS["expd_box_kept_zone"] = {**CRAFT_RECIPE_REVISIONS["expd_box_zone"], "target.kept_mode": "box"}
CRAFT_RECIPE_FUSION["expd_box_kept_zone"] = dict(CRAFT_RECIPE_FUSION["expd_box_zone"])
# Round 2 (2026-11-19 16:30), after the dense screen showed the round-1 rules letting a click-trained
# model's drift through on dense (zones at 0.2 replaced ~12% of the base peaks): stricter thresholds,
# chosen from a node-level diagnostic (dense fold 1 against the toy's box-trained correction).
# - expd_box_zone50 / expd_box_kept_zone50: zones only where the map changed by more than 0.5;
# - expd_box_addv: half-window additions only where the model's map dips to <= 0.3 x the lower peak
#   between the new peak and its nearest base peak (two separate blobs, not one blob's shoulder).
CRAFT_RECIPE_REVISIONS["expd_box_zone50"] = dict(CRAFT_RECIPE_REVISIONS["expd_box_zone"])
CRAFT_RECIPE_FUSION["expd_box_zone50"] = {**CRAFT_RECIPE_FUSION["expd_box_zone"], "zone_tau": 0.5}
CRAFT_RECIPE_REVISIONS["expd_box_kept_zone50"] = dict(CRAFT_RECIPE_REVISIONS["expd_box_kept_zone"])
CRAFT_RECIPE_FUSION["expd_box_kept_zone50"] = {**CRAFT_RECIPE_FUSION["expd_box_kept_zone"], "zone_tau": 0.5}
CRAFT_RECIPE_REVISIONS["expd_box_addv"] = dict(CRAFT_RECIPE_REVISIONS["expd_box_add"])
CRAFT_RECIPE_FUSION["expd_box_addv"] = {**CRAFT_RECIPE_FUSION["expd_box_add"], "add_valley_max": 0.3}
# The user's rule (2026-11-19 ~16:00): keep the 20 px threshold; a drawn box always trains; a deleted node
# the user re-boxed (even a small move) contributes nothing (target.box_deleted "ignore"). Training is the
# same in all four; they differ only in how detection uses the fine-tuned model:
# - expd_gold_anchored: production's anchored rules (additions >= 20 px from every base peak);
# - expd_gold_zone50 / expd_gold_kept_zone50: zones at 0.5 (with one blob per character for the latter);
# - expd_gold_nofuse: no fusion, the fine-tuned model detects alone (still at min_distance 20).
_GOLD = {**CRAFT_RECIPE_REVISIONS["expc_craft_rot"], "target.box_mode": "replace", "target.box_deleted": "ignore"}
CRAFT_RECIPE_REVISIONS["expd_gold_anchored"] = dict(_GOLD)
CRAFT_RECIPE_FUSION["expd_gold_anchored"] = dict(CRAFT_RECIPE_FUSION["expc_craft_rot"])
CRAFT_RECIPE_REVISIONS["expd_gold_zone50"] = dict(_GOLD)
CRAFT_RECIPE_FUSION["expd_gold_zone50"] = {**CRAFT_RECIPE_FUSION["expc_craft_rot"], "zone_tau": 0.5}
CRAFT_RECIPE_REVISIONS["expd_gold_kept_zone50"] = {**_GOLD, "target.kept_mode": "box"}
CRAFT_RECIPE_FUSION["expd_gold_kept_zone50"] = {**CRAFT_RECIPE_FUSION["expc_craft_rot"], "zone_tau": 0.5}
CRAFT_RECIPE_REVISIONS["expd_gold_nofuse"] = dict(_GOLD)  # no fusion entry: the checkpoint replaces the base

# Fresh round (user, 2026-11-19 ~16:10): deviate as little as possible from production (craft_recipe_3),
# keep the 20 px threshold, respect the gold-box rule; box-annotated manuscripts should improve and
# point-annotated ones stay unchanged. Training = craft_recipe_3 with drawn boxes as gold labels (a box
# always trains, uncapped; a re-boxed deleted node contributes nothing); on pages without boxes the
# targets equal craft_recipe_3's. Detection = craft_recipe_3's anchored rules, plus zones at 0.5 only for a
# checkpoint trained with drawn boxes (FusionConfig.zone_needs_boxes, resolved by fusion.gated).
CRAFT_RECIPE_REVISIONS["expd_gold_min"] = {**CRAFT_RECIPE_REVISIONS["craft_recipe_3"], "target.box_mode": "replace",
                                           "target.box_deleted": "ignore"}
CRAFT_RECIPE_FUSION["expd_gold_min"] = {**CRAFT_RECIPE_FUSION["craft_recipe_3"], "zone_tau": 0.5, "zone_needs_boxes": True}
CRAFT_RECIPE_REVISIONS["expd_gold_min_kept"] = {**CRAFT_RECIPE_REVISIONS["expd_gold_min"], "target.kept_mode": "box"}
CRAFT_RECIPE_FUSION["expd_gold_min_kept"] = dict(CRAFT_RECIPE_FUSION["expd_gold_min"])
# The user's question (2026-11-19 ~17:00): "zones at threshold 0" = trust the fine-tuned model everywhere,
# i.e. no fusion: a box-trained checkpoint detects alone (its nodes and map). Training as expd_gold_min(_kept).
CRAFT_RECIPE_REVISIONS["expd_gold_min_nofuse"] = dict(CRAFT_RECIPE_REVISIONS["expd_gold_min"])
CRAFT_RECIPE_REVISIONS["expd_gold_min_kept_nofuse"] = dict(CRAFT_RECIPE_REVISIONS["expd_gold_min_kept"])

# craft_recipe_4 (the GUI's recipe since 2026-11-19, user decision; experiments/downstream_ocr/EXPERIMENT_D.md):
# - training: craft_recipe_3 with drawn boxes as gold labels (target.box_mode "replace"; box_moves is then
#   unused): a drawn box always trains, never capped, and inside its box it replaces the teacher; a deleted
#   node the user re-boxed (a move, however small) contributes nothing (target.box_deleted "ignore"). On pages
#   without drawn boxes the targets equal craft_recipe_3's.
# - detection: no fusion entry, so once CRAFT is fine-tuned the fine-tuned checkpoint detects each new page
#   alone (its nodes and its region score), as craft_recipe_1 did; the 20 px peak window is unchanged.
# Validated only on the box-annotated toy manuscript (app/input_manuscripts/craft_toy_data: page 2 reads
# correctly after fine-tuning on page 1). PENDING (user, 2026-11-19): validate on the real manuscripts once
# they are re-annotated with drawn CRAFT boxes (their ground truth has click additions only; on them this
# recipe trains like craft_recipe_3 but detects without anchoring).
CRAFT_RECIPE_REVISIONS["craft_recipe_4"] = {**CRAFT_RECIPE_REVISIONS["craft_recipe_3"], "target.box_mode": "replace",
                                            "target.box_deleted": "ignore"}

# The recipe the GUI's CRAFT active learning runs (override with the
# CRAFT_RUNTIME_RECIPE_REVISION environment variable). craft_recipe_4 since 2026-11-19
# (user decision); craft_recipe_3 from 2026-11-18; craft_recipe_2 from 2026-11-14;
# craft_recipe_1 before. Existing lineages continue from their active checkpoint with the
# new recipe; a checkpoint's own sidecar decides how it detects, so checkpoints trained
# before the switch keep their recipe's detection until the next fine-tune replaces them.
RUNTIME_CRAFT_RECIPE = "craft_recipe_4"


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


def fusion_config(name: str) -> FusionConfig:
    """How checkpoints of recipe ``name`` are used at detection time; disabled
    (the checkpoint replaces the base) for a recipe without a fusion entry."""
    if name not in CRAFT_RECIPE_REVISIONS:
        raise KeyError(f"unknown CRAFT recipe {name!r}; known: {sorted(CRAFT_RECIPE_REVISIONS)}")
    return FusionConfig(**CRAFT_RECIPE_FUSION.get(name, {}))

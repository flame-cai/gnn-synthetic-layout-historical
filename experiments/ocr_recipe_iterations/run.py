"""Replay the OCR fine-tuning ladder for one recipe variant: the search tool of the
recipe iterations (README.md). Iteration 1 asked why one corrected page raised the
error on some manuscripts; iteration 2 looks for better data efficiency.

It replays the OCR-only, human-layout fine-tuning ladder of the experiment harness
(experiments/downstream_ocr/runners.py, run_local_ocr_with_gt_layout) with the same
folds (read from the October run's folds.json, never written), the same prepared
pages, recipe and evaluator, and lets one training choice change at a time. Variants
are applied by patching this process only; no production or harness file changes.

Usage:
  python experiments/ocr_recipe_iterations/run.py [--iteration 2] --variant control \
      --manuscript mahavakyartha --depths 1 [--folds fold_1 ...] [--seed 2222]

Outputs: <iteration root>/<variant>[__s<seed>]/<manuscript>[__tag]/<fold>/depth_<n>/
  per_page.csv, summary.json; predictions alongside. Iteration 1's root is
  app/tests/logs/ft1_investigation, later ones app/tests/logs/recipe_iterations/iteration_<n>.
"""
from __future__ import annotations

import argparse
import contextlib
import math
import csv
import json
import random
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "app"))

import torch  # noqa: E402

from experiments.downstream_ocr import runners  # noqa: E402
from experiments.downstream_ocr.metrics import evaluate_page  # noqa: E402
from experiments.downstream_ocr.pagexml import empty_page_like, load_pagexml  # noqa: E402
from experiments.downstream_ocr.splits import default_manuscript_paths  # noqa: E402

import recognition.active_learning as al  # noqa: E402
import recognition.train as rtrain  # noqa: E402

# the patches below only take effect if fine-tuning calls these very modules
assert al.train.__module__ == rtrain.__name__, (al.train.__module__, rtrain.__name__)

from recognition.active_learning_recipe import apply_ocr_recipe_revision  # noqa: E402

LOGS = REPO / "app" / "tests" / "logs"
OUT = LOGS / "ft1_investigation"  # iteration 1; main() repoints it for later iterations
# The paper's folds, tracked: <manuscript>.json (Experiment A, 3 training pages) and
# <manuscript>__ext24.json (Experiment B, 24). Copies of the October runs' folds.json,
# which regenerate exactly from splits.make_three_folds(seed=42).
FOLDS_DIR = Path(__file__).resolve().parent / "folds"
ANCHOR_MANUSCRIPT = REPO / "app" / "input_manuscripts" / "vadakautuhala"
BASE = runners.BASE_OCR_CHECKPOINT

# ---------------------------------------------------------------- variants
# Each variant: a dict of knobs. Unlisted knobs take the production value.
#   freeze_bn      keep BatchNorm layers in eval mode while fine-tuning (running
#                  statistics stay those of the base model)
#   anchor_lines   add this many lines from the anchor manuscript to every step
#   select         "best_norm_ed" (production) or "last" (last iterate)
#   lr, num_iter   optimiser settings
#   wise_alpha     after training, interpolate: base + alpha * (finetuned - base)
#   freeze_bn_affine  also stop training the BatchNorm scale and shift
#   freeze_cnn     train only the sequence model and CTC head (feature extractor fixed)
VARIANTS = {
    "control": {},
    "freeze_bn": {"freeze_bn": True},
    "last": {"select": "last"},
    "anchor20": {"anchor_lines": 20},
    "wise050": {"wise_alpha": 0.5},
    "freeze_bn_anchor20": {"freeze_bn": True, "anchor_lines": 20},
    # round 2, around freeze_bn
    "freeze_bn_affine": {"freeze_bn": True, "freeze_bn_affine": True},
    "freeze_cnn": {"freeze_bn": True, "freeze_cnn": True},
    "freeze_bn_lr01": {"freeze_bn": True, "lr": 0.1},
    "freeze_bn_wise075": {"freeze_bn": True, "wise_alpha": 0.75},
    # round 3
    "wise075": {"wise_alpha": 0.75},
}

# Iteration 2: every variant changes improved_recipe_1 (BatchNorm frozen, 75% of each
# update kept), applied through the production code. Knobs:
#   history_lines  history lines replayed per step (recipe: 10); a large number = all
#   epochs         num_iter = epochs x training lines / batch size, capped by max_iter
#   batch_size     lines per optimiser step (recipe: 1)
#   augmentation   augmentation_policy (recipe: none), with the recipe's 10 variants
#   retention      update_retention (recipe 1: 0.75)
ITERATION_2_BASE = "improved_recipe_1"
ITERATION_2_VARIANTS = {
    "control": {},
    "hist30": {"history_lines": 30},
    "histall_e2": {"history_lines": 10**6, "epochs": 2, "max_iter": 180},
    "iter120": {"num_iter": 120},
    "bs4": {"batch_size": 4},
    "aug": {"augmentation": "background_plus_rotation"},
    "ret090": {"retention": 0.9},
    "ret060": {"retention": 0.6},
    "lr04": {"lr": 0.4},
    "histall_e2_bs4": {"history_lines": 10**6, "epochs": 2, "max_iter": 180, "batch_size": 4},
    # screening round 2 (added after round 1: only iter120 beat control at every depth)
    "iter180": {"num_iter": 180},
    "iter120_ret090": {"num_iter": 120, "retention": 0.9},
    "iter120_lr01": {"num_iter": 120, "lr": 0.1},
}
# Iteration 3: every variant changes improved_recipe_2 (recipe 1 with 180 iterations).
# control here has exactly iteration 2's iter180 configuration, so its runs are reused
# (iteration_3/control* link to iteration_2/iter180*).
ITERATION_3_BASE = "improved_recipe_2"
ITERATION_3_VARIANTS = {
    "control": {},
    "iter240": {"num_iter": 240},
    "histall_i180": {"history_lines": 10**6},
    "hist30": {"history_lines": 30},
    "ret060": {"retention": 0.6},
    "lr04": {"lr": 0.4},
    "bs4": {"batch_size": 4},
}
# Iteration 4: every variant changes improved_recipe_3 (recipe 2 with lr 0.4). control has
# exactly iteration 3's lr04 configuration (iteration_4/control* link to iteration_3/lr04*).
# New knobs (iteration_4/README.md):
#   serve_retention  predictions after a step use parent + serve_retention x (step's update);
#                    the chain still continues from parent + update_retention x update
#   average_from     the step's result is the mean of the iterates at the validation checks
#                    (every valInterval iterations) from this fraction of num_iter on,
#                    instead of best_norm_ED
ITERATION_4_BASE = "improved_recipe_3"
ITERATION_4_VARIANTS = {
    "control": {},
    "serve050": {"serve_retention": 0.5},
    "serve060": {"serve_retention": 0.6},
    "swa": {"average_from": 0.5},
    "swa_serve050": {"average_from": 0.5, "serve_retention": 0.5},
    "swa_i360": {"average_from": 0.5, "num_iter": 360},
    "lr06": {"lr": 0.6},
    # screening round 2 (added after round 1: swa_i360, swa_serve050 and serve050 beat control)
    "swa_i360_serve050": {"average_from": 0.5, "num_iter": 360, "serve_retention": 0.5},
}
# Iteration 5: every variant changes improved_recipe_4, whose averaging and served
# checkpoint now run through the production code (iterate_average, serve_retention).
# control has exactly iteration 4's swa_i360_serve050 configuration.
ITERATION_5_BASE = "improved_recipe_4"
ITERATION_5_VARIANTS = {
    "control": {},
    # control through run.py's production path, to check it reproduces iteration 4's
    # swa_i360_serve050 runs that iteration_5/control* link to (fold 1, depth 1)
    "control_equiv": {},
    # screening round 1 (iteration_5/README.md). New knobs:
    #   noval          no validation pass at the checks (they still feed the iterate average)
    #   geo            online affine augmentation of training lines: probability p, vertical
    #                  shift +-shift x height, vertical scale 1-vscale..1+vscale_up, horizontal
    #                  scale +-hscale, shear +-shear
    #   warmup         lr rises linearly over the first this-many iterations
    #   cnn_delay      (a, b): the feature extractor's lr is 0 until iteration a, full by b
    #   balance_new    the newest page's lines are replicated to this share of the draws
    #   anchor_decay   after each update, theta <- theta - gamma (theta - theta_parent)
    #   ctc_smoothing  CTC + eps x per-frame cross-entropy to the uniform distribution
    "noval": {"noval": True},
    "geo": {"noval": True, "geo": {"p": 0.5, "shift": 0.03, "vscale": 0.08, "vscale_up": 0.04, "hscale": 0.10, "shear": 0.10}},
    "warmup40": {"noval": True, "warmup": 40},
    "cnn_delay": {"noval": True, "cnn_delay": (30, 90)},
    "replay_all": {"noval": True, "history_lines": 10**6, "balance_new": 0.5},
    "anchor_decay": {"noval": True, "anchor_decay": 1 / 150},
    "ctc_ls": {"noval": True, "ctc_smoothing": 0.01},
    # screening round 2 (after round 1: geo and replay_all beat control at every depth;
    # diagnose.py: of the serving alternatives only averaging served models across steps
    # helped, in 11/16 cells). New knob:
    #   serve_ema      served model <- (1 - w) x the previous step's served model + w x this step's
    "geo_replay": {"noval": True, "geo": {"p": 0.5, "shift": 0.03, "vscale": 0.08, "vscale_up": 0.04, "hscale": 0.10, "shear": 0.10},
                   "history_lines": 10**6, "balance_new": 0.5},
    "geo_replay_ema": {"noval": True, "geo": {"p": 0.5, "shift": 0.03, "vscale": 0.08, "vscale_up": 0.04, "hscale": 0.10, "shear": 0.10},
                       "history_lines": 10**6, "balance_new": 0.5, "serve_ema": 0.5},
    "geo2_replay": {"noval": True, "geo": {"p": 0.8, "shift": 0.04, "vscale": 0.12, "vscale_up": 0.06, "hscale": 0.15, "shear": 0.15},
                    "history_lines": 10**6, "balance_new": 0.5},
    "geo_replay_i540": {"noval": True, "geo": {"p": 0.5, "shift": 0.03, "vscale": 0.08, "vscale_up": 0.04, "hscale": 0.10, "shear": 0.10},
                        "history_lines": 10**6, "balance_new": 0.5, "num_iter": 540, "average_iterates_from": 1 / 3},
    # screening round 3, on top of geo2_replay. New knobs:
    #   geo["warp"]    {"spacing", "sigma", "clip"}: random grid distortion after the affine
    #   geo["photo"]   {"contrast": (lo, hi), "brightness"}: I <- fill + c (I - fill) + b
    #   iters_per_history_line  num_iter = clamp(this x history lines, rounded up to 5, min_iter, max_iter)
    "geo2w_replay": {"noval": True, "history_lines": 10**6, "balance_new": 0.5,
                     "geo": {"p": 0.8, "shift": 0.04, "vscale": 0.12, "vscale_up": 0.06, "hscale": 0.15, "shear": 0.15,
                             "warp": {"spacing": 0.45, "sigma": 0.02, "clip": 2.5}}},
    "geo2wp_replay": {"noval": True, "history_lines": 10**6, "balance_new": 0.5,
                      "geo": {"p": 0.8, "shift": 0.04, "vscale": 0.12, "vscale_up": 0.06, "hscale": 0.15, "shear": 0.15,
                              "warp": {"spacing": 0.45, "sigma": 0.02, "clip": 2.5},
                              "photo": {"contrast": (0.70, 1.15), "brightness": 10}}},
    "geo2_replay_h10": {"noval": True, "history_lines": 10**6, "balance_new": 0.5,
                        "geo": {"p": 0.8, "shift": 0.04, "vscale": 0.12, "vscale_up": 0.06, "hscale": 0.15, "shear": 0.15},
                        "iters_per_history_line": 10, "min_iter": 360, "max_iter": 2880},
    "geo2w_replay_h10": {"noval": True, "history_lines": 10**6, "balance_new": 0.5,
                         "geo": {"p": 0.8, "shift": 0.04, "vscale": 0.12, "vscale_up": 0.06, "hscale": 0.15, "shear": 0.15,
                                 "warp": {"spacing": 0.45, "sigma": 0.02, "clip": 2.5}},
                         "iters_per_history_line": 10, "min_iter": 360, "max_iter": 2880},
    #   char_lm        predictions decoded by CTC beam search with a character n-gram model of
    #                  the corrected pages' text (iteration_5/char_lm.py); "background": weight
    #                  of the base model's training text (vadakautuhala), 0 = corrected text only
    "geo2_replay_lmlocal": {"noval": True, "history_lines": 10**6, "balance_new": 0.5,
                            "geo": {"p": 0.8, "shift": 0.04, "vscale": 0.12, "vscale_up": 0.06, "hscale": 0.15, "shear": 0.15},
                            "char_lm": {"order": 6, "background": 0.0, "alpha": 0.5, "beta": 1.0, "beam": 16, "prune": -12.0}},
    "geo2_replay_lm": {"noval": True, "history_lines": 10**6, "balance_new": 0.5,
                       "geo": {"p": 0.8, "shift": 0.04, "vscale": 0.12, "vscale_up": 0.06, "hscale": 0.15, "shear": 0.15},
                       "char_lm": {"order": 6, "background": 0.6, "alpha": 0.5, "beta": 2.0, "beam": 16, "prune": -12.0}},
}
# Iteration 6: on top of improved_recipe_5, which runs everything through the production
# code (random_affine, replay_all_history, newest_page_share, validate_at_checks, decoder).
ITERATION_6_BASE = "improved_recipe_5"
ITERATION_6_VARIANTS = {
    "control": {},
    # recipe 5 through the production path (the equivalence check of iteration 5's
    # geo2_replay_lmlocal knobs)
    "control_equiv": {},
    # iteration_6/README.md. Knobs: affine_extra adds iteration 5's warp/photo to
    # production's random affine; iters_per_history_line as in iteration 5
    "warp": {"affine_extra": {"warp": {"spacing": 0.45, "sigma": 0.02, "clip": 2.5}}},
    "warp_h10": {"affine_extra": {"warp": {"spacing": 0.45, "sigma": 0.02, "clip": 2.5}},
                 "iters_per_history_line": 10, "min_iter": 360, "max_iter": 2880},
    "h10": {"iters_per_history_line": 10, "min_iter": 360, "max_iter": 2880},
}
# Iteration 7: on top of improved_recipe_6 = iteration 6's warp_h10. The base is recipe 5 with
# warp_h10's knobs in every variant, so control is iteration 6's warp_h10 run for run (linked)
# and the search does not depend on when recipe 6's production options land.
_WARP_H10 = ITERATION_6_VARIANTS["warp_h10"]
# char_lm (iteration 5's knob) with "pmi": the 6-gram minus pmi x the unigram of the same text
_PMI = {"order": 6, "background": 0.0, "alpha": 0.5, "beta": 0.0, "beam": 16, "prune": -12.0, "pmi": 1.0}
#   pseudo  lines: how many pseudo-labelled lines a step adds; min_chars, min_confidence: a line
#           qualifies if its decoded text has that many characters and its mean per-frame log
#           max-posterior is at least that; pool_pages: the next not-yet-corrected pages of the
#           fold's training order that are transcribed. Step 1 trains twice (the second time
#           with the first pass's served model as teacher), later steps use the previous step's
#           served model.
_PSEUDO = {"lines": 26, "min_chars": 20, "min_confidence": -0.025, "pool_pages": 10}
ITERATION_7_BASE = "improved_recipe_5"
ITERATION_7_VARIANTS = {
    "control": dict(_WARP_H10),
    # control rerun beside the candidates: their step-time reference under the same machine
    # load (another user's job keeps the CPUs busy), and a noise check
    "control_equiv": dict(_WARP_H10),
    # iteration_7/README.md. New knobs: pseudo, char_lm "pmi", case_labels, step_runs
    "pseudo": {**_WARP_H10, "pseudo": _PSEUDO},
    "pmi": {**_WARP_H10, "char_lm": _PMI},
    "case": {**_WARP_H10, "case_labels": True},
    "soup2": {**_WARP_H10, "step_runs": 2},
    "pseudo_pmi_case": {**_WARP_H10, "pseudo": _PSEUDO, "char_lm": _PMI, "case_labels": True},
}
VARIANTS_BY_ITERATION = {1: VARIANTS, 2: ITERATION_2_VARIANTS, 3: ITERATION_3_VARIANTS, 4: ITERATION_4_VARIANTS,
                         5: ITERATION_5_VARIANTS, 6: ITERATION_6_VARIANTS, 7: ITERATION_7_VARIANTS}
BASE_RECIPE_BY_ITERATION = {1: "current_recipe", 2: ITERATION_2_BASE, 3: ITERATION_3_BASE, 4: ITERATION_4_BASE,
                            5: ITERATION_5_BASE, 6: ITERATION_6_BASE, 7: ITERATION_7_BASE}


def base_recipe_knobs(recipe) -> dict:
    """The knobs that replay the base recipe's improved_recipe_7 options, which run.py runs in its
    own form (pseudo labels, PMI decoding, case-preserving labels): none for earlier bases. A
    variant's own knobs override them."""
    knobs = {}
    if getattr(recipe, "case_sensitive_labels", False):
        knobs["case_labels"] = True
    if getattr(recipe, "decoder", "greedy") == "char_lm_pmi_beam":
        knobs["char_lm"] = dict(_PMI)
    if getattr(recipe, "pseudo_label_lines", 0):
        knobs["pseudo"] = {"lines": recipe.pseudo_label_lines, "min_chars": recipe.pseudo_label_min_chars,
                           "min_confidence": recipe.pseudo_label_min_confidence, "pool_pages": recipe.pseudo_label_pool_pages}
    return knobs


def recipe_kwargs(recipe, knobs: dict, *, seed: int = 1111, num_iter: int | None = None) -> dict:
    return dict(
        validation_ratio=0.0,
        # the production split seed for the reference seed, so seed 1111 is the recipe as used
        split_seed=42 + (seed - 1111) // 1111,
        manualSeed=seed,
        oversampling_policy=knobs.get("oversampling", recipe.oversampling_policy),
        augmentation_policy=knobs.get("augmentation", recipe.augmentation_policy),
        history_sample_line_count=knobs.get("history_lines", recipe.history_sample_line_count),
        sibling_checkpoint_strategy=recipe.sibling_checkpoint_strategy,
        width_policy=recipe.width_policy,
        lr_scheduler=recipe.lr_scheduler,
        optimizer_name=recipe.optimizer,
        background_plus_rotation_variant_count=recipe.background_plus_rotation_variant_count,
        shuffle_train_each_epoch=recipe.shuffle_train_each_epoch,
        lr=knobs.get("lr", recipe.lr),
        num_iter=num_iter if num_iter is not None else knobs.get("num_iter", recipe.num_iter),
        adam=recipe.optimizer == "adam",
        freeze_batchnorm=recipe.freeze_batchnorm,
        update_retention=knobs.get("retention", recipe.update_retention),
        # production's iterate averaging and served checkpoint (improved_recipe_4 on); no
        # effect for earlier bases (best_norm_ed, serve_retention None)
        average_iterates_from=knobs.get("average_iterates_from", recipe.average_iterates_from),
        serve_retention=recipe.serve_retention,
        # improved_recipe_5's production options (no effect for earlier bases); the
        # iteration-5 knobs replay_all/balance_new/noval were their monkey-patched forms
        replay_all_history=recipe.replay_all_history,
        newest_page_share=recipe.newest_page_share,
        validate_at_checks=recipe.validate_at_checks,
        # improved_recipe_6's iterations growing with the history (None for earlier bases);
        # the iteration-5/6 knob iters_per_history_line was its run.py form
        num_iter_per_history_line=recipe.num_iter_per_history_line,
        max_num_iter=recipe.max_num_iter,
        batch_size=knobs.get("batch_size", 1),
        workers=0,
        valInterval=5,
    )


def grid_warp(image, fill, rng, spacing, sigma, clip):
    """Random grid distortion (Wigington et al. 2017): control points every spacing x h,
    each moved by N(0, (sigma h)^2) clipped at clip sigma, the field upsampled bicubically.
    rng: the augmenting collate's random.Random (one draw seeds the noise)."""
    import cv2
    import numpy as np
    from PIL import Image
    pixels = np.asarray(image.convert("L")).astype(np.float32)
    h, w = pixels.shape
    step = spacing * h
    grid = (max(2, int(np.ceil(h / step)) + 1), int(np.ceil(w / step)) + 1)
    noise = np.random.default_rng(rng.randrange(2**31))
    limit = clip * sigma * h
    dx, dy = (cv2.resize(np.clip(noise.normal(0, sigma * h, grid), -limit, limit).astype(np.float32), (w, h),
                         interpolation=cv2.INTER_CUBIC) for _ in range(2))
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    out = cv2.remap(pixels, x + dx, y + dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=float(fill))
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def ink_contrast(image, fill, rng, contrast, brightness):
    """I <- fill + c (I - fill) + b: lighter or darker ink on the same paper."""
    import numpy as np
    from PIL import Image
    c = rng.uniform(*contrast)
    b = rng.uniform(-brightness, brightness)
    pixels = np.asarray(image.convert("L")).astype(np.float32)
    return Image.fromarray(np.clip(fill + c * (pixels - fill) + b, 0, 255).astype(np.uint8))


@contextlib.contextmanager
def patched(knobs: dict, anchor_pool: list[dict]):
    """Apply a variant's training changes to this process for the duration."""
    saved = []

    def swap(module, name, value):
        saved.append((module, name, getattr(module, name)))
        setattr(module, name, value)

    if knobs.get("freeze_bn"):
        base_model = rtrain.Model

        class FrozenBnModel(base_model):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                for name, param in self.named_parameters():
                    in_bn = any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for n, m in self.named_modules()
                                if name.startswith(n + ".") and "." not in name[len(n) + 1:])
                    if (knobs.get("freeze_bn_affine") and in_bn) or (knobs.get("freeze_cnn") and name.startswith("FeatureExtraction.")):
                        param.requires_grad_(False)

            def train(self, mode: bool = True):
                super().train(mode)
                for module in self.modules():
                    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                        module.eval()
                return self

        swap(rtrain, "Model", FrozenBnModel)

    if knobs.get("case_labels"):  # iteration 7: the training labels keep their case (M-2148)
        build_options = al._build_finetune_options

        def case_preserving(*args, **kwargs):
            options = build_options(*args, **kwargs)
            options.sensitive = True  # dataset.LmdbDataset lowercases labels unless sensitive
            return options

        swap(al, "_build_finetune_options", case_preserving)

    if knobs.get("anchor_lines"):
        count = int(knobs["anchor_lines"])
        select = al._select_incremental_training_samples

        def with_anchor(prepared_pages, *args, **kwargs):
            samples, meta = select(prepared_pages, *args, **kwargs)
            rng = random.Random(f"anchor:{prepared_pages[-1].page_id}:{count}")
            extra = [{**s, "sample_origin": "anchor"} for s in rng.sample(anchor_pool, min(count, len(anchor_pool)))]
            meta = {**meta, "anchor_line_count": len(extra)}
            return samples + extra, meta

        swap(al, "_select_incremental_training_samples", with_anchor)

    if knobs.get("select") == "last":
        validation = rtrain.validation
        counter = {"n": 0}

        def rising_validation(*args, **kwargs):
            out = list(validation(*args, **kwargs))
            counter["n"] += 1
            out[2] = float(counter["n"])  # norm_ED rises every check, so the last check is "best"
            return tuple(out)

        swap(rtrain, "validation", rising_validation)

    if knobs.get("average_from") is not None:
        validation, train = rtrain.validation, al.train
        acc = {}

        def averaging_validation(model, *args, **kwargs):
            out = validation(model, *args, **kwargs)
            done = 1 if acc["checks"] == 0 else acc["interval"] * acc["checks"]  # updates made so far
            acc["checks"] += 1
            if done > acc["start"]:
                state = {key: value.detach().clone() for key, value in model.state_dict().items()}
                acc["sum"] = state if acc["sum"] is None else {
                    key: acc["sum"][key] + value if value.is_floating_point() else value for key, value in state.items()}
                acc["n"] += 1
            return out

        def averaging_train(opt):
            acc.update(checks=0, n=0, sum=None, interval=int(opt.valInterval), start=float(knobs["average_from"]) * opt.num_iter)
            summary = train(opt)
            # the mean replaces best_norm_ED.pth, which the recipe's sibling strategy selects
            mean = {key: value / acc["n"] if value.is_floating_point() else value for key, value in acc["sum"].items()}
            torch.save(mean, Path(opt.experiment_dir) / "best_norm_ED.pth")
            return {**summary, "averaged_iterates": acc["n"]}

        swap(rtrain, "validation", averaging_validation)
        swap(al, "train", averaging_train)

    # ---- iteration 5 knobs (iteration_5/README.md)
    if knobs.get("noval"):
        # the checks every valInterval iterations still run (they feed the iterate average),
        # but no validation pass over the training lines: recipe 4 selects no checkpoint by it
        def no_validation(model, criterion, loader, converter, opt):
            return 0.0, 0.0, 0.0, [], [], [], 0.0, 0

        swap(rtrain, "validation", no_validation)

    if knobs.get("geo") is not None:
        g = knobs["geo"]  # {"p", "shift", "vscale", "hscale", "shear"}; fractions of the crop
        dataset_module = sys.modules[rtrain.Batch_Balanced_Dataset.__module__]
        base_collate = dataset_module.AlignCollate
        instances = {"n": 0}

        class AugmentingCollate(base_collate):
            """Training batches only (Batch_Balanced_Dataset looks AlignCollate up in its
            module; validation and inference imported their own reference): with probability
            p a line gets one random affine at its original resolution before resizing."""

            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self.rng = random.Random(f"geo:{torch.initial_seed()}:{instances['n']}")  # after _seed_everything
                instances["n"] += 1

            def augment(self, image):
                if self.rng.random() >= g["p"]:
                    return image
                import numpy as np
                from PIL import Image
                w, h = image.size
                sx = self.rng.uniform(1 - g["hscale"], 1 + g["hscale"])
                sy = self.rng.uniform(1 - g["vscale"], 1 + g["vscale_up"])
                sh = self.rng.uniform(-g["shear"], g["shear"])
                ty = self.rng.uniform(-g["shift"], g["shift"]) * h
                out_w = max(1, int(round(w * sx + abs(sh) * h)))  # widen so no character is cut off
                cx, cxo, cy = w / 2, out_w / 2, h / 2
                # output (x', y') <- input (a x' + b y' + c, d x' + e y' + f): the inverse of
                # x' = sx (x - cx) + sh (y - cy) + cxo, y' = sy (y - cy) + cy + ty
                a, b = 1 / sx, -sh / (sx * sy)
                c = cx - cxo / sx + sh * (cy + ty) / (sx * sy)
                e, f = 1 / sy, cy - (cy + ty) / sy
                gray_fill = al._estimate_background_fill(np.asarray(image.convert("L")))
                fill = gray_fill if image.mode == "L" else (gray_fill,) * len(image.getbands())
                out = image.transform((out_w, h), Image.AFFINE, (a, b, c, 0.0, e, f), resample=Image.BICUBIC, fillcolor=fill)
                if g.get("warp"):  # round 3: local grid distortion after the affine, same draw
                    out = self.warp(out, gray_fill, **g["warp"])
                if g.get("photo"):  # round 3: ink contrast and brightness around the background
                    out = self.photo(out, gray_fill, **g["photo"])
                return out

            def warp(self, image, fill, **spec):
                return grid_warp(image, fill, self.rng, **spec)

            def photo(self, image, fill, **spec):
                return ink_contrast(image, fill, self.rng, **spec)

            def __call__(self, batch):
                batch = [(self.augment(image), label) for image, label in (item for item in batch if item is not None)]
                return super().__call__(batch)

        swap(dataset_module, "AlignCollate", AugmentingCollate)

        # Fresh widths every draw make cuDNN benchmark each new shape, which can reserve
        # tens of GB (guard jobs ran out of memory with five jobs per GPU). From 22:20 on
        # 2026-10-27 augmented jobs run without it, as improved_recipe_5's production code
        # does; it changes only which convolution algorithm runs.
        seed_everything = rtrain._seed_everything

        def seed_without_benchmark(opt):
            seed_everything(opt)
            torch.backends.cudnn.benchmark = False

        swap(rtrain, "_seed_everything", seed_without_benchmark)

    if knobs.get("affine_extra") is not None:  # iteration 6, on top of production's random_affine
        extra = knobs["affine_extra"]  # {"warp": {...}, "photo": {...}}, as geo's
        dataset_module = sys.modules[rtrain.Batch_Balanced_Dataset.__module__]

        class ExtendedAffine(dataset_module.RandomLineAffine):
            """Production's random affine; in the same augmented draw, then a grid warp and/or
            an ink contrast change (iteration 5's geo knob, round 3)."""

            def __call__(self, image):
                out = super().__call__(image)
                if out is image:  # not drawn
                    return image
                import numpy as np
                fill = al._estimate_background_fill(np.asarray(image.convert("L")))
                if extra.get("warp"):
                    out = grid_warp(out, fill, self.rng, **extra["warp"])
                if extra.get("photo"):
                    out = ink_contrast(out, fill, self.rng, **extra["photo"])
                return out

        swap(dataset_module, "RandomLineAffine", ExtendedAffine)

    if knobs.get("ctc_smoothing"):
        eps = float(knobs["ctc_smoothing"])
        base_ctc = torch.nn.CTCLoss

        class SmoothedCTC(base_ctc):
            """CTC (per-line mean) + eps x mean over frames of the cross-entropy to the
            uniform distribution over classes (label smoothing for CTC)."""

            def forward(self, log_probs, targets, input_lengths, target_lengths):
                return super().forward(log_probs, targets, input_lengths, target_lengths) - eps * log_probs.mean()

        swap(torch.nn, "CTCLoss", SmoothedCTC)

    if knobs.get("anchor_decay"):
        gamma = float(knobs["anchor_decay"])

        class AnchoredAdadelta(torch.optim.Adadelta):
            """Adadelta, then a decoupled pull toward the step's starting weights (L2-SP to
            the parent, decoupled like AdamW's decay): theta <- theta - gamma (theta - theta_parent)."""

            def __init__(self, params, **k):
                params = list(params)
                super().__init__(params, **k)
                self.anchor = [p.detach().clone() for p in params]  # train() builds it after loading the parent

            @torch.no_grad()
            def step(self, closure=None):
                out = super().step(closure)
                for p, p0 in zip(self.anchor_params, self.anchor):
                    p.lerp_(p0, gamma)
                return out

            @property
            def anchor_params(self):
                return [p for group in self.param_groups for p in group["params"]]

        optim_module = type(sys)("optim_with_anchor")
        optim_module.Adadelta, optim_module.Adam, optim_module.lr_scheduler = AnchoredAdadelta, torch.optim.Adam, torch.optim.lr_scheduler
        swap(rtrain, "optim", optim_module)

    if knobs.get("warmup") or knobs.get("cnn_delay"):
        warm = int(knobs.get("warmup", 0))
        delay = knobs.get("cnn_delay")  # (iterations at lr 0, iteration by which the CNN is at full lr)
        holder = {}
        if delay:
            model_class = rtrain.Model

            class RecordedModel(model_class):
                def __init__(self, *a, **k):
                    super().__init__(*a, **k)
                    holder["model"] = self

            swap(rtrain, "Model", RecordedModel)

        def warm_factor(i):
            return min(1.0, (i + 1) / warm) if warm else 1.0

        def build_scheduler(optimizer, opt):
            # recipe 4 has no scheduler; train() steps this one after every update
            if not delay:
                return torch.optim.lr_scheduler.LambdaLR(optimizer, warm_factor)
            names = {id(p): n for n, p in holder["model"].named_parameters()}
            group = optimizer.param_groups[0]
            cnn = [p for p in group["params"] if names[id(p)].startswith("FeatureExtraction.")]
            group["params"] = [p for p in group["params"] if not names[id(p)].startswith("FeatureExtraction.")]
            optimizer.add_param_group({"params": cnn})
            start, full = delay
            return torch.optim.lr_scheduler.LambdaLR(optimizer, [
                warm_factor, lambda i: warm_factor(i) * min(1.0, max(0.0, (i - start) / (full - start)))])

        swap(rtrain, "_build_scheduler", build_scheduler)

    if knobs.get("balance_new"):
        share = float(knobs["balance_new"])
        materialize = al._materialize_split_dataset

        def balanced(dataset_root, split_name, samples, replication_lookup=None, **k):
            # the newest page's lines are replicated so that they make up about `share`
            # of the training draws, whatever the amount of replayed history
            if split_name == "train" and replication_lookup is not None:
                new = [s for s in samples if s.get("sample_origin") == "current_page"]
                old = len(samples) - len(new)
                copies = max(1, round(share / (1 - share) * old / max(len(new), 1)))
                replication_lookup = {**replication_lookup, **{s["target_name"]: copies for s in new}}
            return materialize(dataset_root, split_name, samples, replication_lookup=replication_lookup, **k)

        swap(al, "_materialize_split_dataset", balanced)

    if knobs.get("error_weighted"):
        score = al.score_page_difficulty

        def by_error_count(prepared_page, checkpoint_path, **k):
            # replicate lines by their share of the page's errors (Page CER sums errors):
            # 1 + min(2, round(errors / mean errors per line)), with the parent model
            result = al.run_checkpoint_on_prepared_pages(checkpoint_path, [prepared_page], output_root=None, **k)
            rows = result.per_line_predictions
            mean = sum(r["edit_distance"] for r in rows) / max(len(rows), 1)
            return {r["line_custom"]: {"line_id": r["line_id"], "line_cer": r["line_cer"],
                                       "replication": 1 + min(2, round(r["edit_distance"] / mean)) if mean > 0 else 1}
                    for r in rows}

        swap(al, "score_page_difficulty", by_error_count)
    try:
        yield
    finally:
        for module, name, value in reversed(saved):
            setattr(module, name, value)


def interpolate_by_module(base_path: Path, tuned_path: Path, shares: dict, out_path: Path) -> Path:
    """base + share x (tuned - base) with the share of each tensor's key prefix
    (e.g. {"FeatureExtraction.": 0.5, "": 0.75}: the first matching prefix wins)."""
    strip = lambda k: k[len("module."):] if k.startswith("module.") else k  # noqa: E731
    base = {strip(k): v for k, v in torch.load(base_path, map_location="cpu").items()}
    tuned = torch.load(tuned_path, map_location="cpu")
    share = lambda k: next(a for prefix, a in shares.items() if strip(k).startswith(prefix))  # noqa: E731
    mixed = {k: base[strip(k)] + share(k) * (v - base[strip(k)]) if v.is_floating_point() else v for k, v in tuned.items()}
    torch.save(mixed, out_path)
    return out_path


def average_states(first: Path, second: Path, weight: float, out_path: Path) -> Path:
    """(1 - weight) x first + weight x second, tensor by tensor (integer buffers: second's)."""
    a, b = torch.load(first, map_location="cpu"), torch.load(second, map_location="cpu")
    strip = lambda k: k[len("module."):] if k.startswith("module.") else k  # noqa: E731
    a = {strip(k): v for k, v in a.items()}
    torch.save({k: (1 - weight) * a[strip(k)] + weight * v if v.is_floating_point() else v for k, v in b.items()}, out_path)
    return out_path


def interpolate(base_path: Path, tuned_path: Path, alpha: float, out_path: Path) -> Path:
    base = torch.load(base_path, map_location="cpu")
    tuned = torch.load(tuned_path, map_location="cpu")
    strip = lambda k: k[len("module."):] if k.startswith("module.") else k  # noqa: E731
    base = {strip(k): v for k, v in base.items()}
    mixed = {}
    for key, value in tuned.items():
        b = base[strip(key)]
        mixed[key] = (b + alpha * (value - b)) if value.is_floating_point() else value
    torch.save(mixed, out_path)
    return out_path


def background_text_lines() -> list[str]:
    """Text of the base model's training manuscript (vadakautuhala), one entry per line."""
    import xml.etree.ElementTree as ET
    lines = []
    for path in sorted((ANCHOR_MANUSCRIPT / "layout_analysis_output" / "page-xml-format").glob("*.xml")):
        for element in ET.parse(path).getroot().iter():
            if element.tag.endswith("Unicode") and element.text and element.text.strip():
                lines.append(element.text.strip())
    return lines


def knob_decoder(spec: dict, classes: list, local: list):
    """The `char_lm` knob's decoder (iteration_5/char_lm.py) over the corrected text `local`.
    Iteration 7's "pmi": the LM term is log P6(c|h) - pmi x log P1(c), P1 the unigram of
    the same text, so the LM adds context but no second character-frequency prior."""
    import importlib.util
    module_spec = importlib.util.spec_from_file_location("char_lm", Path(__file__).resolve().parent / "iteration_5" / "char_lm.py")
    char_lm = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(char_lm)
    spec = dict(spec)
    pmi = float(spec.pop("pmi", 0.0))
    background = background_text_lines() if spec.get("background", 0) > 0 else []
    decoder = char_lm.Decoder(classes, local, background, **spec)
    if pmi:
        inner, unigram = decoder.lm, char_lm.CharLM(local, 1, len(decoder.unique) - 1)

        class PriorCorrectedLM:
            def logprob(self, history: str, ch: str) -> float:
                return inner.logprob(history, ch) - pmi * math.log(unigram.prob("", ch))

        decoder.lm = PriorCorrectedLM()
    return decoder


@contextlib.contextmanager
def extra_training_samples(samples: list[dict]):
    """Iteration 7: add `samples` to every step's training lines selected inside (as history)."""
    if not samples:
        yield
        return
    select = al._select_incremental_training_samples

    def with_extra(prepared_pages, *args, **kwargs):
        selected, meta = select(prepared_pages, *args, **kwargs)
        return selected + list(samples), {**meta, "pseudo_line_count": len(samples)}

    al._select_incremental_training_samples = with_extra
    try:
        yield
    finally:
        al._select_incremental_training_samples = select


def pseudo_labelled_samples(spec: dict, checkpoint, pages: list, decode, width_policy: str) -> tuple[list[dict], dict]:
    """Iteration 7 `pseudo` knob: transcribe the eligible lines of the not-yet-corrected `pages`
    with `checkpoint` (one line per batch, no padding); a line's confidence is its mean per-frame
    log max-posterior. The spec["lines"] most confident lines whose decoded text (`decode` on the
    [T, C] log-probabilities) has at least spec["min_chars"] characters and whose confidence is
    at least spec["min_confidence"] become training samples labelled with that text."""
    from PIL import Image
    from recognition.dataset import AlignCollate
    from recognition.ocr_defaults import get_device, load_inference_model

    model, converter, opt, device = load_inference_model(checkpoint, device=get_device(), width_policy=width_policy)
    collate = AlignCollate(imgH=opt.imgH, imgW=opt.imgW, keep_ratio_with_pad=opt.PAD, width_policy=getattr(opt, "width_policy", "global_2000_pad"))
    samples, _ = al._collect_finetune_corpus_samples(pages)
    scored = []
    with torch.no_grad():
        for sample in samples:
            image, _ = collate([(Image.open(sample["source_path"]).convert("L"), "")])
            text_for_pred = torch.LongTensor(1, opt.batch_max_length + 1).fill_(0).to(device)
            logp = model(image.to(device), text_for_pred, is_train=False).log_softmax(2)[0].float().cpu().numpy()
            scored.append((float(logp.max(1).mean()), sample, logp))
    del model
    torch.cuda.empty_cache()
    chosen = []
    for confidence, sample, logp in sorted(scored, key=lambda item: -item[0]):
        if len(chosen) == int(spec["lines"]) or confidence < float(spec["min_confidence"]):
            break
        text = decode(logp, converter)
        if len(text) >= int(spec["min_chars"]):
            chosen.append({**sample, "label": text, "target_name": f"pseudo__{sample['target_name']}", "sample_origin": "pseudo"})
    return chosen, {"pool_lines": len(samples), "pseudo_lines": len(chosen),
                    "pseudo_page_ids": sorted({s["page_id"] for s in chosen})}


@contextlib.contextmanager
def lm_decoding(spec: dict | None, history: list):
    """Iteration 5 `char_lm` knob: the predictions made inside are decoded by CTC beam search
    with a character language model of the corrected pages' text (history, which includes
    the newest page), instead of greedily. Training is untouched."""
    if not spec:
        yield
        return
    local = [record.text for page in history for record in page.records if record.text]
    original = al.run_line_image_inference_from_loaded_model
    decoders = {}

    def run(image_root, model, converter, opt, device, decoder=None):  # the knob's decoder replaces production's
        key = tuple(converter.character)
        if key not in decoders:
            decoders[key] = knob_decoder(spec, list(converter.character), local)
        decoder = decoders[key]
        outputs = {}

        def recording_model(*args, **kwargs):
            outputs["preds"] = model(*args, **kwargs)
            return outputs["preds"]

        class BeamConverter:
            def decode(self, text_index, length):
                logp = outputs["preds"].log_softmax(2).float().cpu().numpy()
                return [decoder(logp[i, : int(n)]) for i, n in enumerate(length)]

            def __getattr__(self, name):
                return getattr(converter, name)

        return original(image_root, recording_model, BeamConverter(), opt, device)

    al.run_line_image_inference_from_loaded_model = run
    try:
        yield
    finally:
        al.run_line_image_inference_from_loaded_model = original


def scaled_num_iter(knobs: dict, page, history: list) -> int | None:
    """num_iter for the 'epochs' knob: epochs over this step's training lines; for the
    'iters_per_history_line' knob (iteration 5): that many per line on earlier pages."""
    if "iters_per_history_line" in knobs:
        past, _ = al._collect_finetune_corpus_samples(history) if history else ([], [])
        iters = 5 * math.ceil(knobs["iters_per_history_line"] * len(past) / 5)
        return max(int(knobs["min_iter"]), min(int(knobs["max_iter"]), iters))
    if "epochs" not in knobs:
        return None
    current, _ = al._collect_finetune_corpus_samples([page])
    past, _ = al._collect_finetune_corpus_samples(history) if history else ([], [])
    lines = len(current) + min(len(past), int(knobs.get("history_lines", 10)))
    iters = math.ceil(knobs["epochs"] * lines / knobs.get("batch_size", 1))
    return max(60, min(int(knobs.get("max_iter", 10**9)), iters))


def text_decoder(recipe, knobs: dict, history: list):
    """How a variant turns one line's [T, C] CTC log-probabilities into text with the corrected
    pages `history`: the `char_lm` knob's decoder, else the base recipe's (production
    char_lm_beam over the corrected text, greedy without text)."""
    local = [record.text for page in history for record in page.records if record.text]
    cache = {}

    def decode(logp, converter):
        key = tuple(converter.character)
        if key not in cache:
            if knobs.get("char_lm"):
                cache[key] = knob_decoder(knobs["char_lm"], list(converter.character), local)
            elif recipe.decoder == "char_lm_beam" and local:
                cache[key] = al.CtcCharLmDecoder(converter.character, local)
            else:
                cache[key] = None
        if cache[key] is not None:
            return cache[key](logp)
        return converter.decode(torch.from_numpy(logp.argmax(1))[None], torch.IntTensor([logp.shape[0]]))[0]

    return decode


RECORD_FIELDS = ("manuscript_id", "fold_id", "page_id", "status", "page_cer", "page_cer_distance", "page_cer_gt_chars",
                 "textedit", "devanagari_textedit")


def evaluate(paths, fold_id: str, page_ids, prediction_dir: Path) -> list[dict]:
    """Page CER and TextEdit of each test page; both are acceptance metrics (README, "Acceptance gate";
    TextEdit added 2026-11-13). Devanagari-relaxed TextEdit is recorded as a diagnostic."""
    records = []
    for page_id in page_ids:
        gt = load_pagexml(paths.pagexml_dir / f"{page_id}.xml", repair_geometry=True)
        pred_path = prediction_dir / f"{page_id}.xml"
        pred = load_pagexml(pred_path, strict=True, repair_geometry=True) if pred_path.exists() else empty_page_like(gt)
        record = evaluate_page(
            manuscript_id=paths.manuscript_id, fold_id=fold_id, page_id=page_id, gt_page=gt, pred_page=pred,
            status="success" if pred_path.exists() else "empty_response", method_id="ocr_gt_layout",
            calculate_textedit=True, calculate_layout_metrics=False, calculate_page_cer=True,
        )
        records.append({k: record[k] for k in RECORD_FIELDS})
    return records


def write_result(out_dir: Path, records: list[dict], extra: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "per_page.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    distance = sum(float(r["page_cer_distance"]) for r in records)
    chars = sum(float(r["page_cer_gt_chars"]) for r in records)
    summary = {**extra, "micro_page_cer": distance / chars, "page_cer_distance": distance, "page_cer_gt_chars": chars,
               # the harness's headline TextEdit: unweighted mean of per-page ratios (ALL_page_avg)
               "textedit_all_page_avg": sum(float(r["textedit"]) for r in records) / len(records),
               "devanagari_textedit_all_page_avg": (lambda v: sum(v) / len(v) if v else None)(
                   [float(r["devanagari_textedit"]) for r in records if r["devanagari_textedit"] is not None]),
               "pages": len(records)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def anchor_samples(prep_root: Path) -> list[dict]:
    paths = default_manuscript_paths(ANCHOR_MANUSCRIPT)
    page_ids = sorted(p.stem for p in paths.pagexml_dir.glob("*.xml") if not p.name.endswith("_metadata.xml"))
    prepared = runners._prepare_gt_layout_pages(paths, page_ids, prep_root / "vadakautuhala")
    samples, _ = al._collect_finetune_corpus_samples(list(prepared.values()))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--iteration", type=int, default=1, choices=sorted(VARIANTS_BY_ITERATION))
    parser.add_argument("--variant", required=True)
    parser.add_argument("--seed", type=int, default=1111, help="training seed (manualSeed); 1111 is the recipe's")
    parser.add_argument("--manuscript", required=True)
    parser.add_argument("--depths", type=int, nargs="+", default=[1])
    parser.add_argument("--folds", nargs="*")
    parser.add_argument("--keep-checkpoints", action="store_true")
    parser.add_argument("--folds-file", help="folds.json to use (default: folds/<manuscript>__<tag>.json if it exists, else folds/<manuscript>.json)")
    parser.add_argument("--tag", default="", help="suffix for the output directory, e.g. ext24")
    args = parser.parse_args()

    paths = default_manuscript_paths(REPO / "app" / "input_manuscripts" / args.manuscript)
    tagged = FOLDS_DIR / f"{args.manuscript}__{args.tag}.json"
    folds_file = Path(args.folds_file) if args.folds_file else (tagged if args.tag and tagged.exists() else FOLDS_DIR / f"{args.manuscript}.json")
    folds = json.loads(folds_file.read_text())["folds"]
    folds = [f for f in folds if not args.folds or f["fold_id"] in args.folds]
    global OUT
    if args.iteration > 1:
        OUT = LOGS / "recipe_iterations" / f"iteration_{args.iteration}"
    variants = VARIANTS_BY_ITERATION[args.iteration]
    if args.variant != "base" and args.variant not in variants:
        parser.error(f"unknown variant {args.variant!r} for iteration {args.iteration}: {sorted(variants)}")
    # the runtime recipe (as the harness uses it) with the iteration's base revision applied
    recipe = apply_ocr_recipe_revision(runners._load_gui_runtime_ocr_recipe(), BASE_RECIPE_BY_ITERATION[args.iteration])
    knobs = {**base_recipe_knobs(recipe), **variants.get(args.variant, {})}
    run_name = args.variant + (f"__s{args.seed}" if args.seed != 1111 else "")
    work = OUT / run_name / (args.manuscript + (f"__{args.tag}" if args.tag else ""))
    prep_root = OUT / "_prepared" / (run_name + (f"__{args.tag}" if args.tag else ""))  # per run and tag: jobs run in parallel
    anchor_pool = anchor_samples(prep_root) if knobs.get("anchor_lines") else []

    all_pages = sorted({p for f in folds for p in f["train_page_ids"] + f["test_page_ids"]})
    prepared = runners._prepare_gt_layout_pages(paths, all_pages, prep_root / args.manuscript)

    for fold in folds:
        fold_dir = work / fold["fold_id"]
        test = {p: prepared[p] for p in fold["test_page_ids"]}
        if args.variant == "base":
            pred = al.generate_prediction_pagexmls(BASE, test, fold_dir / "depth_0" / "prediction_page_xml", width_policy=recipe.width_policy)
            s = write_result(fold_dir / "depth_0", evaluate(paths, fold["fold_id"], fold["test_page_ids"], Path(pred.prediction_folder)),
                             {"variant": "base", "manuscript_id": args.manuscript, "fold_id": fold["fold_id"], "depth": 0})
            print(json.dumps(s))
            continue
        checkpoint, history, served_average, served_previous = BASE, [], None, BASE
        for step, page_id in enumerate(fold["train_page_ids"][: max(args.depths)], start=1):
            step_dir = fold_dir / "steps" / f"step_{step:02d}_{page_id}"
            started = time.time()
            pseudo_spec, pseudo_samples, pseudo_info = knobs.get("pseudo"), [], {}
            pool = [prepared[p] for p in fold["train_page_ids"][step: step + int((pseudo_spec or {}).get("pool_pages", 0))]]
            if pseudo_spec and step > 1:  # teacher: the previous step's served model and corrected text
                pseudo_samples, pseudo_info = pseudo_labelled_samples(
                    pseudo_spec, served_previous, pool, text_decoder(recipe, knobs, history), recipe.width_policy)
            runs = []
            for run_index in range(int(knobs.get("step_runs", 1))):  # iteration 7 soup: independent runs, averaged
                run_dir = step_dir if knobs.get("step_runs", 1) == 1 else step_dir / f"run_{run_index}"
                with patched(knobs, anchor_pool), extra_training_samples(pseudo_samples):
                    result = al.fine_tune_checkpoint_on_pages(
                        [prepared[page_id]], checkpoint, run_dir, step_index=step,
                        history_source_pages=history,
                        **recipe_kwargs(recipe, knobs, seed=args.seed + 1000 * run_index,
                                        num_iter=scaled_num_iter(knobs, prepared[page_id], history)),
                    )
                if pseudo_spec and step == 1:  # two passes: this step's served model is the teacher
                    pseudo_samples, pseudo_info = pseudo_labelled_samples(
                        pseudo_spec, result.served_checkpoint, pool, text_decoder(recipe, knobs, history + [prepared[page_id]]),
                        recipe.width_policy)
                    with patched(knobs, anchor_pool), extra_training_samples(pseudo_samples):
                        result = al.fine_tune_checkpoint_on_pages(
                            [prepared[page_id]], checkpoint, run_dir / "pseudo_pass", step_index=step,
                            history_source_pages=history,
                            **recipe_kwargs(recipe, knobs, seed=args.seed + 1000 * run_index,
                                            num_iter=scaled_num_iter(knobs, prepared[page_id], history)),
                        )
                runs.append(result)
            tuned = Path(result.output_checkpoint)
            if len(runs) > 1:
                soup = Path(runs[0].unscaled_checkpoint or runs[0].output_checkpoint)
                for count, other in enumerate(runs[1:], start=2):  # running mean of the runs' step results
                    soup = average_states(soup, Path(other.unscaled_checkpoint or other.output_checkpoint), 1.0 / count,
                                          step_dir / f"soup_{count}.pth")
                tuned = al.retain_checkpoint_update(checkpoint, soup, recipe.update_retention, step_dir / "soup_retained.pth")
                result = SimpleNamespace(**{**vars(result), "unscaled_checkpoint": str(soup), "output_checkpoint": str(tuned),
                                            "served_checkpoint": str(al.retain_checkpoint_update(
                                                checkpoint, soup, recipe.serve_retention, step_dir / "soup_served.pth"))})
            if knobs.get("wise_alpha") is not None:
                tuned = interpolate(Path(checkpoint), tuned, float(knobs["wise_alpha"]), step_dir / "wise.pth")
            served = Path(result.served_checkpoint) if recipe.serve_retention is not None else tuned
            if knobs.get("serve_retention") is not None:
                served = al.retain_checkpoint_update(checkpoint, result.unscaled_checkpoint or result.output_checkpoint,
                                                     float(knobs["serve_retention"]), step_dir / "served_update.pth")
            if knobs.get("serve_modules") is not None:  # iteration 5: served share per module
                served = interpolate_by_module(Path(checkpoint), Path(result.unscaled_checkpoint or result.output_checkpoint),
                                               knobs["serve_modules"], step_dir / "served_by_module.pth")
            if knobs.get("serve_ema") is not None:  # iteration 5: served models averaged across steps
                if served_average is not None:
                    served = average_states(served_average, served, float(knobs["serve_ema"]), step_dir / "served_ema.pth")
                served_average = served
            checkpoint, train_seconds = tuned, time.time() - started
            served_previous = served
            history.append(prepared[page_id])
            if step in args.depths:
                out_dir = fold_dir / f"depth_{step}"
                # the base recipe's own decoder (improved_recipe_5: char_lm_beam over the corrected text)
                decoder_kwargs = ({"decoder_text_lines": [r.text for page in history for r in page.records if r.text]}
                                  if recipe.decoder == "char_lm_beam" else {})
                with lm_decoding(knobs.get("char_lm"), history):
                    pred = al.generate_prediction_pagexmls(served, test, out_dir / "prediction_page_xml",
                                                           width_policy=recipe.width_policy, **decoder_kwargs)
                s = write_result(out_dir, evaluate(paths, fold["fold_id"], fold["test_page_ids"], Path(pred.prediction_folder)),
                                 {"variant": args.variant, "knobs": knobs, "manuscript_id": args.manuscript, "fold_id": fold["fold_id"],
                                  "depth": step, "train_pages": fold["train_page_ids"][:step], "train_seconds": train_seconds,
                                  "train_samples": result.train_sample_count, "seed": args.seed,
                                  "num_iter": result.train_options["num_iter"], "base_recipe": BASE_RECIPE_BY_ITERATION[args.iteration],
                                  **({"pseudo": pseudo_info} if pseudo_spec else {})})
                print(json.dumps(s))
        if not args.keep_checkpoints:
            for p in (fold_dir / "steps").rglob("*.pth"):
                if p != checkpoint:
                    p.unlink()


if __name__ == "__main__":
    main()

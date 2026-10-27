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
}
VARIANTS_BY_ITERATION = {1: VARIANTS, 2: ITERATION_2_VARIANTS, 3: ITERATION_3_VARIANTS, 4: ITERATION_4_VARIANTS,
                         5: ITERATION_5_VARIANTS}
BASE_RECIPE_BY_ITERATION = {1: "current_recipe", 2: ITERATION_2_BASE, 3: ITERATION_3_BASE, 4: ITERATION_4_BASE,
                            5: ITERATION_5_BASE}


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
        batch_size=knobs.get("batch_size", 1),
        workers=0,
        valInterval=5,
    )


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
    try:
        yield
    finally:
        for module, name, value in reversed(saved):
            setattr(module, name, value)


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


def scaled_num_iter(knobs: dict, page, history: list) -> int | None:
    """num_iter for the 'epochs' knob: epochs over this step's training lines."""
    if "epochs" not in knobs:
        return None
    current, _ = al._collect_finetune_corpus_samples([page])
    past, _ = al._collect_finetune_corpus_samples(history) if history else ([], [])
    lines = len(current) + min(len(past), int(knobs.get("history_lines", 10)))
    iters = math.ceil(knobs["epochs"] * lines / knobs.get("batch_size", 1))
    return max(60, min(int(knobs.get("max_iter", 10**9)), iters))


def evaluate(paths, fold_id: str, page_ids, prediction_dir: Path) -> list[dict]:
    records = []
    for page_id in page_ids:
        gt = load_pagexml(paths.pagexml_dir / f"{page_id}.xml", repair_geometry=True)
        pred_path = prediction_dir / f"{page_id}.xml"
        pred = load_pagexml(pred_path, strict=True, repair_geometry=True) if pred_path.exists() else empty_page_like(gt)
        record = evaluate_page(
            manuscript_id=paths.manuscript_id, fold_id=fold_id, page_id=page_id, gt_page=gt, pred_page=pred,
            status="success" if pred_path.exists() else "empty_response", method_id="ocr_gt_layout",
            calculate_textedit=False, calculate_layout_metrics=False, calculate_page_cer=True,
        )
        records.append({k: record[k] for k in ("manuscript_id", "fold_id", "page_id", "status", "page_cer", "page_cer_distance", "page_cer_gt_chars")})
    return records


def write_result(out_dir: Path, records: list[dict], extra: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "per_page.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    distance = sum(float(r["page_cer_distance"]) for r in records)
    chars = sum(float(r["page_cer_gt_chars"]) for r in records)
    summary = {**extra, "micro_page_cer": distance / chars, "page_cer_distance": distance, "page_cer_gt_chars": chars, "pages": len(records)}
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
    knobs = variants.get(args.variant, {})
    # the runtime recipe (as the harness uses it) with the iteration's base revision applied
    recipe = apply_ocr_recipe_revision(runners._load_gui_runtime_ocr_recipe(), BASE_RECIPE_BY_ITERATION[args.iteration])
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
        checkpoint, history = BASE, []
        for step, page_id in enumerate(fold["train_page_ids"][: max(args.depths)], start=1):
            step_dir = fold_dir / "steps" / f"step_{step:02d}_{page_id}"
            started = time.time()
            with patched(knobs, anchor_pool):
                result = al.fine_tune_checkpoint_on_pages(
                    [prepared[page_id]], checkpoint, step_dir, step_index=step,
                    history_source_pages=history,
                    **recipe_kwargs(recipe, knobs, seed=args.seed, num_iter=scaled_num_iter(knobs, prepared[page_id], history)),
                )
            tuned = Path(result.output_checkpoint)
            if knobs.get("wise_alpha") is not None:
                tuned = interpolate(Path(checkpoint), tuned, float(knobs["wise_alpha"]), step_dir / "wise.pth")
            served = Path(result.served_checkpoint) if recipe.serve_retention is not None else tuned
            if knobs.get("serve_retention") is not None:
                served = al.retain_checkpoint_update(checkpoint, result.unscaled_checkpoint or result.output_checkpoint,
                                                     float(knobs["serve_retention"]), step_dir / "served_update.pth")
            checkpoint, train_seconds = tuned, time.time() - started
            history.append(prepared[page_id])
            if step in args.depths:
                out_dir = fold_dir / f"depth_{step}"
                pred = al.generate_prediction_pagexmls(served, test, out_dir / "prediction_page_xml", width_policy=recipe.width_policy)
                s = write_result(out_dir, evaluate(paths, fold["fold_id"], fold["test_page_ids"], Path(pred.prediction_folder)),
                                 {"variant": args.variant, "knobs": knobs, "manuscript_id": args.manuscript, "fold_id": fold["fold_id"],
                                  "depth": step, "train_pages": fold["train_page_ids"][:step], "train_seconds": train_seconds,
                                  "train_samples": result.train_sample_count, "seed": args.seed,
                                  "num_iter": result.train_options["num_iter"], "base_recipe": BASE_RECIPE_BY_ITERATION[args.iteration]})
                print(json.dumps(s))
        if not args.keep_checkpoints:
            for p in (fold_dir / "steps").rglob("*.pth"):
                if p != checkpoint:
                    p.unlink()


if __name__ == "__main__":
    main()

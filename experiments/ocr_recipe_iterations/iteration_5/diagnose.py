"""Iteration 5 diagnosis, on top of improved_recipe_4: which parts of the newest update the
served model should keep, whether a longer averaging window helps, whether a model averaged
across page steps helps, and how reliable the model's confident transcriptions of pages
nobody has corrected yet are (could they be trained on).

Held-out pages are pages 17-24 of a fold's Experiment B training list, as in iteration 4:
never that fold's test pages, and never trained on in the first 8 steps. The ladder follows
improved_recipe_4 (seed 1111): each step is trained for 540 iterations (lr_scheduler none,
so the first 360 iterations are recipe 4's own), the chain continues from recipe 4's result
(the mean of the iterates at checks 185-360, 75% of it kept), and the alternatives are
counterfactuals for that step only.

  curve  per step: held-out Page CER of the model recipe 4 serves (parent + 50% of the
         update) and of alternatives: other served shares; separate shares for the
         feature extractor (ResNet) and for the sequence model and CTC head; other
         averaging windows (95-360, 185-540, 275-540); the served models averaged across
         steps. Per held-out line: the served model's confidence, edit distance, length.
  lines  (CPU) training-line lengths: the share of iterations and of characters that short
         lines take, under the CTC loss's per-line mean (each line weighs the same)
  summary  the curve rows of all folds, tabulated; confidence against line error

Usage: python experiments/ocr_recipe_iterations/iteration_5/diagnose.py curve --fold fold_1
       python experiments/ocr_recipe_iterations/iteration_5/diagnose.py lines
       python experiments/ocr_recipe_iterations/iteration_5/diagnose.py summary
Output: app/tests/logs/recipe_iterations/iteration_5/_diag/<mode>_<fold>.jsonl
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("recipe_run", HERE.parent / "run.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)  # sets up sys.path and the recognition imports

import torch  # noqa: E402

from experiments.downstream_ocr import runners  # noqa: E402
from experiments.downstream_ocr.splits import default_manuscript_paths  # noqa: E402
from recognition.active_learning_recipe import apply_ocr_recipe_revision  # noqa: E402

al, rtrain = R.al, R.rtrain
MANUSCRIPT = "dvadasha_mahavakyartha_vicara"
OUT = R.LOGS / "recipe_iterations" / "iteration_5" / "_diag"
strip = lambda k: k[len("module."):] if k.startswith("module.") else k  # noqa: E731
# (start, end]: updates made when a check runs; recipe 4 averages (180, 360]
WINDOWS = {"w185_360": (180, 360), "w95_360": (90, 360), "w185_540": (180, 540), "w275_540": (270, 540)}
NUM_ITER = 540
GROUPS = ("FeatureExtraction.", "SequenceModeling.", "Prediction.")


def load_state(path) -> dict:
    return {strip(k): v.float() if v.is_floating_point() else v for k, v in torch.load(str(path), map_location="cpu").items()}


def mix(parent: dict, tuned: dict, alpha) -> dict:
    """parent + alpha x (tuned - parent); alpha a number or {key prefix: share}."""
    share = (lambda k: alpha) if not isinstance(alpha, dict) else (lambda k: next(a for p, a in alpha.items() if k.startswith(p)))
    return {k: parent[k] + share(k) * (v - parent[k]) if v.is_floating_point() else v for k, v in tuned.items()}


class Evaluator:
    def __init__(self, pages, width_policy, scratch: Path):
        self.pages, self.width_policy, self.path = pages, width_policy, scratch / "eval.pth"
        scratch.mkdir(parents=True, exist_ok=True)

    def __call__(self, state: dict, lines: bool = False):
        torch.save(state, self.path)
        result = al.run_checkpoint_on_prepared_pages(self.path, self.pages, output_root=None, width_policy=self.width_policy)
        cer = result.aggregate_metrics["page_cer"]
        if not lines:
            return cer
        return cer, [[round(math.log(max(r["confidence"], 1e-300)), 4), r["edit_distance"], r["gt_length"], len(r["predicted_text"])]
                     for r in result.per_line_predictions]


def setup(fold_id: str, mode: str):
    paths = default_manuscript_paths(R.REPO / "app" / "input_manuscripts" / MANUSCRIPT)
    folds = json.loads((R.FOLDS_DIR / f"{MANUSCRIPT}__ext24.json").read_text())["folds"]
    fold = next(f for f in folds if f["fold_id"] == fold_id)
    recipe = apply_ocr_recipe_revision(runners._load_gui_runtime_ocr_recipe(), "improved_recipe_4")
    pages = fold["train_page_ids"]
    prepared = runners._prepare_gt_layout_pages(paths, pages, OUT / "_prepared" / f"{mode}_{fold_id}")  # per job
    heldout = [prepared[p] for p in pages[16:24]]
    return fold, recipe, prepared, heldout


def curve(args) -> None:
    fold, recipe, prepared, heldout = setup(args.fold, "curve")
    work = OUT / f"curve_{args.fold}"
    evaluate = Evaluator(heldout, recipe.width_policy, work)
    log = (OUT / f"curve_{args.fold}.jsonl").open("a")
    sums = {}
    calls = {"n": 0}
    validation = rtrain.validation

    def window_validation(model, *a, **k):
        out = validation(model, *a, **k)
        done = 1 if calls["n"] == 0 else 5 * calls["n"]  # updates made when this check runs
        calls["n"] += 1
        state = None
        for name, (start, end) in WINDOWS.items():
            if start < done <= end:
                if state is None:
                    state = {strip(key): v.detach().float().cpu().clone() if v.is_floating_point() else v.detach().cpu().clone()
                             for key, v in model.state_dict().items()}
                s, n = sums.get(name, (None, 0))
                sums[name] = (state if s is None else {key: s[key] + v if v.is_floating_point() else v for key, v in state.items()}, n + 1)
        return out

    base = load_state(R.BASE)
    cer, lines = evaluate(base, lines=True)
    row = {"fold": args.fold, "step": 0, "served": cer, "lines": lines}
    log.write(json.dumps(row) + "\n"); log.flush(); print({k: v for k, v in row.items() if k != "lines"})
    checkpoint, history, ema = R.BASE, [], None
    kwargs = R.recipe_kwargs(recipe, {}, seed=1111, num_iter=NUM_ITER)
    kwargs.update(sibling_checkpoint_strategy="best_norm_ed")  # the windows below replace it
    for step, page_id in enumerate(fold["train_page_ids"][: args.steps], start=1):
        sums.clear(); calls["n"] = 0
        rtrain.validation = window_validation
        started = time.time()
        try:
            al.fine_tune_checkpoint_on_pages([prepared[page_id]], checkpoint, work / f"step_{step:02d}", step_index=step,
                                             history_source_pages=history, **kwargs)
        finally:
            rtrain.validation = validation
        seconds = time.time() - started
        parent = load_state(checkpoint)
        means = {name: {k: v / n if v.is_floating_point() else v for k, v in s.items()} for name, (s, n) in sums.items()}
        update = means["w185_360"]  # recipe 4's step result
        served = mix(parent, update, 0.5)
        cer, lines = evaluate(served, lines=True)
        row = {"fold": args.fold, "step": step, "page": page_id, "train_seconds": seconds,
               "counts": {name: n for name, (_, n) in sums.items()}, "served": cer, "lines": lines}
        row["share"] = {a: evaluate(mix(parent, update, a)) for a in (0.35, 0.65, 0.75)}
        row["module"] = {f"cnn{c}_seq{s}": evaluate(mix(parent, update, {GROUPS[0]: c, GROUPS[1]: s, GROUPS[2]: s}))
                         for c, s in ((0.25, 0.5), (0.25, 0.75), (0.5, 0.75), (0.5, 1.0), (0.75, 0.5))}
        row["window"] = {name: evaluate(mix(parent, m, 0.5)) for name, m in means.items() if name != "w185_360"}
        ema = served if ema is None else {k: 0.5 * ema[k] + 0.5 * v if v.is_floating_point() else v for k, v in served.items()}
        row["across_steps_ema050"] = evaluate(ema)
        log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps({k: v for k, v in row.items() if k != "lines"}))
        chain = mix(parent, update, recipe.update_retention)
        checkpoint = work / f"chain_{step:02d}.pth"
        torch.save(chain, checkpoint)
        history.append(prepared[page_id])
        for p in (work / f"step_{step:02d}").rglob("*.pth"):
            p.unlink()
        if step > 1:
            (work / f"chain_{step - 1:02d}.pth").unlink()


def lines(args) -> None:
    """Line lengths of every fold's first 8 training pages: how the per-line loss spreads
    the iterations over characters."""
    paths = default_manuscript_paths(R.REPO / "app" / "input_manuscripts" / MANUSCRIPT)
    folds = json.loads((R.FOLDS_DIR / f"{MANUSCRIPT}__ext24.json").read_text())["folds"]
    pages = sorted({p for f in folds for p in f["train_page_ids"][:8]})
    prepared = runners._prepare_gt_layout_pages(paths, pages, OUT / "_prepared" / "lines")
    samples, _ = al._collect_finetune_corpus_samples(list(prepared.values()))
    lengths = sorted(len(s["label"]) for s in samples)
    total = sum(lengths)
    out = {"lines": len(lengths), "chars": total, "median": lengths[len(lengths) // 2]}
    for cut in (5, 10, 15, 20):
        short = [n for n in lengths if n <= cut]
        out[f"le{cut}"] = {"share_of_lines": len(short) / len(lengths), "share_of_chars": sum(short) / total}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "lines.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def summary(args) -> None:
    rows = [json.loads(line) for path in sorted(OUT.glob("curve_fold_*.jsonl")) for line in path.open()]
    steps = [r for r in rows if r["step"] > 0]
    print(f"{len(steps)} (fold, step) cells, folds {sorted({r['fold'] for r in steps})}")
    options = {}
    for r in steps:
        for group in ("share", "module", "window"):
            for name in r[group]:
                options[f"{group} {name}"] = (lambda g, n: lambda row: row[g][n])(group, name)
    options["across steps, EMA 0.5"] = lambda row: row["across_steps_ema050"]
    for name, get in options.items():
        diff = [get(r) - r["served"] for r in steps]
        print(f"  {name:28s} change {sum(diff) / len(diff):+.4f}  lower in {sum(d < 0 for d in diff)}/{len(diff)}  worst {max(diff):+.4f}")
    for step in sorted({r["step"] for r in rows}):
        cell = [r for r in rows if r["step"] == step]
        print(f"  step {step}: served {sum(r['served'] for r in cell) / len(cell):.4f}")
    # confidence against error: lines ranked by log-confidence per predicted character
    for step in (0, 1, 4, 8):
        found = [line for r in rows if r["step"] == step for line in r["lines"] if line[2] > 0]
        if not found:
            continue
        found.sort(key=lambda x: -x[0] / max(x[3], 1))
        parts = []
        for frac in (0.25, 0.5, 0.75, 1.0):
            top = found[: max(1, int(len(found) * frac))]
            parts.append(f"top {int(frac * 100)}%: CER {sum(x[1] for x in top) / sum(x[2] for x in top):.4f}")
        print(f"  step {step} lines by confidence ({len(found)}): " + ", ".join(parts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["curve", "lines", "summary"])
    parser.add_argument("--fold", default="fold_1")
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    {"curve": curve, "lines": lines, "summary": summary}[args.mode](args)

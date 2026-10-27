"""Iteration 4 diagnosis: what happens to held-out error inside one page step of
improved_recipe_3, and does re-estimating BatchNorm statistics on a manuscript's own
lines help the untuned model.

Held-out pages are pages 17-24 of a fold's Experiment B training list: never that fold's
test pages, and never trained on in the first 8 steps, so the verifier's test pages are
not used. The ladder follows improved_recipe_3 exactly (run.py's recipe_kwargs, seed
1111); at every step the alternatives are counterfactuals for that step only (the next
step starts from recipe 3's own checkpoint).

  curve  per step: held-out Page CER of the update kept at 75% (recipe 3's retention)
         for snapshots every 20 iterations, the kept checkpoint (best_norm_ED), the last
         iterate, the mean of the snapshots of the second half (iterations 95-180), and
         the kept checkpoint at other retentions
  bn     untuned model with BatchNorm statistics re-estimated on the lines of the first
         k training pages (labels unused), alone and mixed with the original statistics
  tta    decoding changes: posteriors averaged over vertically shifted copies; blank penalty
  tta_depth  the shifted-copy averaging on Figure 3's test slots, untuned and at 8 pages
  summary  the curve rows of all folds, tabulated

Usage: python experiments/ocr_recipe_iterations/iteration_4/diagnose.py curve --fold fold_1 --steps 8
       python experiments/ocr_recipe_iterations/iteration_4/diagnose.py bn --fold fold_1
       python experiments/ocr_recipe_iterations/iteration_4/diagnose.py tta --fold fold_1 [--checkpoint X]
       python experiments/ocr_recipe_iterations/iteration_4/diagnose.py summary
Output: app/tests/logs/recipe_iterations/iteration_4/_diag/<mode>_<fold>.jsonl
"""
from __future__ import annotations

import argparse
import importlib.util
import json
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
from recognition.dataset import AlignCollate, RawDataset  # noqa: E402
from recognition.ocr_defaults import load_inference_model  # noqa: E402

al, rtrain = R.al, R.rtrain
MANUSCRIPT = "dvadasha_mahavakyartha_vicara"
OUT = R.LOGS / "recipe_iterations" / "iteration_4" / "_diag"
strip = lambda k: k[len("module."):] if k.startswith("module.") else k  # noqa: E731


def load_state(path) -> dict:
    return {strip(k): v.float() if v.is_floating_point() else v for k, v in torch.load(str(path), map_location="cpu").items()}


def mix(parent: dict, tuned: dict, alpha: float) -> dict:
    return {k: parent[k] + alpha * (v - parent[k]) if v.is_floating_point() else v for k, v in tuned.items()}


class Evaluator:
    def __init__(self, pages, width_policy, scratch: Path):
        self.pages, self.width_policy, self.path = pages, width_policy, scratch / "eval.pth"
        scratch.mkdir(parents=True, exist_ok=True)

    def __call__(self, state: dict) -> float:
        torch.save(state, self.path)
        result = al.run_checkpoint_on_prepared_pages(self.path, self.pages, output_root=None, width_policy=self.width_policy)
        return result.aggregate_metrics["page_cer"]


def setup(fold_id: str, mode: str):
    paths = default_manuscript_paths(R.REPO / "app" / "input_manuscripts" / MANUSCRIPT)
    folds = json.loads((R.FOLDS_DIR / f"{MANUSCRIPT}__ext24.json").read_text())["folds"]
    fold = next(f for f in folds if f["fold_id"] == fold_id)
    recipe = apply_ocr_recipe_revision(runners._load_gui_runtime_ocr_recipe(), "improved_recipe_3")
    pages = fold["train_page_ids"]
    prepared = runners._prepare_gt_layout_pages(paths, pages, OUT / "_prepared" / f"{mode}_{fold_id}")  # per job: jobs run in parallel
    heldout = [prepared[p] for p in pages[16:24]]
    return fold, recipe, prepared, heldout


def curve(args) -> None:
    fold, recipe, prepared, heldout = setup(args.fold, "curve")
    work = OUT / f"curve_{args.fold}"
    evaluate = Evaluator(heldout, recipe.width_policy, work)
    log = (OUT / f"curve_{args.fold}.jsonl").open("a")
    snaps, tail = {}, {"sum": None, "n": 0}
    calls = {"n": 0}
    validation = rtrain.validation

    def snapshot_validation(model, *a, **k):
        out = validation(model, *a, **k)
        it = 1 if calls["n"] == 0 else 5 * calls["n"]  # updates done when this check runs
        calls["n"] += 1
        state = {strip(key): v.detach().float().cpu().clone() if v.is_floating_point() else v.detach().cpu().clone()
                 for key, v in model.state_dict().items()}
        if it % 20 == 0:
            snaps[it] = state
        if it > 90:
            tail["sum"] = state if tail["sum"] is None else {key: tail["sum"][key] + v if v.is_floating_point() else v for key, v in state.items()}
            tail["n"] += 1
        return out

    base = load_state(R.BASE)
    row = {"fold": args.fold, "step": 0, "kept": evaluate(base)}
    log.write(json.dumps(row) + "\n"); log.flush(); print(row)
    checkpoint, history = R.BASE, []
    for step, page_id in enumerate(fold["train_page_ids"][: args.steps], start=1):
        snaps.clear(); tail.update(sum=None, n=0); calls["n"] = 0
        rtrain.validation = snapshot_validation
        started = time.time()
        try:
            result = al.fine_tune_checkpoint_on_pages(
                [prepared[page_id]], checkpoint, work / f"step_{step:02d}", step_index=step,
                history_source_pages=history, **R.recipe_kwargs(recipe, {}, seed=1111))
        finally:
            rtrain.validation = validation
        seconds = time.time() - started
        parent = load_state(checkpoint)
        unscaled = load_state(result.unscaled_checkpoint)
        row = {"fold": args.fold, "step": step, "page": page_id, "train_seconds": seconds,
               "kept_file": result.selected_best_model, "kept": evaluate(load_state(result.output_checkpoint))}
        row["snap"] = {it: evaluate(mix(parent, s, recipe.update_retention)) for it, s in sorted(snaps.items())}
        row["last"] = row["snap"][max(row["snap"])]
        mean = {k: v / tail["n"] if v.is_floating_point() else v for k, v in tail["sum"].items()}
        row["tail_mean"] = evaluate(mix(parent, mean, recipe.update_retention))
        row["tail_mean_r1"] = evaluate(mean)
        row["retention"] = {a: evaluate(mix(parent, unscaled, a)) for a in (0.5, 0.6, 0.9, 1.0)}
        log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row))
        checkpoint = result.output_checkpoint
        history.append(prepared[page_id])
        for p in (work / f"step_{step - 1:02d}").rglob("*.pth"):
            p.unlink()


def reestimate_bn(checkpoint, pages, width_policy) -> dict:
    """BatchNorm running statistics re-estimated on the pages' line images (labels unused):
    each line is one batch; the statistics are the plain average over lines."""
    model, _, opt, device = load_inference_model(checkpoint, width_policy=width_policy)
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average
        m.train()
    collate = AlignCollate(imgH=opt.imgH, imgW=opt.imgW, keep_ratio_with_pad=opt.PAD, width_policy=width_policy)
    text = torch.LongTensor(1, opt.batch_max_length + 1).fill_(0).to(device)
    with torch.no_grad():
        for page in pages:
            data = RawDataset(root=str(Path(page.finetune_dataset_dir) / "test"), opt=opt)
            for i in range(len(data)):
                image, _ = collate([data[i]])
                model(image.to(device), text, is_train=False)
    return {strip(k): v.detach().float().cpu() if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()}


def bn(args) -> None:
    fold, recipe, prepared, heldout = setup(args.fold, "bn")
    evaluate = Evaluator(heldout, recipe.width_policy, OUT / f"bn_{args.fold}")
    log = (OUT / f"bn_{args.fold}.jsonl").open("a")
    base = load_state(R.BASE)
    row = {"fold": args.fold, "base": evaluate(base)}
    for k in (1, 4, 8):
        adapted = reestimate_bn(R.BASE, [prepared[p] for p in fold["train_page_ids"][:k]], recipe.width_policy)
        stats = {key for key in base if key.endswith(("running_mean", "running_var"))}
        for w in (1.0, 0.5):
            state = {key: (base[key] + w * (adapted[key] - base[key])) if key in stats else base[key] for key in base}
            row[f"pages{k}_w{w}"] = evaluate(state)
    log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row))


def tta(args) -> None:
    """Greedy CTC decoding of per-frame posteriors averaged over vertically shifted copies
    of each line (same width, so the frames align); and with the blank's log-probability
    lowered by a constant (deletions outnumber insertions about 2:1)."""
    import torch.nn.functional as F

    fold, recipe, prepared, heldout = setup(args.fold, "tta")
    evaluate = Evaluator(heldout, recipe.width_policy, OUT / f"tta_{args.fold}")
    original = al.run_line_image_inference_from_loaded_model

    def shifted(image, dy):
        if dy == 0:
            return image
        padded = F.pad(image, (0, 0, abs(dy), abs(dy)), mode="replicate")
        return padded[:, :, abs(dy) + dy: abs(dy) + dy + image.size(2), :]

    def with_tta(shifts, blank_penalty=0.0):
        class Model(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, image, text, is_train=False):
                probs = sum(self.inner(shifted(image, dy), text, is_train=is_train).softmax(2) for dy in shifts) / len(shifts)
                logp = probs.clamp_min(1e-12).log()
                logp[:, :, 0] -= blank_penalty  # index 0 is the CTC blank
                return logp

        def run(image_root, model, converter, opt, device):
            return original(image_root, Model(model), converter, opt, device)
        return run

    log = (OUT / f"tta_{args.fold}.jsonl").open("a")
    checkpoints = {"base": R.BASE}
    if args.checkpoint:
        checkpoints["tuned"] = args.checkpoint
    for name, path in checkpoints.items():
        row = {"fold": args.fold, "checkpoint": name}
        for label, shifts, penalty in (("none", (0,), 0.0), ("dy1", (-1, 0, 1), 0.0), ("dy2", (-2, 0, 2), 0.0),
                                       ("dy12", (-2, -1, 0, 1, 2), 0.0), ("bp0.5", (0,), 0.5), ("bp1", (0,), 1.0),
                                       ("bp1.5", (0,), 1.5), ("bp2", (0,), 2.0), ("bp3", (0,), 3.0)):
            al.run_line_image_inference_from_loaded_model = with_tta(shifts, penalty) if label != "none" else original
            try:
                row[label] = evaluate(load_state(path))
            finally:
                al.run_line_image_inference_from_loaded_model = original
        log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row))


def tta_depth(args) -> None:
    """Side measurement, not a candidate: shifted-copy posterior averaging on Figure 3's
    test slots for the untuned model (depth 0) and recipe 3's depth-8 checkpoints (control's
    three seeds, kept by run.py), scored like run.py. Is its gain larger after fine-tuning?"""
    import torch.nn.functional as F

    paths = default_manuscript_paths(R.REPO / "app" / "input_manuscripts" / MANUSCRIPT)
    folds = json.loads((R.FOLDS_DIR / f"{MANUSCRIPT}__ext24.json").read_text())["folds"]
    control = R.LOGS / "recipe_iterations" / "iteration_3"
    prep = control / "_prepared" / "lr04__ext24" / MANUSCRIPT
    original = al.run_line_image_inference_from_loaded_model

    def shifted(image, dy):
        padded = F.pad(image, (0, 0, abs(dy), abs(dy)), mode="replicate")
        return padded[:, :, abs(dy) + dy: abs(dy) + dy + image.size(2), :]

    class Averaged(torch.nn.Module):
        def __init__(self, inner, shifts):
            super().__init__()
            self.inner, self.shifts = inner, shifts

        def forward(self, image, text, is_train=False):
            probs = sum(self.inner(shifted(image, dy), text, is_train=is_train).softmax(2) for dy in self.shifts) / len(self.shifts)
            return probs.clamp_min(1e-12).log()

    settings = {"none": None, "dy1": (-1, 0, 1), "dy12": (-2, -1, 0, 1, 2)}
    totals = {}
    log = (OUT / "tta_depth.jsonl").open("a")
    for fold in folds:
        test = {p: al.load_prepared_page_dataset(prep / p / "manifest.json") for p in fold["test_page_ids"]}
        checkpoints = {("depth_0", "base"): R.BASE}
        for run in ("lr04", "lr04__s2222", "lr04__s3333"):
            found = list((control / run / f"{MANUSCRIPT}__ext24" / fold["fold_id"] / "steps").glob("step_08_*/training_run/retained_update.pth"))
            if found:
                checkpoints[("depth_8", run)] = found[0]
        for (depth, run), checkpoint in checkpoints.items():
            row = {"fold": fold["fold_id"], "depth": depth, "run": run}
            for label, shifts in settings.items():
                al.run_line_image_inference_from_loaded_model = original if shifts is None else (
                    lambda root, model, converter, opt, device, s=shifts: original(root, Averaged(model, s), converter, opt, device))
                try:
                    out = OUT / "tta_depth" / fold["fold_id"] / depth / run / label
                    pred = al.generate_prediction_pagexmls(checkpoint, test, out, width_policy="batch_max_pad")
                    records = R.evaluate(paths, fold["fold_id"], fold["test_page_ids"], Path(pred.prediction_folder))
                finally:
                    al.run_line_image_inference_from_loaded_model = original
                dist = sum(float(r["page_cer_distance"]) for r in records)
                chars = sum(float(r["page_cer_gt_chars"]) for r in records)
                row[label] = dist / chars
                key = (depth, label)
                totals[key] = (totals.get(key, (0, 0))[0] + dist, totals.get(key, (0, 0))[1] + chars)
            log.write(json.dumps(row) + "\n"); log.flush(); print(json.dumps(row))
    for depth in ("depth_0", "depth_8"):
        none = totals[(depth, "none")][0] / totals[(depth, "none")][1]
        print(depth, f"none {none:.4f}", " ".join(f"{label} {totals[(depth, label)][0] / totals[(depth, label)][1] - none:+.4f}" for label in settings if label != "none"))


def summary(args) -> None:
    """The curve rows of every fold: each alternative's mean held-out Page CER over the
    (fold, step) cells, its change from the kept checkpoint, and how often it is lower;
    and how much successive snapshots after iteration 80 differ."""
    rows = [json.loads(line) for path in sorted(OUT.glob("curve_fold_*.jsonl")) for line in path.open()]
    rows = [r for r in rows if r["step"] > 0]
    options = {"kept (recipe 3)": lambda r: r["kept"], "last iterate": lambda r: r["last"],
               "second-half mean": lambda r: r["tail_mean"], "second-half mean, all of the update": lambda r: r["tail_mean_r1"]}
    options.update({f"kept, retention {a}": (lambda a: lambda r: r["retention"][a])(a) for a in ("0.5", "0.6", "0.9", "1.0")})
    kept = [r["kept"] for r in rows]
    print(f"{len(rows)} (fold, step) cells, folds {sorted({r['fold'] for r in rows})}, steps {sorted({r['step'] for r in rows})}")
    for name, get in options.items():
        values = [get(r) for r in rows]
        diff = [v - k for v, k in zip(values, kept)]
        print(f"  {name:38s} mean {sum(values) / len(values):.4f}  change {sum(diff) / len(diff):+.4f}  "
              f"lower in {sum(d < 0 for d in diff)}/{len(diff)}  worst {max(diff):+.4f}")
    jumps = [abs(r["snap"][b] - r["snap"][a]) for r in rows for a, b in zip(list(r["snap"])[3:], list(r["snap"])[4:])]
    print(f"  successive snapshots (20 iterations apart, from iteration 80): mean |change| {sum(jumps) / len(jumps):.4f}, max {max(jumps):.4f}")
    for step in sorted({r["step"] for r in rows}):
        cell = [r for r in rows if r["step"] == step]
        print(f"  step {step}: kept {sum(r['kept'] for r in cell) / len(cell):.4f}  "
              f"second-half mean {sum(r['tail_mean'] for r in cell) / len(cell):.4f}  last {sum(r['last'] for r in cell) / len(cell):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["curve", "bn", "tta", "tta_depth", "summary"])
    parser.add_argument("--fold", default="fold_1")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--checkpoint", help="tta: a fine-tuned checkpoint to test besides the base model")
    args = parser.parse_args()
    {"curve": curve, "bn": bn, "tta": tta, "tta_depth": tta_depth, "summary": summary}[args.mode](args)

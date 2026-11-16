"""Experiment C tables and contrasts, as fixed in EXPERIMENT_C.md ("Metrics and analysis").

    python experiments/downstream_ocr/scripts/expc_aggregate.py [<root>] [--out DIR] [--include-smoke]
    python experiments/downstream_ocr/scripts/expc_aggregate.py app/tests/logs/expC_2x2 --design coupling_2x2

* Per seed, per (manuscript, arm, cell, depth): Page CER = micro over the five folds'
  test-page slots, TextEdit = mean over those slots (the harness's own aggregation).
* Point estimate: the mean over seeds; the seed spread (min-max) beside it.
* Pooled rows: every manuscript's slots together, per seed, then the mean over seeds.
* Contrasts: page-clustered paired bootstrap (``significance.paired``: 10,000 resamples,
  clusters = manuscript+page, since a page recurs across folds) of seed-averaged per-slot
  values; TextEdit goes through the same function with one "character" per slot, so its
  estimate is the mean over slots.
* Completeness: a (manuscript, seed) with fewer than five folds is reported and its
  rows are marked partial; seeds missing a fold are left out of the seed average only
  when ``--allow-partial`` is given (pilot inspection), never for the final tables.

Writes ``<out>/cells.csv``, ``<out>/contrasts.csv`` and ``<out>/report.md``.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments" / "ocr_recipe_iterations"))
from significance import paired  # noqa: E402

MANUSCRIPTS = ("mahavakyartha", "dvadasha_mahavakyartha_vicara", "moderate_layout", "dense_layout", "circular_layout")
FOLDS = tuple(f"fold_{i}" for i in range(1, 6))
ARMS = {"pred": ("none", "C", "G", "O", "CG", "CO", "GO", "CGO"), "pgnn": ("none", "C", "O", "CO"),
        "human": ("none", "C", "O", "CO")}
DEPTHS = (1, 2, 3)

# (label, family, a, b): a - b, each "arm:cell"; negative = a is better
CONTRASTS = [
    ("CRAFT ft, all on", "1 CRAFT", "pred:CGO", "pred:GO"),
    ("CRAFT ft, OCR on", "1 CRAFT", "pred:CO", "pred:O"),
    ("CRAFT ft, GNN on", "1 CRAFT", "pred:CG", "pred:G"),
    ("CRAFT ft alone", "1 CRAFT", "pred:C", "pred:none"),
    ("GNN ft, OCR on", "2 GNN", "pred:GO", "pred:O"),
    ("GNN ft, CRAFT+OCR on", "2 GNN", "pred:CGO", "pred:CO"),
    *[(f"perfect GNN adds ({c})", "3 layout", f"pred:{c}", f"pgnn:{c}") for c in ("none", "C", "O", "CO")],
    *[(f"perfect nodes add ({c})", "3 layout", f"pgnn:{c}", f"human:{c}") for c in ("none", "C", "O", "CO")],
    # supplementary (not in the pre-fixed list): the fine-tuned GNN against the perfect one
    ("perfect GNN vs ft GNN (O)", "3s layout (supp.)", "pred:GO", "pgnn:O"),
    ("perfect GNN vs ft GNN (CO)", "3s layout (supp.)", "pred:CGO", "pgnn:CO"),
]
INTERACTION = ("interaction (CGO-GO)-(CO-O)", "4 interaction", ("pred:CGO", "pred:GO"), ("pred:CO", "pred:O"))

# Coupling 2x2 (fixed 2026-11-15, before its runs): CGO with re-cut and/or sync switched off,
# in a rerun of the predicted-layout arm. "(rerun)" rows repeat the main design's
# predicted-arm contrasts with the same seeds: they measure run-level noise, not new seeds.
ARMS_2X2 = {"pred": ("none", "C", "G", "O", "CG", "CO", "GO", "CGO", "CGO_indep", "CGO_sync", "CGO_recut",
                    "CGO_indep_basecut", "CGO_recut_basecut")}
CONTRASTS_2X2 = [
    ("both couplings (C's training vs A's)", "5 coupling", "pred:CGO", "pred:CGO_indep"),
    ("re-cut, sync off", "5 coupling", "pred:CGO_recut", "pred:CGO_indep"),
    ("re-cut, sync on", "5 coupling", "pred:CGO", "pred:CGO_sync"),
    ("sync, re-cut off", "5 coupling", "pred:CGO_sync", "pred:CGO_indep"),
    ("sync, re-cut on", "5 coupling", "pred:CGO", "pred:CGO_recut"),
    # why re-cut (added 2026-11-15 before any 2x2 fold finished): the same test lines, crops
    # cut on CRAFT_k's heatmap (above) or on CRAFT_0's ("_basecut")
    ("re-cut, sync off, base-heatmap test crops", "7 re-cut mechanism", "pred:CGO_recut_basecut", "pred:CGO_indep_basecut"),
    ("test crops CRAFT_k vs base heatmap, base-crop OCR", "7 re-cut mechanism", "pred:CGO_indep", "pred:CGO_indep_basecut"),
    ("test crops CRAFT_k vs base heatmap, re-cut OCR", "7 re-cut mechanism", "pred:CGO_recut", "pred:CGO_recut_basecut"),
    ("CRAFT ft, A's training", "6 CRAFT", "pred:CGO_indep", "pred:GO"),
    ("CRAFT ft, C's training", "6 CRAFT", "pred:CGO", "pred:GO"),
    *[(f"{label} (rerun)", f"R{family}", a, b) for label, family, a, b in CONTRASTS
      if a.startswith("pred:") and b.startswith("pred:") and "supp" not in family],
]
INTERACTIONS_2X2 = [
    ("interaction re-cut x sync", "4 interaction", ("pred:CGO", "pred:CGO_sync"), ("pred:CGO_recut", "pred:CGO_indep")),
    # matching: does the re-cut help more when the test crops are cut the same way?
    ("interaction re-cut x test-crop heatmap", "4 interaction", ("pred:CGO_recut", "pred:CGO_indep"),
     ("pred:CGO_recut_basecut", "pred:CGO_indep_basecut")),
    (f"{INTERACTION[0]} (rerun)", "4 interaction (rerun)", INTERACTION[2], INTERACTION[3]),
]
# "full" (revision 2, 2026-11-15): every arm and the coupling cells in one run, so the main
# contrasts are native (no "(rerun)" replicas) and the 2x2 ones share their models.
ARMS_FULL = {"pred": ARMS_2X2["pred"], "pgnn": ARMS["pgnn"], "human": ARMS["human"]}
# Added 2026-11-16 for the recipe search (each part's own contrasts, EXPERIMENT_C.md "What each
# kind of candidate can move"); full design only, so earlier designs' tables are unchanged.
# With an untuned cell at every depth, "none" resolves to the same-depth (LM-decoded) one.
CONTRASTS_SEARCH = [
    ("GNN ft alone", "2 GNN", "pred:G", "pred:none"),
    ("OCR ft alone", "8 OCR", "pred:O", "pred:none"),
    ("OCR ft, GNN on", "8 OCR", "pred:GO", "pred:G"),
    ("OCR ft, human layout", "8 OCR", "human:O", "human:none"),
]
CONTRASTS_FULL = CONTRASTS + [c for c in CONTRASTS_2X2 if not c[1].startswith("R")] + CONTRASTS_SEARCH
INTERACTIONS_FULL = [INTERACTION] + [i for i in INTERACTIONS_2X2 if "(rerun)" not in i[0]]
DESIGNS = {"main": (ARMS, CONTRASTS, [INTERACTION]), "coupling_2x2": (ARMS_2X2, CONTRASTS_2X2, INTERACTIONS_2X2),
           "full": (ARMS_FULL, CONTRASTS_FULL, INTERACTIONS_FULL)}


def method_id(arm: str, cell: str, depth: int) -> str:
    return f"expc__{arm}__{cell}__ft{depth}"


NONE_AT_DEPTH = False  # set by main(): revision-2 runs have an untuned cell at every depth


def resolve(spec: str, depth: int) -> str:
    """'arm:cell' at a depth. Every cell at depth 0 is the untuned cell. Untuned at depth k is
    revision 2's untuned cell decoded with the LM of the k corrected pages; revision 1 had only
    the depth-0 one."""
    arm, cell = spec.split(":")
    if depth == 0 or (cell == "none" and not NONE_AT_DEPTH):
        return method_id(arm, "none", 0)
    return method_id(arm, cell, depth)


def page_textedit(row: dict) -> float:
    return float(row.get("textedit_all_page_avg", row["textedit"]))


def load(root: Path, include_smoke: bool, seeds=None, design: str = "main"):
    """slots[(ms, seed)][method_id][(ms, fold, page)] = (cer_distance, cer_chars, textedit)."""
    slots = defaultdict(lambda: defaultdict(dict))
    folds_present = defaultdict(set)
    for done in sorted(root.glob("*/seed_*/fold_*/DONE.json")):
        fold_dir = done.parent
        manifest = json.loads((fold_dir / "manifest.json").read_text())
        if manifest.get("smoke") and not include_smoke:
            continue
        if manifest.get("design", "main") != design:
            raise ValueError(f"{fold_dir}: design {manifest.get('design', 'main')!r}, expected {design!r}")
        ms, seed, fold = manifest["manuscript"], int(manifest["seed"]), manifest["fold_id"]
        if seeds and seed not in seeds:
            continue
        folds_present[(ms, seed)].add(fold)
        with (fold_dir / "records.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                if row.get("page_cer") is None:
                    raise ValueError(f"{fold_dir}: page {row['page_id']} of {row['method_id']} has no Page CER")
                key = (row["manuscript_id"], row["fold_id"], row["page_id"])
                slots[(ms, seed)][row["method_id"]][key] = (
                    float(row["page_cer_distance"]), float(row["page_cer_gt_chars"]), page_textedit(row))
    return slots, folds_present


def metrics(values) -> tuple[float, float]:
    values = list(values)
    chars = sum(v[1] for v in values)
    return (sum(v[0] for v in values) / chars if chars else float("nan"),
            statistics.mean(v[2] for v in values) if values else float("nan"))


def seed_averaged(slots, ms_list, seeds, mid):
    """Seed-averaged per-slot values of one method over the given manuscripts."""
    out = {}
    for ms in ms_list:
        per_seed = [slots[(ms, s)].get(mid, {}) for s in seeds]
        common = set.intersection(*(set(p) for p in per_seed)) if per_seed else set()
        for key in common:
            vals = [p[key] for p in per_seed]
            out[key] = tuple(statistics.mean(v[i] for v in vals) for i in range(3))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=str(REPO / "app" / "tests" / "logs" / "expC"))
    parser.add_argument("--out", default=None)
    parser.add_argument("--include-smoke", action="store_true")
    parser.add_argument("--allow-partial", action="store_true", help="pilot inspection: use whatever folds exist")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seeds", type=int, nargs="+", help="only these seeds (interim inspection; needs --allow-partial)")
    parser.add_argument("--design", choices=sorted(DESIGNS), default="main")
    args = parser.parse_args()
    arms, contrasts, interactions = DESIGNS[args.design]
    root = Path(args.root)
    out = Path(args.out) if args.out else root / "_aggregate"
    out.mkdir(parents=True, exist_ok=True)
    slots, folds_present = load(root, args.include_smoke, set(args.seeds or ()), args.design)
    global NONE_AT_DEPTH
    NONE_AT_DEPTH = any(method_id("pred", "none", 1) in per for per in slots.values())
    manuscripts = [m for m in MANUSCRIPTS if any(k[0] == m for k in folds_present)]
    seeds_by_ms = {m: sorted(s for (mm, s) in folds_present if mm == m) for m in manuscripts}
    report = ["# Experiment C aggregate" + (f" (design {args.design})" if args.design != "main" else ""), "", f"root `{root}`", ""]
    incomplete = {f"{m} seed {s}": sorted(set(FOLDS) - f) for (m, s), f in folds_present.items() if set(FOLDS) - f}
    missing_seeds = {m: sorted({1111, 2222, 3333} - set(seeds_by_ms[m])) for m in manuscripts
                     if {1111, 2222, 3333} - set(seeds_by_ms[m])}
    partial = bool(incomplete or missing_seeds or len(manuscripts) < len(MANUSCRIPTS))
    report += ["## Completeness", "", f"- folds missing: {incomplete or 'none'}", f"- seeds missing: {missing_seeds or 'none'}",
               f"- manuscripts present: {manuscripts}", ""]
    if partial and not args.allow_partial:
        (out / "report.md").write_text("\n".join(report + ["**Incomplete: no tables (use --allow-partial to inspect).**"]))
        print("\n".join(report))
        sys.exit("incomplete results; rerun with --allow-partial to inspect")
    if partial:
        report += ["**PARTIAL RESULTS (pilot inspection only; not for conclusions).**", ""]

    # cells
    rows = []
    groups = [(m, [m]) for m in manuscripts] + ([("POOLED", manuscripts)] if len(manuscripts) > 1 else [])
    for group, ms_list in groups:
        seeds = sorted(set.intersection(*(set(seeds_by_ms[m]) for m in ms_list)))
        for arm, cells in arms.items():
            for cell in cells:
                for depth in (((0, *DEPTHS) if NONE_AT_DEPTH else (0,)) if cell == "none" else DEPTHS):
                    mid = method_id(arm, cell, depth)
                    per_seed = []
                    for s in seeds:
                        values = [v for m in ms_list for v in slots[(m, s)].get(mid, {}).values()]
                        if values:
                            per_seed.append((s, *metrics(values), len(values)))
                    if not per_seed:
                        continue
                    cer = [p[1] for p in per_seed]
                    te = [p[2] for p in per_seed]
                    rows.append({"group": group, "arm": arm, "cell": cell, "depth": depth, "seeds": len(per_seed),
                                 "slots_per_seed": "/".join(str(p[3]) for p in per_seed),
                                 "page_cer": statistics.mean(cer), "page_cer_seed_min": min(cer), "page_cer_seed_max": max(cer),
                                 "textedit": statistics.mean(te), "textedit_seed_min": min(te), "textedit_seed_max": max(te)})
    with (out / "cells.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # contrasts
    def pair_values(a_specs, b_specs, family, depth, getter):
        """(a slots, b slots, a name, b name) of a contrast; slots map (ms, fold, page) to
        (Page CER distance, ground-truth characters, TextEdit)."""
        if family.startswith("4"):
            (a1, b1), (a2, b2) = a_specs, b_specs
            va, vb, vc, vd = (getter(resolve(x, depth)) for x in (a1, b1, a2, b2))
            keys = set(va) & set(vb) & set(vc) & set(vd)
            # (a1 - b1) - (a2 - b2) as a paired difference of composite slots:
            # (distance difference, the slot's ground-truth characters, TextEdit difference)
            left = {k: (va[k][0] - vb[k][0], va[k][1], va[k][2] - vb[k][2]) for k in keys}
            right = {k: (vc[k][0] - vd[k][0], vc[k][1], vc[k][2] - vd[k][2]) for k in keys}
            return left, right, f"{a1}-{b1}", f"{a2}-{b2}"
        a_name, b_name = resolve(a_specs[0], depth), resolve(b_specs[0], depth)
        if a_name == b_name:
            return None
        return getter(a_name), getter(b_name), a_name, b_name

    def point(a_vals, b_vals):
        keys = sorted(set(a_vals) & set(b_vals))
        chars = sum(a_vals[k][1] for k in keys)
        return (sum(a_vals[k][0] - b_vals[k][0] for k in keys) / chars,
                statistics.mean(a_vals[k][2] - b_vals[k][2] for k in keys))

    contrast_rows = []
    for group, ms_list in groups:
        seeds = sorted(set.intersection(*(set(seeds_by_ms[m]) for m in ms_list)))
        cache = {}

        def avg(mid):
            if mid not in cache:
                cache[mid] = seed_averaged(slots, ms_list, seeds, mid)
            return cache[mid]

        def one_seed(seed):
            return lambda mid: {k: v for m in ms_list for k, v in slots[(m, seed)].get(mid, {}).items()}

        for depth in DEPTHS:
            jobs = [(label, family, (a,), (b,)) for label, family, a, b in contrasts]
            jobs += interactions
            for label, family, a_specs, b_specs in jobs:
                values = pair_values(a_specs, b_specs, family, depth, avg)
                if values is None or not (set(values[0]) & set(values[1])):
                    continue
                a_vals, b_vals, a_name, b_name = values
                label_seed = f"expC:{group}:{depth}:{label}"
                cer = paired({k: v[:2] for k, v in a_vals.items()}, {k: v[:2] for k, v in b_vals.items()}, label_seed,
                             n=args.resamples)
                te = paired({k: (v[2], 1.0) for k, v in a_vals.items()}, {k: (v[2], 1.0) for k, v in b_vals.items()},
                            label_seed + ":te", n=args.resamples)
                # run-level noise: the contrast in each seed's own runs (the page bootstrap cannot
                # see noise shared by every page of one training run)
                per_seed = []
                for seed in seeds:
                    va, vb, *_ = pair_values(a_specs, b_specs, family, depth, one_seed(seed))
                    if set(va) & set(vb):
                        per_seed.append(point(va, vb))
                contrast_rows.append({"group": group, "depth": depth, "family": family, "contrast": label,
                                      "a": a_name, "b": b_name, "slots": cer[4], "pages": cer[5],
                                      "page_cer_diff": cer[0], "page_cer_lo": cer[1], "page_cer_hi": cer[2],
                                      "page_cer_seed_min": min(p[0] for p in per_seed),
                                      "page_cer_seed_max": max(p[0] for p in per_seed),
                                      "page_cer_seeds_negative": sum(p[0] < 0 for p in per_seed),
                                      "textedit_diff": te[0], "textedit_lo": te[1], "textedit_hi": te[2],
                                      "textedit_seed_min": min(p[1] for p in per_seed),
                                      "textedit_seed_max": max(p[1] for p in per_seed),
                                      "textedit_seeds_negative": sum(p[1] < 0 for p in per_seed),
                                      "seeds": len(per_seed)})
    with (out / "contrasts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(contrast_rows[0]))
        writer.writeheader()
        writer.writerows(contrast_rows)

    # untuned cells should not depend on the seed (check 7)
    report += ["## Untuned cells across seeds (should agree up to GPU nondeterminism)", ""]
    for r in rows:
        if r["cell"] == "none" and r["seeds"] > 1:
            report.append(f"- {r['group']} {r['arm']}:none@{r['depth']} Page CER seed range {r['page_cer_seed_max'] - r['page_cer_seed_min']:.5f}, "
                          f"TextEdit {r['textedit_seed_max'] - r['textedit_seed_min']:.5f}")
    report += ["", "## Cells (mean over seeds [seed min, max])", ""]
    for group, _ in groups:
        report += [f"### {group}", "", "| arm | cell | depth | Page CER | TextEdit | slots/seed |", "| --- | --- | --- | --- | --- | --- |"]
        for r in rows:
            if r["group"] == group:
                report.append(f"| {r['arm']} | {r['cell']} | {r['depth']} | {r['page_cer']:.4f} [{r['page_cer_seed_min']:.4f}, "
                              f"{r['page_cer_seed_max']:.4f}] | {r['textedit']:.4f} [{r['textedit_seed_min']:.4f}, "
                              f"{r['textedit_seed_max']:.4f}] | {r['slots_per_seed']} |")
        report.append("")
    report += ["## Contrasts (a - b; negative = a better)", "",
               "[95% page-clustered bootstrap of seed-averaged slots] covers page sampling only; "
               "{seed min, max; seeds < 0} is the contrast in each seed's own runs, the run-level noise "
               "(GPU training is not bit-reproducible, and the OCR ladder amplifies it). A contrast is only "
               "read as established when its interval excludes 0 *and* every seed agrees in sign.", ""]
    for group, _ in groups:
        report += [f"### {group}", "",
                   "| depth | contrast | Page CER diff [95% pages] {seed min, max; seeds < 0} | TextEdit diff [95% pages] "
                   "{seed min, max; seeds < 0} | slots / pages |", "| --- | --- | --- | --- | --- |"]
        for c in contrast_rows:
            if c["group"] == group:
                report.append(f"| {c['depth']} | {c['contrast']} | {c['page_cer_diff']:+.4f} [{c['page_cer_lo']:+.4f}, "
                              f"{c['page_cer_hi']:+.4f}] {{{c['page_cer_seed_min']:+.4f}, {c['page_cer_seed_max']:+.4f}; "
                              f"{c['page_cer_seeds_negative']}/{c['seeds']}}} | {c['textedit_diff']:+.4f} "
                              f"[{c['textedit_lo']:+.4f}, {c['textedit_hi']:+.4f}] {{{c['textedit_seed_min']:+.4f}, "
                              f"{c['textedit_seed_max']:+.4f}; {c['textedit_seeds_negative']}/{c['seeds']}}} | "
                              f"{c['slots']} / {c['pages']} |")
        report.append("")
    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()

"""Candidate against incumbent, for the Experiment C recipe search (EXPERIMENT_C.md,
"Autonomous recipe search": the rules applied here are fixed there).

    python experiments/downstream_ocr/scripts/expc_compare.py <candidate root> <incumbent root> \
        [--seeds 1111] [--out DIR] [--resamples 10000] [--allow-partial]

The two roots must hold the same design (default ``full``) on the same folds. Slots are
paired across the roots by (manuscript, fold, page) and seed, and aggregated as
``expc_aggregate.py`` does: per seed, Page CER = micro over the slots and TextEdit = mean
over them; point estimate = mean over the seeds; interval = page-clustered paired bootstrap
of seed-averaged slots (``significance.paired``); seed range = the contrast in each seed's
own runs. Negative = the candidate is better.

Stage: ``screen`` when only seed 1111 is compared, ``confirm`` when all three are.

Writes, under ``--out`` (default ``<candidate>/_compare_vs_<incumbent name>[_s1111]``):

* ``delta_cells.csv``: candidate - incumbent for every cell, per manuscript and pooled,
  depths 0-3 (point estimate and seed range; the controls are read from here);
* ``decision.csv``: candidate CGO - incumbent CGO at depths 1-3, with intervals (table a);
* ``compounding.csv``: the compounding table of each root and its change (table c);
* ``compare.json``: the verdicts (screen pass / winner, best-winner score, where
  compounding was spotted, carrier) and both roots' recipes;
* ``report.md``: all of it, readable.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import expc_aggregate as agg  # noqa: E402
from expc_aggregate import paired  # noqa: E402

SEEDS = (1111, 2222, 3333)
WATCHED = ("circular_layout", "dense_layout")  # compounding is watched here (user decision 2026-11-16)
CAND, INC = "cand", "inc"

# Table c. Each row is (label, left terms, right terms): left - right, with terms (coefficient, spec).
COMPOUNDING = [
    ("CRAFT gain, C's training (CGO - GO)", [(1, "pred:CGO")], [(1, "pred:GO")]),
    ("CRAFT gain, A's training (CGO_indep - GO)", [(1, "pred:CGO_indep")], [(1, "pred:GO")]),
    ("C - A (CGO - CGO_indep)", [(1, "pred:CGO")], [(1, "pred:CGO_indep")]),
    ("interaction (CGO - GO) - (CO - O)", [(1, "pred:CGO"), (-1, "pred:GO")], [(1, "pred:CO"), (-1, "pred:O")]),
    ("crop side (CGO_indep - CGO_indep_basecut)", [(1, "pred:CGO_indep")], [(1, "pred:CGO_indep_basecut")]),
]
C_MINUS_A = COMPOUNDING[2][0]


# --------------------------------------------------------------------------- loading


def load_root(root: Path, seeds, design: str, allow_partial: bool):
    slots, folds_present = agg.load(root, False, set(seeds), design)
    missing = [f"{m} seed {s}: {sorted(set(agg.FOLDS) - folds_present.get((m, s), set()))}"
               for m in agg.MANUSCRIPTS for s in seeds if set(agg.FOLDS) - folds_present.get((m, s), set())]
    if missing and not allow_partial:
        sys.exit(f"{root}: incomplete for seeds {list(seeds)}: {missing}")
    return slots, missing


def root_recipes(root: Path) -> dict:
    manifest = json.loads(next(root.glob("*/seed_*/fold_*/manifest.json")).read_text(encoding="utf-8"))
    return manifest.get("recipes") or {"craft": manifest.get("craft_recipe"), "ocr": manifest.get("ocr_recipe"),
                                       "gnn_config": manifest.get("canonical_gnn_config"), "crop_overrides": {},
                                       "note": "run before the recipe switches; these are the fixed revision-2 recipes"}


# --------------------------------------------------------------------------- contrasts


class Engine:
    """Contrasts between linear combinations of cells, each cell from either root."""

    def __init__(self, stores: dict, ms_list, seeds, resamples: int):
        self.stores, self.ms_list, self.seeds, self.resamples = stores, list(ms_list), list(seeds), resamples
        self._avg = {}

    def averaged(self, root, mid):
        key = (root, mid)
        if key not in self._avg:
            self._avg[key] = agg.seed_averaged(self.stores[root], self.ms_list, self.seeds, mid)
        return self._avg[key]

    def one_seed(self, root, mid, seed):
        return {k: v for m in self.ms_list for k, v in self.stores[root][(m, seed)].get(mid, {}).items()}

    @staticmethod
    def combine(values: list[tuple[int, dict]]) -> dict:
        """sum(coefficient * cell) per slot: (distance, the first term's ground-truth
        characters, TextEdit); slots present in every term only."""
        keys = set.intersection(*(set(v) for _, v in values))
        return {k: (sum(c * v[k][0] for c, v in values), values[0][1][k][1], sum(c * v[k][2] for c, v in values))
                for k in keys}

    def side(self, terms, depth, getter):
        return self.combine([(coef, getter(root, agg.resolve(spec, depth))) for coef, root, spec in terms])

    @staticmethod
    def point(a: dict, b: dict) -> tuple[float, float]:
        keys = sorted(set(a) & set(b))
        chars = sum(a[k][1] for k in keys)
        return (sum(a[k][0] - b[k][0] for k in keys) / chars, statistics.mean(a[k][2] - b[k][2] for k in keys))

    def contrast(self, left, right, depth, label, bootstrap=True) -> dict | None:
        a = self.side(left, depth, self.averaged)
        b = self.side(right, depth, self.averaged)
        if not set(a) & set(b):
            return None
        per_seed = []
        for seed in self.seeds:
            getter = lambda root, mid, s=seed: self.one_seed(root, mid, s)  # noqa: E731
            per_seed.append(self.point(self.side(left, depth, getter), self.side(right, depth, getter)))
        est = self.point(a, b)
        row = {"page_cer_diff": est[0], "textedit_diff": est[1],
               "page_cer_seed_min": min(p[0] for p in per_seed), "page_cer_seed_max": max(p[0] for p in per_seed),
               "textedit_seed_min": min(p[1] for p in per_seed), "textedit_seed_max": max(p[1] for p in per_seed),
               "seeds": len(per_seed), "slots": len(set(a) & set(b))}
        if bootstrap:
            cer = paired({k: v[:2] for k, v in a.items()}, {k: v[:2] for k, v in b.items()}, label, n=self.resamples)
            te = paired({k: (v[2], 1.0) for k, v in a.items()}, {k: (v[2], 1.0) for k, v in b.items()}, label + ":te",
                        n=self.resamples)
            row.update({"page_cer_lo": cer[1], "page_cer_hi": cer[2], "textedit_lo": te[1], "textedit_hi": te[2],
                        "pages": cer[5]})
        return row

    def cell_metrics(self, root, spec, depth) -> tuple[float, float]:
        """The cell itself (3-seed mean of per-seed Page CER and TextEdit), as cells.csv has it."""
        mid = agg.resolve(spec, depth)
        per_seed = [agg.metrics(self.one_seed(root, mid, s).values()) for s in self.seeds]
        return statistics.mean(p[0] for p in per_seed), statistics.mean(p[1] for p in per_seed)


def better(row: dict, metric: str) -> bool:
    return row[f"{metric}_diff"] < 0


def established_better(row: dict, metric: str) -> bool:
    """Page interval below 0 and every seed below 0 (the rule of 'Metrics and analysis')."""
    return row.get(f"{metric}_hi", 0.0) < 0 and row[f"{metric}_seed_max"] < 0


def compounding_spotted(row: dict, n_seeds: int) -> bool:
    """C - A below 0 on both metrics, and all three seeds below 0 on Page CER."""
    return (n_seeds == len(SEEDS) and better(row, "page_cer") and better(row, "textedit")
            and row["page_cer_seed_max"] < 0)


# --------------------------------------------------------------------------- main


def fmt(row: dict, metric: str, interval=True) -> str:
    if row is None:
        return "n/a"
    s = f"{row[f'{metric}_diff']:+.4f}"
    if interval and f"{metric}_lo" in row:
        s += f" [{row[f'{metric}_lo']:+.4f}, {row[f'{metric}_hi']:+.4f}]"
    s += f" {{{row[f'{metric}_seed_min']:+.4f}, {row[f'{metric}_seed_max']:+.4f}}}"
    if interval and f"{metric}_lo" in row and established_better(row, metric):
        s += " *"
    return s


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("candidate")
    parser.add_argument("incumbent")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, help="default: all three")
    parser.add_argument("--design", default="full", choices=sorted(agg.DESIGNS))
    parser.add_argument("--out")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--allow-partial", action="store_true", help="inspection only: missing folds are skipped")
    args = parser.parse_args(argv)
    cand_root, inc_root = Path(args.candidate).resolve(), Path(args.incumbent).resolve()
    seeds = sorted(args.seeds or SEEDS)
    stage = "screen" if seeds == [1111] else ("confirm" if seeds == list(SEEDS) else "partial")
    out = Path(args.out) if args.out else cand_root / (f"_compare_vs_{inc_root.name}" + ("_s1111" if stage == "screen" else ""))
    out.mkdir(parents=True, exist_ok=True)

    stores, missing = {}, {}
    stores[CAND], missing[CAND] = load_root(cand_root, seeds, args.design, args.allow_partial)
    stores[INC], missing[INC] = load_root(inc_root, seeds, args.design, args.allow_partial)
    agg.NONE_AT_DEPTH = all(any(agg.method_id("pred", "none", 1) in per for per in s.values()) for s in stores.values())
    arms = agg.DESIGNS[args.design][0]
    # same folds and test pages: the CGO slots of the two roots must coincide
    for (m, s), per in stores[CAND].items():
        mine = set(per.get(agg.method_id("pred", "CGO", 3), {}))
        theirs = set(stores[INC].get((m, s), {}).get(agg.method_id("pred", "CGO", 3), {}))
        if mine != theirs and not args.allow_partial:
            sys.exit(f"{m} seed {s}: the two roots score different test slots ({len(mine)} vs {len(theirs)})")
    manuscripts = [m for m in agg.MANUSCRIPTS if any(k[0] == m for k in stores[CAND])]
    groups = [(m, [m]) for m in manuscripts] + [("POOLED", manuscripts)]

    delta_rows, decision_rows, comp_rows = [], [], []
    cgo = {}
    for group, ms_list in groups:
        eng = Engine(stores, ms_list, seeds, args.resamples)
        for arm, cells in arms.items():
            for cell in cells:
                for depth in (((0, 1, 2, 3) if agg.NONE_AT_DEPTH else (0,)) if cell == "none" else agg.DEPTHS):
                    spec = f"{arm}:{cell}"
                    row = eng.contrast([(1, CAND, spec)], [(1, INC, spec)], depth, f"cmp:{group}:{depth}:{spec}",
                                       bootstrap=False)
                    if row:
                        c, i = eng.cell_metrics(CAND, spec, depth), eng.cell_metrics(INC, spec, depth)
                        delta_rows.append({"group": group, "arm": arm, "cell": cell, "depth": depth,
                                           "cand_page_cer": c[0], "inc_page_cer": i[0],
                                           "cand_textedit": c[1], "inc_textedit": i[1], **row})
        for depth in agg.DEPTHS:
            row = eng.contrast([(1, CAND, "pred:CGO")], [(1, INC, "pred:CGO")], depth, f"cmp:{group}:{depth}:CGO")
            c, i = eng.cell_metrics(CAND, "pred:CGO", depth), eng.cell_metrics(INC, "pred:CGO", depth)
            row = {"group": group, "depth": depth, "cand_page_cer": c[0], "cand_textedit": c[1],
                   "inc_page_cer": i[0], "inc_textedit": i[1], **row}
            decision_rows.append(row)
            cgo[(group, depth)] = row
            for label, left, right in COMPOUNDING:
                for which, lt, rt in (
                        ("candidate", [(c_, CAND, s_) for c_, s_ in left], [(c_, CAND, s_) for c_, s_ in right]),
                        ("incumbent", [(c_, INC, s_) for c_, s_ in left], [(c_, INC, s_) for c_, s_ in right]),
                        # change: candidate (left - right) - incumbent (left - right)
                        ("change", [(c_, CAND, s_) for c_, s_ in left] + [(-c_, CAND, s_) for c_, s_ in right],
                         [(c_, INC, s_) for c_, s_ in left] + [(-c_, INC, s_) for c_, s_ in right])):
                    r = eng.contrast(lt, rt, depth, f"cmp:{group}:{depth}:{label}:{which}")
                    if r:
                        comp_rows.append({"group": group, "depth": depth, "row": label, "which": which, **r})

    # verdicts (depth 3, the runbook's rules)
    pooled = cgo[("POOLED", 3)]
    both_better = better(pooled, "page_cer") and better(pooled, "textedit")
    c_minus_a = {r["group"]: r for r in comp_rows if r["row"] == C_MINUS_A and r["which"] == "candidate" and r["depth"] == 3}
    spotted = {g: compounding_spotted(r, len(seeds)) for g, r in c_minus_a.items()}
    untuned = [r for r in delta_rows if r["cell"] == "none"]
    recipes = {"candidate": root_recipes(cand_root), "incumbent": root_recipes(inc_root)}
    verdict = {
        "stage": stage, "seeds": seeds, "candidate": str(cand_root), "incumbent": str(inc_root), "recipes": recipes,
        "missing_folds": missing,
        "delta_cgo_pooled_d3": {"page_cer": pooled["page_cer_diff"], "textedit": pooled["textedit_diff"]},
        "screen_pass": both_better if stage == "screen" else None,
        "winner": both_better if stage == "confirm" else None,
        "established_better": {m: established_better(pooled, m) for m in ("page_cer", "textedit")},
        "best_winner_score": (pooled["cand_page_cer"] + pooled["cand_textedit"]) / 2,
        "compounding_spotted": spotted if stage == "confirm" else "not read at the screen (one seed)",
        "compounding_established": {g: {m: established_better(r, m) for m in ("page_cer", "textedit")}
                                    for g, r in c_minus_a.items()} if stage == "confirm" else None,
        "compounding_carrier": any(spotted.get(g) for g in WATCHED) if stage == "confirm" else None,
        "controls_max_abs_delta_untuned": max((max(abs(r["page_cer_diff"]), abs(r["textedit_diff"])) for r in untuned),
                                              default=None),
        "crop_overrides_differ": recipes["candidate"].get("crop_overrides") != recipes["incumbent"].get("crop_overrides"),
    }
    if missing[CAND] or missing[INC]:  # --allow-partial dropped folds: no verdict (harness audit 2026-11-16)
        verdict.update({"screen_pass": None, "winner": None, "compounding_spotted": "withheld (partial)",
                        "compounding_carrier": None, "partial": True})
        stage = "partial"

    for name, rows in (("delta_cells.csv", delta_rows), ("decision.csv", decision_rows), ("compounding.csv", comp_rows)):
        fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        with (out / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    (out / "compare.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")

    lines = [f"# {cand_root.name} vs {inc_root.name} ({stage}, seeds {seeds})", "",
             "Negative = candidate better. `diff [95% pages] {seed min, max}`; * = established better.", "",
             "## Verdict", ""]
    if stage == "screen":
        lines.append(f"- **Screen {'PASS' if both_better else 'FAIL'}**: Δ CGO pooled d3 "
                     f"{pooled['page_cer_diff']:+.4f} / {pooled['textedit_diff']:+.4f} (both must be < 0).")
    elif stage == "confirm":
        lines.append(f"- **{'WINNER' if both_better else 'Not a winner'}**: Δ CGO pooled d3 "
                     f"{pooled['page_cer_diff']:+.4f} / {pooled['textedit_diff']:+.4f}; established better: "
                     f"{verdict['established_better']}; best-winner score {verdict['best_winner_score']:.4f}.")
        lines.append(f"- **Compounding spotted** (C - A < 0 on both metrics, all seeds < 0 on Page CER): "
                     f"{[g for g, v in spotted.items() if v] or 'nowhere'}; carrier: {verdict['compounding_carrier']}.")
    else:
        lines.append("- Partial seed set: no verdict.")
    lines.append(f"- Controls: largest |Δ| of an untuned cell {verdict['controls_max_abs_delta_untuned']:.5f}"
                 + (" (crop overrides differ, so untuned cells may move)" if verdict["crop_overrides_differ"] else
                    " (must be 0 unless the candidate changes cropping)"))
    lines += ["", f"Recipes: candidate `{json.dumps(recipes['candidate'])}`", "",
              f"incumbent `{json.dumps(recipes['incumbent'])}`", "",
              "## a. Decision: candidate CGO - incumbent CGO", "",
              "| group | depth | candidate CGO | incumbent CGO | Δ Page CER | Δ TextEdit |", "| --- | --- | --- | --- | --- | --- |"]
    for r in decision_rows:
        lines.append(f"| {r['group']} | {r['depth']} | {r['cand_page_cer']:.4f} / {r['cand_textedit']:.4f} | "
                     f"{r['inc_page_cer']:.4f} / {r['inc_textedit']:.4f} | {fmt(r, 'page_cer')} | {fmt(r, 'textedit')} |")
    lines += ["", "## c. Compounding (depth 3; circular and dense first)", "",
              "| group | row | candidate | incumbent | change |", "| --- | --- | --- | --- | --- |"]
    order = [g for g in WATCHED if g in manuscripts] + ["POOLED"] + [g for g in manuscripts if g not in WATCHED]
    by = {(r["group"], r["depth"], r["row"], r["which"]): r for r in comp_rows}
    for g in order:
        for label, *_ in COMPOUNDING:
            cells = [by.get((g, 3, label, w)) for w in ("candidate", "incumbent", "change")]
            lines.append(f"| {g} | {label} | " + " | ".join(
                "n/a" if c is None else f"{fmt(c, 'page_cer')} / {fmt(c, 'textedit')}" for c in cells) + " |")
    lines += ["", "CRAFT gain with C's training by depth (Page CER, candidate / incumbent):", ""]
    for g in order:
        vals = [(by.get((g, d, COMPOUNDING[0][0], "candidate")), by.get((g, d, COMPOUNDING[0][0], "incumbent")))
                for d in agg.DEPTHS]
        lines.append(f"- {g}: " + ", ".join(f"d{d} {c['page_cer_diff']:+.4f} / {i['page_cer_diff']:+.4f}"
                                            for d, (c, i) in zip(agg.DEPTHS, vals) if c and i))
    lines += ["", "## Every cell, depth 3: candidate - incumbent (point {seed range}); controls are read here", "",
              "| group | arm | cell | Δ Page CER | Δ TextEdit |", "| --- | --- | --- | --- | --- |"]
    for r in delta_rows:
        if r["depth"] == 3:
            lines.append(f"| {r['group']} | {r['arm']} | {r['cell']} | {fmt(r, 'page_cer', False)} | {fmt(r, 'textedit', False)} |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()

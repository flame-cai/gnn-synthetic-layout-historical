"""Collect the October 2026 run into a frozen results bundle (Stage 2).

Specification: experiments/downstream_ocr/OCTOBER_2026_RUN.md, "Results archive".

Reads the kept run outputs (Stage 1) and writes, under
experiments/downstream_ocr/results/oct2026/:

  figure1_finetuning_by_layout.{json,csv}  Experiment A: four conditions x depths 0-3,
                                           plus every VLM level, per manuscript
  figure2_extended_dvadasha.{json,csv}     Experiment B: the same, depths 0-24
  table1_vlm_results.{json,csv}            every VLM, per manuscript and pooled
                                           (Easy, Hard, All), on Experiment A's slots
  best_vlm.json                            the chosen VLM per manuscript and experiment,
                                           with every candidate's numbers
  checks.json                              checks 1-6 of the specification
  manifest.json                            source path and SHA-256 of every file read

Per-manuscript values and intervals are copied from each run's own
report/summary_metrics.json. Only the pooled Table 1 rows are computed here, from the
same per-page records with the harness's own cluster bootstrap. The renderers
(make_figures.py / make_ablation_tables.py --run-set oct2026) read only this bundle.

Usage:
  python experiments/downstream_ocr/scripts/collect_oct2026_results.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from experiments.downstream_ocr.reporting import (  # noqa: E402
    BOOTSTRAP_CONFIDENCE_LEVEL,
    BOOTSTRAP_METRICS,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    _bootstrap_micro_metric,
)

LOGS = REPO / "app" / "tests" / "logs"
DEFAULT_OUTPUT = REPO / "experiments" / "downstream_ocr" / "results" / "oct2026"

# Fixed in the specification before any result ("Layout groups").
LAYOUT_GROUPS = {
    "easy": ("dvadasha_mahavakyartha_vicara", "moderate_layout", "mahavakyartha"),
    "hard": ("dense_layout", "circular_layout"),
}
MANUSCRIPT_GROUP = {m: group for group, ms in LAYOUT_GROUPS.items() for m in ms}
EXPERIMENT_B_MANUSCRIPT = "dvadasha_mahavakyartha_vicara"

EXPERIMENTS = {
    "A": {
        "runs": {
            "joint": "oct2026_joint_5fold",
            "gnn_only": "oct2026_gnn_only_5fold",
            "ocr_only": "oct2026_ocr_only_5fold",
        },
        "manuscripts": tuple(m for ms in LAYOUT_GROUPS.values() for m in ms),
        "depths": (0, 1, 2, 3),
        # one manuscript per run root: <root>/<manuscript>/...
        "per_manuscript_dirs": True,
    },
    "B": {
        "runs": {
            "joint": "oct2026_ext24_joint_5fold",
            "gnn_only": "oct2026_ext24_gnn_only_5fold",
            "ocr_only": "oct2026_ext24_ocr_only_5fold",
        },
        "manuscripts": (EXPERIMENT_B_MANUSCRIPT,),
        "depths": (0, 1, 2, 3, 4, 8, 16, 24),
        # a single --manuscript-root writes straight into the root
        "per_manuscript_dirs": False,
    },
}

# VLM methods in display order; any that has no metrics yet (OpenAI is deferred, Gemini
# may be blocked) is simply absent from the bundle.
VLM_METHODS = ("gemini_e2e", "openai_e2e", "claude_e2e", "sarvam_e2e")
VLM_LABELS = {
    "gemini_e2e": "Gemini",
    "openai_e2e": "ChatGPT",
    "claude_e2e": "Claude",
    "sarvam_e2e": "Sarvam Vision",
}
# Page CER of these is computed from emitted line order (Sarvam Page CER note).
OUTPUT_ORDER_PAGE_CER = {"sarvam_e2e"}

# condition -> (run, method id at depth N); depth 0 always comes from the joint run
# (specification, "How the requested conditions map onto runs and methods").
CONDITIONS = {
    "gnn_only": ("gnn_only", "annotation_tool_pred_layout_ft_{n}"),
    "ocr_only": ("ocr_only", "annotation_tool_pred_layout_ft_{n}"),
    "joint": ("joint", "annotation_tool_pred_layout_ft_{n}"),
    "ocr_only_gt_layout": ("ocr_only", "annotation_tool_gt_layout_ft_{n}"),
}
DEPTH0_METHOD = {
    "gnn_only": "annotation_tool_e2e",
    "ocr_only": "annotation_tool_e2e",
    "joint": "annotation_tool_e2e",
    "ocr_only_gt_layout": "annotation_tool_gt_layout",
}

# A recipe set is one OCR fine-tuning recipe's runs. current_recipe is the October run
# as specified (results/oct2026/, committed). improved_recipe_1 repeats only the joint
# runs with the improved OCR recipe (OCTOBER_2026_RUN.md, "Improved recipe"): its two
# curves are the joint run's predicted-layout and human-layout columns; the VLM rows are
# the current-recipe joint roots' (recipe-independent, same folds, checked below); and
# Moderate Layout moves to the Hard group (user decision, 2026-10-26).
PAPER_LAYOUT_GROUPS = {
    "easy": ("dvadasha_mahavakyartha_vicara", "mahavakyartha"),
    "hard": ("moderate_layout", "dense_layout", "circular_layout"),
}
RECIPE_SETS = {
    "current_recipe": {
        "output": DEFAULT_OUTPUT,
        "layout_groups": LAYOUT_GROUPS,
        "experiments": EXPERIMENTS,
        "conditions": CONDITIONS,
        "vlm_runs": {"A": "oct2026_joint_5fold", "B": "oct2026_ext24_joint_5fold"},
    },
    "improved_recipe_1": {
        "output": REPO / "experiments" / "downstream_ocr" / "results" / "oct2026_improved_recipe_1",
        "layout_groups": PAPER_LAYOUT_GROUPS,
        "experiments": {
            "A": {**EXPERIMENTS["A"], "runs": {"joint": "oct2026_improved_recipe_1_joint_5fold"},
                  "manuscripts": tuple(m for ms in PAPER_LAYOUT_GROUPS.values() for m in ms)},
            "B": {**EXPERIMENTS["B"], "runs": {"joint": "oct2026_improved_recipe_1_ext24_joint_5fold"}},
        },
        "conditions": {
            "joint": ("joint", "annotation_tool_pred_layout_ft_{n}"),
            "gt_layout": ("joint", "annotation_tool_gt_layout_ft_{n}"),
        },
        "vlm_runs": {"A": "oct2026_joint_5fold", "B": "oct2026_ext24_joint_5fold"},
    },
}
# Each later recipe repeats improved_recipe_1's set-up with its own joint runs.
for _n in (2, 3, 4, 5, 6):
    _name = f"improved_recipe_{_n}"
    RECIPE_SETS[_name] = {
        **RECIPE_SETS["improved_recipe_1"],
        "output": REPO / "experiments" / "downstream_ocr" / "results" / f"oct2026_{_name}",
        "experiments": {
            "A": {**RECIPE_SETS["improved_recipe_1"]["experiments"]["A"], "runs": {"joint": f"oct2026_{_name}_joint_5fold"}},
            "B": {**RECIPE_SETS["improved_recipe_1"]["experiments"]["B"], "runs": {"joint": f"oct2026_{_name}_ext24_joint_5fold"}},
        },
    }
DEPTH0_METHOD["gt_layout"] = "annotation_tool_gt_layout"
VLM_RUNS = RECIPE_SETS["current_recipe"]["vlm_runs"]


def _vlm_run_label(experiment: str) -> str:
    """'joint' when the VLM rows live in the experiment's own joint root (current_recipe)."""
    same = VLM_RUNS[experiment] == EXPERIMENTS[experiment]["runs"]["joint"]
    return "joint" if same else "current_recipe_joint"


def use_recipe_set(name: str) -> dict:
    """Point the module-level tables at one recipe set's runs and grouping."""
    global LAYOUT_GROUPS, MANUSCRIPT_GROUP, EXPERIMENTS, CONDITIONS, VLM_RUNS
    chosen = RECIPE_SETS[name]
    LAYOUT_GROUPS = chosen["layout_groups"]
    MANUSCRIPT_GROUP = {m: group for group, ms in LAYOUT_GROUPS.items() for m in ms}
    EXPERIMENTS = chosen["experiments"]
    CONDITIONS = chosen["conditions"]
    VLM_RUNS = chosen["vlm_runs"]
    return chosen

INTERVAL_METRICS = tuple(BOOTSTRAP_METRICS)  # micro_page_cer, textedit, relaxed textedit
LAYOUT_METRICS = ("pixel_f1", "object_g_f1_50", "object_g_f1_75")
# Check 1: the specification says July agreed "to within about 2e-4" Page CER; July's
# largest spread was 2.38e-4 (circular_layout, annotation_tool_gt_layout).
FROZEN_ROW_TOLERANCE = 3e-4
SELECTION_METRIC = "textedit_all_page_avg"
TIEBREAK_METRIC = "micro_page_cer"


class Sources:
    """Every file read, hashed once, for manifest.json."""

    def __init__(self) -> None:
        self.files: dict[str, str] = {}

    def read_text(self, path: Path) -> str:
        data = path.read_bytes()
        self.files[_rel(path)] = hashlib.sha256(data).hexdigest()
        return data.decode("utf-8")

    def json(self, path: Path):
        return json.loads(self.read_text(path))

    def csv(self, path: Path) -> list[dict]:
        return list(csv.DictReader(self.read_text(path).splitlines()))


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def _float(value):
    if value in (None, ""):
        return None
    return float(value)


class RunTree:
    """One run root, for one manuscript."""

    def __init__(self, root: Path, manuscript_id: str, per_manuscript_dirs: bool, sources: Sources):
        self.root = root / manuscript_id if per_manuscript_dirs else root
        self.manuscript_id = manuscript_id
        self.sources = sources
        self._summary = None

    def exists(self) -> bool:
        return (self.root / "report" / "summary_metrics.json").exists()

    def summary(self) -> dict:
        if self._summary is None:
            rows = self.sources.json(self.root / "report" / "summary_metrics.json")
            self._summary = {row["method_id"]: row for row in rows}
            for row in rows:
                if row["manuscript_id"] != self.manuscript_id:
                    raise ValueError(f"{self.root}: summary row for {row['manuscript_id']}")
        return self._summary

    def has(self, method_id: str) -> bool:
        return method_id in self.summary()

    def per_page(self, method_id: str) -> list[dict]:
        return self.sources.csv(self.root / "metrics" / method_id / "per_page.csv")

    def folds(self) -> dict:
        return self.sources.json(self.root / "folds.json")


def _metric_rows(tree: RunTree, method_id: str, base: dict) -> list[dict]:
    """One row per metric for one method on one manuscript, from the run's own report."""
    summary = tree.summary()[method_id]
    per_page = tree.per_page(method_id)
    failed = sorted(
        {row["page_id"] for row in per_page if row["status"] != "success"},
        key=str,
    )
    common = {
        **base,
        "method_id": method_id,
        "slot_count": int(summary["page_count"]),
        "failed_slot_count": sum(row["status"] != "success" for row in per_page),
        "failed_page_ids": failed,
        "source": _rel(tree.root / "report" / "summary_metrics.json"),
    }
    if len(per_page) != common["slot_count"]:
        raise ValueError(f"{tree.root}/{method_id}: {len(per_page)} per-page rows, summary says {common['slot_count']}")
    rows = []
    for metric in INTERVAL_METRICS:
        value = _float(summary[metric])
        # the summary value must be what the per-page records give; a mismatch means
        # the report and the metrics on disk are from different runs
        numerator, denominator, _ = BOOTSTRAP_METRICS[metric]
        num = sum(float(r[numerator]) for r in per_page if r.get(numerator) not in (None, ""))
        den = sum(float(r[denominator]) for r in per_page if r.get(denominator) not in (None, ""))
        if value is not None and den and abs(num / den - value) > 1e-9:
            raise ValueError(f"{tree.root}/{method_id}/{metric}: summary {value} != per-page {num / den}")
        rows.append(
            {
                **common,
                "metric": metric,
                "value": value,
                "ci_lower": _float(summary.get(f"{metric}_ci_lower")),
                "ci_upper": _float(summary.get(f"{metric}_ci_upper")),
                "unique_page_count": int(summary.get(f"{metric}_bootstrap_unique_pages") or 0),
            }
        )
    for metric in LAYOUT_METRICS:
        rows.append(
            {
                **common,
                "metric": metric,
                "value": _float(summary.get(metric)),
                "ci_lower": None,
                "ci_upper": None,
                "unique_page_count": None,
            }
        )
    return rows


def collect_experiment(name: str, logs: Path, sources: Sources, *, allow_missing: bool) -> tuple[list[dict], dict]:
    spec = EXPERIMENTS[name]
    rows, trees = [], {}
    for manuscript_id in spec["manuscripts"]:
        trees[manuscript_id] = {
            run: RunTree(logs / root, manuscript_id, spec["per_manuscript_dirs"], sources)
            for run, root in spec["runs"].items()
        }
        missing = [run for run, tree in trees[manuscript_id].items() if not tree.exists()]
        if missing:
            if not allow_missing:
                raise FileNotFoundError(f"Experiment {name}, {manuscript_id}: no report for {missing}")
            print(f"skipping Experiment {name} {manuscript_id}: no report for {missing}")
            del trees[manuscript_id]
            continue
        run_trees = trees[manuscript_id]
        run_trees["vlm"] = RunTree(logs / VLM_RUNS[name], manuscript_id, spec["per_manuscript_dirs"], sources)
        if run_trees["vlm"].root != run_trees["joint"].root:
            # the VLM rows are only comparable if they were scored on the very same folds
            if run_trees["vlm"].folds()["folds"] != run_trees["joint"].folds()["folds"]:
                raise ValueError(f"{manuscript_id}: VLM run {VLM_RUNS[name]} has different folds from {spec['runs']['joint']}")
        group = MANUSCRIPT_GROUP[manuscript_id]
        for condition, (run, pattern) in CONDITIONS.items():
            for depth in spec["depths"]:
                source_run, method_id = (
                    ("joint", DEPTH0_METHOD[condition]) if depth == 0 else (run, pattern.format(n=depth))
                )
                base = {
                    "experiment": name,
                    "layout_group": group,
                    "manuscript_id": manuscript_id,
                    "series": condition,
                    "series_kind": "curve",
                    "depth": depth,
                    "run": source_run,
                    "run_root": spec["runs"][source_run],
                }
                rows += _metric_rows(run_trees[source_run], method_id, base)
        for method_id in VLM_METHODS:
            if not run_trees["vlm"].has(method_id):
                continue
            base = {
                "experiment": name,
                "layout_group": group,
                "manuscript_id": manuscript_id,
                "series": method_id,
                "series_kind": "vlm_level",
                "depth": None,
                "run": _vlm_run_label(name),
                "run_root": VLM_RUNS[name],
            }
            rows += _metric_rows(run_trees["vlm"], method_id, base)
    return rows, trees


def _lookup(rows: list[dict]) -> dict:
    return {(r["manuscript_id"], r["series"], r["depth"], r["metric"]): r for r in rows}


def best_vlm(rows: list[dict], experiment: str) -> dict:
    """Lowest TextEdit over the experiment's slots, failed pages as empty; ties to Page CER."""
    lookup = _lookup(rows)
    out = {}
    for manuscript_id in sorted({r["manuscript_id"] for r in rows}):
        candidates = {
            method_id: {
                "label": VLM_LABELS[method_id],
                SELECTION_METRIC: lookup[(manuscript_id, method_id, None, SELECTION_METRIC)]["value"],
                TIEBREAK_METRIC: lookup[(manuscript_id, method_id, None, TIEBREAK_METRIC)]["value"],
                "page_cer_from_output_order": method_id in OUTPUT_ORDER_PAGE_CER,
                "failed_slot_count": lookup[(manuscript_id, method_id, None, SELECTION_METRIC)]["failed_slot_count"],
            }
            for method_id in VLM_METHODS
            if (manuscript_id, method_id, None, SELECTION_METRIC) in lookup
        }
        if not candidates:
            continue
        chosen = min(
            candidates,
            key=lambda m: (candidates[m][SELECTION_METRIC], candidates[m][TIEBREAK_METRIC], VLM_METHODS.index(m)),
        )
        out[manuscript_id] = {
            "experiment": experiment,
            "chosen": chosen,
            "chosen_label": VLM_LABELS[chosen],
            "rule": f"lowest {SELECTION_METRIC} over all test-page slots (failed pages scored as empty output); ties to lower {TIEBREAK_METRIC}",
            "candidates": candidates,
        }
    return out


def table1_rows(rows_a: list[dict], trees_a: dict) -> list[dict]:
    """Every VLM per manuscript, then pooled Easy, Hard and All, on Experiment A's slots."""
    out = [
        {**row, "pool": row["manuscript_id"]}
        for row in rows_a
        if row["series_kind"] == "vlm_level" and row["metric"] in INTERVAL_METRICS
    ]
    pools = {
        "pooled_easy": LAYOUT_GROUPS["easy"],
        "pooled_hard": LAYOUT_GROUPS["hard"],
        "pooled_all": LAYOUT_GROUPS["easy"] + LAYOUT_GROUPS["hard"],
    }
    for method_id in VLM_METHODS:
        for pool, manuscripts in pools.items():
            present = [m for m in manuscripts if m in trees_a and trees_a[m]["vlm"].has(method_id)]
            if len(present) != len(manuscripts):
                continue  # a pooled row needs every manuscript of its pool
            per_page = [row for m in present for row in trees_a[m]["vlm"].per_page(method_id)]
            for metric in INTERVAL_METRICS:
                numerator, denominator, _ = BOOTSTRAP_METRICS[metric]
                result = _bootstrap_micro_metric(
                    per_page,
                    numerator_key=numerator,
                    denominator_key=denominator,
                    seed_label=f"oct2026:{pool}:{method_id}:{metric}",
                )
                out.append(
                    {
                        "experiment": "A",
                        "layout_group": pool.removeprefix("pooled_"),
                        "manuscript_id": None,
                        "pool": pool,
                        "pooled_manuscripts": list(present),
                        "series": method_id,
                        "series_kind": "vlm_level",
                        "depth": None,
                        "run": _vlm_run_label("A"),
                        "run_root": VLM_RUNS["A"],
                        "method_id": method_id,
                        "metric": metric,
                        "value": result["estimate"],
                        "ci_lower": result["ci_lower"],
                        "ci_upper": result["ci_upper"],
                        "unique_page_count": result["unique_page_count"],
                        "slot_count": len(per_page),
                        "failed_slot_count": sum(r["status"] != "success" for r in per_page),
                        "failed_page_ids": sorted(
                            {f"{r['manuscript_id']}/{r['page_id']}" for r in per_page if r["status"] != "success"}
                        ),
                        "source": "computed by collect_oct2026_results.py from the per-page records",
                    }
                )
    return out


def run_checks(name: str, trees: dict) -> dict:
    """Checks 1-4 of the specification, within one experiment; numbers, not verdicts only."""
    spec = EXPERIMENTS[name]
    fine_depths = [d for d in spec["depths"] if d > 0]

    def value(tree, method_id, metric="micro_page_cer"):
        return _float(tree.summary()[method_id][metric])

    out = {"1_frozen_rows_agree_across_runs": [], "2_gnn_only_gt_column_flat": [],
           "3_ocr_only_pred_layout_metrics_flat": [], "4_finetuned_ocr_rows_agree_across_runs": []}
    for manuscript_id, runs in trees.items():
        # check 1 compares every distinct run root: for improved_recipe_1 that is the
        # improved joint run against the current-recipe joint run (the "vlm" root)
        distinct = {run: tree for run, tree in runs.items() if run != "vlm" or tree.root != runs["joint"].root}
        for method_id in ("annotation_tool_e2e", "annotation_tool_gt_layout"):
            values = {run: value(tree, method_id) for run, tree in distinct.items()}
            spread = max(values.values()) - min(values.values())
            out["1_frozen_rows_agree_across_runs"].append(
                {"manuscript_id": manuscript_id, "method_id": method_id, "page_cer_by_run": values,
                 "spread": spread, "tolerance": FROZEN_ROW_TOLERANCE, "ok": spread <= FROZEN_ROW_TOLERANCE}
            )
        if "gnn_only" not in runs:
            continue  # checks 2-4 need the single-model ablation runs
        gnn = runs["gnn_only"]
        base = value(gnn, "annotation_tool_gt_layout")
        diffs = {d: value(gnn, f"annotation_tool_gt_layout_ft_{d}") - base for d in fine_depths}
        out["2_gnn_only_gt_column_flat"].append(
            {"manuscript_id": manuscript_id, "page_cer_minus_depth0": diffs,
             "ok": max(abs(v) for v in diffs.values()) <= FROZEN_ROW_TOLERANCE}
        )
        ocr = runs["ocr_only"]
        for metric in LAYOUT_METRICS:
            base = value(ocr, "annotation_tool_e2e", metric)
            diffs = {d: value(ocr, f"annotation_tool_pred_layout_ft_{d}", metric) - base for d in fine_depths}
            out["3_ocr_only_pred_layout_metrics_flat"].append(
                {"manuscript_id": manuscript_id, "metric": metric, "minus_e2e": diffs,
                 "ok": max(abs(v) for v in diffs.values()) <= 1e-9}
            )
        diffs = {
            d: value(runs["joint"], f"annotation_tool_gt_layout_ft_{d}") - value(ocr, f"annotation_tool_gt_layout_ft_{d}")
            for d in fine_depths
        }
        out["4_finetuned_ocr_rows_agree_across_runs"].append(
            {"manuscript_id": manuscript_id, "joint_minus_ocr_only_gt_layout_page_cer": diffs,
             "max_abs": max(abs(v) for v in diffs.values()),
             "ok": max(abs(v) for v in diffs.values()) <= 0.005}
        )
    return out


def vlm_completeness(cache_root: Path, sources: Sources, manuscripts: tuple[str, ...]) -> list[dict]:
    """Check 5: a terminal record for every page, and the failures with their reasons."""
    out = []
    for manuscript_id in manuscripts:
        for method_id in VLM_METHODS:
            pages_dir = cache_root / manuscript_id / method_id / "pages"
            if not pages_dir.exists():
                continue
            results = [sources.json(p) for p in sorted(pages_dir.glob("*/result.json"))]
            out.append(
                {
                    "manuscript_id": manuscript_id,
                    "method_id": method_id,
                    "page_count": len(results),
                    "success_count": sum(r["status"] == "success" for r in results),
                    "failures": [
                        {"page_id": r["page_id"], "status": r["status"], "error": r.get("error"),
                         "attempt_statuses": [a.get("status") for a in r.get("attempts", [])]}
                        for r in results
                        if r["status"] != "success"
                    ],
                }
            )
    return out


JULY_RUNS = {
    "joint": "ft_joint_gnn_ocr_5fold_no_deleted_nodes",
    "gnn_only": "ft_gnn_only_5fold_no_deleted_nodes",
    "ocr_only": "ft_ocr_only_5fold",
}
JULY_IDS = {"moderate_layout": "yajn", "dense_layout": "dense", "circular_layout": "circle_new"}


def july_regression(trees_a: dict, logs: Path, sources: Sources) -> list[dict]:
    """Check 6: October minus July, per run, manuscript, method; Page CER and TextEdit."""
    out = []
    for manuscript_id, july_id in JULY_IDS.items():
        if manuscript_id not in trees_a:
            continue
        for run, july_root in JULY_RUNS.items():
            path = logs / july_root / july_id / "report" / "summary_metrics.json"
            july = {row["method_id"]: row for row in sources.json(path)}
            october = trees_a[manuscript_id][run].summary()
            for method_id in sorted(set(july) & set(october)):
                if not method_id.startswith("annotation_tool_"):
                    continue
                out.append(
                    {
                        "run": run,
                        "manuscript_id": manuscript_id,
                        "method_id": method_id,
                        **{
                            f"{metric}_october_minus_july": _float(october[method_id][metric]) - _float(july[method_id][metric])
                            for metric in ("micro_page_cer", "textedit_all_page_avg")
                        },
                    }
                )
    return out


CSV_FIELDS = [
    "experiment", "layout_group", "manuscript_id", "pool", "series", "series_kind", "depth",
    "metric", "value", "ci_lower", "ci_upper", "slot_count", "unique_page_count",
    "failed_slot_count", "failed_page_ids", "run", "run_root", "method_id", "source",
]


def write_rows(output: Path, stem: str, rows: list[dict], description: str) -> None:
    payload = {
        "description": description,
        "interval": {
            "confidence_level": BOOTSTRAP_CONFIDENCE_LEVEL,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "cluster_unit": "manuscript_id+page_id",
        },
        "rows": rows,
    }
    (output / f"{stem}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (output / f"{stem}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "failed_page_ids": " ".join(row.get("failed_page_ids") or [])})


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logs-root", default=str(LOGS))
    parser.add_argument("--vlm-cache", default=str(LOGS / "oct2026_vlm_cache"))
    parser.add_argument("--recipe", choices=sorted(RECIPE_SETS), default="current_recipe",
                        help="Which recipe's runs to collect (default: current_recipe, the October run as specified).")
    parser.add_argument("--output-dir", help="Default: the recipe set's results directory.")
    parser.add_argument("--experiment", action="append", choices=sorted(EXPERIMENTS), dest="experiments",
                        help="Collect only this experiment (repeatable; default: both).")
    parser.add_argument("--allow-missing", action="store_true",
                        help="Skip manuscripts whose runs have no report yet (development only).")
    args = parser.parse_args()

    logs = Path(args.logs_root)
    chosen = use_recipe_set(args.recipe)
    output = Path(args.output_dir) if args.output_dir else chosen["output"]
    output.mkdir(parents=True, exist_ok=True)
    sources = Sources()
    experiments = args.experiments or sorted(EXPERIMENTS)

    collected, checks, best = {}, {}, {}
    for name in experiments:
        rows, trees = collect_experiment(name, logs, sources, allow_missing=args.allow_missing)
        collected[name] = (rows, trees)
        checks[f"experiment_{name}"] = run_checks(name, trees)
        best[f"experiment_{name}"] = best_vlm(rows, name)

    if "A" in collected:
        rows_a, trees_a = collected["A"]
        write_rows(output, "figure1_finetuning_by_layout", rows_a,
                   "Experiment A: four fine-tuning conditions at depths 0-3 and every VLM level, per manuscript.")
        write_rows(output, "table1_vlm_results", table1_rows(rows_a, trees_a),
                   "Every VLM on Experiment A's test-page slots, per manuscript and pooled (Easy, Hard, All); failed pages scored as empty output.")
        checks["5_vlm_cache_completeness"] = vlm_completeness(Path(args.vlm_cache), sources, EXPERIMENTS["A"]["manuscripts"])
        if args.recipe == "current_recipe":
            checks["6_july_regression"] = july_regression(trees_a, logs, sources)
    if "B" in collected:
        write_rows(output, "figure2_extended_dvadasha", collected["B"][0],
                   "Experiment B: four fine-tuning conditions at depths 0-24 and every VLM level, dvadasha_mahavakyartha_vicara.")

    (output / "best_vlm.json").write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")
    (output / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "collector": _rel(Path(__file__)),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "recipe": args.recipe,
        "layout_groups": {group: list(ms) for group, ms in LAYOUT_GROUPS.items()},
        "experiments": experiments,
        "allow_missing": args.allow_missing,
        "sources": dict(sorted(sources.files.items())),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for path in sorted(output.iterdir()):
        print(f"wrote {_rel(path)}")


if __name__ == "__main__":
    main()

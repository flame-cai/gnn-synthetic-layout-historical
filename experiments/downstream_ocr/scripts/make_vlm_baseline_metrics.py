"""Score the released Gemini predictions on the canonical folds.

The two Gemini baselines in `dataset_release/multi-modal-LLM-outputs/` were acquired once
per page, before any fold existed, so they carry no metrics of their own. This script runs
them through the same evaluator, the same ground truth and the same fold test sets that the
annotation-tool ablation runs use, and writes a metrics tree shaped like any other harness
run so `make_figures.py` can read aggregates rather than pasted numbers.

Each aggregate is annotated with the harness's 95% cluster bootstrap over unique pages
(`reporting._bootstrap_micro_metric`, 10,000 resamples, seed 42), so a Gemini level can be
drawn with the same kind of interval the fine-tuning tables already report.

Two methods:

  gemini_e2e     page image only; the model must find the lines and read them
  gemini_layout  page image plus the human ground-truth baselines drawn over it, so the
                 model only has to transcribe. Comparable to the harness's GT-layout
                 condition, not to the predicted-layout methods.

`gemini_layout` is not in the harness method registry (it was acquired through the
app-internal layout-grounded path, and its `gemini_gt_layout` slot is disabled), so its
MethodSpec is rebuilt here from the release manifest's provider block.

Two aggregates are written per method:

  aggregate                 every fold test-page slot. A page the API never returned is an
                            empty prediction scoring as a total miss, which is the harness
                            convention and keeps the page set identical to every other
                            method in the run.
  aggregate_returned_pages  the same records minus every page slot where *either* Gemini
                            method failed, so the two variants stay on one page set. This
                            separates the model from the run: on moderate_layout three of
                            fifteen pages were lost to API timeouts and errors.

Usage:
  python experiments/downstream_ocr/scripts/make_vlm_baseline_metrics.py \
      --output-root app/tests/logs/vlm_gemini_release_5fold
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# Unlike its siblings in this directory, this script imports the harness itself.
# `scripts/` is not a package, so run-as-a-file needs the repo root on the path.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.downstream_ocr.metrics import aggregate_page_records
from experiments.downstream_ocr.pagexml import PAGE_XML_2013_NAMESPACE
from experiments.downstream_ocr.runners import (
    REPO_ROOT,
    MethodSpec,
    _find_page_image,
    _write_csv,
    _write_json,
    evaluate_prediction_folder,
    method_by_id,
)
# Private, deliberately: the point is to run the *same* interval procedure the tables
# already report, not a second one that happens to agree most of the time.
from experiments.downstream_ocr.reporting import (
    BOOTSTRAP_CONFIDENCE_LEVEL,
    BOOTSTRAP_METRICS,
    BOOTSTRAP_RESAMPLES,
    _bootstrap_micro_metric,
)
from experiments.downstream_ocr.reproducibility import write_reproducibility_manifest
from experiments.downstream_ocr.splits import (
    ManuscriptPaths,
    default_manuscript_paths,
    discover_page_ids,
    load_folds_json,
)

RELEASE = Path("dataset_release/multi-modal-LLM-outputs")
RELEASE_FOLDS = Path("dataset_release/folds")
MANUSCRIPT_ROOT = Path("app/input_manuscripts")
# The folds are seed-42 derived and identical in all three ablation runs; the joint run is
# read as their shared origin so this tree cannot drift from the curves it is plotted with.
CANONICAL_RUN = Path("app/tests/logs/ft_joint_gnn_ocr_5fold_no_deleted_nodes")

# harness manuscript id (used by the reports and the figures) -> released directory name
MANUSCRIPTS = {
    "yajn": "moderate_layout",
    "dense": "dense_layout",
    "circle_new": "circular_layout",
}

GEMINI_LAYOUT = MethodSpec(
    method_id="gemini_layout",
    display_name="Gemini (Ground-Truth Layout)",
    uses_gt_layout=True,
    provider_id="gemini",
    model_id="gemini-3.5-flash",
    provides_layout=True,
    page_cer_uses_output_order=False,
)

REPORTED_KEYS = (
    "page_count",
    "valid_output_rate",
    "micro_page_cer",
    "micro_page_cer_ci_lower",
    "micro_page_cer_ci_upper",
    "textedit_all_page_avg",
    "textedit_all_page_avg_ci_lower",
    "textedit_all_page_avg_ci_upper",
    "devanagari_textedit_all_page_avg",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def methods() -> dict[str, MethodSpec]:
    return {"gemini_e2e": method_by_id("gemini_e2e"), "gemini_layout": GEMINI_LAYOUT}


def _page_grid(pagexml_path: Path) -> tuple[str | None, str | None, str | None]:
    page = ET.parse(pagexml_path).getroot().find(f"{{{PAGE_XML_2013_NAMESPACE}}}Page")
    if page is None:
        raise ValueError(f"{pagexml_path}: no Page element.")
    return page.get("imageFilename"), page.get("imageWidth"), page.get("imageHeight")


def check_release_contract(
    *,
    source: Path,
    method: MethodSpec,
    manifest: dict,
    paths: ManuscriptPaths,
    page_ids: tuple[str, ...],
) -> dict:
    """Refuse to score predictions that were not made about the pages we are scoring.

    Three invariants, in descending order of how badly a violation would poison the score:

    1. The page raster the model was sent must be byte-identical to the one the ground truth
       is defined on. Without this the baseline and the curves are about different pixels.
    2. A layout-grounded method must have consumed exactly the PAGE-XML it is scored against,
       because those baselines *are* its input.
    3. Every prediction must sit on the ground truth's pixel grid, so no rescaling is implied.

    The end-to-end method's `pagexml_sha256` is only the digest of the template the adapter
    read image dimensions from, not model input, so a later revision of the transcriptions is
    recorded rather than fatal -- the same allowance the harness spells `--allow-vlm-pagexml-drift`.
    Invariant 3 is what actually protects the geometry in that case.
    """
    if sorted(manifest["page_ids"]) != sorted(page_ids):
        raise ValueError(f"{source}: manifest page set does not match the manuscript.")
    provider = manifest["provider"]
    if provider["method_id"] != method.method_id or provider["model_id"] != method.model_id:
        raise ValueError(f"{source}: manifest provider does not match {method.method_id}.")

    pagexml_matched, pagexml_drifted = 0, []
    for page_id in page_ids:
        request = json.loads((source / "pages" / page_id / "request.json").read_text())
        gt_xml = paths.pagexml_dir / f"{page_id}.xml"

        image_path = _find_page_image(page_id, (paths.images_dir,))
        if request["image_sha256"] != _sha256(image_path):
            raise ValueError(
                f"{source}/pages/{page_id}: the model was sent a different page raster "
                f"({request['image_sha256'][:16]}) than {image_path} carries."
            )

        recorded = request.get("pagexml_sha256")
        if recorded == _sha256(gt_xml):
            pagexml_matched += 1
        elif recorded is not None:
            if method.uses_gt_layout:
                raise ValueError(
                    f"{source}/pages/{page_id}: layout-grounded request consumed PAGE-XML "
                    f"{recorded[:16]} but the scored ground truth is {_sha256(gt_xml)[:16]}."
                )
            pagexml_drifted.append(page_id)

        grid = _page_grid(source / "pages" / page_id / "prediction.xml")
        if grid != _page_grid(gt_xml):
            raise ValueError(
                f"{source}/pages/{page_id}: prediction is on page grid {grid}, "
                f"ground truth is on {_page_grid(gt_xml)}."
            )

    return {
        "page_image_digest_pages_checked": len(page_ids),
        "page_grid_pages_checked": len(page_ids),
        "pagexml_digest_pages_matched": pagexml_matched,
        "pagexml_digest_drifted_page_ids": pagexml_drifted,
        "pagexml_drift_allowed": not method.uses_gt_layout,
    }


def stage_predictions(source: Path, page_ids: tuple[str, ...], stage: Path) -> Path:
    """Flatten `pages/<id>/prediction.xml` to `<id>.xml`, reused by every fold."""
    stage.mkdir(parents=True, exist_ok=True)
    for page_id in page_ids:
        (stage / f"{page_id}.xml").write_bytes(
            (source / "pages" / page_id / "prediction.xml").read_bytes()
        )
    return stage


def add_bootstrap_cis(aggregate: dict, records: list[dict], *, seed_label: str) -> dict:
    """Annotate an aggregate with the harness's own confidence intervals, in place.

    Calls `reporting._bootstrap_micro_metric` rather than reimplementing it, so a Gemini
    level carries an interval built exactly like the ones already sitting in
    `table_2_annotation_tool_gains.json`: a 95% percentile bootstrap over unique pages,
    clustered on manuscript+page so a page appearing in several of the non-partitioned
    folds is resampled once rather than as several independent observations.

    A fold-level interval would be the wrong instrument here twice over. These predictions
    are one-shot and identical in every fold a page appears in, so there is no fold-to-fold
    variation to measure; and with five folds over an overlapping page set, the spread of
    fold means understates the sampling uncertainty that actually matters, which is which
    pages the manuscript happened to contain.

    The bootstrap's own point estimate is checked against the aggregate it annotates. That
    is the whole guard against the two drifting apart: if the resampler and the aggregator
    ever disagree about what the metric means, this raises instead of shipping a plausible
    interval around the wrong centre.
    """
    for metric_key, (numerator_key, denominator_key, _) in BOOTSTRAP_METRICS.items():
        estimate = aggregate.get(metric_key)
        if estimate is None:
            continue
        result = _bootstrap_micro_metric(
            records,
            numerator_key=numerator_key,
            denominator_key=denominator_key,
            seed_label=f"{seed_label}:{metric_key}",
        )
        if result is None:
            continue
        if abs(result["estimate"] - estimate) > 1e-9:
            raise ValueError(
                f"{seed_label}: bootstrap centre {result['estimate']!r} disagrees with "
                f"aggregate {metric_key}={estimate!r}"
            )
        aggregate[f"{metric_key}_ci_lower"] = result["ci_lower"]
        aggregate[f"{metric_key}_ci_upper"] = result["ci_upper"]
        aggregate[f"{metric_key}_bootstrap_unique_pages"] = result["unique_page_count"]
    aggregate["bootstrap_confidence_level"] = BOOTSTRAP_CONFIDENCE_LEVEL
    aggregate["bootstrap_resamples"] = BOOTSTRAP_RESAMPLES
    aggregate["bootstrap_cluster_unit"] = "manuscript_id+page_id"
    return aggregate


def run(output_root: Path) -> dict:
    output_root.mkdir(parents=True, exist_ok=True)
    # No local checkpoint is involved: every prediction here was acquired once, off-line,
    # and ships in the release. Only the code state is worth pinning.
    write_reproducibility_manifest(output_root, repo_root=REPO_ROOT)
    summary = {}

    for manuscript_id, released_id in MANUSCRIPTS.items():
        paths = default_manuscript_paths(MANUSCRIPT_ROOT / released_id)
        page_ids = discover_page_ids(paths)
        folds = load_folds_json(CANONICAL_RUN / manuscript_id / "folds.json", page_ids=page_ids)

        shipped = json.loads((RELEASE_FOLDS / f"{released_id}.json").read_text())
        if [f["test_page_ids"] for f in shipped["folds"]] != [list(f.test_page_ids) for f in folds]:
            raise ValueError(f"{released_id}: released folds disagree with the canonical run.")

        run_root = output_root / manuscript_id
        _write_json(
            run_root / "folds.json",
            json.loads((CANONICAL_RUN / manuscript_id / "folds.json").read_text()),
        )

        records_by_method, statuses_by_method, contracts = {}, {}, {}
        for method_id, method in methods().items():
            source = RELEASE / released_id / method_id
            manifest = json.loads((source / "manifest.json").read_text())
            contracts[method_id] = check_release_contract(
                source=source,
                method=method,
                manifest=manifest,
                paths=paths,
                page_ids=page_ids,
            )
            statuses = {page: entry["status"] for page, entry in manifest["pages"].items()}
            statuses_by_method[method_id] = statuses
            stage = stage_predictions(
                source, page_ids, run_root / "runs" / method_id / "prediction_page_xml"
            )
            records = []
            for fold in folds:
                records.extend(
                    evaluate_prediction_folder(
                        paths=paths,
                        fold=fold,
                        method=method,
                        prediction_dir=stage,
                        statuses=statuses,
                    )
                )
            records_by_method[method_id] = records
            contracts[method_id]["manifest"] = {
                "provider": manifest["provider"],
                "prompt_sha256": manifest["prompt_sha256"],
                "success_count": manifest["success_count"],
                "page_count": manifest["page_count"],
                "failed_page_ids": sorted(p for p, s in statuses.items() if s != "success"),
            }

        # One shared page set for both variants, so the pair stays comparable.
        withheld = sorted(
            {page for statuses in statuses_by_method.values() for page, s in statuses.items() if s != "success"}
        )

        for method_id, method in methods().items():
            records = records_by_method[method_id]
            returned = [r for r in records if r["page_id"] not in set(withheld)]
            payload = {
                "method": dataclasses.asdict(method),
                "manuscript_id": manuscript_id,
                "released_manuscript_id": released_id,
                "prediction_source": str((RELEASE / released_id / method_id).resolve()),
                "release_contract": contracts[method_id],
                "folds": [dataclasses.asdict(f) for f in folds],
                "aggregate": add_bootstrap_cis(
                    aggregate_page_records(records),
                    records,
                    seed_label=f"vlm:{manuscript_id}:{method_id}:all",
                ),
                "aggregate_returned_pages": add_bootstrap_cis(
                    aggregate_page_records(returned),
                    returned,
                    seed_label=f"vlm:{manuscript_id}:{method_id}:returned",
                ),
                "returned_pages_excluded_page_ids": withheld,
                "page_records": records,
            }
            _write_json(run_root / "metrics" / method_id / "metrics.json", payload)
            _write_csv(run_root / "metrics" / method_id / "per_page.csv", records)
            summary[f"{manuscript_id}/{method_id}"] = {
                "manuscript_id": manuscript_id,
                "released_manuscript_id": released_id,
                "method_id": method_id,
                "failed_page_ids": contracts[method_id]["manifest"]["failed_page_ids"],
                "returned_pages_excluded_page_ids": withheld,
                "aggregate": {k: payload["aggregate"][k] for k in REPORTED_KEYS},
                "aggregate_returned_pages": {
                    k: payload["aggregate_returned_pages"][k] for k in REPORTED_KEYS
                },
            }
            all_pages, ret = payload["aggregate"], payload["aggregate_returned_pages"]
            print(
                f"{manuscript_id:11s} {method_id:14s} "
                f"all {all_pages['page_count']:3d}p "
                f"CER={all_pages['micro_page_cer']:.4f} TE={all_pages['textedit_all_page_avg']:.4f} "
                f"| returned {ret['page_count']:3d}p "
                f"CER={ret['micro_page_cer']:.4f} TE={ret['textedit_all_page_avg']:.4f}"
            )

    _write_json(output_root / "vlm_baseline_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        default="app/tests/logs/vlm_gemini_release_5fold",
        help="Metrics tree to write; make_figures.py reads it with --vlm-root.",
    )
    args = parser.parse_args()
    output_root = Path(args.output_root)
    run(output_root)
    print(f"\nwrote {output_root / 'vlm_baseline_summary.json'}")


if __name__ == "__main__":
    main()

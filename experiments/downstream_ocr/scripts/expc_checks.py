"""Print Experiment C's common-sense checks for finished fold jobs.

    python experiments/downstream_ocr/scripts/expc_checks.py [<root>] [--seed S] [--fold F] [--compare-root R]

One block per (manuscript, seed, fold) with DONE.json: CRAFT drift, stored-vs-fresh base
detection, re-cut crop changes, sync statistics, perfect-GNN statistics, prediction
sanity, timings, and the cell table (TextEdit / Page CER), with flags for anything that
breaks an expectation in EXPERIMENT_C.md ("Common-sense checks"). ``--compare-root`` (the
coupling 2x2 against the main run, same seeds and folds) also checks that every untuned
cell reproduces the other run exactly and prints how far the fine-tuned cells moved
(run-level GPU noise).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]


def _craft_settings(recipes: dict) -> tuple[dict, dict]:
    """(training config, fusion config) of a fold's CRAFT recipe: from its manifest when
    recorded (``identity`` since 2026-11-16), else resolved by name with today's registry."""
    import dataclasses
    import sys

    sys.path.insert(0, str(REPO / "src"))
    if recipes.get("craft_config") is not None and recipes.get("craft_fusion") is not None:
        # A field added to RecipeConfig/TargetConfig after a manifest was written is absent from it;
        # its default reproduces the older code exactly (opt-in fields), so read a missing field as
        # its default. Otherwise "same training" would fail to match and silently skip the CRAFT_k
        # checkpoint control (round 4, 2026-11-17: edit_norm).
        from craft_finetuning.targets import TargetConfig
        from craft_finetuning.train import RecipeConfig

        config = {**dataclasses.asdict(RecipeConfig()), **recipes["craft_config"]}
        if isinstance(recipes["craft_config"].get("target"), dict):
            config["target"] = {**dataclasses.asdict(TargetConfig()), **recipes["craft_config"]["target"]}
        return config, recipes["craft_fusion"]
    from craft_finetuning.recipes import fusion_config, recipe_config

    name = recipes.get("craft") or "craft_recipe_2"
    return dataclasses.asdict(recipe_config(name)), fusion_config(name).to_dict()


def control_failures(fold_dir: Path, other: Path, checks: dict, manifest: dict) -> list[str]:
    """Hard controls against the incumbent's fold, by candidate kind (harness audit
    2026-11-16). CRAFT_0 (the fresh base detection) must always reproduce. A candidate with
    the same CRAFT training must reproduce every CRAFT_k checkpoint; with the same training
    and the same node fusion (any crop map), the node edits, the sync and the perfect-GNN
    statistics too. Each failure disqualifies the candidate (runbook step 4)."""
    theirs = json.loads((other / "checks.json").read_text())
    their_manifest = json.loads((other / "manifest.json").read_text())
    mine_rec = manifest.get("recipes") or {"craft": manifest.get("craft_recipe")}
    their_rec = their_manifest.get("recipes") or {"craft": their_manifest.get("craft_recipe")}
    hard = []
    if checks["stored_vs_fresh_base_detection"] != theirs["stored_vs_fresh_base_detection"]:
        hard.append("CRAFT_0's fresh base detection differs from the incumbent's")
    if checks["craft_fusion"].get("0") != theirs["craft_fusion"].get("0"):
        hard.append("CRAFT_0's nodes differ from the incumbent's")
    (mine_cfg, mine_fus), (their_cfg, their_fus) = _craft_settings(mine_rec), _craft_settings(their_rec)
    if mine_cfg != their_cfg:
        return hard
    for step_dir in sorted((fold_dir / "craft").glob("step_*")):
        if step_dir.name == "step_00":
            continue
        a = json.loads((step_dir / "craft_manifest.json").read_text()).get("checkpoint_sha256")
        b_path = other / "craft" / step_dir.name / "craft_manifest.json"
        b = json.loads(b_path.read_text()).get("checkpoint_sha256") if b_path.exists() else "missing"
        if a != b:
            hard.append(f"same CRAFT training, but {step_dir.name}'s checkpoint differs from the incumbent's")
    node_rules = {k: v for k, v in mine_fus.items() if k != "map_mode"}
    if node_rules == {k: v for k, v in their_fus.items() if k != "map_mode"}:
        for key in ("craft_fusion", "gnn_sync", "perfect_gnn"):
            if key in checks and checks[key] != theirs.get(key):
                hard.append(f"same CRAFT nodes expected, but checks.json {key!r} differs from the incumbent's")
    return hard


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else float("nan")


def report(fold_dir: Path, compare_root: Path | None = None) -> list[str]:
    flags = []
    checks = json.loads((fold_dir / "checks.json").read_text())
    summary = json.loads((fold_dir / "summary.json").read_text())
    manifest = json.loads((fold_dir / "manifest.json").read_text())
    test_ids = checks["fold"]["test_page_ids"]
    print(f"\n=== {fold_dir.relative_to(fold_dir.parents[2])}  ({manifest['total_seconds'] / 60:.0f} min, device {manifest['device']})")
    if manifest.get("recipes") and not manifest["recipes"].get("is_default"):
        print("recipes (candidate):", {k: v for k, v in manifest["recipes"].items() if k != "gnn_config_sha256"})
    print("timings (s):", {k: v for k, v in manifest["timings_seconds"].items() if v >= 30}, "| CUDA peak MB:", manifest.get("cuda_peak_mb"))

    svf = checks["stored_vs_fresh_base_detection"]
    exact = sum(v["stored_nodes_exactly_redetected"] for v in svf.values())
    stored = sum(v["stored_nodes"] for v in svf.values())
    print(f"stored vs fresh base detection: {exact}/{stored} stored nodes re-detected within 0.5 px; "
          f"heatmap px differing (mean) {_mean([v['heatmap_px_diff_frac'] for v in svf.values()]):.4f}")

    for step, rows in sorted(checks["craft_fusion"].items(), key=lambda kv: int(kv[0])):
        tests = [r for r in rows if r["page_id"] in test_ids]
        deleted = _mean([r["deleted"] for r in tests])
        added = _mean([r["added"] for r in tests])
        orig = _mean([r["orig_peaks"] for r in tests])
        print(f"CRAFT step {step}: test pages mean {orig:.0f} base peaks, {deleted:.1f} deleted, {added:.1f} added")
        if int(step) == 0 and (deleted or added):
            flags.append("CRAFT_0 edited its own detection (fusion identity broken)")

    for step, crops in sorted(checks["recut_crops"].items(), key=lambda kv: int(kv[0])):
        print(f"re-cut step {step}: {crops['changed']}/{crops['lines']} training-line crops changed; "
              f"lines only in base {crops['only_in_base']}, only in re-cut {crops['only_in_other']}")
        if crops["only_in_base"] or crops["only_in_other"]:
            flags.append(f"re-cut step {step} changed the set of training lines")

    for step, pages in sorted(checks["gnn_sync"].items(), key=lambda kv: int(kv[0])):
        tot = {k: sum(p[k] for p in pages.values()) for k in next(iter(pages.values()))}
        print(f"sync step {step}: {tot}")

    for step, pages in sorted(checks.get("perfect_gnn", {}).items(), key=lambda kv: int(kv[0])):
        keys = ("detected_nodes", "corrected_nodes", "matched", "joined_line", "strays", "corrected_nodes_missed",
                "human_cuts", "cuts_transferred", "cuts_dropped", "cuts_line_id_mismatch")
        tot = {k: sum(p.get(k, 0) for p in pages.values()) for k in keys}
        print(f"perfect GNN on CRAFT_{step}: {tot}")
        if tot["cuts_line_id_mismatch"]:
            flags.append(f"perfect GNN step {step}: {tot['cuts_line_id_mismatch']} cut(s) whose line id disagrees with its nodes")

    gt_double = None
    preds = checks["predictions"]
    missing = {k: v["pages_missing"] for k, v in preds.items() if v["pages_missing"]}
    unpaired = {k: v["unpaired_double_dandas"] for k, v in preds.items() if v["unpaired_double_dandas"]}
    doubles = {k: v["double_dandas"] for k, v in preds.items()}
    print(f"predictions: {len(preds)} cells; pages missing {missing or 'none'}; unpaired ।। {unpaired or 'none'}; "
          f"॥ per cell min/max {min(doubles.values())}/{max(doubles.values())}")
    orient = {k: v["orientation"] for k, v in preds.items() if v.get("orientation")}
    if orient:
        rotated = {k.split("__")[2] + "@" + k.split("__")[3]: v["rotated"] for k, v in orient.items() if v["rotated"]}
        print(f"OCR orientation check: lines checked per cell {min(v['checked'] for v in orient.values())}-"
              f"{max(v['checked'] for v in orient.values())}; rotated 180: {rotated or 'none'}")
    if missing:
        flags.append(f"missing predictions {missing}")
    if unpaired:
        flags.append(f"unpaired ।। in predictions {unpaired}")

    def get(arm, cell, depth, metric):
        return summary[f"expc__{arm}__{cell}__ft{depth}"][metric]

    print(f"{'arm':6s} {'cell':17s} " + "  ".join(f"d{d} TE / CER   " for d in range(4)))
    for step, b in sorted(checks.get("basecut", {}).items(), key=lambda kv: int(kv[0])):
        bl, tc = b["baselines"], b["test_crops"]
        print(f"basecut step {step}: baselines identical on {bl['identical_pages']}/{bl['pages']} pages "
              f"({bl['lines_a']} vs {bl['lines_b']} lines); {tc['changed']}/{tc['lines']} test crops differ; "
              f"lines only in one {tc['only_in_base'] + tc['only_in_other']}")
        if bl["identical_pages"] != bl["pages"]:
            flags.append(f"basecut step {step}: baselines differ from the CRAFT_k layout (only the heatmap may)")
    for arm, cells in (("pred", ("none", "C", "G", "O", "CG", "CO", "GO", "CGO", "CGO_indep", "CGO_sync", "CGO_recut",
                                 "CGO_indep_basecut", "CGO_recut_basecut")),
                       ("pgnn", ("none", "C", "O", "CO")), ("human", ("none", "C", "O", "CO"))):
        if f"expc__{arm}__none__ft0" not in summary:
            continue
        for cell in cells:
            parts = []
            for d in range(4):
                key = f"expc__{arm}__{cell}__ft{d}"
                if key in summary:
                    parts.append(f"{summary[key]['textedit_all_page_avg']:.4f} / {summary[key]['micro_page_cer']:.4f}")
                else:
                    parts.append(" " * 15)
            if parts != [" " * 15] * 4:
                print(f"{arm:6s} {cell:17s} " + "  ".join(parts))
    if all(f"expc__{a}__none__ft0" in summary for a in ("human", "pgnn")):
        h, p, r = (get(a, "none", 0, "micro_page_cer") for a in ("human", "pgnn", "pred"))
        if not (h <= p + 1e-9 and p <= r + 1e-9):
            flags.append(f"depth-0 Page CER ordering human {h:.4f} <= pgnn {p:.4f} <= pred {r:.4f} does not hold")
    other = compare_root / fold_dir.relative_to(fold_dir.parents[2]) if compare_root else None
    same_pages = other and (other / "DONE.json").exists() and \
        json.loads((other / "checks.json").read_text())["fold"] == checks["fold"]
    if other and (other / "DONE.json").exists() and not same_pages:
        print(f"vs {compare_root.name}: different test pages (smoke?), not compared")
    elif same_pages:
        for failure in control_failures(fold_dir, other, checks, manifest):
            flags.append(f"HARD: {failure}")
        theirs = json.loads((other / "summary.json").read_text())
        # recipe search: a candidate that changes cropping moves the untuned cells too
        crop_mine = (manifest.get("recipes") or {}).get("crop_overrides") or {}
        crop_theirs = (json.loads((other / "manifest.json").read_text()).get("recipes") or {}).get("crop_overrides") or {}
        if crop_mine != crop_theirs:
            print(f"vs {compare_root.name}: crop overrides differ ({crop_mine} vs {crop_theirs}); untuned cells may move")
        moved = []
        for mid in sorted(set(summary) & set(theirs)):
            d = {m: abs(summary[mid][m] - theirs[mid][m]) for m in ("micro_page_cer", "textedit_all_page_avg")}
            if summary[mid]["depth"] == 0 and any(d.values()) and crop_mine == crop_theirs:
                flags.append(f"untuned {mid} differs from {compare_root.name} by {d}")
            elif summary[mid]["depth"] > 0:
                moved.append(d["micro_page_cer"])
        print(f"vs {compare_root.name}: {len(set(summary) & set(theirs))} shared cells; fine-tuned cells' |dPage CER| "
              f"median {np.median(moved):.4f}, max {max(moved):.4f} (same seed, rerun)" if moved else "no shared fine-tuned cells")
    elif compare_root:
        print(f"vs {compare_root.name}: no finished counterpart")
    print("FLAGS:", flags or "none")
    return flags


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=str(REPO / "app" / "tests" / "logs" / "expC"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--fold")
    parser.add_argument("--compare-root", help="another run of the same folds (e.g. the main run for the 2x2)")
    args = parser.parse_args()
    all_flags = {}
    provenance = {}  # code and inputs per finished fold: one run must use one of each
    for done in sorted(Path(args.root).glob("*/seed_*/fold_*/DONE.json")):
        fold_dir = done.parent
        if args.seed and fold_dir.parent.name != f"seed_{args.seed}":
            continue
        if args.fold and fold_dir.name != args.fold:
            continue
        flags = report(fold_dir, Path(args.compare_root) if args.compare_root else None)
        manifest = json.loads((fold_dir / "manifest.json").read_text())
        provenance[str(fold_dir)] = (manifest["manuscript"], manifest.get("code_provenance"),
                                     json.dumps(manifest.get("loaded_code_sha256"), sort_keys=True),
                                     json.dumps(manifest.get("input_sha256"), sort_keys=True))
        if flags:
            all_flags[str(fold_dir)] = flags
    if provenance:
        trees = {json.dumps(v[1], sort_keys=True) for v in provenance.values()}
        print(f"\ncode provenance: {len(trees)} distinct across {len(provenance)} folds: "
              f"{[json.loads(t) and json.loads(t).get('tree_sha256', 'live repo')[:16] if json.loads(t) else 'not recorded' for t in trees]}")
        if len({v[2] for v in provenance.values()}) > 1 and any(v[2] != "null" for v in provenance.values()):
            all_flags["code"] = ["the folds ran different code (loaded_code_sha256 differs)"]
        for ms in sorted({v[0] for v in provenance.values()}):
            inputs = {v[3] for v in provenance.values() if v[0] == ms}
            if len(inputs) > 1 and "null" not in inputs:
                all_flags[f"inputs {ms}"] = ["the folds saw different inputs (input_sha256 differs)"]
    print("\nALL FLAGS:", json.dumps(all_flags, indent=1, ensure_ascii=False) if all_flags else "none")
    hard = {k: [f for f in v if f.startswith("HARD:")] for k, v in all_flags.items()}
    hard = {k: v for k, v in hard.items() if v}
    print("HARD FAILURES (disqualify):", json.dumps(hard, indent=1) if hard else "none")


if __name__ == "__main__":
    main()

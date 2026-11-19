"""Experiment C: CRAFT, GNN and OCR fine-tuned in step, as a full factorial.

Specification, design decisions and caveats: ``EXPERIMENT_C.md`` (this folder).

One job = one manuscript, one training seed, one or more of Experiment A's folds. Per
fold and per ladder step k (1..3), in dependency order:

0. CRAFT_0: one fresh base-CRAFT detection of every test and training page, on the
   job's device. Every CRAFT-off input (test-page nodes and heatmaps, base OCR crops)
   comes from it, and every CRAFT_k fusion reuses its base map, so CRAFT-on and
   CRAFT-off inputs differ only by the fine-tuned editor. (A fresh detection does not
   reproduce the stored upload-time artifacts bit for bit; ``stored_vs_fresh`` records
   by how much. The ground truth and the unsynced GNN's corrected graphs are the stored,
   human-corrected ones.)
1. CRAFT_k continues CRAFT_{k-1} on training pages 1..k (``craft_recipe_2``; edit
   targets from each page's *base* detection, which is what the annotator corrected;
   distillation anchor CRAFT_{k-1}, as the GUI does). Training pages 1..k and every
   test page are detected the anchored way (base CRAFT detects, CRAFT_k edits).
2. GNN, two ladders, each continuing its step k-1 checkpoint:
   * unsynced: the human-corrected graphs (Experiment A's input);
   * synced: the human line labels transferred onto CRAFT_k's detections of pages
     1..k (``craft_ladder.build_synced_gnn_root``), rebuilt at every step.
3. OCR (``improved_recipe_6``), two ladders, each continuing its step k-1 checkpoint:
   * base crops: human baselines cut on CRAFT_0's heatmap;
   * re-cut: human baselines cut on CRAFT_k's heatmap, for every page 1..k at step k.

Training never depends on another model's *fine-tuning status* beyond these two
couplings, so every cell of the factorial is a combination of the trained models
(cells share models and are therefore paired). Test pages are evaluated in three arms:

* ``pred``  (8 cells, CRAFT x GNN x OCR on/off): CRAFT nodes and heatmap -> GNN -> OCR;
* ``pgnn``  (4 cells, CRAFT x OCR): a perfect GNN groups CRAFT's nodes into the
  ground-truth lines (its own training target: the MST of each line); stray nodes stay
  one-node lines; human circle cuts are carried over;
* ``human`` (4 cells, CRAFT x OCR): human-corrected baselines, cut on the base or the
  CRAFT_k heatmap.

``--coupling-2x2`` (its own output root) evaluates the ``pred`` arm only, plus CGO with the
couplings switched off: ``CGO_sync`` (base-crop OCR), ``CGO_recut`` (unsynced GNN) and
``CGO_indep`` (neither: Experiment A's independent training), all on CRAFT_k's detection,
and ``CGO_indep_basecut`` / ``CGO_recut_basecut``: the same test lines with their crops cut
on CRAFT_0's heatmap.

Metrics are the harness's own (``runners.evaluate_prediction_folder``,
``metrics.aggregate_page_records``); nothing about them changes here.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import runners
from .metrics import aggregate_page_records
from .runners import (
    BASE_OCR_CHECKPOINT,
    PRETRAINED_GNN_CONFIG,
    PRETRAINED_GNN_MODEL,
    MethodSpec,
    _copy_raw_manuscript_for_auto_layout,
    _corrected_text_lines,
    _ensure_app_import_path,
    _load_gui_runtime_ocr_recipe,
    _load_manuscript_line_segmentation_args,
    _prepare_annotation_tool_predicted_layout_pages,
    _prepare_generated_layout_page,
    _prepare_gt_layout_pages,
    evaluate_prediction_folder,
    select_ocr_recipe_revision,
)
from .splits import Fold, ManuscriptPaths, default_manuscript_paths, discover_page_ids, load_folds_json, make_three_folds

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
OUTPUT_ROOT = REPO_ROOT / "app" / "tests" / "logs" / "expC"
CLEANUP_ROOTS = (REPO_ROOT / "app" / "tests" / "logs", REPO_ROOT / "experiments")
FOLDS_DIR = REPO_ROOT / "experiments" / "ocr_recipe_iterations" / "folds"
CANONICAL_GNN_CONFIG = REPO_ROOT / "experiments" / "downstream_ocr" / "configs" / "gnn_finetuning_no_deleted_nodes.yaml"
MANUSCRIPTS = ("circular_layout", "dense_layout", "moderate_layout", "mahavakyartha", "dvadasha_mahavakyartha_vicara")
CRAFT_RECIPE = "craft_recipe_2"
OCR_RECIPE = "improved_recipe_6"
SEEDS = (1111, 2222, 3333)
REFERENCE_SEED = 1111  # the recipes' own seeds: seed 1111 is each recipe exactly as configured
DEPTHS = (1, 2, 3)
GNN_AUGMENTATION_WORKERS = 8  # parallelism only (each variant is seeded on its own)

PRED_CELLS = ("C", "G", "O", "CG", "CO", "GO", "CGO")
CRAFT_OCR_CELLS = ("C", "O", "CO")
ARMS = ("pred", "pgnn", "human")
# Coupling 2x2 (user decision 2026-11-15): CGO with the couplings switched off. "CGO" has
# both (re-cut OCR crops, synced GNN graphs); "_sync" keeps only sync, "_recut" only the
# re-cut, "_indep" neither (Experiment A's independent fine-tuning). "_basecut" (user
# decision 2026-11-15, same run): the same test lines as "_indep"/"_recut" (CRAFT_k nodes,
# unsynced GNN_k), but their polygons and crops cut on CRAFT_0's heatmap, so the re-cut is
# measured on both kinds of test crop. Own output root.
COUPLING_CELLS = ("CGO_indep", "CGO_sync", "CGO_recut", "CGO_indep_basecut", "CGO_recut_basecut")
COUPLING_OUTPUT_ROOT = REPO_ROOT / "app" / "tests" / "logs" / "expC_2x2"
# Designs: "main" (the three arms), "coupling_2x2" (predicted arm + coupling cells), "full"
# (both, one run; revision 2 of 2026-11-15). Each design writes to its own root.
DESIGNS = ("main", "coupling_2x2", "full")


# --------------------------------------------------------------------------- recipes


@dataclasses.dataclass(frozen=True)
class Recipes:
    """The recipe of each pipeline part a fold runs (the autonomous recipe search of
    EXPERIMENT_C.md, 2026-11-16). Every field at its default is revision 2 exactly.

    * ``craft``: a ``craft_finetuning.recipes`` name; it must detect anchored.
    * ``gnn_config``: a GNN fine-tuning YAML shaped like the canonical one (relative paths
      inside it resolve against the repository root); deleted-node supervision must stay off.
    * ``ocr``: an ``OCR_RECIPE_REVISIONS`` name, applied to the GUI's base runtime recipe.
    * ``crop_overrides``: keys of the production line-segmentation strategy's runtime config,
      applied on top of each manuscript's ``line_segmentation_args`` wherever lines are cut
      (training crops, predicted, perfect-GNN and human layouts); stored as sorted
      ``(key, JSON value)`` pairs so the dataclass stays hashable.
    """
    craft: str = CRAFT_RECIPE
    gnn_config: str = str(CANONICAL_GNN_CONFIG)
    ocr: str = OCR_RECIPE
    crop_overrides: tuple = ()
    # CRAFT peak window (``min_distance``, heatmap px) for every detection of the fold (CRAFT_0
    # and CRAFT_k) and for the training pages' target rules; 0 = the manuscript's own setting
    # (Experiment D follow-up, 2026-11-19; the user asked to revisit the 20 px window).
    min_distance: int = 0

    @classmethod
    def build(cls, *, craft=None, gnn_config=None, ocr=None, crop_overrides=None, min_distance=None) -> "Recipes":
        crop = tuple(sorted((str(k), json.dumps(v, sort_keys=True)) for k, v in dict(crop_overrides or {}).items()))
        return cls(craft=craft or CRAFT_RECIPE,
                   gnn_config=str(Path(gnn_config).resolve()) if gnn_config else str(CANONICAL_GNN_CONFIG),
                   ocr=ocr or OCR_RECIPE, crop_overrides=crop, min_distance=int(min_distance or 0))

    @property
    def gnn_config_path(self) -> Path:
        return Path(self.gnn_config)

    def crop_dict(self) -> dict:
        return {k: json.loads(v) for k, v in self.crop_overrides}

    def identity(self) -> dict:
        """What decides the results: names, the CRAFT recipe's resolved training and fusion
        settings (so a name redefined in a later snapshot is a different recipe), the GNN
        config's content (with the two YAMLs it refers to), and the crop overrides. Equal
        identities = the same recipes."""
        _ensure_src_path()
        from craft_finetuning.recipes import fusion_config, recipe_config

        return {"craft": self.craft, "craft_config": dataclasses.asdict(recipe_config(self.craft)),
                "craft_fusion": fusion_config(self.craft).to_dict(),
                "gnn_config_sha256": gnn_config_sha256(self.gnn_config_path), "ocr": self.ocr,
                "crop_overrides": self.crop_dict(),
                **({"min_distance": self.min_distance} if self.min_distance else {})}

    def is_default(self) -> bool:
        return self.identity() == DEFAULT_RECIPES.identity()

    def manifest(self) -> dict:
        return {**self.identity(), "gnn_config": self.gnn_config, "is_default": self.is_default()}


def gnn_config_sha256(config_path: Path) -> str:
    """sha256 over a GNN fine-tuning config and the augmentation and preprocessing configs it
    names (relative paths resolve against the repository root, as ``write_seeded_gnn_config`` does)."""
    import yaml

    config_path = Path(config_path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    h = hashlib.sha256(_sha256(config_path).encode())
    for key in ("augmentation_config", "preprocessing_config"):
        h.update(f"{key}\0{_sha256(REPO_ROOT / payload[key])}\n".encode())
    return h.hexdigest()


DEFAULT_RECIPES = Recipes()


def production_crop_config_keys() -> set[str]:
    """Keys --crop-overrides may set: the harness strategy's runtime config (pinned to v1,
    runners.HARNESS_TEXT_LINE_STRATEGY), plus the research opt-in keys the strategy module declares."""
    _ensure_app_import_path()
    from recognition.line_segmentation.runtime_config import PRODUCTION_STRATEGY_RUNTIME_CONFIGS

    name = runners.HARNESS_TEXT_LINE_STRATEGY
    keys = set(PRODUCTION_STRATEGY_RUNTIME_CONFIGS[name])
    if name == "local_polygons_stable_unwrap_v1":
        from recognition.line_segmentation.local_polygons_stable_unwrap import RESEARCH_OPT_IN_KEYS

        keys |= set(RESEARCH_OPT_IN_KEYS)
    return keys


def load_crop_overrides(value: str | None) -> dict:
    """``--crop-overrides``: a JSON object, inline or in a file. Every key must be a key of the
    production strategy's runtime config (a typo would otherwise be silently ignored)."""
    if not value:
        return {}
    path = Path(value)
    overrides = json.loads(path.read_text(encoding="utf-8") if path.is_file() else value)
    if not isinstance(overrides, dict):
        raise ValueError(f"--crop-overrides must be a JSON object, got {type(overrides).__name__}")
    unknown = sorted(set(overrides) - production_crop_config_keys())
    if unknown:
        raise ValueError(f"unknown crop config keys {unknown}; known: {sorted(production_crop_config_keys())}")
    # get_strategy_runtime_config drops None values and forces include_empty_text_lines
    # (harness audit 2026-11-16): such overrides would be silently ignored.
    ignored = sorted(k for k, v in overrides.items() if v is None or k == "include_empty_text_lines")
    if ignored:
        raise ValueError(f"crop overrides {ignored} would be ignored (None value or a key the harness forces)")
    return overrides


def validate_recipes(recipes: Recipes) -> None:
    """Fail before any GPU work if a switch names something that does not exist or that
    Experiment C cannot run (non-anchored CRAFT, a GNN config missing its parts)."""
    import yaml

    _ensure_src_path()
    from craft_finetuning.recipes import fusion_config, recipe_config

    recipe_config(recipes.craft)
    if not fusion_config(recipes.craft).enabled:
        raise ValueError(f"CRAFT recipe {recipes.craft!r} does not detect anchored; Experiment C needs anchored detection")
    if fusion_config(recipes.craft).geometry:
        # write_anchored_detections fuses without layout geometry (harness audit 2026-11-16)
        raise ValueError(f"CRAFT recipe {recipes.craft!r} asks for geometry-aware fusion, which Experiment C does not pass")
    from dataclasses import fields as _fields

    from craft_finetuning.recipes import CRAFT_RECIPE_REVISIONS
    from craft_finetuning.targets import TargetConfig
    from craft_finetuning.train import RecipeConfig

    target_fields = {f.name for f in _fields(TargetConfig)}
    recipe_fields = {f.name for f in _fields(RecipeConfig)}

    def known(key: str) -> bool:
        if key.startswith("target."):
            return key.removeprefix("target.") in target_fields
        return key in recipe_fields or key in target_fields

    typos = sorted(k for k in CRAFT_RECIPE_REVISIONS[recipes.craft] if not known(k))
    if typos:
        raise ValueError(f"CRAFT recipe {recipes.craft!r} sets unknown fields {typos}")
    _ensure_app_import_path()
    from recognition.active_learning_recipe import OCR_RECIPE_REVISIONS

    if recipes.ocr not in OCR_RECIPE_REVISIONS:
        raise ValueError(f"unknown OCR recipe revision {recipes.ocr!r}; known: {sorted(OCR_RECIPE_REVISIONS)}")
    payload = yaml.safe_load(recipes.gnn_config_path.read_text(encoding="utf-8"))
    for key in ("augmentation_config", "preprocessing_config", "random_seed", "training_params"):
        if key not in payload:
            raise ValueError(f"GNN config {recipes.gnn_config} has no {key!r}")
    for key in ("augmentation_config", "preprocessing_config"):
        if not (REPO_ROOT / payload[key]).is_file():
            raise ValueError(f"GNN config {recipes.gnn_config}: {key} {payload[key]} not found")
    unknown = sorted(set(recipes.crop_dict()) - production_crop_config_keys())
    if unknown:
        raise ValueError(f"unknown crop config keys {unknown}")


# --------------------------------------------------------------------------- cells


def cell_flags(cell: str) -> dict:
    """Which models a cell fine-tunes (a coupling suffix does not change them)."""
    if cell == "none":
        return {"craft": False, "gnn": False, "ocr": False}
    base = cell.split("_")[0]
    return {"craft": "C" in base, "gnn": "G" in base, "ocr": "O" in base}


def cell_coupling(cell: str) -> dict:
    """Whether a cell's OCR trained on re-cut crops, its GNN on synced graphs, and its test
    crops were cut on CRAFT_0's heatmap instead of CRAFT_k's. In the main design re-cut and
    sync follow CRAFT fine-tuning; the 2x2 cells switch them off."""
    base, _, suffix = cell.partition("_")
    if suffix and cell not in COUPLING_CELLS:
        raise ValueError(f"unknown cell {cell!r}")
    f = cell_flags(cell)
    coupling = suffix.removesuffix("_basecut")
    return {"recut": f["craft"] and f["ocr"] and coupling in ("", "recut"),
            "sync": f["craft"] and f["gnn"] and coupling in ("", "sync"),
            "basecut": suffix.endswith("_basecut")}


def method_id(arm: str, cell: str, depth: int) -> str:
    return f"expc__{arm}__{cell}__ft{depth}"


def parse_method_id(value: str) -> dict:
    _, arm, cell, depth = value.split("__")
    return {"arm": arm, "cell": cell, "depth": int(depth.removeprefix("ft"))}


def cell_table(depths=DEPTHS, coupling_2x2: bool = False, design: str | None = None) -> list[dict]:
    """Every evaluated (arm, cell, depth): every cell at each depth, plus 'none' at depth 0 per arm.
    The 2x2 design evaluates the predicted-layout arm only, plus the coupling cells; "full"
    evaluates every arm and the coupling cells."""
    design = design or ("coupling_2x2" if coupling_2x2 else "main")
    if design not in DESIGNS:
        raise ValueError(design)
    arms = ("pred",) if design == "coupling_2x2" else ARMS
    rows = [{"arm": arm, "cell": "none", "depth": 0} for arm in arms]
    for depth in depths:
        # revision 2: untuned at depth k = nothing fine-tuned, but the k corrected pages feed the
        # OCR's character-LM decoder, as in the GUI (depth 0 decodes greedily)
        rows += [{"arm": arm, "cell": "none", "depth": depth} for arm in arms]
        rows += [{"arm": "pred", "cell": cell, "depth": depth} for cell in PRED_CELLS]
        if design in ("coupling_2x2", "full"):
            rows += [{"arm": "pred", "cell": cell, "depth": depth} for cell in COUPLING_CELLS]
        if design in ("main", "full"):
            rows += [{"arm": arm, "cell": cell, "depth": depth} for arm in ("pgnn", "human") for cell in CRAFT_OCR_CELLS]
    for row in rows:
        row["method_id"] = method_id(row["arm"], row["cell"], row["depth"])
        if row["arm"] != "pred" and cell_flags(row["cell"])["gnn"]:
            raise AssertionError(row)
    return rows


def pred_layout_key(cell: str, depth: int) -> tuple:
    """(detection, GNN, depth) of a predicted-layout cell's test pages: detection 'base'
    (CRAFT_0), 'craft' (CRAFT_k) or 'craft_basecut' (CRAFT_k's nodes, CRAFT_0's heatmap);
    GNN 'pre' (pretrained), 'gnnu' (unsynced GNN_k) or 'gnns' (synced GNN_k)."""
    f, c = cell_flags(cell), cell_coupling(cell)
    if not f["craft"] and not f["gnn"]:
        return ("base", "pre", 0)
    gnn = ("gnns" if c["sync"] else "gnnu") if f["gnn"] else "pre"
    detection = ("craft_basecut" if c["basecut"] else "craft") if f["craft"] else "base"
    return (detection, gnn, depth)


def pred_layout_name(key: tuple) -> str:
    detection, gnn, k = key
    det = {"base": "base", "craft": f"craft{k}", "craft_basecut": f"craft{k}basecut"}[detection]
    return f"pred_{det}_{'pre' if gnn == 'pre' else f'{gnn}{k}'}"


def build_basecut_artifacts(base_dir: Path, craft_dir: Path, out_dir: Path, page_ids) -> Path:
    """Detection artifacts with CRAFT_k's node files and CRAFT_0's heatmap: the GNN reads only
    the node files, the line polygons (and so the OCR crops) are cut on the heatmap."""
    _ensure_src_path()
    from craft_finetuning.artifacts import ARTIFACT_FILES

    out_dir = Path(out_dir)
    shutil.rmtree(out_dir, ignore_errors=True)
    for page_id in page_ids:
        for pattern in ARTIFACT_FILES:
            rel = pattern.format(p=page_id)
            src = (Path(base_dir) if rel.startswith("heatmaps/") else Path(craft_dir)) / rel
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    return out_dir


def baseline_identity(layout_a: Path, layout_b: Path, page_ids) -> dict:
    """Whether two predicted layouts have the same baselines (PAGE-XML Baseline points)."""
    import xml.etree.ElementTree as ET

    def baselines(path):
        return [el.get("points") for el in ET.parse(path).getroot().iter() if el.tag.endswith("Baseline")]

    out = {"pages": 0, "identical_pages": 0, "lines_a": 0, "lines_b": 0}
    for page_id in page_ids:
        a = baselines(Path(layout_a) / "ocr_source_page_xml" / f"{page_id}.xml")
        b = baselines(Path(layout_b) / "ocr_source_page_xml" / f"{page_id}.xml")
        out["pages"] += 1
        out["identical_pages"] += int(a == b)
        out["lines_a"] += len(a)
        out["lines_b"] += len(b)
    return out


def ocr_ladder_name(cell: str) -> str | None:
    """'base' (base-crop OCR_k), 'recut' (re-cut OCR_k), or None (the base OCR)."""
    if not cell_flags(cell)["ocr"]:
        return None
    return "recut" if cell_coupling(cell)["recut"] else "base"


# --------------------------------------------------------------------------- seeds


def seed_settings(seed: int, gnn_config: Path = CANONICAL_GNN_CONFIG) -> dict:
    """The training seeds of every model for one Experiment C seed; seed 1111 reproduces
    each recipe's own seeds (CRAFT 1111, GNN 43 / augmentation 42, OCR manualSeed 1111
    and split seed 42), the other seeds shift all of them (OCR as ocr_recipe_iterations/run.py)."""
    import yaml

    offset = int(seed) - REFERENCE_SEED
    gnn = yaml.safe_load(Path(gnn_config).read_text(encoding="utf-8"))
    augment = yaml.safe_load((REPO_ROOT / gnn["augmentation_config"]).read_text(encoding="utf-8"))
    return {
        "seed": int(seed),
        "craft_seed": int(seed),
        "gnn_random_seed": int(gnn["random_seed"]) + offset,
        "gnn_augmentation_base_seed": int(augment["general"]["base_seed"]) + offset,
        "ocr_manual_seed": int(seed),
        "ocr_split_seed": 42 + offset // 1111,
    }


def write_seeded_gnn_config(seed: int, out_dir: Path, *, smoke: bool = False,
                            gnn_config: Path = CANONICAL_GNN_CONFIG) -> Path:
    """The GNN fine-tuning config (canonical by default; ``--gnn-config`` for a candidate)
    with this seed's seeds (and augmentation workers capped for a shared machine); seed 1111
    changes no setting."""
    import yaml

    settings = seed_settings(seed, gnn_config)
    payload = yaml.safe_load(Path(gnn_config).read_text(encoding="utf-8"))
    augment = yaml.safe_load((REPO_ROOT / payload["augmentation_config"]).read_text(encoding="utf-8"))
    augment["general"]["base_seed"] = settings["gnn_augmentation_base_seed"]
    augment["general"]["num_workers"] = GNN_AUGMENTATION_WORKERS
    payload["random_seed"] = settings["gnn_random_seed"]
    if smoke:
        payload["training_params"]["epochs"] = 1
    out_dir.mkdir(parents=True, exist_ok=True)
    augment_path = out_dir / "augment.yaml"
    augment_path.write_text(yaml.safe_dump(augment, sort_keys=False), encoding="utf-8")
    payload["augmentation_config"] = str(augment_path.resolve())
    payload["preprocessing_config"] = str((REPO_ROOT / payload["preprocessing_config"]).resolve())
    config_path = out_dir / "gnn_finetuning.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return config_path


# --------------------------------------------------------------------------- helpers


def _ensure_src_path() -> None:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_experiment_a_folds(paths: ManuscriptPaths) -> tuple[Fold, ...]:
    """Experiment A's folds (tracked), checked against the fold procedure itself."""
    page_ids = discover_page_ids(paths)
    folds = load_folds_json(FOLDS_DIR / f"{paths.manuscript_id}.json", page_ids=page_ids)
    regenerated = make_three_folds(page_ids, train_size=3, fold_count=5, seed=42)
    if [(f.fold_id, f.train_page_ids, f.test_page_ids) for f in folds] != [
        (f.fold_id, f.train_page_ids, f.test_page_ids) for f in regenerated
    ]:
        raise ValueError(f"{paths.manuscript_id}: tracked folds differ from make_three_folds(seed=42)")
    for fold in folds:
        if set(fold.train_page_ids) & set(fold.test_page_ids):
            raise ValueError(f"{paths.manuscript_id}/{fold.fold_id}: a training page is also a test page")
    return folds


# --------------------------------------------------------------------------- CRAFT


def write_anchored_detections(*, base_cache: dict, editor_model, fusion, page_ids, step_dir: Path, min_distance: int,
                              device, image_dir: Path) -> list[dict]:
    """The four detection artifacts of ``page_ids`` into ``step_dir``, as
    ``craft_ladder._write_fused_artifacts`` writes them (anchored: the base map
    detects, the editor edits), except that the base map comes from ``base_cache``
    (one base pass per page and fold), and ``editor_model=None`` writes the base
    detection itself (fusing a map with itself is the identity)."""
    _ensure_src_path()
    from craft_finetuning.artifacts import compute_page_artifacts, save_artifact_files
    from craft_finetuning.fusion import fuse_with_config

    heatmap_dir, data_dir = Path(step_dir) / "heatmaps", Path(step_dir) / "gnn-dataset"
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for page_id in page_ids:
        base_score, dims_text = base_cache[page_id]
        if editor_model is None:
            editor_score = base_score
        else:
            editor_score = compute_page_artifacts(editor_model, Path(image_dir) / f"{page_id}.jpg", min_distance, device,
                                                  tta_shift=int(fusion.editor_tta_shift))[0]
        score, raw_points, stats = fuse_with_config(base_score, editor_score, min_distance, fusion, None)
        longest = max(score.shape)
        normalized = raw_points / longest if longest > 0 else raw_points
        save_artifact_files(score, raw_points, normalized, dims_text,
                            heatmap_path=heatmap_dir / f"{page_id}.jpg",
                            normalized_path=data_dir / f"{page_id}_inputs_normalized.txt",
                            unnormalized_path=data_dir / f"{page_id}_inputs_unnormalized.txt",
                            dims_path=data_dir / f"{page_id}_dims.txt")
        written.append({"page_id": page_id, "nodes": int(len(raw_points)), "heatmap_shape": list(score.shape),
                        "fusion": {k: (int(v) if isinstance(v, (int, np.integer)) else v) for k, v in stats.items()}})
    return written


def stored_vs_fresh(paths: ManuscriptPaths, step0_dir: Path, page_ids) -> dict:
    """How far this fold's fresh base detection (CRAFT_0) is from the stored upload-time
    artifacts that the annotator corrected (a diagnostic; Experiment C never mixes them)."""
    import cv2
    from scipy.spatial import cKDTree

    out = {}
    for page_id in page_ids:
        stored = cv2.imread(str(paths.root / "heatmaps" / f"{page_id}.jpg"), cv2.IMREAD_GRAYSCALE)
        fresh = cv2.imread(str(step0_dir / "heatmaps" / f"{page_id}.jpg"), cv2.IMREAD_GRAYSCALE)
        a = np.loadtxt(paths.root / "gnn-dataset" / f"{page_id}_inputs_unnormalized.txt", ndmin=2)[:, :2]
        b = np.loadtxt(step0_dir / "gnn-dataset" / f"{page_id}_inputs_unnormalized.txt", ndmin=2)[:, :2]
        exact = int((cKDTree(b).query(a)[0] < 0.5).sum()) if len(a) and len(b) else 0
        out[page_id] = {
            "heatmap_px_diff_frac": float((stored != fresh).mean()) if stored is not None and stored.shape == fresh.shape else None,
            "heatmap_max_abs_diff": int(np.abs(stored.astype(int) - fresh.astype(int)).max()) if stored is not None and stored.shape == fresh.shape else None,
            "stored_nodes": int(len(a)), "fresh_nodes": int(len(b)), "stored_nodes_exactly_redetected": exact,
        }
    return out


def craft_training_plan(edit_counts: list[int]) -> list[list[int] | None]:
    """The GUI's CRAFT schedule for pages 1..depth saved in order (``craft_active_learning_runtime``:
    a save trains only if its page has at least one node edit; a job replays every page with
    at least one edit, newest first). Entry k-1 is the list of page positions (0-based)
    CRAFT_k trains on, or None when page k has no edit and CRAFT_k = CRAFT_{k-1}."""
    plan = []
    for k in range(1, len(edit_counts) + 1):
        if edit_counts[k - 1] < 1:
            plan.append(None)
        else:
            plan.append([i for i in reversed(range(k)) if edit_counts[i] >= 1])
    return plan


def run_incremental_craft_ladder(*, paths: ManuscriptPaths, fold: Fold, depth: int, seed: int, out_dir: Path,
                                 device, smoke: bool = False, craft_recipe: str = CRAFT_RECIPE,
                                 min_distance_override: int = 0) -> dict[int, dict]:
    """CRAFT_0 (the base detector) and CRAFT_1..CRAFT_depth, each continuing the previous
    one, with their anchored detections of every test page and of training pages 1..k
    (all training pages for CRAFT_0) in ``step_<k>/``. One base pass per page serves
    every step, the training targets and CRAFT_0, so CRAFT-on and CRAFT-off inputs differ
    only by the fine-tuned editor. As in the GUI, step k trains only if page k has a node
    edit, on the edited pages 1..k newest first; otherwise CRAFT_k = CRAFT_{k-1}
    (``craft_training_plan``)."""
    _ensure_src_path()
    import torch

    from craft_finetuning.artifacts import compute_page_artifacts
    from craft_finetuning.detection import load_craft
    from craft_finetuning.pages import load_page, manuscript_min_distance
    from craft_finetuning.recipes import fusion_config, recipe_config
    from craft_finetuning.train import finetune

    cfg = dataclasses.replace(recipe_config(craft_recipe), seed=int(seed))
    if smoke:
        cfg = dataclasses.replace(cfg, steps=2, steps_per_extra_page=0, max_steps=2)
    fusion = fusion_config(craft_recipe)
    if not fusion.enabled:
        raise AssertionError(f"{craft_recipe} is expected to detect anchored")
    min_distance = int(min_distance_override) or manuscript_min_distance(paths.root)
    image_dir = paths.root / "images_resized"
    base = load_craft(None, device)
    train_ids = tuple(fold.train_page_ids[:depth])
    all_ids = list(fold.test_page_ids) + list(train_ids)
    base_cache = {}
    for page_id in all_ids:
        score, _, _, dims_text = compute_page_artifacts(base, image_dir / f"{page_id}.jpg", min_distance, device)
        base_cache[page_id] = (score, dims_text)
    # The target rules' window follows the override (the raw nodes stay the stored ones the
    # human corrected).
    pages = [dataclasses.replace(load_page(paths.root, page_id), min_distance=min_distance) for page_id in train_ids]
    edit_counts = [int(p.n_added + p.n_deleted) for p in pages]  # the GUI's node_edit_count
    plan = craft_training_plan(edit_counts)
    # Edit targets come from the detection each page was corrected against: the base one.
    maps = {f"{p.manuscript}/{p.page_id}": base_cache[p.page_id][0] for p in pages}
    steps: dict[int, dict] = {}
    step0 = out_dir / "step_00"
    shutil.rmtree(step0, ignore_errors=True)
    written0 = write_anchored_detections(base_cache=base_cache, editor_model=None, fusion=fusion, page_ids=all_ids,
                                         step_dir=step0, min_distance=min_distance, device=device, image_dir=image_dir)
    steps[0] = {"step_dir": str(step0), "checkpoint": None, "detected_page_ids": all_ids, "written": written0,
                "stored_vs_fresh": stored_vs_fresh(paths, step0, all_ids)}
    _write_json(step0 / "craft_manifest.json", steps[0])
    previous, model = None, None  # the current CRAFT_k checkpoint and editor (None: the base detector)
    from craft_finetuning.fusion import gated
    from craft_finetuning.targets import pages_have_boxes

    trained_with_boxes = False  # the lineage's box gate (fusion.gated): any drawn box in a page trained so far
    for k in range(1, depth + 1):
        step_dir = out_dir / f"step_{k:02d}"
        shutil.rmtree(step_dir, ignore_errors=True)
        step_dir.mkdir(parents=True)
        t0 = time.time()
        positions = plan[k - 1]
        report = None
        if positions is not None:
            trained_with_boxes = trained_with_boxes or pages_have_boxes([pages[i] for i in positions])
            state, report, new_model = finetune(
                [pages[i] for i in positions], cfg, device, init_checkpoint=previous, teacher_checkpoint=previous,
                detection_maps=maps, log=None,
            )
            checkpoint = step_dir / "model.pth"
            torch.save(state, checkpoint)
            del model
            model, previous = new_model, str(checkpoint)
            report.pop("history", None)
        detect_ids = list(fold.test_page_ids) + list(train_ids[:k])
        written = write_anchored_detections(base_cache=base_cache, editor_model=model, fusion=gated(fusion, trained_with_boxes),
                                            page_ids=detect_ids, step_dir=step_dir, min_distance=min_distance, device=device,
                                            image_dir=image_dir)
        if getattr(device, "type", str(device)) == "cuda":
            torch.cuda.empty_cache()
        steps[k] = {
            "step_dir": str(step_dir),
            "trained": positions is not None,
            "page_node_edits": edit_counts[k - 1],
            "checkpoint": previous,  # None while no page so far had a node edit: CRAFT_k is the base
            "checkpoint_sha256": _sha256(Path(previous)) if previous else None,
            "train_page_ids": [train_ids[i] for i in positions] if positions is not None else [],
            "detected_page_ids": detect_ids,
            "written": written,
            "report": report,
            "seconds": time.time() - t0,
        }
        _write_json(step_dir / "craft_manifest.json", steps[k])
    del base, model
    return steps


# --------------------------------------------------------------------------- GNN


def run_gnn_ladder(*, train_ids: tuple[str, ...], source_dir_for_step: Callable[[int], Path], config_path: Path,
                   base_checkpoint: Path, out_dir: Path, fine_tune_step_fn=None) -> dict:
    """The canonical GNN ladder (``gnn_finetuning.run_gnn_finetuning_ladder``), except
    that step k reads every page's graph from ``source_dir_for_step(k)``. With one fixed
    source directory it plans exactly what the canonical ladder plans (unit-tested)."""
    _ensure_src_path()
    from gnn_training.gnn_finetuning import (
        _process_graph_or_fail,
        augment_corrected_graph_page,
        fine_tune_gnn_checkpoint,
        load_gnn_finetuning_recipe,
        select_history_replay_page_ids,
    )

    recipe = load_gnn_finetuning_recipe(config_path)
    if recipe.deleted_node_supervision["enabled"]:
        raise ValueError("Experiment C uses the canonical recipe without deleted-node supervision")
    step_fn = fine_tune_step_fn or fine_tune_gnn_checkpoint
    base_seed = int(recipe.augmentation_config.general.base_seed)
    source_ids: dict[str, int] = {}
    augmented_cache: dict[tuple[str, str], tuple] = {}
    original_cache: dict[tuple[str, str], object] = {}

    def augmented(source: Path, page_index: int):
        page_id = train_ids[page_index]
        key = (str(source), page_id)
        if key not in augmented_cache:
            tag = source_ids.setdefault(str(source), len(source_ids) + 1)
            aug_dir = out_dir / "aug" / f"src{tag:02d}" / f"{page_index + 1:02d}"
            ids = augment_corrected_graph_page(page_id=page_id, page_index=page_index, source_dir=source,
                                               output_dir=aug_dir, recipe=recipe)
            processed = {aid: _process_graph_or_fail(aid, aug_dir, recipe.preprocessing_config) for aid in ids}
            augmented_cache[key] = (ids, processed)
        return augmented_cache[key]

    def original(source: Path, page_index: int):
        page_id = train_ids[page_index]
        key = (str(source), page_id)
        if key not in original_cache:
            original_cache[key] = _process_graph_or_fail(page_id, source, recipe.preprocessing_config)
        return original_cache[key]

    current = Path(base_checkpoint)
    checkpoints: dict[int, Path] = {}
    steps = []
    for k, page_id in enumerate(train_ids, start=1):
        source = Path(source_dir_for_step(k))
        history = tuple(train_ids[: k - 1])
        current_ids, current_processed = augmented(source, k - 1)
        sample_ids = list(current_ids)
        training_data = [current_processed[a] for a in current_ids]
        replay = {}
        for history_index, history_page in enumerate(history):
            h_ids, h_processed = augmented(source, history_index)
            chosen = select_history_replay_page_ids(h_ids, replay_ratio=recipe.history_replay_ratio,
                                                    seed=base_seed + k * 10_000 + history_index)
            replay[history_page] = list(chosen)
            sample_ids.extend(chosen)
            training_data.extend(h_processed[a] for a in chosen)
        validation_ids = tuple(train_ids[:k])
        validation_data = [original(source, j) for j in range(k)]
        result = step_fn(
            base_checkpoint=current,
            training_data=training_data,
            validation_data=validation_data,
            output_dir=out_dir / "steps" / f"{k:02d}_{page_id}",
            recipe=recipe,
            step_index=k,
            current_page_id=page_id,
            history_page_ids=history,
            training_sample_ids=tuple(sample_ids),
            validation_page_ids=validation_ids,
        )
        current = Path(result.output_checkpoint)
        checkpoints[k] = current
        steps.append({"step_index": k, "current_page_id": page_id, "source_dir": str(source),
                      "history_replay_ids": replay, "training_sample_count": len(sample_ids),
                      "validation_page_ids": list(validation_ids), "checkpoint": str(current),
                      "checkpoint_sha256": _sha256(current) if current.is_file() else None,
                      "selected_epoch": result.selected_epoch, "selected_metric": result.selected_metric})
    _write_json(out_dir / "ladder_summary.json", {"train_page_ids": list(train_ids), "base_checkpoint": str(base_checkpoint),
                                                  "config_path": str(config_path), "recipe": recipe.metadata(), "steps": steps})
    return {"checkpoints": checkpoints, "steps": steps}


# --------------------------------------------------------------------------- OCR


def ocr_finetune_kwargs(recipe, settings: dict) -> dict:
    """The harness's OCR step arguments (``runners.run_local_finetuning_ladder``), plus
    this seed's ``manualSeed`` and split seed (1111 / 42: the harness's defaults)."""
    return dict(
        validation_ratio=0.0,
        split_seed=settings["ocr_split_seed"],
        oversampling_policy=recipe.oversampling_policy,
        augmentation_policy=recipe.augmentation_policy,
        history_sample_line_count=recipe.history_sample_line_count,
        sibling_checkpoint_strategy=recipe.sibling_checkpoint_strategy,
        width_policy=recipe.width_policy,
        lr_scheduler=recipe.lr_scheduler,
        optimizer_name=recipe.optimizer,
        background_plus_rotation_variant_count=recipe.background_plus_rotation_variant_count,
        shuffle_train_each_epoch=recipe.shuffle_train_each_epoch,
        lr=recipe.lr,
        num_iter=recipe.num_iter,
        adam=recipe.optimizer == "adam",
        freeze_batchnorm=recipe.freeze_batchnorm,
        update_retention=recipe.update_retention,
        average_iterates_from=recipe.average_iterates_from,
        serve_retention=recipe.serve_retention,
        replay_all_history=recipe.replay_all_history,
        newest_page_share=recipe.newest_page_share,
        validate_at_checks=recipe.validate_at_checks,
        num_iter_per_history_line=recipe.num_iter_per_history_line,
        max_num_iter=recipe.max_num_iter,
        batch_size=1,
        workers=0,
        valInterval=5,
        manualSeed=settings["ocr_manual_seed"],
    )


def run_ocr_ladder(*, train_ids: tuple[str, ...], prepared_for_step: Callable[[int], dict], recipe, settings: dict,
                   out_dir: Path, fine_tune_fn=None) -> dict:
    """Sequential OCR ladder; step k trains page k with pages 1..k-1 as history, all taken
    from ``prepared_for_step(k)`` (the base crops, or crops re-cut on CRAFT_k)."""
    _ensure_app_import_path()
    if fine_tune_fn is None:
        from recognition.active_learning import fine_tune_checkpoint_on_pages as fine_tune_fn
    kwargs = ocr_finetune_kwargs(recipe, settings)
    current = BASE_OCR_CHECKPOINT
    served: dict[int, Path] = {}
    output: dict[int, Path] = {}
    text: dict[int, list[str]] = {}
    for k, page_id in enumerate(train_ids, start=1):
        prepared = prepared_for_step(k)
        history = [prepared[p] for p in train_ids[: k - 1]]
        result = fine_tune_fn([prepared[page_id]], current, out_dir / "finetune" / f"step_{k:02d}_{page_id}",
                              step_index=k, history_source_pages=history, **kwargs)
        current = Path(result.output_checkpoint)
        output[k] = current
        served[k] = Path(getattr(result, "served_checkpoint", None) or result.output_checkpoint)
        text[k] = _corrected_text_lines([prepared[p] for p in train_ids[:k]])
    return {"served": served, "output": output, "text": text}


def prepare_human_layout_pages(paths: ManuscriptPaths, page_ids, out_dir: Path, heatmaps_dir: Path | None = None) -> dict:
    """Human-corrected baselines cut into OCR lines exactly as the harness does
    (``runners._prepare_gt_layout_pages``), on the stored heatmaps or on ``heatmaps_dir``."""
    effective = paths if heatmaps_dir is None else dataclasses.replace(paths, heatmaps_dir=Path(heatmaps_dir))
    return _prepare_gt_layout_pages(effective, tuple(page_ids), out_dir)


# --------------------------------------------------------------------------- perfect GNN


def transfer_line_labels(gt_page, points_xy: np.ndarray) -> tuple[np.ndarray, dict]:
    """Ground-truth line label of every detected node: matched one-to-one to a corrected
    node within half the line's character spacing, else assigned to a line it lies on,
    else -1 (a stray). The rules of ``craft_ladder.build_synced_gnn_root``, without its
    two node edits (it drops strays and adds the nodes the detector missed)."""
    _ensure_src_path()
    from scipy.optimize import linear_sum_assignment

    from craft_finetuning import metrics as M

    labels = np.full(len(points_xy), -1, dtype=int)
    spacing = M.page_spacing(gt_page)
    matched = np.zeros(len(points_xy), dtype=bool)
    if len(points_xy) and len(gt_page.nodes_xy):
        d = np.linalg.norm(points_xy[:, None, :] - gt_page.nodes_xy[None, :, :], axis=-1)
        cost = np.where(d <= M.MATCH_RADIUS * spacing, d, 1e6)
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols):
            if cost[r, c] < 1e6:
                labels[r] = int(gt_page.node_line[c])
                matched[r] = True
    unmatched = np.flatnonzero(~matched)
    if len(unmatched):
        labels[unmatched] = M.assign_to_lines(gt_page, points_xy[unmatched], spacing)
    stats = {
        "detected_nodes": int(len(points_xy)),
        "corrected_nodes": int(len(gt_page.nodes_xy)),
        "matched": int(matched.sum()),
        "joined_line": int(((labels >= 0) & ~matched).sum()),
        "strays": int((labels < 0).sum()),
        "corrected_nodes_missed": int(len(gt_page.nodes_xy) - matched.sum()),
    }
    return labels, stats


def perfect_gnn_edges(points_xy: np.ndarray, labels: np.ndarray) -> list[dict]:
    """The GNN's own training target: the MST of each line's nodes (strays get none)."""
    _ensure_src_path()
    from types import SimpleNamespace

    from gnn_training.gnn_data_preparation.graph_constructor import create_ground_truth_graph_edges

    edges = create_ground_truth_graph_edges(points_xy, labels, SimpleNamespace(algorithm="mst"))
    return [{"source": int(u), "target": int(v), "label": 1} for u, v in sorted(edges)]


def transfer_cuts(gt_xml_path: Path, labels: np.ndarray, gt_node_line: np.ndarray | None = None) -> tuple[list[dict], dict]:
    """The page's human circle cuts, re-attached to the same ground-truth lines' new nodes.
    ``gt_node_line`` (the corrected graph's line labels) checks that a cut's own node
    indices lie on the line its ``resolved_line_numeric_id`` names."""
    _ensure_app_import_path()
    from recognition.line_segmentation.reading_direction import (
        default_reading_direction_metadata_path,
        load_reading_direction_metadata,
    )

    payload = load_reading_direction_metadata(default_reading_direction_metadata_path(gt_xml_path))
    cuts, dropped, mismatched = [], 0, 0
    for annotation in payload.get("line_annotations") or []:
        line = annotation.get("resolved_line_numeric_id")
        own = [int(i) for i in annotation.get("component_node_indices") or []]
        if gt_node_line is not None and own and line is not None:
            valid = [i for i in own if 0 <= i < len(gt_node_line)]
            if not valid or np.bincount(gt_node_line[valid] - gt_node_line.min()).argmax() + gt_node_line.min() != int(line):
                mismatched += 1
        nodes = [int(i) for i in np.flatnonzero(labels == int(line))] if line is not None else []
        if not nodes:
            dropped += 1
            continue
        cut = {k: v for k, v in annotation.items() if k not in ("resolved_line_numeric_id", "status", "component_overlap_ratio")}
        cut["component_node_indices"] = nodes
        cuts.append(cut)
    return cuts, {"human_cuts": len(payload.get("line_annotations") or []), "cuts_transferred": len(cuts),
                  "cuts_dropped": dropped, "cuts_line_id_mismatch": mismatched}


def prepare_perfect_gnn_layout_pages(*, paths: ManuscriptPaths, fold: Fold, preparation_dir: Path,
                                     craft_artifacts_dir: Path | None = None) -> tuple[dict, dict]:
    """Test pages laid out by a perfect GNN on the base (stored) or CRAFT_k detection."""
    _ensure_app_import_path()
    _ensure_src_path()
    from gnn_inference import generate_xml_and_images_for_page

    from craft_finetuning.pages import load_page

    from .craft_ladder import overlay

    manuscript_root = _copy_raw_manuscript_for_auto_layout(paths, preparation_dir / "manuscript")
    if craft_artifacts_dir is not None:
        overlay(Path(craft_artifacts_dir), manuscript_root, fold.test_page_ids)
    line_segmentation_args = _load_manuscript_line_segmentation_args(manuscript_root)
    stats = {}
    for page_id in fold.test_page_ids:
        data_dir = manuscript_root / "gnn-dataset"
        unnormalized = np.loadtxt(data_dir / f"{page_id}_inputs_unnormalized.txt", ndmin=2)
        normalized = np.loadtxt(data_dir / f"{page_id}_inputs_normalized.txt", ndmin=2)
        dims = np.loadtxt(data_dir / f"{page_id}_dims.txt")
        points_xy = unnormalized[:, :2] if len(unnormalized) else np.zeros((0, 2))
        gt_page = load_page(paths.root, page_id)
        labels, page_stats = transfer_line_labels(gt_page, points_xy)
        edges = perfect_gnn_edges(points_xy, labels)
        cuts, cut_stats = transfer_cuts(paths.pagexml_dir / f"{page_id}.xml", labels, gt_page.node_line)
        # nodes in the GUI's image space, exactly as run_gnn_prediction_for_page builds them
        max_dimension = max(float(dims[0]) * 2, float(dims[1]) * 2)
        nodes = [{"x": float(p[0]) * max_dimension, "y": float(p[1]) * max_dimension, "s": 0.0} for p in normalized]
        stray_label = (int(labels.max()) + 1) if len(labels) else 0
        node_labels = []
        for value in labels:
            if value < 0:
                node_labels.append(stray_label)
                stray_label += 1
            else:
                node_labels.append(int(value))
        generate_xml_and_images_for_page(
            str(manuscript_root), page_id, node_labels, edges, line_segmentation_args,
            textbox_labels=[0] * len(nodes), nodes=nodes, text_content={}, reading_direction_annotations=cuts,
            strategy_name=runners.HARNESS_TEXT_LINE_STRATEGY,
        )
        stats[page_id] = {**page_stats, **cut_stats, "gt_lines": int(len(set(gt_page.node_line.tolist()))),
                          "perfect_gnn_edges": len(edges)}
    prepared = {
        page_id: _prepare_generated_layout_page(
            manuscript_root=manuscript_root, page_id=page_id,
            source_xml_dir=preparation_dir / "ocr_source_page_xml", prepared_root=preparation_dir / "ocr_prepared_pages",
        )
        for page_id in fold.test_page_ids
    }
    return prepared, stats


# --------------------------------------------------------------------------- checks


def crop_change_summary(base_pages: dict, other_pages: dict, page_ids) -> dict:
    """How many OCR line crops differ (by pixels) between two preparations of the same pages."""
    from PIL import Image

    out = {"lines": 0, "changed": 0, "only_in_base": 0, "only_in_other": 0, "per_page": {}}
    for page_id in page_ids:
        a, b = base_pages[page_id], other_pages[page_id]
        ra = {r.line_custom: r for r in a.records if r.flat_image_rel_path}
        rb = {r.line_custom: r for r in b.records if r.flat_image_rel_path}
        changed = 0
        for key in set(ra) & set(rb):
            ia = np.asarray(Image.open(Path(a.finetune_dataset_dir) / ra[key].flat_image_rel_path).convert("L"))
            ib = np.asarray(Image.open(Path(b.finetune_dataset_dir) / rb[key].flat_image_rel_path).convert("L"))
            changed += int(ia.shape != ib.shape or not np.array_equal(ia, ib))
        out["lines"] += len(set(ra) | set(rb))
        out["changed"] += changed
        out["only_in_base"] += len(set(ra) - set(rb))
        out["only_in_other"] += len(set(rb) - set(ra))
        out["per_page"][page_id] = {"lines": len(ra), "changed": changed}
    return out


def prediction_summary(prediction_dir: Path, page_ids) -> dict:
    import xml.etree.ElementTree as ET

    lines = chars = double = paired_singles = missing = 0
    for page_id in page_ids:
        path = Path(prediction_dir) / f"{page_id}.xml"
        if not path.exists():
            missing += 1
            continue
        for el in ET.parse(path).getroot().iter():
            if el.tag.endswith("Unicode"):
                text = el.text or ""
                lines += 1
                chars += len(text)
                double += text.count("॥")
                paired_singles += text.count("।।")
    return {"pages_missing": missing, "lines": lines, "chars": chars, "double_dandas": double, "unpaired_double_dandas": paired_singles}


# --------------------------------------------------------------------------- provenance

INPUT_PARTS = ("images_resized", "heatmaps", "gnn-dataset", "layout_analysis_output/gnn-format",
               "layout_analysis_output/page-xml-format", "processing_settings.json")


def _tree_sha256(files: dict[str, str]) -> str:
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(f"{rel}\0{files[rel]}\n".encode())
    return h.hexdigest()


def input_hashes(root: Path) -> dict:
    """One tree hash (over relative path and file sha256) per input part of a manuscript:
    the ground truth (corrected PAGE-XML, reading-direction metadata, corrected graphs), the
    images, the stored detection and the processing settings."""
    root = Path(root)
    out = {}
    for part in INPUT_PARTS:
        path = root / part
        if path.is_file():
            out[part] = _sha256(path)
        elif path.is_dir():
            files = {p.relative_to(path).as_posix(): _sha256(p) for p in sorted(path.rglob("*")) if p.is_file()}
            out[part] = {"files": len(files), "tree_sha256": _tree_sha256(files)}
        else:
            out[part] = None
    return out


def loaded_code_sha256() -> dict:
    """sha256 of every Python module this process imported from the repository (or from the
    snapshot it runs from): the code the fold actually ran."""
    root = REPO_ROOT.resolve()
    out = {}
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if not file or not file.endswith(".py"):
            continue
        path = Path(file).resolve()
        if path.is_relative_to(root):
            out[path.relative_to(root).as_posix()] = _sha256(path)
    return dict(sorted(out.items()))


def code_provenance() -> dict:
    """Where the code came from: a frozen snapshot (``expc_snapshot.py``) or the live repo."""
    meta_path = REPO_ROOT / "SNAPSHOT.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {"snapshot": str(REPO_ROOT), "tree_sha256": meta["tree_sha256"], "git_head": meta["git_head"],
                "created_at": meta["created_at"], "uncommitted_paths": len(meta["git_status"])}
    return {"snapshot": None, "live_repo": str(REPO_ROOT)}


def enable_determinism() -> None:
    """PyTorch's deterministic algorithms (warn-only: OCR training's CTC loss and adaptive
    average pooling have no deterministic GPU backward, so OCR still varies run to run;
    probe of 2026-11-15: CRAFT then repeats bit for bit, GNN weights to ~1e-6)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def deterministic_state() -> dict:
    import torch

    return {"deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def orientation_summary(per_line_predictions) -> dict:
    """The OCR orientation check of one cell (``recognition/auto_orientation.py``): lines it
    looked at, and the lines whose 180-degree reading it kept."""
    checked = [line for line in per_line_predictions if line.get("auto_orientation")]
    rotated = [line for line in checked if line["auto_orientation"]["selected_transform"] != "identity"]
    return {"checked": len(checked), "rotated": len(rotated),
            "rotated_lines": [[line["page_id"], line["line_custom"], line["auto_orientation"]["reason"]] for line in rotated]}


# --------------------------------------------------------------------------- fold


def run_fold(*, paths: ManuscriptPaths, fold: Fold, seed: int, fold_dir: Path, depths=DEPTHS, smoke: bool = False,
             max_test_pages: int | None = None, keep_checkpoints: bool = False, coupling_2x2: bool = False,
             design: str | None = None, deterministic: bool = False, recipes: Recipes = DEFAULT_RECIPES) -> dict:
    import torch

    _ensure_app_import_path()
    from recognition.active_learning import generate_prediction_pagexmls

    if max_test_pages:
        fold = Fold(fold_id=fold.fold_id, train_page_ids=fold.train_page_ids, test_page_ids=fold.test_page_ids[:max_test_pages])
    depth = max(depths)
    train_ids = tuple(fold.train_page_ids[:depth])
    started = time.time()
    shutil.rmtree(fold_dir, ignore_errors=True)
    fold_dir.mkdir(parents=True)
    settings = seed_settings(seed, recipes.gnn_config_path)
    select_ocr_recipe_revision(recipes.ocr)
    runners.select_crop_overrides(recipes.crop_dict())
    recipe = _load_gui_runtime_ocr_recipe()
    if smoke:
        recipe = dataclasses.replace(recipe, num_iter=5, num_iter_per_history_line=None, max_num_iter=None)
    if recipe.decoder != "char_lm_beam" or recipe.width_policy != "batch_max_pad":
        raise AssertionError(f"unexpected OCR recipe {recipe.to_dict()}")
    if deterministic:
        enable_determinism()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gnn_config = write_seeded_gnn_config(seed, fold_dir / "configs", smoke=smoke, gnn_config=recipes.gnn_config_path)
    timings, checks = {}, {"fold": {"train_page_ids": list(fold.train_page_ids), "test_page_ids": list(fold.test_page_ids)}}

    def timed(name, fn):
        t0 = time.time()
        value = fn()
        timings[name] = round(time.time() - t0, 1)
        print(f"[{paths.manuscript_id} seed {seed} {fold.fold_id}] {name}: {timings[name]} s", flush=True)
        return value

    # 1. CRAFT_k and its detections
    craft = timed("craft_ladder", lambda: run_incremental_craft_ladder(
        paths=paths, fold=fold, depth=depth, seed=settings["craft_seed"], out_dir=fold_dir / "craft", device=device, smoke=smoke,
        craft_recipe=recipes.craft, min_distance_override=recipes.min_distance))
    craft_dir = {k: Path(v["step_dir"]) for k, v in craft.items()}  # 0: the base detector (CRAFT off)
    checks["craft_fusion"] = {k: [{"page_id": w["page_id"], "nodes": w["nodes"], **w["fusion"]} for w in v["written"]]
                              for k, v in craft.items()}
    checks["stored_vs_fresh_base_detection"] = craft[0]["stored_vs_fresh"]

    # 2. GNN ladders
    from .craft_ladder import build_synced_gnn_root

    corrected = paths.root / "layout_analysis_output" / "gnn-format"
    gnn_unsynced = timed("gnn_unsynced", lambda: run_gnn_ladder(
        train_ids=train_ids, source_dir_for_step=lambda k: corrected, config_path=gnn_config,
        base_checkpoint=PRETRAINED_GNN_MODEL, out_dir=fold_dir / "gnn_unsynced"))
    sync_reports = {}

    def synced_source(k):
        root = build_synced_gnn_root(paths=paths, train_page_ids=train_ids[:k], craft_dir=craft_dir[k],
                                     output_root=fold_dir / "gnn_synced" / "sync_roots" / f"step_{k:02d}")
        sync_reports[k] = json.loads((root / "gnn_sync_report.json").read_text(encoding="utf-8"))
        return root / "layout_analysis_output" / "gnn-format"

    gnn_synced = timed("gnn_synced", lambda: run_gnn_ladder(
        train_ids=train_ids, source_dir_for_step=synced_source, config_path=gnn_config,
        base_checkpoint=PRETRAINED_GNN_MODEL, out_dir=fold_dir / "gnn_synced"))
    checks["gnn_sync"] = sync_reports

    # 3. OCR ladders
    base_train_pages = timed("prepare_base_crops", lambda: prepare_human_layout_pages(
        paths, train_ids, fold_dir / "ocr_base" / "prepared", heatmaps_dir=craft_dir[0] / "heatmaps"))
    recut_pages = {}

    def recut_for_step(k):
        recut_pages[k] = prepare_human_layout_pages(paths, train_ids[:k], fold_dir / "ocr_recut" / "prepared" / f"step_{k:02d}",
                                                    heatmaps_dir=craft_dir[k] / "heatmaps")
        return recut_pages[k]

    ocr_base = timed("ocr_base_crops", lambda: run_ocr_ladder(
        train_ids=train_ids, prepared_for_step=lambda k: base_train_pages, recipe=recipe, settings=settings,
        out_dir=fold_dir / "ocr_base"))
    ocr_recut = timed("ocr_recut", lambda: run_ocr_ladder(
        train_ids=train_ids, prepared_for_step=recut_for_step, recipe=recipe, settings=settings,
        out_dir=fold_dir / "ocr_recut"))
    checks["recut_crops"] = {k: crop_change_summary(base_train_pages, recut_pages[k], train_ids[:k]) for k in recut_pages}
    if any(ocr_base["text"][k] != ocr_recut["text"][k] for k in ocr_base["text"]):
        raise AssertionError("re-cut changed the training text; only crop geometry may change")

    # 4. Test-page layouts (only those some evaluated cell reads)
    design = design or ("coupling_2x2" if coupling_2x2 else "main")
    rows = cell_table(depths, design=design)
    arms = {row["arm"] for row in rows}
    layouts = fold_dir / "layouts"
    gnn_checkpoint = {"pre": lambda k: PRETRAINED_GNN_MODEL, "gnnu": lambda k: gnn_unsynced["checkpoints"][k],
                      "gnns": lambda k: gnn_synced["checkpoints"][k]}
    order = {("base", "pre"): 0, ("craft", "pre"): 1, ("base", "gnnu"): 2, ("craft", "gnns"): 3, ("craft", "gnnu"): 4,
             ("craft_basecut", "gnnu"): 5}
    artifacts = {"base": lambda k: craft_dir[0], "craft": lambda k: craft_dir[k],
                 "craft_basecut": lambda k: build_basecut_artifacts(craft_dir[0], craft_dir[k],
                                                                    fold_dir / "craft" / f"basecut_{k:02d}", fold.test_page_ids)}
    pred = {}
    for key in sorted({pred_layout_key(r["cell"], r["depth"]) for r in rows if r["arm"] == "pred"},
                      key=lambda t: (t[2], order[t[:2]])):
        detection, gnn, k = key
        name = pred_layout_name(key)
        pred[key] = timed(f"layout_{name}", lambda: _prepare_annotation_tool_predicted_layout_pages(
            paths=paths, fold=fold, preparation_dir=layouts / name, gnn_model_path=gnn_checkpoint[gnn](k),
            gnn_config_path=PRETRAINED_GNN_CONFIG, craft_artifacts_dir=artifacts[detection](k)))
    basecut = [key for key in pred if key[0] == "craft_basecut"]
    if basecut:
        # same lines as the CRAFT_k layout, only the heatmap that cuts them differs
        checks["basecut"] = {key[2]: {
            "baselines": baseline_identity(layouts / pred_layout_name(("craft", key[1], key[2])),
                                           layouts / pred_layout_name(key), fold.test_page_ids),
            "test_crops": crop_change_summary(pred[("craft", key[1], key[2])], pred[key], fold.test_page_ids),
        } for key in basecut}
    pgnn, human, pgnn_stats = {}, {}, {}
    for k in ((0, *depths) if "pgnn" in arms else ()):
        pgnn[k], pgnn_stats[k] = timed(f"layout_pgnn_{'base' if k == 0 else f'craft{k}'}", lambda: prepare_perfect_gnn_layout_pages(
            paths=paths, fold=fold, preparation_dir=layouts / f"pgnn_{'base' if k == 0 else f'craft{k}'}",
            craft_artifacts_dir=craft_dir[k]))
    for k in ((0, *depths) if "human" in arms else ()):
        human[k] = timed(f"layout_human_{'base' if k == 0 else f'craft{k}'}", lambda: prepare_human_layout_pages(
            paths, fold.test_page_ids, layouts / f"human_{'base' if k == 0 else f'craft{k}'}",
            heatmaps_dir=craft_dir[k] / "heatmaps"))
    if pgnn:
        checks["perfect_gnn"] = pgnn_stats
    if human:
        checks["human_test_crops_craft_vs_base"] = {k: crop_change_summary(human[0], human[k], fold.test_page_ids) for k in depths}

    # 5. Predictions, one per cell
    def layout_for(arm, cell, k):
        if arm == "pred":
            return pred[pred_layout_key(cell, k)]
        table = pgnn if arm == "pgnn" else human
        return table[k if cell_flags(cell)["craft"] else 0]

    def ocr_for(cell, k):
        """(checkpoint, decoder text). Like the GUI (``ocr_active_learning_runtime.recognition_decoder``),
        recognition decodes with the character LM of the corrected text of pages 1..k whether or
        not the OCR is fine-tuned; greedily only before any page is corrected (depth 0)."""
        ladder = {None: None, "base": ocr_base, "recut": ocr_recut}[ocr_ladder_name(cell)]
        text = ocr_base["text"][k] if k > 0 else None
        if ladder is None:
            return BASE_OCR_CHECKPOINT, text
        return ladder["served"][k], text

    records, predictions = [], {}
    for row in rows:
        arm, cell, k = row["arm"], row["cell"], row["depth"]
        test_pages = layout_for(arm, cell, k)
        checkpoint, decoder_text = ocr_for(cell, k)
        prediction_dir = fold_dir / "predictions" / row["method_id"]
        decoder_kwargs = {"decoder_text_lines": decoder_text} if decoder_text else {}
        t0 = time.time()
        prediction = generate_prediction_pagexmls(checkpoint, {p: test_pages[p] for p in fold.test_page_ids},
                                                  prediction_dir, width_policy=recipe.width_policy, **decoder_kwargs)
        spec = MethodSpec(method_id=row["method_id"], display_name=row["method_id"], uses_gt_layout=arm == "human",
                          uses_finetuning=k > 0, finetune_page_count=k)
        cell_records = evaluate_prediction_folder(paths=paths, fold=fold, method=spec,
                                                  prediction_dir=Path(prediction.prediction_folder))
        for record in cell_records:
            record.update({"experiment": "C", "seed": seed, "arm": arm, "cell": cell, "depth": k})
        records.extend(cell_records)
        predictions[row["method_id"]] = {"checkpoint": str(checkpoint), "decoder": "char_lm_beam" if decoder_text else "greedy",
                                         "seconds": round(time.time() - t0, 1),
                                         "orientation": orientation_summary(prediction.per_line_predictions),
                                         **prediction_summary(Path(prediction.prediction_folder), fold.test_page_ids)}
    timings["predictions_and_scoring"] = round(sum(v["seconds"] for v in predictions.values()), 1)
    checks["predictions"] = predictions

    summary = {}
    for row in rows:
        cell_records = [r for r in records if r["method_id"] == row["method_id"]]
        agg = aggregate_page_records(cell_records)
        summary[row["method_id"]] = {**row, "pages": len(cell_records), "micro_page_cer": agg.get("micro_page_cer"),
                                     "textedit_all_page_avg": agg.get("textedit_all_page_avg"),
                                     "devanagari_textedit_all_page_avg": agg.get("devanagari_textedit_all_page_avg"),
                                     "object_g_f1_50": agg.get("object_g_f1_50"), "pixel_f1": agg.get("pixel_f1")}
    with (fold_dir / "records.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    _write_json(fold_dir / "summary.json", summary)
    _write_json(fold_dir / "checks.json", checks)

    keep = set()
    if keep_checkpoints:
        keep |= {gnn_unsynced["checkpoints"][depth], gnn_synced["checkpoints"][depth],
                 ocr_base["served"][depth], ocr_base["output"][depth], ocr_recut["served"][depth], ocr_recut["output"][depth]}
        if craft[depth]["checkpoint"]:
            keep.add(Path(craft[depth]["checkpoint"]))
    cleanup = cleanup_fold(fold_dir, keep=keep)
    manifest = {
        "experiment": "C", "manuscript": paths.manuscript_id, "fold_id": fold.fold_id, "seed": seed, "settings": settings,
        "depths": list(depths), "smoke": smoke, "max_test_pages": max_test_pages,
        "design": design, "arms": sorted(arms), "deterministic": deterministic_state(),
        "craft_recipe": recipes.craft, "ocr_recipe": recipes.ocr, "ocr_recipe_fields": recipe.to_dict(),
        "recipes": recipes.manifest(), "crop_overrides_applied": runners.active_crop_overrides(),
        "gnn_config": str(gnn_config), "canonical_gnn_config": str(CANONICAL_GNN_CONFIG),
        "base_ocr_checkpoint_sha256": _sha256(BASE_OCR_CHECKPOINT), "pretrained_gnn_sha256": _sha256(PRETRAINED_GNN_MODEL),
        "device": str(device), "timings_seconds": timings, "total_seconds": round(time.time() - started, 1),
        "cuda_peak_mb": ({"allocated": round(torch.cuda.max_memory_allocated() / 2**20),
                          "reserved": round(torch.cuda.max_memory_reserved() / 2**20)} if device.type == "cuda" else None),
        "code_provenance": code_provenance(), "loaded_code_sha256": loaded_code_sha256(),
        "input_sha256": input_hashes(paths.root),
        "folds_file_sha256": _sha256(FOLDS_DIR / f"{paths.manuscript_id}.json"),
        "cleanup": cleanup, "code_sha256": {p.name: _sha256(p) for p in (
            Path(__file__), Path(runners.__file__), REPO_ROOT / "experiments/downstream_ocr/craft_ladder.py")},
    }
    _write_json(fold_dir / "manifest.json", manifest)
    _write_json(fold_dir / "DONE.json", {"finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    return summary


def cleanup_fold(fold_dir: Path, keep=frozenset()) -> dict:
    """Delete the fold's model checkpoints and LMDBs (after recording their SHA-256s),
    except ``keep``. Refuses to touch anything outside the experiment cleanup zones."""
    fold_dir = Path(fold_dir).resolve()
    if not any(str(fold_dir).startswith(str(root.resolve()) + os.sep) for root in CLEANUP_ROOTS):
        raise RuntimeError(f"refusing to clean outside the experiment zones: {fold_dir}")
    keep = {Path(p).resolve() for p in keep}
    deleted, kept, freed = [], [], 0
    for path in sorted(fold_dir.rglob("*")):
        if path.is_file() and path.suffix in (".pth", ".pt"):
            entry = {"path": str(path.relative_to(fold_dir)), "sha256": _sha256(path), "bytes": path.stat().st_size}
            if path.resolve() in keep:
                kept.append(entry)
                continue
            freed += entry["bytes"]
            path.unlink()
            deleted.append(entry)
    for path in sorted(fold_dir.rglob("lmdb"), reverse=True):
        if path.is_dir():
            freed += sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
            shutil.rmtree(path)
    return {"deleted_checkpoints": deleted, "kept_checkpoints": kept, "freed_bytes": freed}


# --------------------------------------------------------------------------- CLI


def root_design_guard(output_root: Path, design: str, smoke: bool) -> None:
    """One output root holds one design (a fold run deletes its directory first): the two
    fixed roots belong to their designs, any other root is claimed by its first run
    (``_design.json``) and refused to any other design."""
    fixed = {OUTPUT_ROOT.resolve(): "main", COUPLING_OUTPUT_ROOT.resolve(): "coupling_2x2"}
    root = Path(output_root).resolve()
    if root in fixed:
        if fixed[root] != design:
            sys.exit(f"design {design!r} must not write to {root} (the {fixed[root]!r} root)")
        return
    if design == "main" and not smoke:
        sys.exit(f"the main design writes only to {OUTPUT_ROOT} (or a smoke root)")
    marker = root / "_design.json"
    if marker.exists():
        claimed = json.loads(marker.read_text(encoding="utf-8"))["design"]
        if claimed != design:
            sys.exit(f"{root} holds design {claimed!r}, not {design!r}")
        return
    root.mkdir(parents=True, exist_ok=True)
    _write_json(marker, {"design": design, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})


def root_recipes_guard(output_root: Path, recipes: Recipes, smoke: bool) -> None:
    """One output root holds one recipe set, so a root's folds are always comparable: the
    two fixed roots and any root that already holds revision-2 folds without a marker take
    only the default recipes; any other root is claimed by its first run (``_recipes.json``)
    and refused to a different recipe set."""
    root = Path(output_root).resolve()
    identity = recipes.identity()
    if root in {OUTPUT_ROOT.resolve(), COUPLING_OUTPUT_ROOT.resolve()}:
        if not recipes.is_default():
            sys.exit(f"{root} holds the default recipes only")
        return
    marker = root / "_recipes.json"
    if marker.exists():
        claimed = json.loads(marker.read_text(encoding="utf-8"))["identity"]
        if claimed != identity:
            sys.exit(f"{root} holds recipes {claimed}, not {identity}")
        return
    if any(root.glob("*/seed_*/fold_*/DONE.json")) and not recipes.is_default():
        sys.exit(f"{root} already holds folds run with the default recipes (no _recipes.json)")
    root.mkdir(parents=True, exist_ok=True)
    _write_json(marker, {"identity": identity, "recipes": recipes.manifest(), "smoke": smoke,
                         "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})


def recipes_from_args(args) -> Recipes:
    recipes = Recipes.build(craft=args.craft_recipe, gnn_config=args.gnn_config, ocr=args.ocr_recipe,
                            crop_overrides=load_crop_overrides(args.crop_overrides),
                            min_distance=getattr(args, "min_distance", None))
    validate_recipes(recipes)
    return recipes


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manuscript", required=True, choices=MANUSCRIPTS)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    parser.add_argument("--fold-id", action="append", dest="fold_ids", help="default: all five")
    parser.add_argument("--design", choices=DESIGNS, help="default main (coupling_2x2 with --coupling-2x2)")
    parser.add_argument("--output-root", help=f"default {OUTPUT_ROOT} (main), {COUPLING_OUTPUT_ROOT} (coupling_2x2); "
                                              "required for full")
    parser.add_argument("--coupling-2x2", action="store_true", help="same as --design coupling_2x2")
    parser.add_argument("--no-deterministic", dest="deterministic", action="store_false",
                        help="leave PyTorch's nondeterministic GPU algorithms on (default: deterministic mode)")
    parser.add_argument("--smoke", action="store_true", help="tiny training budgets, to test the plumbing only")
    parser.add_argument("--max-test-pages", type=int)
    parser.add_argument("--depths", type=int, nargs="+", default=list(DEPTHS))
    parser.add_argument("--redo", action="store_true", help="rerun folds that already have DONE.json")
    # recipe switches (autonomous recipe search, EXPERIMENT_C.md); defaults = revision 2
    parser.add_argument("--craft-recipe", help=f"craft_finetuning.recipes name (default {CRAFT_RECIPE}; must detect anchored)")
    parser.add_argument("--gnn-config", help=f"GNN fine-tuning YAML (default {CANONICAL_GNN_CONFIG.relative_to(REPO_ROOT)})")
    parser.add_argument("--ocr-recipe", help=f"OCR_RECIPE_REVISIONS name (default {OCR_RECIPE})")
    parser.add_argument("--crop-overrides", help="JSON object or a JSON file: production line-segmentation strategy "
                                                 "config keys applied on top of each manuscript's line_segmentation_args "
                                                 "(default: none)")
    parser.add_argument("--min-distance", type=int, help="CRAFT peak window for every detection and the target rules "
                                                         "(default: the manuscript's processing_settings.json)")
    args = parser.parse_args(argv)
    recipes = recipes_from_args(args)
    if args.coupling_2x2 and args.design not in (None, "coupling_2x2"):
        sys.exit("--coupling-2x2 contradicts --design")
    design = args.design or ("coupling_2x2" if args.coupling_2x2 else "main")
    if design == "full" and not args.output_root:
        sys.exit("--design full needs its own --output-root")
    output_root = Path(args.output_root or (COUPLING_OUTPUT_ROOT if design == "coupling_2x2" else OUTPUT_ROOT))
    root_design_guard(output_root, design, args.smoke)
    root_recipes_guard(output_root, recipes, args.smoke)
    print(f"recipes: {recipes.manifest()}", flush=True)
    if args.deterministic:
        enable_determinism()  # before anything touches CUDA (cuBLAS reads its workspace setting once)
    paths = default_manuscript_paths(REPO_ROOT / "app" / "input_manuscripts" / args.manuscript)
    folds = load_experiment_a_folds(paths)
    if args.fold_ids:
        folds = tuple(f for f in folds if f.fold_id in args.fold_ids)
    for fold in folds:
        fold_dir = output_root / args.manuscript / f"seed_{args.seed}" / fold.fold_id
        if (fold_dir / "DONE.json").exists() and not args.redo:
            print(f"skip {fold_dir} (done)")
            continue
        run_fold(paths=paths, fold=fold, seed=args.seed, fold_dir=fold_dir, depths=tuple(sorted(args.depths)),
                 smoke=args.smoke, max_test_pages=args.max_test_pages,
                 keep_checkpoints=(args.seed == REFERENCE_SEED and fold.fold_id == "fold_1" and not args.smoke),
                 design=design, deterministic=args.deterministic, recipes=recipes)


if __name__ == "__main__":
    main()

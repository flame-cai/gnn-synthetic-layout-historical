"""Experiment D: a small, fast CRAFT fine-tuning verifier on a toy manuscript.

Spec, decisions and results: ``EXPERIMENT_D.md`` next to this file. Built 2026-11-19 for the
toy manuscript ``app/input_manuscripts/craft_toy_data``: two identical pages, one line "ककक"
whose base CRAFT detection has two nodes for three characters. Page 1 is the fine-tuning
page, page 2 the evaluation page; both have human corrections drawn as boxes and gold
transcriptions in their PAGE-XML.

A **CRAFT cell** = a CRAFT arm (no fine-tuning, or a ``craft_finetuning.recipes`` recipe plus
research overrides of its targets and detection-time fusion; ``CANDIDATES``) x a CRAFT seed.
Per cell:

1. CRAFT is fine-tuned on the training page as the GUI's first ``craft_fine_tune`` job does
   (``craft_active_learning_runtime.run_craft_finetune_job``): init and teacher are the base
   checkpoint, edit targets come from the page's frozen detection map.
2. The evaluation page is detected as the GUI's just-in-time detection does
   (``craft_detection._detect_page``): anchored fusion with the arm's fusion settings, or
   the editor alone when its fusion is disabled; no fine-tuning is the base detection.
3. The pretrained GNN forms lines, the GUI's text-line strategy (v2) builds the PAGE-XML and
   crops, and every OCR arm reads them with every decoder: TextEdit and Page CER against the
   evaluation page's gold. GNN fine-tuning is not an arm: its data builder needs at least 10
   nodes per page (``gnn_preprocessing_v2.yaml``), and the toy pages have 3.

OCR arms: ``base`` (the pretrained checkpoint) and ``ft`` (fine-tuned on the training page with
``improved_recipe_6`` from its committed crops, as the GUI's OCR active learning does).
Decoders: ``greedy`` and ``lm`` (the GUI's char-LM beam over the committed training-page
text; on this toy that text equals the evaluation gold, so ``lm`` can leak the answer).

A **crop cell** reads the evaluation page's own human layout with the base OCR, cutting the
polygons on the production map (the page's CRAFT heatmap) or on the CRAFT label map (the
``box_mode="replace"`` training target: drawn boxes as Gaussians, deleted detections removed,
kept detections as CRAFT drew them), in the real page and in a stress scenario where CRAFT's
map has lost the ink of every boxed character that had no raw peak (a character CRAFT missed).

Usage (GPU picked by ``CUDA_VISIBLE_DEVICES``; outputs under ``app/tests/logs/expD/<run>``)::

    python experiments/downstream_ocr/experiment_d.py --run baseline --seeds 1111,2222,3333
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_ROOT = REPO_ROOT / "app" / "input_manuscripts" / "craft_toy_data"
DEFAULT_OUT = REPO_ROOT / "app" / "tests" / "logs" / "expD"
STRATEGY = "local_polygons_stable_unwrap_v2"  # the GUI's text-line strategy (the harnesses' v1 is not used here)
OCR_RECIPE = "improved_recipe_6"  # the GUI's OCR recipe revision
NODE_MATCH_PX = 4.0  # diagnostics: a peak within this many heatmap px of a node matches it

# CRAFT arms: a recipe plus overrides of its TargetConfig ("target") and FusionConfig ("fusion").
_BOX = {"box_mode": "replace"}
_ADD = {"add_min_frac": 0.5, "add_base_max": 1.0}
CANDIDATES: dict[str, dict | None] = {
    "none": None,  # no CRAFT fine-tuning: the base detector
    "craft_recipe_3": {"recipe": "craft_recipe_3"},  # the GUI's recipe until 2026-11-19 (box-aware moves, anchored)
    "craft_recipe_4": {"recipe": "craft_recipe_4"},  # the GUI's recipe since 2026-11-19 (gold boxes, detects alone)
    "expc_craft_rot": {"recipe": "expc_craft_rot"},  # Experiment C's winner (rot_topo's CRAFT)
    "craft_recipe_1": {"recipe": "craft_recipe_1"},  # no moves; the editor replaces the base
    "r3_add": {"recipe": "craft_recipe_3", "fusion": _ADD},  # fusion fix only
    "r3_zone": {"recipe": "craft_recipe_3", "fusion": {"zone_tau": 0.2}},  # fusion fix only
    "rot_add": {"recipe": "expc_craft_rot", "fusion": _ADD},  # fusion fix on Experiment C's winner
    "rot_zone": {"recipe": "expc_craft_rot", "fusion": {"zone_tau": 0.2}},  # fusion fix on Experiment C's winner
    "r3_box": {"recipe": "craft_recipe_3", "target": _BOX},  # target fix only
    "r3_box_add": {"recipe": "craft_recipe_3", "target": _BOX, "fusion": _ADD},
    "r3_box_zone": {"recipe": "craft_recipe_3", "target": _BOX, "fusion": {"zone_tau": 0.2}},
    "r3_box_nofuse": {"recipe": "craft_recipe_3", "target": _BOX, "fusion": {"enabled": False}},
    # registered research recipes (src/craft_finetuning/recipes.py; expc_craft_rot + gold boxes + a rule)
    "expd_box_zone": {"recipe": "expd_box_zone"},
    "expd_box_add": {"recipe": "expd_box_add"},
    "expd_box_kept_zone": {"recipe": "expd_box_kept_zone"},
    # round 2 (stricter thresholds after the dense screen)
    "expd_box_zone50": {"recipe": "expd_box_zone50"},
    "expd_box_kept_zone50": {"recipe": "expd_box_kept_zone50"},
    "expd_box_addv": {"recipe": "expd_box_addv"},
    # the user's rule (box always trains; a re-boxed deleted node contributes nothing), per detection rule
    "expd_gold_anchored": {"recipe": "expd_gold_anchored"},
    "expd_gold_zone50": {"recipe": "expd_gold_zone50"},
    "expd_gold_kept_zone50": {"recipe": "expd_gold_kept_zone50"},
    "expd_gold_nofuse": {"recipe": "expd_gold_nofuse"},
    # fresh round (minimal deviation from craft_recipe_3; zones behind the box gate)
    "expd_gold_min": {"recipe": "expd_gold_min"},
    "expd_gold_min_kept": {"recipe": "expd_gold_min_kept"},
    "expd_gold_min_nofuse": {"recipe": "expd_gold_min_nofuse"},
    "expd_gold_min_kept_nofuse": {"recipe": "expd_gold_min_kept_nofuse"},
}


# --------------------------------------------------------------------------- setup


def _imports():
    from experiments.downstream_ocr import experiment_c as C
    from experiments.downstream_ocr import runners as R

    R._ensure_app_import_path()
    C._ensure_src_path()
    return C, R


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception as exc:  # pragma: no cover
        return f"<git failed: {exc}>"


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def craft_arm_configs(name: str, seed: int, smoke: bool = False):
    """(RecipeConfig, FusionConfig) of a CRAFT arm, or (None, None) for "none"."""
    from craft_finetuning.recipes import fusion_config, recipe_config

    spec = CANDIDATES[name]
    if spec is None:
        return None, None
    cfg = recipe_config(spec["recipe"])
    cfg = dataclasses.replace(cfg, seed=int(seed), target=dataclasses.replace(cfg.target, **spec.get("target", {})))
    if smoke:
        cfg = dataclasses.replace(cfg, steps=2, steps_per_extra_page=0, max_steps=2)
    fusion = dataclasses.replace(fusion_config(spec["recipe"]), **spec.get("fusion", {}))
    return cfg, fusion


def frozen_detection_map(root: Path, page_id: str) -> tuple[np.ndarray | None, dict]:
    """The page's frozen JIT detection map (what the GUI's CRAFT job trains on), or None."""
    provenance_path = root / "craft_detection" / "pages" / f"{page_id}.json"
    if not provenance_path.exists():
        return None, {}
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    rel = (provenance.get("region_score") or {}).get("path")
    if not provenance.get("frozen") or not rel or not (root / rel).exists():
        return None, provenance
    with np.load(root / rel) as npz:
        return np.asarray(npz["region_score"], dtype=np.float32), provenance


def blobs_per_node(score: np.ndarray, page, rel: float = 0.3) -> list[int]:
    """Diagnostic ("one blob per character"): local maxima (3x3) of ``score`` above ``rel`` x its
    maximum inside each corrected node's drawn box, or, for a node without one, a box of the page's
    median drawn-box size centred on it (a +-min_distance/2 square when the page has no box)."""
    from scipy.ndimage import maximum_filter

    score = np.asarray(score, dtype=np.float32)
    peaks = (score == maximum_filter(score, size=3)) & (score > rel * float(score.max()))
    boxes = np.asarray(page.node_box, dtype=float).reshape(-1, 4) if page.node_box is not None else np.full((len(page.nodes_xy), 4), np.nan)
    drawn = boxes[~np.isnan(boxes).any(axis=1)]
    w, h = (np.median(drawn[:, 2] - drawn[:, 0]), np.median(drawn[:, 3] - drawn[:, 1])) if len(drawn) else (page.min_distance,) * 2
    out = []
    for n, (x, y) in enumerate(page.nodes_xy):
        x0, y0, x1, y1 = boxes[n] if n < len(boxes) and not np.isnan(boxes[n]).any() else (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
        r0, r1 = max(0, int(np.ceil(y0))), min(score.shape[0], int(np.floor(y1)) + 1)
        c0, c1 = max(0, int(np.ceil(x0))), min(score.shape[1], int(np.floor(x1)) + 1)
        out.append(int(peaks[r0:r1, c0:c1].sum()))
    return out


def match_points(points: np.ndarray, nodes: np.ndarray, radius: float = NODE_MATCH_PX) -> dict:
    """Greedy one-to-one matching of detected points to corrected nodes (diagnostic only)."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    nodes = np.asarray(nodes, dtype=float).reshape(-1, 2)
    if not len(points) or not len(nodes):
        return {"points": int(len(points)), "nodes": int(len(nodes)), "matched": 0}
    d = np.linalg.norm(points[:, None, :] - nodes[None, :, :], axis=2)
    used_p, used_n, matched = set(), set(), 0
    for i, j in sorted(zip(*np.nonzero(d <= radius)), key=lambda ij: d[ij]):
        if i in used_p or j in used_n:
            continue
        used_p.add(i)
        used_n.add(j)
        matched += 1
    return {"points": int(len(points)), "nodes": int(len(nodes)), "matched": int(matched)}


# --------------------------------------------------------------------------- CRAFT


def train_craft(page, teacher_map, cfg, device):
    from craft_finetuning.train import finetune

    state, report, model = finetune(
        [page], cfg, device, init_checkpoint=None, teacher_checkpoint=None,
        detection_maps={f"{page.manuscript}/{page.page_id}": teacher_map}, log=None,
    )
    report.pop("history", None)
    del state
    return model, report


def target_diagnostic(page, teacher_map, cfg) -> dict:
    """Does the training target itself have the corrected nodes as its peaks?"""
    from craft_finetuning.detection import peaks_from_score
    from craft_finetuning.targets import build_page_target

    target = build_page_target(page, teacher_map, cfg.target)
    peaks = peaks_from_score(target.target, page.min_distance)
    return {"counts": target.counts, "target_peaks": np.round(peaks[:, :2], 1).tolist(),
            "target_vs_corrected": match_points(peaks[:, :2], page.nodes_xy)}


def detect_eval_page(*, base_score, dims_text, editor, fusion, page_id: str, image_dir: Path, out_dir: Path,
                     min_distance: int, device, human_page=None) -> dict:
    """The evaluation page's four detection artifacts into ``out_dir``, as the GUI detects it.
    ``human_page`` (the evaluation page's corrected annotation) adds the blobs-per-node diagnostic."""
    from craft_finetuning.artifacts import compute_page_artifacts, save_artifact_files
    from craft_finetuning.detection import peaks_from_score
    from craft_finetuning.fusion import fuse_with_config

    info: dict = {}
    if human_page is not None:
        info["blobs_per_human_node"] = {"base": blobs_per_node(base_score, human_page)}
    if editor is None:
        score, points, stats = base_score, peaks_from_score(base_score, min_distance), None
    else:
        editor_score = compute_page_artifacts(editor, image_dir / f"{page_id}.jpg", min_distance, device,
                                              tta_shift=int(fusion.editor_tta_shift))[0]
        editor_peaks = peaks_from_score(editor_score, min_distance)
        info["editor_peaks"] = np.round(editor_peaks[:, :2], 1).tolist()
        info["editor_max_abs_change"] = float(np.abs(editor_score - base_score).max())
        if human_page is not None:
            info["blobs_per_human_node"]["editor"] = blobs_per_node(editor_score, human_page)
        if fusion.enabled:
            score, points, stats = fuse_with_config(base_score, editor_score, min_distance, fusion, None)
        else:  # the checkpoint replaces the base detector (craft_recipe_1 style)
            score, points, stats = editor_score, editor_peaks, None
        if human_page is not None:
            info["blobs_per_human_node"]["final"] = blobs_per_node(score, human_page)
    longest = max(score.shape)
    normalized = points / longest if longest > 0 else points
    for sub in ("heatmaps", "gnn-dataset"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    save_artifact_files(score, points, normalized, dims_text,
                        heatmap_path=out_dir / "heatmaps" / f"{page_id}.jpg",
                        normalized_path=out_dir / "gnn-dataset" / f"{page_id}_inputs_normalized.txt",
                        unnormalized_path=out_dir / "gnn-dataset" / f"{page_id}_inputs_unnormalized.txt",
                        dims_path=out_dir / "gnn-dataset" / f"{page_id}_dims.txt")
    info.update(nodes=np.round(points[:, :2], 1).tolist(), fusion_stats=stats)
    return info


# --------------------------------------------------------------------------- lines, OCR, metrics


def build_lines(work: Path, page_id: str) -> dict:
    """GNN (or the saved human graph, when ``work`` has one) -> PAGE-XML lines and crops (v2)."""
    C, R = _imports()
    from gnn_inference import generate_xml_and_images_for_page, run_gnn_prediction_for_page

    graph = run_gnn_prediction_for_page(str(work), page_id, str(R.PRETRAINED_GNN_MODEL), str(R.PRETRAINED_GNN_CONFIG))
    n = len(graph["nodes"])
    generate_xml_and_images_for_page(
        str(work), page_id, graph.get("textline_labels", [-1] * n), graph["edges"],
        R._load_manuscript_line_segmentation_args(work), textbox_labels=graph.get("textbox_labels") or [0] * n,
        nodes=graph["nodes"], text_content={}, reading_direction_annotations=[], strategy_name=STRATEGY,
    )
    return {"gnn_nodes": n, "gnn_edges": int(len(graph["edges"])), "from_saved_graph": bool(graph.get("from_saved_graph"))}


def read_and_score(*, work: Path, page_id: str, cell_dir: Path, ocr_checkpoints: dict, lm_lines: list[str],
                   paths, fold, decoders) -> list[dict]:
    C, R = _imports()
    from recognition.active_learning import generate_prediction_pagexmls

    from experiments.downstream_ocr.metrics import aggregate_page_records
    from experiments.downstream_ocr.pagexml import load_pagexml

    prepared = R._prepare_generated_layout_page(manuscript_root=work, page_id=page_id,
                                                source_xml_dir=cell_dir / "ocr_source_page_xml",
                                                prepared_root=cell_dir / "ocr_prepared_pages")
    xml = load_pagexml(work / "layout_analysis_output" / "page-xml-format" / f"{page_id}.xml", repair_geometry=True)
    rows = []
    for ocr_arm, checkpoint in ocr_checkpoints.items():
        for decoder in decoders:
            kwargs = {"decoder_text_lines": lm_lines} if decoder == "lm" else {}
            out = cell_dir / "pred" / f"{ocr_arm}_{decoder}"
            shutil.rmtree(out, ignore_errors=True)
            pred = generate_prediction_pagexmls(checkpoint, {page_id: prepared}, out, width_policy="batch_max_pad", **kwargs)
            records = R.evaluate_prediction_folder(
                paths=paths, fold=fold, prediction_dir=Path(pred.prediction_folder),
                method=R.MethodSpec(method_id=f"expD_{ocr_arm}_{decoder}", display_name=f"{ocr_arm}/{decoder}",
                                    uses_gt_layout=False),
            )
            agg = aggregate_page_records(records)
            rows.append({
                "ocr": ocr_arm, "decoder": decoder,
                "page_cer": float(agg["micro_page_cer"]), "textedit": float(agg["textedit_all_page_avg"]),
                "text": [p["predicted_text"] for p in pred.per_line_predictions],
                "lines": len(xml.lines),
            })
    return rows


def train_ocr(*, root: Path, train_page: str, pagexml_dir: Path, seed: int, out_dir: Path) -> Path:
    """OCR fine-tuned on the training page's committed crops (``pagexml_dir``), as the GUI does."""
    C, R = _imports()
    from recognition.active_learning import prepare_page_datasets

    R.select_ocr_recipe_revision(OCR_RECIPE)
    prepared = prepare_page_datasets(images_dir=root / "images_resized", pagexml_dir=pagexml_dir, page_ids=[train_page],
                                     output_root=out_dir / "prepared", line_segmentation_metadata_dir=pagexml_dir)
    ladder = C.run_ocr_ladder(train_ids=(train_page,), prepared_for_step=lambda k: prepared,
                              recipe=R._load_gui_runtime_ocr_recipe(), settings=C.seed_settings(int(seed)), out_dir=out_dir)
    return Path(ladder["served"][1])


# --------------------------------------------------------------------------- crop maps


def label_map(page, teacher_map: np.ndarray, base_target_cfg) -> np.ndarray:
    """The CRAFT label map of a corrected page: the ``box_mode="replace"`` training target."""
    from craft_finetuning.targets import build_page_target

    return build_page_target(page, teacher_map, dataclasses.replace(base_target_cfg, box_mode="replace")).target


def missed_ink_map(page, teacher_map: np.ndarray, margin: int = 2) -> tuple[np.ndarray, list[int]]:
    """Stress scenario: the map with the ink of every boxed character that has no raw peak inside
    its box (a character CRAFT missed) removed, as if CRAFT had seen nothing there."""
    out = np.asarray(teacher_map, dtype=np.float32).copy()
    erased = []
    if page.node_box is None:
        return out, erased
    for a in np.flatnonzero(page.node_added):
        box = page.node_box[a]
        if np.isnan(box).any():
            continue
        x0, y0, x1, y1 = box
        inside = ((page.raw_xy[:, 0] >= x0) & (page.raw_xy[:, 0] <= x1) & (page.raw_xy[:, 1] >= y0) & (page.raw_xy[:, 1] <= y1))
        if inside.any():
            continue
        r0, r1 = max(0, int(np.floor(y0)) - margin), min(out.shape[0], int(np.ceil(y1)) + margin + 1)
        c0, c1 = max(0, int(np.floor(x0)) - margin), min(out.shape[1], int(np.ceil(x1)) + margin + 1)
        out[r0:r1, c0:c1] = 0.0
        erased.append(int(a))
    return out, erased


def write_heatmap_jpg(score: np.ndarray, path: Path) -> None:
    """A region score as the app's heatmap JPEG (``artifacts.save_artifact_files``'s encoding)."""
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), 255 * np.asarray(score, dtype=np.float32))  # exactly as the app writes it


def human_layout_root(root: Path, page_id: str, dest: Path, paths) -> Path:
    """A working copy of the manuscript with the page's saved human graph (nodes, edges, labels,
    boxes), so ``build_lines`` re-cuts the human layout exactly as a Layout save does."""
    C, R = _imports()
    work = R._copy_raw_manuscript_for_auto_layout(paths, dest)
    src = root / "layout_analysis_output" / "gnn-format"
    dst = work / "layout_analysis_output" / "gnn-format"
    dst.mkdir(parents=True, exist_ok=True)
    for path in src.glob(f"{page_id}_*"):
        shutil.copy2(path, dst / path.name)
    return work


def polygon_points(xml_path: Path) -> list[list[tuple[int, int]]]:
    import xml.etree.ElementTree as ET

    out = []
    for element in ET.parse(xml_path).getroot().iter():
        if element.tag.endswith("TextLine"):
            for child in element:
                if child.tag.endswith("Coords"):
                    out.append([tuple(int(v) for v in p.split(",")) for p in child.get("points", "").split()])
    return out


# --------------------------------------------------------------------------- run


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--train-page", default="1")
    parser.add_argument("--eval-page", default="2")
    parser.add_argument("--run", required=True, help="run name; outputs in app/tests/logs/expD/<run>")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--candidates", default=",".join(CANDIDATES))
    parser.add_argument("--seeds", default="1111,2222,3333")
    parser.add_argument("--ocr", default="base,ft", help="OCR arms: base and/or ft")
    parser.add_argument("--decoders", default="greedy,lm")
    parser.add_argument("--crop-cells", action="store_true", help="also run the crop cells (human layout)")
    parser.add_argument("--no-craft-cells", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="2 CRAFT steps; checks the plumbing")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-distance", type=int, default=0,
                        help="CRAFT peak window for every detection and the target rules (0: the manuscript's)")
    args = parser.parse_args(argv)

    C, R = _imports()
    C.enable_determinism()
    import torch

    from craft_finetuning.artifacts import compute_page_artifacts, overlay_artifacts
    from craft_finetuning.detection import load_craft
    from craft_finetuning.pages import load_page, manuscript_min_distance
    from craft_finetuning.recipes import recipe_config

    from experiments.downstream_ocr.pagexml import load_pagexml
    from experiments.downstream_ocr.splits import Fold, default_manuscript_paths

    root = args.root.resolve()
    out = (args.out_root / args.run).resolve()
    if out.exists():
        raise SystemExit(f"{out} exists; pick another --run name")
    out.mkdir(parents=True)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    candidates = [c for c in args.candidates.split(",") if c]
    unknown = [c for c in candidates if c not in CANDIDATES]
    if unknown:
        raise SystemExit(f"unknown candidates {unknown}; known: {list(CANDIDATES)}")
    seeds = [int(s) for s in args.seeds.split(",") if s]
    ocr_arms = [a for a in args.ocr.split(",") if a]
    decoders = [d for d in args.decoders.split(",") if d]
    train, evalp = str(args.train_page), str(args.eval_page)
    paths = default_manuscript_paths(root)
    fold = Fold(fold_id="expD", train_page_ids=(train,), test_page_ids=(evalp,))
    min_distance = int(args.min_distance) or manuscript_min_distance(root)
    image_dir = root / "images_resized"
    lm_lines = [ln.text for ln in load_pagexml(paths.pagexml_dir / f"{train}.xml", repair_geometry=True).lines if ln.text]
    gold = [ln.text for ln in load_pagexml(paths.pagexml_dir / f"{evalp}.xml", repair_geometry=True).lines]
    code_files = sorted((REPO_ROOT / "src" / "craft_finetuning").glob("*.py")) + [Path(__file__).resolve()]
    _write_json(out / "manifest.json", {
        "args": vars(args), "device": str(device), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "git_head": _git("rev-parse", "HEAD"), "git_status": _git("status", "--porcelain").splitlines(),
        "code_sha256": {str(p.relative_to(REPO_ROOT)): _sha256(p) for p in code_files},
        "candidates": {c: CANDIDATES[c] for c in candidates}, "strategy": STRATEGY, "ocr_recipe": OCR_RECIPE,
        "train_page": train, "eval_page": evalp, "lm_lines": lm_lines, "gold": gold, "min_distance": min_distance,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    log = open(out / "progress.log", "a", encoding="utf-8")

    def say(message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    # One base pass per page: the evaluation page's base map anchors every fusion.
    base = load_craft(None, device)
    base_eval = compute_page_artifacts(base, image_dir / f"{evalp}.jpg", min_distance, device)
    base_eval_score, base_eval_dims = base_eval[0], base_eval[3]
    train_page = dataclasses.replace(load_page(root, train), min_distance=min_distance)
    teacher_map, provenance = frozen_detection_map(root, train)
    teacher_source = "frozen_detection" if teacher_map is not None else "fresh_base"
    if teacher_map is None:
        teacher_map = compute_page_artifacts(base, image_dir / f"{train}.jpg", min_distance, device)[0]
    say(f"train page {train}: {len(train_page.raw_xy)} raw peaks, {len(train_page.nodes_xy)} corrected nodes, "
        f"teacher map = {teacher_source} ({provenance.get('checkpoint_id')})")
    eval_page = dataclasses.replace(load_page(root, evalp), min_distance=min_distance)  # human nodes: diagnostics only
    del base
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # OCR checkpoints: base, and per seed the GUI-path fine-tune on the training page.
    ocr_ckpts: dict[int, dict] = {}
    for seed in seeds:
        ocr_ckpts[seed] = {}
        if "base" in ocr_arms:
            ocr_ckpts[seed]["base"] = R.BASE_OCR_CHECKPOINT
        if "ft" in ocr_arms:
            t0 = time.time()
            ocr_ckpts[seed]["ft"] = train_ocr(root=root, train_page=train, pagexml_dir=paths.pagexml_dir, seed=seed,
                                              out_dir=out / "ocr" / f"s{seed}")
            say(f"OCR ft seed {seed}: {ocr_ckpts[seed]['ft']} ({time.time() - t0:.0f}s)")

    rows_path = out / "results.jsonl"
    rows: list[dict] = []

    def emit(row: dict) -> None:
        rows.append(row)
        with rows_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    # ---------------------------------------------------------------- CRAFT cells
    if not args.no_craft_cells:
        for name in candidates:
            for seed in seeds:
                t0 = time.time()
                cell = f"{name}__s{seed}"
                cell_dir = out / "cells" / cell
                cfg, fusion = craft_arm_configs(name, seed, smoke=args.smoke)
                if fusion is not None:  # the box gate: zones only for a lineage trained with drawn boxes
                    from craft_finetuning.fusion import gated
                    from craft_finetuning.targets import pages_have_boxes

                    fusion = gated(fusion, pages_have_boxes([train_page]))
                row = {"kind": "craft", "cell": cell, "candidate": name, "seed": seed, "spec": CANDIDATES[name]}
                editor = None
                if cfg is not None:
                    row["train_target"] = target_diagnostic(train_page, teacher_map, cfg)
                    editor, report = train_craft(train_page, teacher_map, cfg, device)
                    row["train_report"] = {k: report[k] for k in ("edit_counts", "steps", "train_seconds", "peak_vram_gb")}
                det = detect_eval_page(base_score=base_eval_score, dims_text=base_eval_dims, editor=editor, fusion=fusion,
                                       page_id=evalp, image_dir=image_dir, out_dir=cell_dir / "det",
                                       min_distance=min_distance, device=device, human_page=eval_page)
                det["nodes_vs_eval_human"] = match_points(np.asarray(det["nodes"]).reshape(-1, 2), eval_page.nodes_xy)
                if "editor_peaks" in det:
                    det["editor_vs_eval_human"] = match_points(np.asarray(det["editor_peaks"]).reshape(-1, 2), eval_page.nodes_xy)
                row["detection"] = det
                del editor
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                work = R._copy_raw_manuscript_for_auto_layout(paths, cell_dir / "manuscript")
                overlay_artifacts(cell_dir / "det", work, [evalp])
                row["lines"] = build_lines(work, evalp)
                for r in read_and_score(work=work, page_id=evalp, cell_dir=cell_dir, ocr_checkpoints=ocr_ckpts[seed],
                                        lm_lines=lm_lines, paths=paths, fold=fold, decoders=decoders):
                    emit({**row, **r, "seconds": round(time.time() - t0, 1)})
                say(f"{cell}: nodes {len(det['nodes'])} fusion {det.get('fusion_stats')} -> "
                    + "; ".join(f"{r['ocr']}/{r['decoder']} {r['text']} CER {r['page_cer']:.3f}" for r in rows if r.get("cell") == cell))
                shutil.rmtree(cell_dir / "manuscript" / "images", ignore_errors=True)

    # ---------------------------------------------------------------- crop cells
    if args.crop_cells:
        base_target = recipe_config("craft_recipe_3").target
        eval_map, eval_prov = frozen_detection_map(root, evalp)
        if eval_map is None:
            raise SystemExit(f"crop cells need the evaluation page's frozen detection map ({evalp})")
        saved_coords = polygon_points(paths.pagexml_dir / f"{evalp}.xml")
        stressed, erased = missed_ink_map(eval_page, eval_map)
        maps = {
            ("real", "heatmap"): None,  # the page's own heatmap JPEG, as the GUI cut it
            ("real", "label"): label_map(eval_page, eval_map, base_target),
            ("missed_ink", "heatmap"): stressed,
            ("missed_ink", "label"): label_map(eval_page, stressed, base_target),
        }
        say(f"crop cells: eval page frozen detection {eval_prov.get('detection_id')}; stress erases boxed nodes {erased}")
        for (scenario, kind), score in maps.items():
            t0 = time.time()
            cell = f"crop_{scenario}_{kind}"
            cell_dir = out / "cells" / cell
            work = human_layout_root(root, evalp, cell_dir / "manuscript", paths)
            if score is not None:
                write_heatmap_jpg(score, work / "heatmaps" / f"{evalp}.jpg")
            row = {"kind": "crop", "cell": cell, "scenario": scenario, "map": kind, "erased_nodes": erased if scenario != "real" else []}
            row["lines"] = build_lines(work, evalp)
            coords = polygon_points(work / "layout_analysis_output" / "page-xml-format" / f"{evalp}.xml")
            row["reproduces_saved_coords"] = coords == saved_coords
            row["polygon_x_extent"] = [[min(p[0] for p in poly), max(p[0] for p in poly)] for poly in coords if poly]
            for r in read_and_score(work=work, page_id=evalp, cell_dir=cell_dir, ocr_checkpoints={"base": R.BASE_OCR_CHECKPOINT},
                                    lm_lines=lm_lines, paths=paths, fold=fold, decoders=decoders):
                emit({**row, **r, "seconds": round(time.time() - t0, 1)})
            say(f"{cell}: x-extent {row['polygon_x_extent']} reproduces saved {row['reproduces_saved_coords']} -> "
                + "; ".join(f"{r['decoder']} {r['text']} CER {r['page_cer']:.3f}" for r in rows if r.get("cell") == cell))
            shutil.rmtree(cell_dir / "manuscript" / "images", ignore_errors=True)

    write_summary(out, rows)
    say(f"done: {len(rows)} rows -> {out / 'summary.md'}")
    return 0


def write_summary(out: Path, rows: list[dict]) -> None:
    """``summary.csv`` (one row per cell x OCR x decoder) and ``summary.md`` (means over seeds)."""
    fields = ["kind", "cell", "candidate", "scenario", "map", "seed", "ocr", "decoder", "nodes", "added", "deleted",
              "page_cer", "textedit", "text"]
    flat = []
    for r in rows:
        det = r.get("detection") or {}
        stats = det.get("fusion_stats") or {}
        flat.append({
            "kind": r["kind"], "cell": r["cell"], "candidate": r.get("candidate", ""), "scenario": r.get("scenario", ""),
            "map": r.get("map", ""), "seed": r.get("seed", ""), "ocr": r["ocr"], "decoder": r["decoder"],
            "nodes": len(det.get("nodes", [])) if det else "", "added": stats.get("added", ""),
            "deleted": stats.get("deleted", ""), "page_cer": round(r["page_cer"], 4), "textedit": round(r["textedit"], 4),
            "text": " | ".join(r["text"]),
        })
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat)
    lines = ["# Experiment D summary", "",
             "Means over seeds (CRAFT cells) of Page CER / TextEdit on the evaluation page; nodes = detected nodes "
             "(seed values); texts = distinct line readings.", ""]
    groups: dict[tuple, list[dict]] = {}
    for f_row in flat:
        key = (f_row["kind"], f_row["candidate"] or f"{f_row['scenario']}/{f_row['map']}", f_row["ocr"], f_row["decoder"])
        groups.setdefault(key, []).append(f_row)
    lines += ["| kind | arm | OCR | decoder | nodes | Page CER | TextEdit | readings |", "|---|---|---|---|---|---|---|---|"]
    for (kind, arm, ocr, decoder), items in groups.items():
        cer = np.mean([i["page_cer"] for i in items])
        te = np.mean([i["textedit"] for i in items])
        nodes = ",".join(str(i["nodes"]) for i in items)
        texts = sorted({i["text"] for i in items})
        lines.append(f"| {kind} | {arm} | {ocr} | {decoder} | {nodes} | {cer:.4f} | {te:.4f} | {' / '.join(texts)} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())

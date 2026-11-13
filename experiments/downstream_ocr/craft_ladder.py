"""Fold-local CRAFT fine-tuning ladder for the downstream harness (opt-in).

For each requested depth k, CRAFT is fine-tuned on the fold's first k
training pages (pooled, from the original checkpoint, with the named recipe
from ``src/craft_finetuning/recipes.py``). The fold's held-out test pages are
then re-detected with it. Their heatmaps and nodes are written to
``<output_dir>/step_<k>/`` with the same layout as a manuscript root, so
``overlay_artifacts`` can copy them over the per-depth manuscript copy that
predicted-layout preparation makes.

Training pages keep their committed artifacts (user decision, 2026-11-11):
only pages nobody has corrected are re-detected. Nothing is written to the
real manuscript root.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"


def _ensure_src_path() -> None:
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))


def run_craft_ladder(*, paths, fold, page_counts, recipe_name: str, output_dir: Path) -> dict[int, Path]:
    _ensure_src_path()
    import torch

    from craft_finetuning.artifacts import write_artifacts
    from craft_finetuning.pages import load_page, manuscript_min_distance
    from craft_finetuning.recipes import recipe_config
    from craft_finetuning.train import finetune

    cfg = recipe_config(recipe_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    min_distance = manuscript_min_distance(paths.root)
    output_dir = Path(output_dir)
    result: dict[int, Path] = {}
    for count in sorted({int(c) for c in page_counts if int(c) > 0}):
        step_dir = output_dir / f"step_{count:02d}"
        key = {
            "recipe": recipe_name,
            "config": asdict(cfg),
            "manuscript": paths.manuscript_id,
            "train_page_ids": list(fold.train_page_ids[:count]),
            "test_page_ids": list(fold.test_page_ids),
            "gnn_sync": gnn_sync_enabled(),
        }
        manifest_path = step_dir / "craft_manifest.json"
        if manifest_path.exists():
            try:
                if json.loads(manifest_path.read_text(encoding="utf-8")).get("key") == json.loads(json.dumps(key)):
                    result[count] = step_dir
                    continue
            except Exception:
                pass
        shutil.rmtree(step_dir, ignore_errors=True)
        step_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        pages = [load_page(paths.root, page_id) for page_id in fold.train_page_ids[:count]]
        _, report, model = finetune(pages, cfg, device, log=None)
        pages_to_write = list(fold.test_page_ids)
        if gnn_sync_enabled():
            pages_to_write += [p for p in fold.train_page_ids[:count] if p not in pages_to_write]
        written = write_artifacts(
            model, step_dir, pages_to_write, min_distance, device, image_dir=paths.root / "images_resized"
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        report.pop("history", None)
        manifest_path.write_text(
            json.dumps({"key": key, "report": report, "written": written, "seconds": time.time() - t0}, indent=2),
            encoding="utf-8",
        )
        result[count] = step_dir
    return result


def overlay(craft_dir: Path | None, manuscript_copy: Path, page_ids) -> None:
    if craft_dir is None:
        return
    _ensure_src_path()
    from craft_finetuning.artifacts import overlay_artifacts

    overlay_artifacts(craft_dir, manuscript_copy, page_ids)


# --- Experimental (opt-in, env CRAFT_GNN_SYNC=1): keep the GNN in sync with CRAFT_k ----
#
# Diagnosis 2026-11-11: a GNN fine-tuned on graphs built from the ORIGINAL CRAFT's
# nodes fragments the denser node sets a fine-tuned CRAFT produces (dense_layout:
# CRAFT helps with the pretrained GNN, hurts with the fine-tuned one). This builds,
# for depth k, training graphs in CRAFT_k's node style: CRAFT_k peaks on each
# training page inherit the human line labels (matched peaks replace their corrected
# node; unmatched peaks lying on a line join it; stray peaks are dropped, as a user
# would delete them), and human-added nodes no peak covers are kept.


def gnn_sync_enabled() -> bool:
    import os

    return os.environ.get("CRAFT_GNN_SYNC") == "1"


def build_synced_gnn_root(*, paths, train_page_ids, craft_dir: Path, output_root: Path) -> Path:
    _ensure_src_path()
    import numpy as np

    from craft_finetuning import metrics as M
    from craft_finetuning.pages import load_page

    output_root = Path(output_root)
    shutil.rmtree(output_root, ignore_errors=True)
    out_dir = output_root / "layout_analysis_output" / "gnn-format"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for page_id in train_page_ids:
        page = load_page(paths.root, page_id)
        peaks = np.loadtxt(Path(craft_dir) / "gnn-dataset" / f"{page_id}_inputs_unnormalized.txt", ndmin=2)
        peaks_xy = peaks[:, :2] if len(peaks) else np.zeros((0, 2))
        spacing = M.page_spacing(page)
        pred_ok, ref_ok = M.match_points(peaks_xy, page.nodes_xy, M.MATCH_RADIUS * spacing)
        # matched pairs: recover the pairing (Hungarian inside match_points is not returned)
        from scipy.optimize import linear_sum_assignment

        xy, labels = [], []
        if len(peaks_xy) and len(page.nodes_xy):
            d = np.linalg.norm(peaks_xy[:, None, :] - page.nodes_xy[None, :, :], axis=-1)
            cost = np.where(d <= M.MATCH_RADIUS * spacing, d, 1e6)
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < 1e6:
                    xy.append(peaks_xy[r])
                    labels.append(int(page.node_line[c]))
        extra = peaks_xy[~pred_ok]
        extra_labels = M.assign_to_lines(page, extra, spacing) if len(extra) else np.zeros(0, int)
        for p, lab in zip(extra, extra_labels):
            if lab >= 0:
                xy.append(p)
                labels.append(int(lab))
        for index in np.flatnonzero(~ref_ok):
            xy.append(page.nodes_xy[index])
            labels.append(int(page.node_line[index]))
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        longest = float(max(page.heatmap_shape))
        unnormalized = np.column_stack([xy, np.zeros(len(xy))])
        normalized = np.column_stack([xy / longest, np.zeros(len(xy))])
        np.savetxt(out_dir / f"{page_id}_inputs_unnormalized.txt", unnormalized, fmt="%f")
        np.savetxt(out_dir / f"{page_id}_inputs_normalized.txt", normalized, fmt="%f")
        np.savetxt(out_dir / f"{page_id}_labels_textline.txt", np.asarray(labels, dtype=int), fmt="%d")
        dims_src = paths.root / "layout_analysis_output" / "gnn-format" / f"{page_id}_dims.txt"
        shutil.copy2(dims_src, out_dir / f"{page_id}_dims.txt")
        report[page_id] = {
            "corrected_nodes": int(len(page.nodes_xy)),
            "matched": int(ref_ok.sum()),
            "extra_on_lines": int((extra_labels >= 0).sum()) if len(extra) else 0,
            "stray_dropped": int((extra_labels < 0).sum()) if len(extra) else 0,
            "added_kept": int((~ref_ok).sum()),
            "synced_nodes": int(len(xy)),
        }
    (output_root / "gnn_sync_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return output_root

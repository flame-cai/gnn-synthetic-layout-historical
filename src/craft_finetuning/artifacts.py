"""Write CRAFT page artifacts exactly as ``segment_graph.images2points`` does.

Used to re-detect pages with a fine-tuned checkpoint: the downstream harness
overwrites held-out pages in its per-depth manuscript copy, and the GUI will
re-detect pages that have not been corrected yet. Corrected pages keep the
artifacts they were committed with (user decision, 2026-11-11).

Files per page (``<root>`` is a manuscript directory):
  heatmaps/<page>.jpg                         255 * region score (8-bit JPEG)
  gnn-dataset/<page>_inputs_unnormalized.txt  peak x, y, radius (heatmap px)
  gnn-dataset/<page>_inputs_normalized.txt    the above / longest heatmap side
  gnn-dataset/<page>_dims.txt                 "<W/2> <H/2>" of images_resized
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .detection import loadImage, peaks_from_score, region_score


def compute_page_artifacts(model, image_path: str | Path, min_distance: int, device, tta_shift: int = 0):
    """Detect one page in memory: ``(score, raw_points, normalized, dims_text)``.

    ``score`` is the float32 region score (H // 2, W // 2); ``dims_text`` is the
    exact ``_dims.txt`` content. Nothing is written. ``tta_shift`` > 0 phase-
    averages the score (``detection.region_score``); anchored detection uses it
    for the fine-tuned editor only. 0 (default) is the upload's single pass."""
    image = loadImage(str(image_path))
    score = region_score(model, image, device, tta_shift=tta_shift)
    raw_points = peaks_from_score(score, min_distance)
    longest = max(score.shape)
    normalized = raw_points / longest if longest > 0 else raw_points
    height, width = image.shape[:2]
    return score, raw_points, normalized, f"{width/2} {height/2}"


def save_artifact_files(
    score, raw_points, normalized, dims_text: str, *, heatmap_path, normalized_path, unnormalized_path, dims_path
) -> None:
    """Write the four artifact files with the bytes ``images2points`` writes.

    ``heatmap_path`` must end in ``.jpg``: ``cv2.imwrite`` picks the encoder
    from the suffix."""
    cv2.imwrite(str(heatmap_path), 255 * score)
    np.savetxt(normalized_path, normalized, fmt="%f")
    np.savetxt(unnormalized_path, raw_points, fmt="%f")
    Path(dims_path).write_text(dims_text)


def write_page_artifacts(
    model, manuscript_root: str | Path, page_id: str, min_distance: int, device, image_dir: str | Path | None = None
) -> dict:
    """Write one page's artifacts under ``manuscript_root``; the image is read
    from ``image_dir`` (default ``<manuscript_root>/images_resized``)."""
    root = Path(manuscript_root)
    image_path = Path(image_dir or root / "images_resized") / f"{page_id}.jpg"
    score, raw_points, normalized, dims_text = compute_page_artifacts(model, image_path, min_distance, device)

    heatmap_dir = root / "heatmaps"
    data_dir = root / "gnn-dataset"
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    save_artifact_files(
        score,
        raw_points,
        normalized,
        dims_text,
        heatmap_path=heatmap_dir / f"{page_id}.jpg",
        normalized_path=data_dir / f"{page_id}_inputs_normalized.txt",
        unnormalized_path=data_dir / f"{page_id}_inputs_unnormalized.txt",
        dims_path=data_dir / f"{page_id}_dims.txt",
    )
    return {"page_id": page_id, "nodes": int(len(raw_points)), "heatmap_shape": list(score.shape)}


ARTIFACT_FILES = ("heatmaps/{p}.jpg", "gnn-dataset/{p}_inputs_normalized.txt", "gnn-dataset/{p}_inputs_unnormalized.txt", "gnn-dataset/{p}_dims.txt")


def write_artifacts(model, manuscript_root, page_ids, min_distance: int, device, image_dir=None) -> list[dict]:
    return [write_page_artifacts(model, manuscript_root, p, min_distance, device, image_dir) for p in page_ids]


def overlay_artifacts(source_root: str | Path, target_root: str | Path, page_ids) -> int:
    """Copy re-detected pages' artifacts from ``source_root`` over ``target_root``."""
    import shutil

    copied = 0
    for page_id in page_ids:
        for pattern in ARTIFACT_FILES:
            src = Path(source_root) / pattern.format(p=page_id)
            if not src.exists():
                raise FileNotFoundError(src)
            dst = Path(target_root) / pattern.format(p=page_id)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
    return copied

"""Compute and write one page's CRAFT artifacts exactly as the GNN core's bulk detector
(``src/gnn_inference/segmentation/segment_graph.images2points``) does.

Just-in-time detection (``app/craft_detection.py``) uses them for every page,
with the base or a fine-tuned checkpoint.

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


def compute_page_artifacts(model, image_path: str | Path, min_distance: int, device):
    """Detect one page in memory: ``(score, raw_points, normalized, dims_text)``.

    ``score`` is the float32 region score (H // 2, W // 2); ``dims_text`` is the
    exact ``_dims.txt`` content. Nothing is written."""
    image = loadImage(str(image_path))
    score = region_score(model, image, device)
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

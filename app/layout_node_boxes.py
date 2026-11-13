"""Character boxes drawn in Layout Mode, kept beside the saved graph.

In Layout Mode a user can drag a rectangle around one character; the GUI adds
a node at the rectangle's centroid and keeps the rectangle on that node as
``node["box"] = [x0, y0, x1, y1]`` in GUI image coordinates. The box is the
character's exact extent, which CRAFT fine-tuning uses instead of guessing the
size from neighbouring nodes (``src/craft_finetuning/pages.py`` reads it).

Every layout save writes the boxes to a sidecar next to the node files:

    layout_analysis_output/gnn-format/<page>_node_boxes.json
    {"schema_version": 1, "coordinate_space": "heatmap",
     "boxes": {"<node index>": [x0, y0, x1, y1], ...}}

The node index is the row in ``<page>_inputs_unnormalized.txt`` and the
coordinates are heatmap pixels, converted from image coordinates with the same
factor the save applies to node x/y. Only nodes with a box appear; a save with
no boxes removes the sidecar, so a page without one behaves exactly as before.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
from pathlib import Path
from typing import Iterable, Mapping, Sequence


LOGGER = logging.getLogger(__name__)

NODE_BOXES_SUFFIX = "_node_boxes.json"
NODE_BOXES_SCHEMA_VERSION = 1
NODE_BOXES_COORDINATE_SPACE = "heatmap"

# A box must contain its node. Node files are written with six decimals and the
# loader rebuilds heatmap x/y from normalized coordinates, so allow half a pixel.
_CONTAINMENT_TOLERANCE_HEATMAP_PX = 0.5

Box = list[float]


def node_boxes_sidecar_path(gnn_format_dir: str | Path, page_id: str) -> Path:
    return Path(gnn_format_dir) / f"{page_id}{NODE_BOXES_SUFFIX}"


def _ordered_finite_box(raw) -> Box | None:
    """``[x0, y0, x1, y1]`` with x0 < x1 and y0 < y1, or None if it is not one."""
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(value) for value in raw)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (x0, y0, x1, y1)):
        return None
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]


def write_node_boxes_sidecar(
    gnn_format_dir: str | Path,
    page_id: str,
    nodes: Iterable[Mapping],
    image_to_heatmap_scale: float,
) -> Path | None:
    """Write the sidecar for the node list being saved, or remove a stale one.

    ``nodes`` are the frontend nodes in saved order (image coordinates). Returns
    the sidecar path when one was written, None when the page has no boxes.
    """
    boxes: dict[str, Box] = {}
    for index, node in enumerate(nodes):
        raw_box = node.get("box") if isinstance(node, Mapping) else None
        if raw_box is None:
            continue
        box = _ordered_finite_box(raw_box)
        if box is None:
            LOGGER.warning(
                "Ignoring malformed node box page_id=%s node_index=%d box=%r", page_id, index, raw_box
            )
            continue
        boxes[str(index)] = [round(value * image_to_heatmap_scale, 6) for value in box]

    path = node_boxes_sidecar_path(gnn_format_dir, page_id)
    if not boxes:
        if path.exists():
            path.unlink()
        return None

    payload = {
        "schema_version": NODE_BOXES_SCHEMA_VERSION,
        "coordinate_space": NODE_BOXES_COORDINATE_SPACE,
        "boxes": boxes,
    }
    # Atomic replace: CRAFT fine-tuning may read the sidecar while a save runs.
    # A plain write (not mkstemp) keeps the umask/ACL mode the other node files
    # get, so a manuscript shared between accounts stays readable.
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(temporary, path)
    return path


def load_node_boxes_sidecar(
    gnn_format_dir: str | Path,
    page_id: str,
    node_points_heatmap: Sequence[Sequence[float]],
) -> dict[int, Box]:
    """Boxes from the sidecar in heatmap pixels, keyed by node index.

    ``node_points_heatmap`` are the saved nodes' heatmap x/y in saved order. A
    box whose index is out of range, or that no longer contains its node, does
    not belong to the current node list and is dropped. A missing or unreadable
    sidecar yields no boxes: page load must never fail because of it.
    """
    path = node_boxes_sidecar_path(gnn_format_dir, page_id)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        LOGGER.warning("Ignoring unreadable node boxes sidecar %s: %s", path, exc)
        return {}
    if (
        not isinstance(payload, Mapping)
        or payload.get("schema_version") != NODE_BOXES_SCHEMA_VERSION
        or payload.get("coordinate_space") != NODE_BOXES_COORDINATE_SPACE
        or not isinstance(payload.get("boxes"), Mapping)
    ):
        LOGGER.warning("Ignoring node boxes sidecar with an unsupported schema: %s", path)
        return {}

    boxes: dict[int, Box] = {}
    dropped: list[str] = []
    tolerance = _CONTAINMENT_TOLERANCE_HEATMAP_PX
    for key, raw_box in payload["boxes"].items():
        try:
            index = int(key)
        except (TypeError, ValueError):
            dropped.append(str(key))
            continue
        box = _ordered_finite_box(raw_box)
        if box is None or not 0 <= index < len(node_points_heatmap):
            dropped.append(str(key))
            continue
        x, y = float(node_points_heatmap[index][0]), float(node_points_heatmap[index][1])
        x0, y0, x1, y1 = box
        if not (x0 - tolerance <= x <= x1 + tolerance and y0 - tolerance <= y <= y1 + tolerance):
            dropped.append(str(key))
            continue
        boxes[index] = box
    if dropped:
        LOGGER.warning(
            "Dropped %d node box(es) that do not match the saved nodes in %s: %s",
            len(dropped),
            path,
            dropped[:10],
        )
    return boxes

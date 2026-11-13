"""Load one corrected manuscript page for CRAFT fine-tuning and evaluation.

All geometry is returned in CRAFT heatmap pixels: the region-score grid that
CRAFT produces for ``images_resized/<page>.jpg``, i.e. ``(H // 2, W // 2)``.

Node provenance comes from comparing two files the app already keeps:

* ``gnn-dataset/<page>_inputs_normalized.txt``: the raw CRAFT peaks, written
  once at upload and never overwritten.
* ``layout_analysis_output/gnn-format/<page>_inputs_normalized.txt``: the
  corrected graph, rewritten on every Layout Mode save.

Nodes the user kept have identical normalized coordinates in both files (the
GUI cannot move nodes), so a raw node with no corrected partner was deleted
and a corrected node with no raw partner was added by the user.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from .graphemes import count_range

_NS = re.compile(r"\{.*\}")
_LINE_ID = re.compile(r"structure_line_id_(\d+)")
MATCH_TOLERANCE_HEATMAP_PX = 0.5


@dataclass
class LineAnnotation:
    label: int
    transcript: str | None
    gold_count: int | None
    count_upper: int | None
    node_indices: np.ndarray


@dataclass
class PageAnnotation:
    manuscript: str
    page_id: str
    image_path: Path
    heatmap_shape: tuple[int, int]  # (rows, cols)
    min_distance: int
    raw_xy: np.ndarray  # (N, 2) x, y
    raw_radius: np.ndarray  # (N,)
    raw_deleted: np.ndarray  # (N,) bool
    raw_to_node: np.ndarray  # (N,) corrected index or -1
    nodes_xy: np.ndarray  # (M, 2)
    node_added: np.ndarray  # (M,) bool
    node_to_raw: np.ndarray  # (M,) raw index or -1
    node_line: np.ndarray  # (M,) line label
    edges: np.ndarray  # (E, 2) corrected node indices
    lines: dict[int, LineAnnotation] = field(default_factory=dict)
    node_box: np.ndarray | None = None  # (M, 4) x0, y0, x1, y1 heatmap px; NaN where no box was drawn

    @property
    def n_added(self) -> int:
        return int(self.node_added.sum())

    @property
    def n_deleted(self) -> int:
        return int(self.raw_deleted.sum())


def _load_points(path: Path) -> np.ndarray:
    if not path.exists() or path.stat().st_size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    return np.loadtxt(path, ndmin=2)


def _read_lines(xml_path: Path) -> dict[int, str | None]:
    out: dict[int, str | None] = {}
    if not xml_path.exists():
        return out
    root = ET.parse(xml_path).getroot()
    for element in root.iter():
        if _NS.sub("", element.tag) != "TextLine":
            continue
        match = _LINE_ID.search(element.get("custom", "") or "")
        if match is None:
            continue
        text = None
        for child in element.iter():
            if _NS.sub("", child.tag) == "Unicode":
                text = child.text
                break
        out[int(match.group(1))] = text
    return out


def _read_node_boxes(path: Path, n_nodes: int, longest: float, dims_longest: float) -> np.ndarray:
    """Boxes drawn in Layout Mode (``<page>_node_boxes.json``), in heatmap px."""
    boxes = np.full((n_nodes, 4), np.nan)
    if not path.exists():
        return boxes
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("coordinate_space") != "heatmap":
        raise ValueError(f"{path}: unsupported coordinate_space {payload.get('coordinate_space')!r}")
    # Node coordinates are rescaled from the dims-file space to the array grid
    # (normalized * longest); apply the same factor to the boxes.
    factor = longest / dims_longest if dims_longest > 0 else 1.0
    for key, box in (payload.get("boxes") or {}).items():
        index = int(key)
        if 0 <= index < n_nodes and len(box) == 4:
            x0, y0, x1, y1 = (float(v) * factor for v in box)
            boxes[index] = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    return boxes


def manuscript_min_distance(manuscript_root: Path) -> int:
    settings = Path(manuscript_root) / "processing_settings.json"
    if settings.exists():
        try:
            return int(json.loads(settings.read_text(encoding="utf-8")).get("min_distance", 20))
        except Exception:
            pass
    return 20


def heatmap_shape_for_image(image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as image:
        width, height = image.size
    return height // 2, width // 2


def load_page(manuscript_root: str | Path, page_id: str) -> PageAnnotation:
    root = Path(manuscript_root)
    image_path = root / "images_resized" / f"{page_id}.jpg"
    rows, cols = heatmap_shape_for_image(image_path)
    longest = float(max(rows, cols))

    raw_norm = _load_points(root / "gnn-dataset" / f"{page_id}_inputs_normalized.txt")
    raw_unnorm = _load_points(root / "gnn-dataset" / f"{page_id}_inputs_unnormalized.txt")
    gnn_format = root / "layout_analysis_output" / "gnn-format"
    corrected_norm = _load_points(gnn_format / f"{page_id}_inputs_normalized.txt")
    labels_path = gnn_format / f"{page_id}_labels_textline.txt"
    node_line = (
        np.loadtxt(labels_path, ndmin=1).astype(int)
        if labels_path.exists() and labels_path.stat().st_size
        else np.zeros(len(corrected_norm), dtype=int)
    )
    edges_path = gnn_format / f"{page_id}_edges.txt"
    edges = (
        np.loadtxt(edges_path, ndmin=2).astype(int)
        if edges_path.exists() and edges_path.stat().st_size
        else np.zeros((0, 2), dtype=int)
    )

    raw_xy = raw_norm[:, :2] * longest
    raw_radius = raw_unnorm[:, 2] if len(raw_unnorm) == len(raw_norm) else np.zeros(len(raw_norm))
    nodes_xy = corrected_norm[:, :2] * longest

    raw_to_node = np.full(len(raw_xy), -1, dtype=int)
    node_to_raw = np.full(len(nodes_xy), -1, dtype=int)
    if len(raw_xy) and len(nodes_xy):
        distances, nearest = cKDTree(raw_xy).query(nodes_xy)
        order = np.argsort(distances)
        for node_index in order:
            raw_index = int(nearest[node_index])
            if distances[node_index] > MATCH_TOLERANCE_HEATMAP_PX:
                break
            if raw_to_node[raw_index] == -1:
                raw_to_node[raw_index] = node_index
                node_to_raw[node_index] = raw_index

    dims_path = gnn_format / f"{page_id}_dims.txt"
    dims_longest = float(np.max(np.loadtxt(dims_path))) if dims_path.exists() and dims_path.stat().st_size else longest
    node_box = _read_node_boxes(gnn_format / f"{page_id}_node_boxes.json", len(nodes_xy), longest, dims_longest)

    transcripts = _read_lines(root / "layout_analysis_output" / "page-xml-format" / f"{page_id}.xml")
    lines: dict[int, LineAnnotation] = {}
    for label in sorted(set(node_line.tolist())):
        text = transcripts.get(label)
        gold, upper = count_range(text) if text and text.strip() else (None, None)
        lines[label] = LineAnnotation(
            label=label,
            transcript=text,
            gold_count=gold,
            count_upper=upper,
            node_indices=np.flatnonzero(node_line == label),
        )

    return PageAnnotation(
        manuscript=root.name,
        page_id=page_id,
        image_path=image_path,
        heatmap_shape=(rows, cols),
        min_distance=manuscript_min_distance(root),
        raw_xy=raw_xy,
        raw_radius=raw_radius,
        raw_deleted=raw_to_node < 0,
        raw_to_node=raw_to_node,
        nodes_xy=nodes_xy,
        node_added=node_to_raw < 0,
        node_to_raw=node_to_raw,
        node_line=node_line,
        edges=edges,
        lines=lines,
        node_box=node_box,
    )


def list_pages(manuscript_root: str | Path) -> list[str]:
    root = Path(manuscript_root) / "layout_analysis_output" / "gnn-format"
    return sorted(p.name[: -len("_inputs_normalized.txt")] for p in root.glob("*_inputs_normalized.txt"))

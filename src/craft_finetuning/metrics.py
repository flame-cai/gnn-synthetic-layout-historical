"""CRAFT-only metrics on a corrected page (no GNN in the loop).

Two families, both in heatmap pixels and scaled by the page's own character
spacing so one setting serves every manuscript:

* Grapheme count per line (gold label): each detected peak is assigned to the
  nearest ground-truth text line (its corrected nodes and the edges between
  them), if it lies within ``LINE_TOLERANCE`` x spacing; otherwise it is an
  "outside" peak. Per transcribed line, ``detected - gold_count``.
* Correction effort: one-to-one matching of peaks to the human-corrected nodes
  within ``MATCH_RADIUS`` x spacing. Unmatched corrected nodes are nodes the
  user would still have to add, unmatched peaks are nodes they would have to
  delete. The corrected graph is silver (users accept harmless extra nodes),
  so this is a burden estimate, not a gold label.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .pages import PageAnnotation

LINE_TOLERANCE = 0.6
MATCH_RADIUS = 0.5


def page_spacing(page: PageAnnotation) -> float:
    """Median length of corrected same-line edges (heatmap px)."""
    if len(page.edges):
        a, b = page.nodes_xy[page.edges[:, 0]], page.nodes_xy[page.edges[:, 1]]
        same = page.node_line[page.edges[:, 0]] == page.node_line[page.edges[:, 1]]
        lengths = np.linalg.norm(a - b, axis=1)[same]
        lengths = lengths[lengths > 0]
        if len(lengths):
            return float(np.median(lengths))
    if len(page.nodes_xy) > 1:
        d, _ = cKDTree(page.nodes_xy).query(page.nodes_xy, k=2)
        return float(np.median(d[:, 1]))
    return 10.0


def _line_segments(page: PageAnnotation) -> tuple[np.ndarray, np.ndarray]:
    segs, labels = [], []
    for e0, e1 in page.edges:
        if page.node_line[e0] == page.node_line[e1]:
            segs.append((page.nodes_xy[e0], page.nodes_xy[e1]))
            labels.append(page.node_line[e0])
    for index, xy in enumerate(page.nodes_xy):  # every node, so singletons count too
        segs.append((xy, xy))
        labels.append(page.node_line[index])
    if not segs:
        return np.zeros((0, 2, 2)), np.zeros(0, dtype=int)
    return np.asarray(segs, dtype=np.float64), np.asarray(labels, dtype=int)


def point_segment_distances(points: np.ndarray, segments: np.ndarray) -> np.ndarray:
    a, b = segments[:, 0], segments[:, 1]
    ab = b - a
    denom = np.maximum((ab**2).sum(1), 1e-12)
    ap = points[:, None, :] - a[None]
    t = np.clip((ap * ab[None]).sum(-1) / denom[None], 0.0, 1.0)
    closest = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(points[:, None, :] - closest, axis=-1)


def assign_to_lines(page: PageAnnotation, points: np.ndarray, spacing: float) -> np.ndarray:
    segments, labels = _line_segments(page)
    if len(points) == 0 or len(segments) == 0:
        return np.full(len(points), -1, dtype=int)
    out = np.full(len(points), -1, dtype=int)
    for start in range(0, len(points), 512):
        d = point_segment_distances(points[start : start + 512], segments)
        nearest = d.argmin(1)
        ok = d[np.arange(len(nearest)), nearest] <= LINE_TOLERANCE * spacing
        out[start : start + 512] = np.where(ok, labels[nearest], -1)
    return out


def match_points(pred: np.ndarray, ref: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one matching within ``radius``; returns (pred_matched, ref_matched) bool masks."""
    pred_ok = np.zeros(len(pred), dtype=bool)
    ref_ok = np.zeros(len(ref), dtype=bool)
    if len(pred) == 0 or len(ref) == 0:
        return pred_ok, ref_ok
    d = np.linalg.norm(pred[:, None, :] - ref[None, :, :], axis=-1)
    cost = np.where(d <= radius, d, 1e6)
    rows, cols = linear_sum_assignment(cost)
    good = cost[rows, cols] < 1e6
    pred_ok[rows[good]] = True
    ref_ok[cols[good]] = True
    return pred_ok, ref_ok


def match_counts(pred: np.ndarray, ref: np.ndarray, radius: float) -> tuple[int, int, int]:
    pred_ok, ref_ok = match_points(pred, ref, radius)
    tp = int(ref_ok.sum())
    return tp, len(pred) - tp, len(ref) - tp


@dataclass
class PageScore:
    manuscript: str
    page_id: str
    n_peaks: int
    outside: int
    tp: int
    fp: int
    fn: int
    lines: list[tuple[int, int, int, int]]  # (label, detected, gold, upper)
    added_total: int = 0
    added_found: int = 0
    kept_total: int = 0
    kept_found: int = 0
    deleted_total: int = 0
    deleted_firing: int = 0

    def as_dict(self) -> dict:
        return {
            "manuscript": self.manuscript,
            "page_id": self.page_id,
            "n_peaks": self.n_peaks,
            "outside": self.outside,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "lines": self.lines,
            "added_total": self.added_total,
            "added_found": self.added_found,
            "kept_total": self.kept_total,
            "kept_found": self.kept_found,
            "deleted_total": self.deleted_total,
            "deleted_firing": self.deleted_firing,
        }


def score_page(page: PageAnnotation, peaks_xy: np.ndarray) -> PageScore:
    spacing = page_spacing(page)
    peaks_xy = np.asarray(peaks_xy, dtype=np.float64).reshape(-1, 2)
    assigned = assign_to_lines(page, peaks_xy, spacing)
    lines = []
    for label, line in page.lines.items():
        if line.gold_count is None:
            continue
        lines.append((int(label), int((assigned == label).sum()), int(line.gold_count), int(line.count_upper)))
    radius = MATCH_RADIUS * spacing
    pred_ok, ref_ok = match_points(peaks_xy, page.nodes_xy, radius)
    tp = int(ref_ok.sum())
    fp, fn = len(peaks_xy) - tp, len(page.nodes_xy) - tp
    deleted_xy = page.raw_xy[page.raw_deleted]
    firing = 0
    spare = peaks_xy[~pred_ok]
    if len(deleted_xy) and len(spare):
        d, _ = cKDTree(spare).query(deleted_xy)
        firing = int((d <= radius).sum())
    return PageScore(
        page.manuscript,
        page.page_id,
        len(peaks_xy),
        int((assigned < 0).sum()),
        tp,
        fp,
        fn,
        lines,
        added_total=int(page.node_added.sum()),
        added_found=int(ref_ok[page.node_added].sum()),
        kept_total=int((~page.node_added).sum()),
        kept_found=int(ref_ok[~page.node_added].sum()),
        deleted_total=int(len(deleted_xy)),
        deleted_firing=firing,
    )


def summarize(scores: list[PageScore]) -> dict:
    lines = np.asarray([l for s in scores for l in s.lines], dtype=np.float64).reshape(-1, 4)
    detected, gold, upper = lines[:, 1], lines[:, 2], lines[:, 3]
    err = detected - gold
    range_err = np.maximum(0, gold - detected) + np.maximum(0, detected - upper)
    tp = sum(s.tp for s in scores)
    fp = sum(s.fp for s in scores)
    fn = sum(s.fn for s in scores)
    pages = max(len(scores), 1)
    return {
        "pages": len(scores),
        "lines": int(len(lines)),
        "count_mae": float(np.abs(err).mean()) if len(err) else float("nan"),
        "count_bias": float(err.mean()) if len(err) else float("nan"),
        "count_exact": float((err == 0).mean()) if len(err) else float("nan"),
        "count_within1": float((np.abs(err) <= 1).mean()) if len(err) else float("nan"),
        "range_mae": float(range_err.mean()) if len(err) else float("nan"),
        "outside_per_page": sum(s.outside for s in scores) / pages,
        "adds_needed_per_page": fn / pages,
        "deletes_needed_per_page": fp / pages,
        "effort_per_page": (fp + fn) / pages,
        "added_found_rate": sum(s.added_found for s in scores) / max(1, sum(s.added_total for s in scores)),
        "kept_found_rate": sum(s.kept_found for s in scores) / max(1, sum(s.kept_total for s in scores)),
        "deleted_firing_rate": sum(s.deleted_firing for s in scores) / max(1, sum(s.deleted_total for s in scores)),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
    }

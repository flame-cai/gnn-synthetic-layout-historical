"""Correction-aware region-score targets for one corrected page.

The target is the detector's own region score at detection time (the
"teacher"), edited only where the user corrected the page in Layout Mode:

* Deleted peak whose blob is separate from every kept peak (bleed-through,
  stains, noise): its watershed basin becomes 0 (a hard negative).
* Deleted peak whose blob (score > ``blob_threshold``, the polygon threshold)
  is shared with a kept peak (one character split in two): both basins are
  replaced by one Gaussian at the kept node whose covariance is the teacher's
  score-weighted spread over the union. The ink stays covered, so the line
  polygon built from the thresholded heatmap does not shrink.
* Added node with a drawn box (``<page>_node_boxes.json``): a gold label. Inside
  its box the target is a Gaussian at the node with sigma = box side /
  ``box_sigma_divisor`` (CRAFT's own character-box targets), whatever the
  teacher had there; its peak is the line's median kept peak, raised above any
  kept peak that shares its peak window from outside the box.
* Deleted peak the user re-boxed (inside a drawn box, or within
  ``move_radius_frac`` x ``min_distance`` of a boxed node it pairs with): it
  contributes nothing; only the box trains.

An added node without a box is not a training signal. Everything outside the
returned ``edit_mask`` is supervised by the teacher itself (distillation),
which preserves the heatmap shape that peak extraction (0.4 of the page range)
and the polygon code (0.45) were tuned on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed

from .pages import PageAnnotation


def recorded(value):
    """A configuration field written to training reports with the only value the code implements.
    It is not an ``__init__`` argument, so it cannot be changed by accident."""
    return field(default=value, init=False)


@dataclass(kw_only=True)
class TargetConfig:
    """Target settings; the production values are in ``recipes.recipe_config``."""

    basin_floor: float  # teacher score bounding a peak's watershed basin
    blob_threshold: float  # teacher score defining a blob (the polygon threshold)
    gaussian_truncate: float  # Gaussians are cut at this many sigmas
    suppress_dilation_px: int  # a suppressed basin grows by this many px into unassigned pixels
    min_sigma_px: float
    keep_floor: float  # kept-peak basin pixels above this teacher score form the keep mask
    nms_aware: bool = recorded(True)
    nms_yield: float = recorded(0.85)
    box_sigma_divisor: float  # drawn box -> sigma = side / divisor
    use_additions: bool = recorded(True)
    move_radius_frac: float  # a deleted peak this close (x min_distance) to a boxed node it pairs with is re-boxed
    box_moves: bool = recorded(True)
    box_mode: str = recorded("replace")
    kept_mode: str = recorded("")
    box_deleted: str = recorded("ignore")
    use_split: bool = recorded(True)
    use_paste: bool = recorded(True)
    move_radius_pitch: float = recorded(0.0)
    del_offtext_pitch: float = recorded(0.0)
    add_min_pitch: float = recorded(0.0)
    cover_mode: str = recorded("")
    cover_scope: str = recorded("unedited_lines")
    cover_sigma_scale: float = recorded(1.75)
    cover_mean_shift: float = recorded(0.5)
    cover_cell_pitch: float = recorded(1.0)
    cover_line_margin_pitch: float = recorded(0.5)
    cover_floor: float = recorded(0.2)
    cover_min_ink_px: int = recorded(6)
    cover_window_px: int = recorded(25)
    cover_k: float = recorded(0.2)


@dataclass
class PageTarget:
    target: np.ndarray  # float32 (rows, cols)
    edit_mask: np.ndarray  # bool (rows, cols)
    counts: dict
    keep_mask: np.ndarray | None = None  # bool: kept (human-verified) peak basins outside edits


def _round_xy(xy: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    cols = np.clip(np.rint(xy[:, 0]).astype(int), 0, shape[1] - 1)
    rows = np.clip(np.rint(xy[:, 1]).astype(int), 0, shape[0] - 1)
    return rows, cols


def _weighted_cov(mask: np.ndarray, weights: np.ndarray, center_xy: np.ndarray) -> np.ndarray | None:
    rows, cols = np.nonzero(mask)
    if len(rows) < 3:
        return None
    w = weights[rows, cols].astype(np.float64)
    if w.sum() <= 0:
        return None
    dx = cols - center_xy[0]
    dy = rows - center_xy[1]
    w = w / w.sum()
    return np.array([[np.sum(w * dx * dx), np.sum(w * dx * dy)], [np.sum(w * dx * dy), np.sum(w * dy * dy)]])


def _regularize(cov: np.ndarray, min_sigma: float) -> np.ndarray:
    vals, vecs = np.linalg.eigh((cov + cov.T) / 2)
    vals = np.maximum(vals, min_sigma**2)
    return (vecs * vals) @ vecs.T


def _render_gaussian(shape, center_xy, cov, peak, truncate) -> tuple[slice, slice, np.ndarray]:
    sx, sy = np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])
    x0 = int(max(0, np.floor(center_xy[0] - truncate * sx)))
    x1 = int(min(shape[1], np.ceil(center_xy[0] + truncate * sx) + 1))
    y0 = int(max(0, np.floor(center_xy[1] - truncate * sy)))
    y1 = int(min(shape[0], np.ceil(center_xy[1] + truncate * sy) + 1))
    if x1 <= x0 or y1 <= y0:
        return slice(0, 0), slice(0, 0), np.zeros((0, 0), np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.stack([xx - center_xy[0], yy - center_xy[1]], -1)
    inv = np.linalg.inv(cov)
    m = np.einsum("...i,ij,...j->...", d, inv, d)
    g = peak * np.exp(-0.5 * m)
    g[m > truncate**2] = 0.0
    return slice(y0, y1), slice(x0, x1), g.astype(np.float32)


def _boxed_nodes(page: PageAnnotation) -> np.ndarray:
    """(M,) bool: corrected nodes with a drawn box (``<page>_node_boxes.json``)."""
    n = len(page.nodes_xy)
    if page.node_box is None:
        return np.zeros(n, dtype=bool)
    box = np.asarray(page.node_box, dtype=float).reshape(-1, 4)[:n]
    out = np.zeros(n, dtype=bool)
    out[: len(box)] = ~np.isnan(box).any(axis=1)
    return out


def _box_rect_mask(shape: tuple[int, int], box: np.ndarray) -> np.ndarray:
    """Pixels whose centre lies inside the box (x0, y0, x1, y1; heatmap px)."""
    x0, y0, x1, y1 = (float(v) for v in box)
    mask = np.zeros(shape, dtype=bool)
    c0, c1 = max(0, int(np.ceil(x0))), min(shape[1] - 1, int(np.floor(x1)))
    r0, r1 = max(0, int(np.ceil(y0))), min(shape[0] - 1, int(np.floor(y1)))
    if c1 >= c0 and r1 >= r0:
        mask[r0 : r1 + 1, c0 : c1 + 1] = True
    return mask


def _moved_deletions(page: PageAnnotation, radius: float, adds: np.ndarray) -> set[int]:
    """Deleted raw peaks that pair with one of the added nodes ``adds`` closer than ``radius``
    (greedy, nearest first, one-to-one)."""
    dels = np.flatnonzero(page.raw_deleted)
    if radius <= 0 or not len(dels) or not len(adds):
        return set()
    dist = np.linalg.norm(page.raw_xy[dels][:, None, :] - page.nodes_xy[adds][None, :, :], axis=2)
    cand = sorted((dist[i, j], i, j) for i, j in zip(*np.nonzero(dist < radius)))
    used_d, used_a = set(), set()
    for _, i, j in cand:
        if i in used_d or j in used_a:
            continue
        used_d.add(i)
        used_a.add(j)
    return {int(dels[i]) for i in used_d}


def build_page_target(page: PageAnnotation, teacher: np.ndarray, cfg: TargetConfig) -> PageTarget:
    shape = teacher.shape
    teacher = np.clip(teacher.astype(np.float32), 0.0, 1.0)
    target = teacher.copy()
    edit = np.zeros(shape, dtype=bool)
    # "split" and "moved" are always 0; they stay in the counts written to training reports.
    counts = {"suppressed": 0, "merged": 0, "split": 0, "pasted": 0, "moved": 0}

    n_raw = len(page.raw_xy)
    if n_raw == 0 and len(page.nodes_xy) == 0:
        return PageTarget(target, edit, counts)

    # Watershed basins of the teacher, one per raw CRAFT peak.
    markers = np.zeros(shape, dtype=np.int32)
    raw_rows, raw_cols = _round_xy(page.raw_xy, shape) if n_raw else (np.zeros(0, int), np.zeros(0, int))
    markers[raw_rows, raw_cols] = np.arange(1, n_raw + 1)
    support = teacher > cfg.basin_floor
    basins = watershed(-teacher, markers, mask=support) if n_raw else np.zeros(shape, np.int32)
    blobs, _ = ndimage.label(teacher > cfg.blob_threshold)
    raw_blob = blobs[raw_rows, raw_cols] if n_raw else np.zeros(0, int)
    raw_peak = teacher[raw_rows, raw_cols] if n_raw else np.zeros(0, np.float32)

    # Kept raw peaks whose basin has at least 3 pixels above basin_floor: the reference set for
    # a drawn box's peak height.
    kept_raw = np.flatnonzero(~page.raw_deleted)
    slices = ndimage.find_objects(basins)
    reference_raw = []
    for r in kept_raw:
        sl = slices[r] if r < len(slices) else None
        if sl is not None and np.count_nonzero((basins[sl] == r + 1) & (teacher[sl] > cfg.basin_floor)) >= 3:
            reference_raw.append(int(r))
    reference_set = set(reference_raw)

    def line_peak(line_label: int) -> float:
        """Median teacher peak of the line's reference peaks (of the page's, with fewer than two)."""
        nodes = np.flatnonzero((page.node_line == line_label) & (page.node_to_raw >= 0))
        raws = [int(page.node_to_raw[n]) for n in nodes if int(page.node_to_raw[n]) in reference_set]
        if len(raws) < 2:
            raws = reference_raw
        if not raws:
            return 0.8
        return float(np.median(raw_peak[raws]))

    boxed_added = np.flatnonzero(page.node_added & _boxed_nodes(page))
    box_rects = {int(a): _box_rect_mask(shape, page.node_box[a]) for a in boxed_added}
    box_union = np.zeros(shape, dtype=bool)
    for rect in box_rects.values():
        box_union |= rect

    # --- Deletions -------------------------------------------------------
    merge_groups: dict[int, list[int]] = {}
    reboxed = {int(d) for d in np.flatnonzero(page.raw_deleted) if box_union[raw_rows[d], raw_cols[d]]}
    reboxed |= _moved_deletions(page, cfg.move_radius_frac * page.min_distance, boxed_added)
    for d in np.flatnonzero(page.raw_deleted):
        if int(d) in reboxed:
            counts["box_redetected"] = counts.get("box_redetected", 0) + 1
            counts["box_deleted_ignored"] = counts.get("box_deleted_ignored", 0) + 1
            continue
        partner = -1
        if raw_blob[d] > 0:
            same_blob = [k for k in kept_raw if raw_blob[k] == raw_blob[d]]
            if same_blob:
                dist = np.linalg.norm(page.raw_xy[same_blob] - page.raw_xy[d], axis=1)
                partner = int(same_blob[int(np.argmin(dist))])
        if partner >= 0:
            merge_groups.setdefault(partner, []).append(int(d))
        else:
            region = basins == d + 1
            if cfg.suppress_dilation_px:
                region = ndimage.binary_dilation(region, iterations=cfg.suppress_dilation_px) & (
                    (basins == d + 1) | (basins == 0)
                )
            target[region] = 0.0
            edit |= region
            counts["suppressed"] += 1

    for k, deleted in merge_groups.items():
        union = np.isin(basins, [k + 1] + [d + 1 for d in deleted])
        cov = _weighted_cov(union & support, teacher, page.raw_xy[k])
        if cov is None:
            continue
        cov = _regularize(cov, cfg.min_sigma_px)
        ys, xs, g = _render_gaussian(shape, page.raw_xy[k], cov, float(raw_peak[k]), cfg.gaussian_truncate)
        target[union] = 0.0
        if g.size:
            window = union[ys, xs]
            target[ys, xs][window] = g[window]
        edit |= union
        counts["merged"] += len(deleted)

    # --- Drawn boxes -----------------------------------------------------
    if len(boxed_added):
        # Inside a box the target IS the box Gaussian (the max over overlapping boxes); outside,
        # its tails only raise the target. A kept peak closer than min_distance / 2 (Chebyshev,
        # the peak filter's window) from outside the box is outranked.
        half_window = page.min_distance / 2.0
        layer = np.zeros(shape, np.float32)
        replace = np.zeros(shape, dtype=bool)
        for a in boxed_added:
            peak = line_peak(int(page.node_line[a]))
            rivals = [float(raw_peak[r]) for r in kept_raw
                      if max(abs(page.raw_xy[r][0] - page.nodes_xy[a][0]), abs(page.raw_xy[r][1] - page.nodes_xy[a][1]))
                      < half_window and not box_rects[int(a)][raw_rows[r], raw_cols[r]]]
            if rivals and max(rivals) >= peak:
                peak = min(1.0, max(rivals) + 0.02)
                counts["box_window_conflicts"] = counts.get("box_window_conflicts", 0) + 1
            x0, y0, x1, y1 = page.node_box[a]
            sx = max(cfg.min_sigma_px, (x1 - x0) / cfg.box_sigma_divisor)
            sy = max(cfg.min_sigma_px, (y1 - y0) / cfg.box_sigma_divisor)
            ys, xs, g = _render_gaussian(shape, page.nodes_xy[a], np.diag([sx * sx, sy * sy]), peak, cfg.gaussian_truncate)
            if g.size:
                layer[ys, xs] = np.maximum(layer[ys, xs], g)
                edit[ys, xs] |= g > cfg.basin_floor
            replace |= box_rects[int(a)]
            edit |= box_rects[int(a)]
            counts["pasted"] += 1
            counts["box_replaced"] = counts.get("box_replaced", 0) + 1
        target[replace] = layer[replace]
        tails = ~replace & (layer > 0)
        target[tails] = np.maximum(target[tails], layer[tails])

    keep = np.isin(basins, kept_raw + 1) & (teacher > cfg.keep_floor) & ~edit if len(kept_raw) else np.zeros(shape, bool)
    return PageTarget(target.astype(np.float32), edit, counts, keep)

"""Correction-aware region-score targets for one corrected page.

The target is the original CRAFT's own region score (the "teacher"), edited
only where the user corrected the page in Layout Mode:

* Deleted peak whose blob is separate from every kept peak (bleed-through,
  stains, noise): its watershed basin becomes 0 (a hard negative).
* Deleted peak whose blob (score > ``blob_threshold``, the polygon threshold)
  is shared with a kept peak (one character split in two): both basins are
  replaced by one Gaussian at the kept node whose covariance is the teacher's
  score-weighted spread over the union. The ink stays covered, so the line
  polygon built from the thresholded heatmap does not shrink.
* Added node inside a kept peak's blob (two characters merged into one peak):
  that basin is re-rendered as two Gaussians, one per node.
* Added node with no teacher blob (missed character): a Gaussian is pasted.

Gaussians for added nodes take the line's median kept-blob covariance and peak
height (page median as fallback), so new blobs look like the teacher's. When
the user drew a box for the node in Layout Mode (``<page>_node_boxes.json``),
the Gaussian's sigma is the box side / 4 instead, as in CRAFT's own
character-box targets.

Everything outside the returned ``edit_mask`` is supervised by the teacher
itself (distillation), which preserves the heatmap shape that peak extraction
(0.4 of the page range) and the polygon code (0.45) were tuned on.

Optional edit selection (iteration 6, all off by default): a deleted peak with
an added node close by is a re-positioned detection ("move", ``resolve_moves``),
not a negative plus a positive, and both stay kept; geometry-aware selection
(``_geometry_select``) trains only the edits anchored detection can make.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed

from .pages import PageAnnotation


@dataclass
class TargetConfig:
    basin_floor: float = 0.05
    blob_threshold: float = 0.45
    gaussian_truncate: float = 3.0
    suppress_dilation_px: int = 1
    min_sigma_px: float = 1.5
    keep_floor: float = 0.2
    nms_aware: bool = False  # added node inside another node's peak window: render below that node's peak
    nms_yield: float = 0.85
    box_sigma_divisor: float = 4.0  # drawn box -> sigma = side / divisor (CRAFT char-box Gaussian)
    use_additions: bool = True  # False: learn only from deletions (added nodes stay distillation targets)
    # Iteration 6 (2026-11-13); every default keeps the earlier targets.
    # Moves: a deleted raw peak and an added node closer than
    # move_radius_frac * min_distance are one detection the user re-positioned
    # (delete + add), not a false positive plus a missed character; both are
    # treated as kept (no edit). 0 disables.
    move_radius_frac: float = 0.0
    use_split: bool = True  # False: an added node inside a kept blob is no edit (the blob stays the teacher's)
    use_paste: bool = True  # False: an added node with no teacher blob is no edit
    # Geometry-aware edit selection: scales from the page's own corrected graph
    # (geometry.layout_geometry([page])). Move radius = move_radius_pitch * pitch;
    # a deletion is trained only off the text (>= del_offtext_pitch * pitch from
    # every corrected node); an addition only >= add_min_pitch * pitch from every
    # kept raw peak. 0 disables each rule.
    move_radius_pitch: float = 0.0
    del_offtext_pitch: float = 0.0
    add_min_pitch: float = 0.0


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


def resolve_moves(page: PageAnnotation, radius: float) -> tuple[PageAnnotation, int]:
    """Pair deleted raw peaks with added nodes closer than ``radius`` (greedy,
    nearest first, one-to-one) and treat each pair as one kept detection at the
    raw peak. Returns a new page (the input is not modified) and the pair count."""
    dels = np.flatnonzero(page.raw_deleted)
    adds = np.flatnonzero(page.node_added)
    if radius <= 0 or not len(dels) or not len(adds):
        return page, 0
    dist = np.linalg.norm(page.raw_xy[dels][:, None, :] - page.nodes_xy[adds][None, :, :], axis=2)
    cand = sorted((dist[i, j], i, j) for i, j in zip(*np.nonzero(dist < radius)))
    raw_deleted, node_added = page.raw_deleted.copy(), page.node_added.copy()
    raw_to_node, node_to_raw = page.raw_to_node.copy(), page.node_to_raw.copy()
    used_d, used_a, n = set(), set(), 0
    for _, i, j in cand:
        if i in used_d or j in used_a:
            continue
        used_d.add(i)
        used_a.add(j)
        d, a = int(dels[i]), int(adds[j])
        raw_deleted[d], node_added[a] = False, False
        raw_to_node[d], node_to_raw[a] = a, d
        n += 1
    return dataclasses.replace(
        page, raw_deleted=raw_deleted, node_added=node_added, raw_to_node=raw_to_node, node_to_raw=node_to_raw
    ), n


def _geometry_select(page: PageAnnotation, cfg: TargetConfig) -> tuple[PageAnnotation, dict]:
    """Keep only the edits geometry-aware anchored detection can make; the rest
    become no-edit (kept). Scales come from the page's own pitch; a page with too
    little text for a pitch is returned unchanged."""
    from .geometry import layout_geometry

    geo = layout_geometry([page])
    out = {"geo_moved": 0, "geo_del_ontext": 0, "geo_add_close": 0}
    if geo is None:
        return page, out
    pitch = geo["pitch"]
    if cfg.move_radius_pitch > 0:
        page, out["geo_moved"] = resolve_moves(page, cfg.move_radius_pitch * pitch)
    raw_deleted, node_added = page.raw_deleted.copy(), page.node_added.copy()
    if cfg.del_offtext_pitch > 0 and raw_deleted.any() and len(page.nodes_xy):
        dels = np.flatnonzero(raw_deleted)
        d = np.linalg.norm(page.raw_xy[dels][:, None, :] - page.nodes_xy[None, :, :], axis=2).min(axis=1)
        ontext = dels[d < cfg.del_offtext_pitch * pitch]
        raw_deleted[ontext] = False  # treated as kept: no negative on in-line peaks
        out["geo_del_ontext"] = int(len(ontext))
    if cfg.add_min_pitch > 0 and node_added.any():
        kept = page.raw_xy[~page.raw_deleted]
        adds = np.flatnonzero(node_added)
        if len(kept):
            d = np.linalg.norm(page.nodes_xy[adds][:, None, :] - kept[None, :, :], axis=2).min(axis=1)
            close = adds[d < cfg.add_min_pitch * pitch]
            node_added[close] = False  # no edit (node_to_raw stays -1, so it is simply not rendered)
            out["geo_add_close"] = int(len(close))
    return dataclasses.replace(page, raw_deleted=raw_deleted, node_added=node_added), out


def build_page_target(page: PageAnnotation, teacher: np.ndarray, config: TargetConfig | None = None) -> PageTarget:
    cfg = config or TargetConfig()
    shape = teacher.shape
    teacher = np.clip(teacher.astype(np.float32), 0.0, 1.0)
    target = teacher.copy()
    edit = np.zeros(shape, dtype=bool)
    counts = {"suppressed": 0, "merged": 0, "split": 0, "pasted": 0}
    if cfg.move_radius_frac > 0:
        page, counts["moved"] = resolve_moves(page, cfg.move_radius_frac * page.min_distance)
    if cfg.move_radius_pitch > 0 or cfg.del_offtext_pitch > 0 or cfg.add_min_pitch > 0:
        page, geo_counts = _geometry_select(page, cfg)
        for key, value in geo_counts.items():
            counts[key] = counts.get(key, 0) + value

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

    # Teacher blob shape per kept raw peak (for added-node Gaussians).
    kept_raw = np.flatnonzero(~page.raw_deleted)
    slices = ndimage.find_objects(basins)
    kept_cov: dict[int, np.ndarray] = {}
    for r in kept_raw:
        sl = slices[r] if r < len(slices) else None
        if sl is None:
            continue
        local = basins[sl] == r + 1
        sub = teacher[sl]
        center = page.raw_xy[r] - np.array([sl[1].start, sl[0].start])
        cov = _weighted_cov(local & (sub > cfg.basin_floor), sub, center)
        if cov is not None:
            kept_cov[r] = _regularize(cov, cfg.min_sigma_px)

    def drawn_box_cov(node: int) -> np.ndarray | None:
        if page.node_box is None or node >= len(page.node_box) or np.isnan(page.node_box[node]).any():
            return None
        x0, y0, x1, y1 = page.node_box[node]
        sx = max(cfg.min_sigma_px, (x1 - x0) / cfg.box_sigma_divisor)
        sy = max(cfg.min_sigma_px, (y1 - y0) / cfg.box_sigma_divisor)
        return np.diag([sx * sx, sy * sy])

    def line_reference(line_label: int) -> tuple[np.ndarray, float]:
        nodes = np.flatnonzero((page.node_line == line_label) & (page.node_to_raw >= 0))
        raws = [int(page.node_to_raw[n]) for n in nodes if int(page.node_to_raw[n]) in kept_cov]
        if len(raws) < 2:
            raws = list(kept_cov.keys())
        if not raws:
            s = 4.0
            return np.diag([s * s, s * s]), 0.8
        covs = np.stack([kept_cov[r] for r in raws])
        return np.median(covs, axis=0), float(np.median(raw_peak[raws]))

    # --- Deletions -------------------------------------------------------
    merge_groups: dict[int, list[int]] = {}
    for d in np.flatnonzero(page.raw_deleted):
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

    # --- Additions -------------------------------------------------------
    added = np.flatnonzero(page.node_added) if cfg.use_additions else np.zeros(0, dtype=int)
    split_groups: dict[int, list[int]] = {}
    pasted = []
    if len(added):
        add_rows, add_cols = _round_xy(page.nodes_xy[added], shape)
        for a, row, col in zip(added, add_rows, add_cols):
            host = int(basins[row, col]) - 1
            if host >= 0 and not page.raw_deleted[host] and raw_blob[host] > 0 and blobs[row, col] == raw_blob[host]:
                if cfg.use_split:
                    split_groups.setdefault(host, []).append(int(a))
            elif cfg.use_paste:
                pasted.append(int(a))

    # Peak-window competition: peaks closer than min_distance/2 (Chebyshev) cannot
    # both survive the app's maximum filter. Kept nodes win; among added nodes the
    # first one rendered wins. Losers keep their ink coverage but sit below the winner.
    half_window = page.min_distance / 2.0
    winners = [(page.raw_xy[r], float(raw_peak[r])) for r in kept_raw]

    def peak_for(xy: np.ndarray, peak: float) -> tuple[float, bool]:
        if not cfg.nms_aware:
            return peak, True
        for wxy, wpeak in winners:
            if max(abs(wxy[0] - xy[0]), abs(wxy[1] - xy[1])) < half_window:
                return min(peak, cfg.nms_yield * wpeak), False
        return peak, True

    for host, nodes in split_groups.items():
        region = basins == host + 1
        cov_ref, _ = line_reference(int(page.node_line[nodes[0]]))
        layer = np.zeros(shape, np.float32)
        centers = [(page.raw_xy[host], float(raw_peak[host]))]
        for a in nodes:
            peak_a, wins = peak_for(page.nodes_xy[a], float(raw_peak[host]))
            centers.append((page.nodes_xy[a], peak_a))
            if wins:
                winners.append((page.nodes_xy[a], peak_a))
        covs = [cov_ref] + [drawn_box_cov(a) if drawn_box_cov(a) is not None else cov_ref for a in nodes]
        for (center, peak_c), cov_c in zip(centers, covs):
            ys, xs, g = _render_gaussian(shape, center, cov_c, peak_c, cfg.gaussian_truncate)
            if g.size:
                layer[ys, xs] = np.maximum(layer[ys, xs], g)
        target[region] = layer[region]
        edit |= region
        counts["split"] += len(nodes)

    for a in pasted:
        cov_ref, peak = line_reference(int(page.node_line[a]))
        box_cov = drawn_box_cov(a)
        if box_cov is not None:
            cov_ref = box_cov
        peak, wins = peak_for(page.nodes_xy[a], peak)
        if wins:
            winners.append((page.nodes_xy[a], peak))
        ys, xs, g = _render_gaussian(shape, page.nodes_xy[a], cov_ref, peak, cfg.gaussian_truncate)
        if not g.size:
            continue
        target[ys, xs] = np.maximum(target[ys, xs], g)
        edit[ys, xs] |= g > cfg.basin_floor
        counts["pasted"] += 1

    keep = np.isin(basins, kept_raw + 1) & (teacher > cfg.keep_floor) & ~edit if len(kept_raw) else np.zeros(shape, bool)
    return PageTarget(target.astype(np.float32), edit, counts, keep)

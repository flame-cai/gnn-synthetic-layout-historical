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

Optional ink coverage (Experiment C recipe search, 2026-11-16; off by default,
``cover_mode=""``): the nodes the annotator verified (kept nodes of lines with no
node edit) and the nodes they added get ink-fitted Gaussian labels
(``_ink_cover``), so that a fine-tuned map covers each character's ink, matras and
vowel signs included, for the line crops. It only raises the target
(max(target, Gaussian)) and returns those pixels as ``cover_mask``, supervised by
their own loss term (``RecipeConfig.cover_weight``).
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
    # craft_recipe_3: a delete + drawn-box pair within the move radius is a negative and a positive
    # when the box marks ink the base missed, and a capped positive with the deleted peak ignored when
    # it re-centres the same blob (resolve_box_moves); without a box it stays a move.
    box_moves: bool = False
    # Experiment D (2026-11-19, research; "" keeps every earlier target): "replace" makes a drawn box
    # a gold label (user, 2026-11-19: "a box drawn by user in the UI is a golden label. Craft must be
    # finetuned on it and no rule should override that training"). A boxed added node is always a
    # positive at the box centre: never a move, a split, or capped, and always trained (even with
    # use_additions off). Inside its box the teacher is replaced by the box Gaussian, kept peaks'
    # blobs included, so no sub-character lobe can out-compete the node in the peak window; a kept
    # peak that shares the box centre's peak window from outside the box is outranked. A deleted raw
    # peak inside a box is a negative outside every box. Clicked (unboxed) additions and the other
    # deletions keep the rules above; box_moves is then unused.
    box_mode: str = ""
    # Experiment D (research; "" off): "box" renders each kept detection on a line that has a drawn
    # box as one Gaussian shaped like the line's median drawn box (sigma = side / box_sigma_divisor,
    # the teacher's own peak height), replacing the teacher inside that virtual box (real boxes win),
    # so every character of a corrected line is taught as one blob, not CRAFT's sub-character lobes.
    kept_mode: str = ""
    # box_mode "replace": what a deleted raw peak the user re-boxed (inside a drawn box, or a move: paired
    # with a boxed node within the move radius) teaches. "residual" (default): the part of its basin
    # outside every box that is nearer to it than to any corrected node is a negative. "ignore" (user,
    # 2026-11-19: "even for a small node move, the deleted node will not contribute to the training, but
    # the added node (via the box drawn by user) will be used"): nothing, neither negative nor kept; only
    # the box trains.
    box_deleted: str = "residual"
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
    # Ink coverage (Experiment C recipe search, 2026-11-16); "" keeps every earlier target.
    # A covered node's ink = the dark pixels (Sauvola on the darkest-channel image: ink is
    # dark in every channel, so red rules and stains are not ink) nearer to it than to any
    # other corrected node, within cover_cell_pitch x the page's pitch. Its label is a
    # Gaussian with covariance cover_sigma_scale^2 x that ink's covariance (1.75: the 0.45
    # contour of a 0.8 peak reaches about 2 ink sigmas), mean node + cover_mean_shift x
    # (ink centroid - node), and peak max(teacher at the node, the line's median kept
    # peak) for a verified node, or the edit target's own value for an added node.
    cover_mode: str = ""  # "" (off) | "ink"
    cover_scope: str = "unedited_lines"  # "unedited_lines": verified kept nodes + added nodes | "all": every corrected node
    cover_sigma_scale: float = 1.75
    cover_mean_shift: float = 0.5
    cover_cell_pitch: float = 1.0
    # A covered pixel (and a node's ink pixel) must be nearer to its node than to any node of
    # another line by this many pitches; a cover component that still joins two lines the
    # teacher's 0.45 blobs did not join is reverted, so lines never glue together.
    cover_line_margin_pitch: float = 0.5
    cover_floor: float = 0.2  # cover label pixels below this stay distillation pixels (no low tails)
    cover_min_ink_px: int = 6
    cover_window_px: int = 25  # Sauvola window, heatmap px (odd)
    cover_k: float = 0.2  # Sauvola k


@dataclass
class PageTarget:
    target: np.ndarray  # float32 (rows, cols)
    edit_mask: np.ndarray  # bool (rows, cols)
    counts: dict
    keep_mask: np.ndarray | None = None  # bool: kept (human-verified) peak basins outside edits
    cover_mask: np.ndarray | None = None  # bool: ink-coverage label pixels outside edits (cover_mode only)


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


def pages_have_boxes(pages) -> bool:
    """True when any added node of ``pages`` carries a drawn box (gold supervision); the box
    gate of ``fusion.gated`` keys on it."""
    return any(bool((_boxed_nodes(page) & np.asarray(page.node_added, dtype=bool)).any()) for page in pages)


def _box_rect_mask(shape: tuple[int, int], box: np.ndarray) -> np.ndarray:
    """Pixels whose centre lies inside the box (x0, y0, x1, y1; heatmap px)."""
    x0, y0, x1, y1 = (float(v) for v in box)
    mask = np.zeros(shape, dtype=bool)
    c0, c1 = max(0, int(np.ceil(x0))), min(shape[1] - 1, int(np.floor(x1)))
    r0, r1 = max(0, int(np.ceil(y0))), min(shape[0] - 1, int(np.floor(y1)))
    if c1 >= c0 and r1 >= r0:
        mask[r0 : r1 + 1, c0 : c1 + 1] = True
    return mask


def _move_pairs(page: PageAnnotation, radius: float, adds_mask: np.ndarray | None = None) -> list[tuple[int, int]]:
    """(deleted raw peak, added node) pairs closer than ``radius``: greedy, nearest first,
    one-to-one. ``adds_mask`` (M,) restricts the added nodes that may pair."""
    dels = np.flatnonzero(page.raw_deleted)
    adds = np.flatnonzero(page.node_added if adds_mask is None else page.node_added & adds_mask)
    if radius <= 0 or not len(dels) or not len(adds):
        return []
    dist = np.linalg.norm(page.raw_xy[dels][:, None, :] - page.nodes_xy[adds][None, :, :], axis=2)
    cand = sorted((dist[i, j], i, j) for i, j in zip(*np.nonzero(dist < radius)))
    used_d, used_a, pairs = set(), set(), []
    for _, i, j in cand:
        if i in used_d or j in used_a:
            continue
        used_d.add(i)
        used_a.add(j)
        pairs.append((int(dels[i]), int(adds[j])))
    return pairs


def _keep_pairs(page: PageAnnotation, pairs: list[tuple[int, int]]) -> PageAnnotation:
    """Each (deleted raw peak, added node) pair becomes one kept detection at the raw peak."""
    raw_deleted, node_added = page.raw_deleted.copy(), page.node_added.copy()
    raw_to_node, node_to_raw = page.raw_to_node.copy(), page.node_to_raw.copy()
    for d, a in pairs:
        raw_deleted[d], node_added[a] = False, False
        raw_to_node[d], node_to_raw[a] = a, d
    return dataclasses.replace(
        page, raw_deleted=raw_deleted, node_added=node_added, raw_to_node=raw_to_node, node_to_raw=node_to_raw
    )


def resolve_moves(page: PageAnnotation, radius: float, adds_mask: np.ndarray | None = None) -> tuple[PageAnnotation, int]:
    """Pair deleted raw peaks with added nodes closer than ``radius`` (greedy,
    nearest first, one-to-one) and treat each pair as one kept detection at the
    raw peak. Returns a new page (the input is not modified) and the pair count.
    ``adds_mask`` restricts the added nodes that may pair (``box_mode``: unboxed only)."""
    pairs = _move_pairs(page, radius, adds_mask)
    return (_keep_pairs(page, pairs), len(pairs)) if pairs else (page, 0)


def resolve_box_moves(
    page: PageAnnotation, radius: float, teacher: np.ndarray
) -> tuple[PageAnnotation, dict, np.ndarray, set[int]]:
    """``box_moves``: ``resolve_moves``, except for a pair whose added node carries a drawn box
    (the user deleted a node and boxed a character next to it). Anchored detection can delete a
    base peak, or add one where the base score is at most MIN_PEAK_VALUE, but never move one. The
    teacher's score at the box centre (the base CRAFT map outside edited basins), on the min-max
    scale of fusion's addition test, decides:

    * at most MIN_PEAK_VALUE, the box marks ink the detector missed: the pair stays a deletion
      (a negative) and an addition (a positive Gaussian from the box);
    * above it, the box re-centres the deleted peak's own blob: that peak is ignored (neither
      suppressed nor reinforced as kept) and the box is pasted as a positive, capped below the
      peak (``nms_aware``) so the editor keeps the node it cannot move.

    Returns the page, counts, the ignored raw peaks (mask) and the added nodes to paste."""
    from .detection import MIN_PEAK_VALUE  # here, so importing targets stays free of torch

    pairs = _move_pairs(page, radius)
    lo, hi = float(teacher.min()), float(teacher.max())
    plain, ignored, force_paste = [], [], set()
    counts = {"moved": 0, "box_new_ink": 0, "box_recentred": 0}
    for d, a in pairs:
        box = page.node_box[a] if page.node_box is not None and a < len(page.node_box) else None
        if box is None or np.isnan(box).any():
            plain.append((d, a))
            continue
        rows, cols = _round_xy(page.nodes_xy[a : a + 1], teacher.shape)
        score = (float(teacher[rows[0], cols[0]]) - lo) / (hi - lo) if hi > lo else 0.0
        if score <= MIN_PEAK_VALUE:
            counts["box_new_ink"] += 1
        else:
            ignored.append(d)
            force_paste.add(a)
            counts["box_recentred"] += 1
    if plain:
        page = _keep_pairs(page, plain)
    counts["moved"] = len(plain)
    ignored_raw = np.zeros(len(page.raw_xy), dtype=bool)
    if ignored:
        ignored_raw[ignored] = True
        raw_deleted = page.raw_deleted.copy()
        raw_deleted[ignored] = False
        page = dataclasses.replace(page, raw_deleted=raw_deleted)
    return page, counts, ignored_raw, force_paste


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


def build_page_target(
    page: PageAnnotation, teacher: np.ndarray, config: TargetConfig | None = None, image: np.ndarray | None = None
) -> PageTarget:
    """``image``: the page's RGB image at inference scale (2x the heatmap); needed only
    with ``cover_mode`` (ink coverage)."""
    cfg = config or TargetConfig()
    if cfg.cover_mode not in ("", "ink"):
        raise ValueError(f"unknown cover_mode {cfg.cover_mode!r}")
    if cfg.cover_mode and image is None:
        raise ValueError("cover_mode needs the page image")
    if cfg.box_mode not in ("", "replace"):
        raise ValueError(f"unknown box_mode {cfg.box_mode!r}")
    if cfg.kept_mode not in ("", "box"):
        raise ValueError(f"unknown kept_mode {cfg.kept_mode!r}")
    if cfg.kept_mode and cfg.box_mode != "replace":
        raise ValueError("kept_mode needs box_mode='replace'")
    if cfg.box_deleted not in ("residual", "ignore"):
        raise ValueError(f"unknown box_deleted {cfg.box_deleted!r}")
    if cfg.box_deleted != "residual" and cfg.box_mode != "replace":
        raise ValueError("box_deleted needs box_mode='replace'")
    box_auth = cfg.box_mode == "replace"
    shape = teacher.shape
    teacher = np.clip(teacher.astype(np.float32), 0.0, 1.0)
    target = teacher.copy()
    edit = np.zeros(shape, dtype=bool)
    counts = {"suppressed": 0, "merged": 0, "split": 0, "pasted": 0}
    ignored_raw = np.zeros(len(page.raw_xy), dtype=bool)  # box_moves: re-centred peaks, not trained on
    force_paste: set[int] = set()
    if cfg.move_radius_frac > 0:
        if box_auth:  # only clicked (unboxed) additions can be moves
            page, counts["moved"] = resolve_moves(page, cfg.move_radius_frac * page.min_distance, ~_boxed_nodes(page))
        elif cfg.box_moves:
            page, move_counts, ignored_raw, force_paste = resolve_box_moves(
                page, cfg.move_radius_frac * page.min_distance, teacher
            )
            counts.update(move_counts)
        else:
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
    kept_raw = np.flatnonzero(~page.raw_deleted & ~ignored_raw)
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

    # box_mode "replace": the drawn boxes of added nodes, rendered after every other edit.
    boxed_added = np.flatnonzero(page.node_added & _boxed_nodes(page)) if box_auth else np.zeros(0, int)  # gold: always
    box_rects = {int(a): _box_rect_mask(shape, page.node_box[a]) for a in boxed_added}
    box_union = np.zeros(shape, dtype=bool)
    for rect in box_rects.values():
        box_union |= rect

    # --- Deletions -------------------------------------------------------
    negative = np.zeros(shape, dtype=bool)  # suppressed basins and merge unions (cover never raises them)
    merge_groups: dict[int, list[int]] = {}
    reboxed = {int(d) for d in np.flatnonzero(page.raw_deleted) if box_auth and box_union[raw_rows[d], raw_cols[d]]}
    if box_auth and cfg.box_deleted == "ignore" and cfg.move_radius_frac > 0:
        # a move onto a drawn box: the deleted peak just outside the box counts as re-boxed too
        reboxed |= {d for d, _ in _move_pairs(page, cfg.move_radius_frac * page.min_distance, _boxed_nodes(page))}
    for d in np.flatnonzero(page.raw_deleted):
        if int(d) in reboxed and cfg.box_deleted == "ignore":
            counts["box_redetected"] = counts.get("box_redetected", 0) + 1
            counts["box_deleted_ignored"] = counts.get("box_deleted_ignored", 0) + 1
            continue  # the user's rule: only the box trains
        if box_auth and box_union[raw_rows[d], raw_cols[d]]:
            # The box re-detects this character. The rest of the deleted peak's basin (outside every
            # box, nearer to this peak than to any corrected node) is a negative, so no residual lobe
            # of the old detection survives as a peak; ink nearer to another node is left alone.
            region = (basins == d + 1) & ~box_union
            rr, cc = np.nonzero(region)
            if len(rr):
                from scipy.spatial import cKDTree

                seeds = np.concatenate([page.raw_xy[d : d + 1], page.nodes_xy], axis=0)
                own = cKDTree(seeds).query(np.column_stack([cc, rr]).astype(float))[1] == 0
                region = np.zeros(shape, dtype=bool)
                region[rr[own], cc[own]] = True
            target[region] = 0.0
            edit |= region
            negative |= region
            counts["suppressed"] += 1
            counts["box_redetected"] = counts.get("box_redetected", 0) + 1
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
            negative |= region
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
        negative |= union
        counts["merged"] += len(deleted)

    # --- Additions -------------------------------------------------------
    added = np.flatnonzero(page.node_added) if cfg.use_additions else np.zeros(0, dtype=int)
    if len(boxed_added):
        added = np.array([a for a in added if int(a) not in box_rects], dtype=int)  # boxes: rendered below
    split_groups: dict[int, list[int]] = {}
    pasted = []
    if len(added):
        add_rows, add_cols = _round_xy(page.nodes_xy[added], shape)
        for a, row, col in zip(added, add_rows, add_cols):
            host = int(basins[row, col]) - 1
            if (
                int(a) not in force_paste
                and host >= 0
                and not page.raw_deleted[host]
                and not ignored_raw[host]
                and raw_blob[host] > 0
                and blobs[row, col] == raw_blob[host]
            ):
                if cfg.use_split:
                    split_groups.setdefault(host, []).append(int(a))
            elif cfg.use_paste:
                pasted.append(int(a))

    # Peak-window competition: peaks closer than min_distance/2 (Chebyshev) cannot
    # both survive the app's maximum filter. Kept nodes win; among added nodes the
    # first one rendered wins. Losers keep their ink coverage but sit below the winner.
    half_window = page.min_distance / 2.0
    # An ignored (re-centred) peak still survives detection, so it caps the boxes pasted next to it.
    winners = [(page.raw_xy[r], float(raw_peak[r])) for r in [*kept_raw, *np.flatnonzero(ignored_raw)]]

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

    def paste_layers(layer: np.ndarray, replace: np.ndarray) -> None:
        """Inside ``replace`` the target IS ``layer``; elsewhere ``layer`` only raises it."""
        target[replace] = layer[replace]
        tails = ~replace & (layer > 0)
        target[tails] = np.maximum(target[tails], layer[tails])

    if cfg.kept_mode == "box" and len(boxed_added):
        # Kept detections on a line with drawn boxes: one box-shaped Gaussian each (virtual box =
        # the line's median drawn box, centred on the kept node; real boxes win inside their own).
        sizes: dict[int, list] = {}
        for a in boxed_added:
            x0, y0, x1, y1 = page.node_box[a]
            sizes.setdefault(int(page.node_line[a]), []).append((x1 - x0, y1 - y0))
        layer = np.zeros(shape, np.float32)
        replace = np.zeros(shape, dtype=bool)
        for r in kept_raw:
            node = int(page.raw_to_node[r])
            line = int(page.node_line[node]) if node >= 0 else None
            if line not in sizes:
                continue
            w, h = np.median(np.asarray(sizes[line], dtype=float), axis=0)
            x, y = page.raw_xy[r]
            sx = max(cfg.min_sigma_px, w / cfg.box_sigma_divisor)
            sy = max(cfg.min_sigma_px, h / cfg.box_sigma_divisor)
            ys, xs, g = _render_gaussian(shape, page.raw_xy[r], np.diag([sx * sx, sy * sy]), float(raw_peak[r]),
                                         cfg.gaussian_truncate)
            if g.size:
                layer[ys, xs] = np.maximum(layer[ys, xs], g)
                edit[ys, xs] |= g > cfg.basin_floor
            rect = _box_rect_mask(shape, np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])) & ~box_union
            replace |= rect
            edit |= rect
            counts["kept_boxed"] = counts.get("kept_boxed", 0) + 1
        paste_layers(layer, replace)

    if len(boxed_added):
        # box_mode "replace": a drawn box is a gold label. Inside it the target IS the box
        # Gaussian (the max over overlapping boxes), whatever was there; the box is never capped,
        # and a kept peak sharing the box centre's peak window from outside the box is outranked.
        layer = np.zeros(shape, np.float32)
        replace = np.zeros(shape, dtype=bool)
        for a in boxed_added:
            _, peak = line_reference(int(page.node_line[a]))
            rivals = [float(raw_peak[r]) for r in kept_raw
                      if max(abs(page.raw_xy[r][0] - page.nodes_xy[a][0]), abs(page.raw_xy[r][1] - page.nodes_xy[a][1]))
                      < half_window and not box_rects[int(a)][raw_rows[r], raw_cols[r]]]
            if rivals and max(rivals) >= peak:
                peak = min(1.0, max(rivals) + 0.02)
                counts["box_window_conflicts"] = counts.get("box_window_conflicts", 0) + 1
            winners.append((page.nodes_xy[a], peak))
            ys, xs, g = _render_gaussian(shape, page.nodes_xy[a], drawn_box_cov(a), peak, cfg.gaussian_truncate)
            if g.size:
                layer[ys, xs] = np.maximum(layer[ys, xs], g)
                edit[ys, xs] |= g > cfg.basin_floor
            replace |= box_rects[int(a)]
            edit |= box_rects[int(a)]
            counts["pasted"] += 1
            counts["box_replaced"] = counts.get("box_replaced", 0) + 1
        paste_layers(layer, replace)

    keep = np.isin(basins, kept_raw + 1) & (teacher > cfg.keep_floor) & ~edit if len(kept_raw) else np.zeros(shape, bool)
    if not cfg.cover_mode:
        return PageTarget(target.astype(np.float32), edit, counts, keep)
    cover, cover_counts = _ink_cover(page, teacher, target, edit, image, cfg, raw_peak, negative)
    counts.update(cover_counts)
    return PageTarget(target.astype(np.float32), edit, counts, keep, cover)


def _ink_mask(image: np.ndarray, shape: tuple[int, int], cfg: TargetConfig) -> np.ndarray:
    """Dark pixels at heatmap scale: the darkest-channel image is (max over R, G, B)
    resized to the heatmap grid, then Sauvola-thresholded (ink is dark in every channel,
    so red rules and red stains do not count)."""
    import cv2
    from skimage.filters import threshold_sauvola

    bright = np.asarray(image).max(axis=2).astype(np.float32)
    small = cv2.resize(bright, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    window = max(3, int(cfg.cover_window_px) // 2 * 2 + 1)
    # r = 128: the dynamic range of the standard deviation for 0-255 data (skimage would take
    # half the float dtype's range, 1, and call every pixel ink)
    return small < threshold_sauvola(small, window_size=window, k=float(cfg.cover_k), r=128.0)


def _ink_cover(page: PageAnnotation, teacher: np.ndarray, target: np.ndarray, edit: np.ndarray, image: np.ndarray,
               cfg: TargetConfig, raw_peak: np.ndarray, negative: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Raise ``target`` (in place) by ink-fitted Gaussians at the covered nodes; return the
    cover mask (pixels whose label is such a Gaussian, outside ``edit``) and counts."""
    from scipy.spatial import cKDTree

    from .geometry import layout_geometry

    shape = teacher.shape
    cover = np.zeros(shape, dtype=bool)
    counts = {"covered": 0, "cover_skipped_little_ink": 0, "cover_reverted_components": 0, "cover_px": 0}
    negative = np.zeros(shape, dtype=bool) if negative is None else negative
    nodes = np.asarray(page.nodes_xy, dtype=float).reshape(-1, 2)
    geo = layout_geometry([page])
    if not len(nodes) or geo is None:
        return cover, counts
    pitch = float(geo["pitch"])
    added = np.asarray(page.node_added, dtype=bool)
    # Edited lines: a line with an added node, or with a deleted raw peak within one pitch of it.
    edited_lines = set(np.unique(page.node_line[added]).tolist())
    deleted_xy = page.raw_xy[page.raw_deleted]
    if len(deleted_xy):
        near = cKDTree(nodes).query(deleted_xy)
        for dist, index in zip(*near):
            if dist <= pitch:
                edited_lines.add(int(page.node_line[index]))
    if cfg.cover_scope == "all":
        chosen = np.ones(len(nodes), dtype=bool)
    elif cfg.cover_scope == "unedited_lines":
        chosen = added | ~np.isin(page.node_line, sorted(edited_lines))
    else:
        raise ValueError(f"unknown cover_scope {cfg.cover_scope!r}")
    # Line reference peak: median teacher peak of the line's kept raw nodes (page median fallback).
    kept_peak = {}
    for n in np.flatnonzero(page.node_to_raw >= 0):
        kept_peak.setdefault(int(page.node_line[n]), []).append(float(raw_peak[int(page.node_to_raw[n])]))
    page_median = float(np.median([v for vals in kept_peak.values() for v in vals])) if kept_peak else 0.8
    line_peak = {k: float(np.median(v)) for k, v in kept_peak.items()}

    ink = _ink_mask(image, shape, cfg)
    radius = cfg.cover_cell_pitch * pitch
    # Cells over the corrected nodes and the deleted raw peaks, so the ink of a deleted
    # detection (bleed-through, stains) never counts as a kept character's ink.
    tree = cKDTree(np.concatenate([nodes, deleted_xy.reshape(-1, 2)], axis=0))
    rows_all, cols_all = np.nonzero(ink)
    if not len(rows_all):
        return cover, counts
    dist, owner = tree.query(np.column_stack([cols_all, rows_all]).astype(float))
    ok = (dist <= radius) & (owner < len(nodes))
    rows_all, cols_all, owner = rows_all[ok], cols_all[ok], owner[ok]
    order = np.argsort(owner, kind="stable")
    rows_all, cols_all, owner = rows_all[order], cols_all[order], owner[order]
    line_of = np.asarray(page.node_line)
    other_line_tree = {int(L): (cKDTree(nodes[line_of != L]) if (line_of != L).any() else None)
                       for L in np.unique(line_of)}
    margin = float(cfg.cover_line_margin_pitch) * pitch
    if margin > 0 and len(owner):  # a node's ink must also be clear of other lines by the margin
        keep_ink = np.ones(len(owner), dtype=bool)
        for L in np.unique(line_of[owner]):
            tree_other = other_line_tree[int(L)]
            if tree_other is None:
                continue
            sel = line_of[owner] == L
            d_other = tree_other.query(np.column_stack([cols_all[sel], rows_all[sel]]).astype(float))[0]
            d_own = np.hypot(cols_all[sel] - nodes[owner[sel], 0], rows_all[sel] - nodes[owner[sel], 1])
            keep_ink[np.flatnonzero(sel)] = d_other - d_own >= margin
        rows_all, cols_all, owner = rows_all[keep_ink], cols_all[keep_ink], owner[keep_ink]
    starts = np.searchsorted(owner, np.arange(len(nodes) + 1))
    before = target.copy()
    for n in np.flatnonzero(chosen):
        r = rows_all[starts[n]:starts[n + 1]]
        c = cols_all[starts[n]:starts[n + 1]]
        if len(r) < max(3, int(cfg.cover_min_ink_px)):
            counts["cover_skipped_little_ink"] += 1
            continue
        centroid = np.array([c.mean(), r.mean()])
        d = np.stack([c - centroid[0], r - centroid[1]])
        cov = _regularize((d @ d.T) / len(r), cfg.min_sigma_px) * float(cfg.cover_sigma_scale) ** 2
        mean = nodes[n] + float(cfg.cover_mean_shift) * (centroid - nodes[n])
        rr, cc = _round_xy(nodes[n : n + 1], shape)
        if added[n]:
            peak = float(target[rr[0], cc[0]])  # the edit target's own peak (NMS-aware rendering kept)
        else:
            peak = max(float(teacher[rr[0], cc[0]]), line_peak.get(int(page.node_line[n]), page_median))
        if peak <= cfg.basin_floor:
            continue
        ys, xs, g = _render_gaussian(shape, mean, cov, peak, cfg.gaussian_truncate)
        if not g.size:
            continue
        # the node's own cell: pixels nearer to it than to any other corrected node, and nearer
        # than any node of another line by the line margin
        yy, xx = np.mgrid[ys, xs]
        pts = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
        cell = tree.query(pts)[1].reshape(g.shape) == n
        if other_line_tree[int(page.node_line[n])] is not None:
            d_other = other_line_tree[int(page.node_line[n])].query(pts)[0].reshape(g.shape)
            d_own = np.hypot(xx - nodes[n, 0], yy - nodes[n, 1])
            cell &= d_other - d_own >= margin
        # never inside an edit, except an added node's own positive edit region; never a
        # suppressed basin or a merge union (``negative``)
        edit_w, neg_w = edit[ys, xs], negative[ys, xs]
        allowed = (~edit_w | (target[ys, xs] > 0)) & ~neg_w if added[n] else ~edit_w
        raise_px = cell & allowed & (g >= cfg.cover_floor) & (g > target[ys, xs])
        if not raise_px.any():
            continue
        target[ys, xs][raise_px] = g[raise_px]
        cover[ys, xs] |= raise_px
        counts["covered"] += 1
    # Revert any cover component that joins two lines the teacher's blobs did not join.
    if cover.any():
        thr = cfg.blob_threshold
        rr, cc = _round_xy(nodes, shape)
        labels_before, _ = ndimage.label(before > thr)
        labels_after, n_after = ndimage.label(target > thr)

        def line_pairs(labels):
            comp_lines: dict[int, set] = {}
            for lab, line in zip(labels[rr, cc], line_of):
                if lab > 0:
                    comp_lines.setdefault(int(lab), set()).add(int(line))
            return comp_lines

        joined_before = set()
        for lines in line_pairs(labels_before).values():
            joined_before |= {(a, b) for a in lines for b in lines if a < b}
        for lab, lines in line_pairs(labels_after).items():
            pairs = {(a, b) for a in lines for b in lines if a < b}
            if pairs - joined_before:
                region = (labels_after == lab) & cover
                target[region] = before[region]
                cover[region] = False
                counts["cover_reverted_components"] += 1
    cover &= ~edit
    counts["cover_px"] = int(cover.sum())
    return cover, counts

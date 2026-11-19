"""Anchored detection: a fine-tuned CRAFT edits the base detection instead of replacing it.

Ported from the CRAFT recipe iteration 6 (2026-11-13,
``experiments/craft_recipe_iterations/it6/README.md``).

Why: CRAFT's peaks are fragile (a 1 px shift of a dense page moves or loses about
11% of the kept nodes), so any weight update re-draws many peaks of dense text,
and the GNN was fitted to the base detector's node pattern. Here the fine-tuned
model (the "editor", map ``sk``) only makes the two kinds of edit a human makes
to the base detection (map ``s0``), each judged with the app's peak threshold
(``MIN_PEAK_VALUE`` = 0.4 of the page's min-max range):

* **delete** a base peak where the editor's normalized score is at or below 0.4
  (the editor no longer sees a character there: bleed-through, stains);
* **add** an editor peak that lies at least ``min_distance`` (the peak window)
  from every surviving base peak, where the base's normalized score is at or
  below 0.4 (a character the base missed entirely, not a split of a blob);
* every other node stays exactly where the base put it.

With the manuscript's layout geometry (``geometry.layout_geometry`` of its
corrected pages), the rules take their scale from the character pitch:

* a deletion also needs the peak to be off the text: no surviving base peak
  within ``del_pitch`` x pitch, so a character inside a line is never removed;
* an addition needs ``add_pitch`` x pitch from every surviving peak instead of
  ``min_distance``.

The region score handed to the polygon code (``map_mode="orig"``) is the base
map, with each deleted peak's watershed basin replaced by min(base, editor) and
each added peak's editor basin by max(base, editor), so no polygon shrinks
except where a blob is deleted. ``map_mode="k"`` hands over the editor's own map
instead (the nodes are fused either way). ``map_mode="union"`` (research, opt-in by
recipe name; Experiment C recipe search 2026-11-16) hands over max(base, editor)
everywhere: the fine-tuned model can add coverage to the crop map but never remove
any, not even in a deleted peak's basin.

Fusing a map with itself returns it unchanged, with the same peaks.

Experiment D options (2026-11-19, research; the defaults keep every rule above):

* ``add_min_frac``: a geometry-free addition needs ``add_min_frac`` x ``min_distance``
  from every surviving base peak (1.0, the whole window, as above; 0.5 is the half
  window the peak filter itself resolves);
* ``add_base_max``: the base's normalized score at an added peak must be at most this
  (0.4 as above; 1.0 lifts the veto, so a character whose ink the base saw but whose
  peak the base's own window suppressed can be added);
* ``zone_tau`` > 0, local replacement: where the editor's normalized map differs from
  the base's by more than ``zone_tau`` (dilated by half the peak window), the editor's
  peaks replace the base peaks and, in ``map_mode="orig"``, its map replaces the base
  map; everywhere else the rules above apply;
* ``add_valley_max`` < 1, separation: an addition also needs the editor's normalized
  map to dip, on the straight segment to the nearest surviving base peak, to at most
  ``add_valley_max`` x the lower of the two ends, so the editor sees two separate blobs
  and not one blob's shoulder (1.0, the default, never vetoes: the ends lie on the
  segment).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.segmentation import watershed

from .detection import MIN_PEAK_VALUE, peaks_from_score

MAP_MODES = ("orig", "k", "union")
BASIN_FLOOR = 0.05


@dataclass(frozen=True)
class FusionConfig:
    """How a fine-tuned checkpoint is used at detection time.

    ``enabled``: anchored detection (else the checkpoint replaces the base).
    ``geometry``: use the manuscript's pitch when the checkpoint has one.
    ``del_pitch`` / ``add_pitch``: the geometric rules' scales, in pitches;
    <= 0 keeps that rule geometry-free. ``editor_tta_shift``: even image px; > 0
    averages the editor's map over 4 phase shifts before it decides (the base
    map and node positions are never phase-averaged). ``map_mode``: see
    ``MAP_MODES``. ``add_min_frac``, ``add_base_max``, ``zone_tau``: the
    Experiment D options in the module docstring (defaults: the rules above).
    """

    enabled: bool = False
    geometry: bool = True
    del_pitch: float = 1.5
    add_pitch: float = 0.6
    editor_tta_shift: int = 0
    map_mode: str = "orig"
    add_min_frac: float = 1.0
    add_base_max: float = MIN_PEAK_VALUE
    zone_tau: float = 0.0
    add_valley_max: float = 1.0
    # Box gate (user, 2026-11-19: improve box-annotated manuscripts, leave point-annotated ones
    # unchanged): zones apply only to a checkpoint whose training pages had drawn (gold) boxes;
    # otherwise detection is exactly the anchored rules. Resolve with ``gated``.
    zone_needs_boxes: bool = False

    def __post_init__(self):
        if self.map_mode not in MAP_MODES:
            raise ValueError(f"unknown fusion map_mode {self.map_mode!r}; known: {MAP_MODES}")
        if int(self.editor_tta_shift) < 0 or int(self.editor_tta_shift) % 2:
            raise ValueError(f"editor_tta_shift must be even and >= 0, got {self.editor_tta_shift!r}")
        if not float(self.add_min_frac) > 0:
            raise ValueError(f"add_min_frac must be > 0, got {self.add_min_frac!r}")
        if not 0.0 <= float(self.add_base_max) <= 1.0:
            raise ValueError(f"add_base_max must be in [0, 1], got {self.add_base_max!r}")
        if not float(self.zone_tau) >= 0:
            raise ValueError(f"zone_tau must be >= 0, got {self.zone_tau!r}")
        if not 0.0 <= float(self.add_valley_max) <= 1.0:
            raise ValueError(f"add_valley_max must be in [0, 1], got {self.add_valley_max!r}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict | None) -> "FusionConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in (payload or {}).items() if key in known})


def gated(config: FusionConfig, trained_with_boxes: bool) -> FusionConfig:
    """``config`` as it applies to a checkpoint trained with (or without) drawn boxes: with
    ``zone_needs_boxes`` and no box, the zones are off (``zone_tau`` 0), so a checkpoint learned
    from point corrections only detects exactly as the anchored rules do."""
    if config.zone_needs_boxes and not trained_with_boxes and config.zone_tau > 0:
        from dataclasses import replace

        return replace(config, zone_tau=0.0)
    return config


def geometry_pitch(geometry: dict | None) -> float | None:
    """The geometry's pitch if it is a usable positive number, else None."""
    try:
        pitch = float((geometry or {}).get("pitch"))
    except (TypeError, ValueError):
        return None
    return pitch if math.isfinite(pitch) and pitch > 0 else None


def _norm(score: np.ndarray) -> np.ndarray:
    lo, hi = float(score.min()), float(score.max())
    return (score - lo) / (hi - lo) if hi > lo else np.zeros_like(score)


def _basins(score: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    markers = np.zeros(score.shape, dtype=np.int32)
    if len(peaks):
        rows = np.clip(np.rint(peaks[:, 1]).astype(int), 0, score.shape[0] - 1)
        cols = np.clip(np.rint(peaks[:, 0]).astype(int), 0, score.shape[1] - 1)
        markers[rows, cols] = np.arange(1, len(peaks) + 1)
    return watershed(-score, markers, mask=score > BASIN_FLOOR)


def fuse_scores(
    s0: np.ndarray,
    sk: np.ndarray,
    min_distance: int,
    map_mode: str = "orig",
    geometry: dict | None = None,
    del_pitch: float = 1.5,
    add_pitch: float = 0.6,
    add_min_frac: float = 1.0,
    add_base_max: float = MIN_PEAK_VALUE,
    zone_tau: float = 0.0,
    add_valley_max: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return ``(fused_score, points, stats)``.

    ``s0`` is the base region score, ``sk`` the fine-tuned one (same shape).
    ``points`` is (N, 3) x, y, radius in heatmap px, like ``peaks_from_score``:
    the surviving base peaks, then the added editor peaks. ``geometry`` switches
    on the geometric rules (see the module docstring); ``del_pitch`` or
    ``add_pitch`` <= 0 keeps that rule geometry-free. ``add_min_frac``,
    ``add_base_max`` and ``zone_tau`` are the Experiment D options (module
    docstring; the defaults keep the rules above). ``stats`` counts base and
    editor peaks, deletions, additions, and deletions vetoed because the peak
    lies on the text (plus the zones' share when ``zone_tau`` > 0).
    """
    if map_mode not in MAP_MODES:
        raise ValueError(f"unknown fusion map_mode {map_mode!r}; known: {MAP_MODES}")
    if s0.shape != sk.shape:
        raise ValueError(f"base and fine-tuned region scores differ in shape: {s0.shape} != {sk.shape}")
    pitch = geometry_pitch(geometry)
    p0 = peaks_from_score(s0, min_distance)
    pk = peaks_from_score(sk, min_distance)
    n0, nk = _norm(s0), _norm(sk)
    shape = s0.shape

    def at(norm, pts):
        r = np.clip(np.rint(pts[:, 1]).astype(int), 0, shape[0] - 1)
        c = np.clip(np.rint(pts[:, 0]).astype(int), 0, shape[1] - 1)
        return norm[r, c]

    delete = at(nk, p0) <= MIN_PEAK_VALUE if len(p0) else np.zeros(0, bool)
    vetoed = 0
    if pitch and del_pitch > 0 and delete.any() and (~delete).any():
        d_surv = cKDTree(p0[~delete, :2]).query(p0[delete, :2])[0]
        on_text = d_surv < del_pitch * pitch
        delete[np.flatnonzero(delete)[on_text]] = False
        vetoed = int(on_text.sum())
    # Local replacement zones (zone_tau > 0): where the editor changed the map, its peaks rule.
    zone = None
    zone0, zonek = np.zeros(len(p0), bool), np.zeros(len(pk), bool)
    if zone_tau > 0:
        changed = (np.abs(nk - n0) > zone_tau) & ((s0 > BASIN_FLOOR) | (sk > BASIN_FLOOR))
        if changed.any():
            r = max(1, int(round(min_distance / 2.0)))
            zone = ndimage.binary_dilation(changed, structure=np.ones((2 * r + 1, 2 * r + 1), dtype=bool))
            zone0 = at(zone, p0).astype(bool) if len(p0) else zone0
            zonek = at(zone, pk).astype(bool) if len(pk) else zonek
    delete = delete | zone0
    survivors = p0[~delete, :2]
    if len(pk) and len(survivors):
        d = cKDTree(survivors).query(pk[:, :2])[0]
    else:
        d = np.full(len(pk), np.inf)
    add_min = add_pitch * pitch if (pitch and add_pitch > 0) else add_min_frac * min_distance
    add = (d >= add_min) & (at(n0, pk) <= add_base_max) & ~zonek if len(pk) else np.zeros(0, bool)
    valley_vetoed = 0
    if add_valley_max < 1.0 and add.any() and len(survivors):
        # separation: the editor's map must dip between the new peak and its nearest base peak
        nearest = cKDTree(survivors).query(pk[add, :2])[1]
        for i, j in zip(np.flatnonzero(add), nearest):
            a, b = pk[i, :2], survivors[j]
            n = max(2, int(np.ceil(float(np.hypot(*(a - b))))) + 1)
            xs, ys = np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)
            v = nk[np.clip(np.rint(ys).astype(int), 0, shape[0] - 1), np.clip(np.rint(xs).astype(int), 0, shape[1] - 1)]
            if float(v.min()) > add_valley_max * max(1e-6, float(min(v[0], v[-1]))):
                add[i] = False
                valley_vetoed += 1
    if zonek.any():  # in a zone, the editor's peaks, unless one would duplicate a surviving base peak
        add |= zonek & (d >= 0.5 * min_distance)

    if map_mode == "k":
        fused = sk.astype(np.float32).copy()
    elif map_mode == "union":
        fused = np.maximum(s0, sk).astype(np.float32)
    else:
        fused = s0.astype(np.float32).copy()
        rule_delete, rule_add = delete & ~zone0, add & ~zonek
        if rule_delete.any():
            region = np.isin(_basins(s0, p0), np.flatnonzero(rule_delete) + 1)
            fused[region] = np.minimum(s0, sk)[region]
        if rule_add.any():
            region = np.isin(_basins(sk, pk), np.flatnonzero(rule_add) + 1)
            fused[region] = np.maximum(s0, sk)[region]
        if zone is not None:
            fused[zone] = sk.astype(np.float32)[zone]
    points = np.concatenate([p0[~delete], pk[add]], axis=0) if len(p0) or len(pk) else np.zeros((0, 3))
    stats = {
        "orig_peaks": int(len(p0)),
        "k_peaks": int(len(pk)),
        "deleted": int(delete.sum()),
        "added": int(add.sum()),
        "delete_vetoed_on_text": vetoed,
    }
    if zone_tau > 0:
        stats.update(zone_px=int(zone.sum()) if zone is not None else 0, zone_base_replaced=int(zone0.sum()),
                     zone_added=int((add & zonek).sum()))
    if add_valley_max < 1.0:
        stats["add_valley_vetoed"] = valley_vetoed
    return fused, points, stats


def fuse_with_config(
    s0: np.ndarray, sk: np.ndarray, min_distance: int, config: FusionConfig, geometry: dict | None = None
) -> tuple[np.ndarray, np.ndarray, dict]:
    """``fuse_scores`` with a ``FusionConfig``; ``geometry`` is ignored when
    ``config.geometry`` is off."""
    return fuse_scores(
        s0,
        sk,
        min_distance,
        map_mode=config.map_mode,
        geometry=geometry if config.geometry else None,
        del_pitch=config.del_pitch,
        add_pitch=config.add_pitch,
        add_min_frac=config.add_min_frac,
        add_base_max=config.add_base_max,
        zone_tau=config.zone_tau,
        add_valley_max=config.add_valley_max,
    )

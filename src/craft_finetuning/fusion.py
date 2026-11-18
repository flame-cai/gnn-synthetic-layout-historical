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
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import numpy as np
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
    ``MAP_MODES``.
    """

    enabled: bool = False
    geometry: bool = True
    del_pitch: float = 1.5
    add_pitch: float = 0.6
    editor_tta_shift: int = 0
    map_mode: str = "orig"

    def __post_init__(self):
        if self.map_mode not in MAP_MODES:
            raise ValueError(f"unknown fusion map_mode {self.map_mode!r}; known: {MAP_MODES}")
        if int(self.editor_tta_shift) < 0 or int(self.editor_tta_shift) % 2:
            raise ValueError(f"editor_tta_shift must be even and >= 0, got {self.editor_tta_shift!r}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict | None) -> "FusionConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in (payload or {}).items() if key in known})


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
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return ``(fused_score, points, stats)``.

    ``s0`` is the base region score, ``sk`` the fine-tuned one (same shape).
    ``points`` is (N, 3) x, y, radius in heatmap px, like ``peaks_from_score``:
    the surviving base peaks, then the added editor peaks. ``geometry`` switches
    on the geometric rules (see the module docstring); ``del_pitch`` or
    ``add_pitch`` <= 0 keeps that rule geometry-free. ``stats`` counts base and
    editor peaks, deletions, additions, and deletions vetoed because the peak
    lies on the text.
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
    survivors = p0[~delete, :2]
    if len(pk) and len(survivors):
        d = cKDTree(survivors).query(pk[:, :2])[0]
    else:
        d = np.full(len(pk), np.inf)
    add_min = add_pitch * pitch if (pitch and add_pitch > 0) else min_distance
    add = (d >= add_min) & (at(n0, pk) <= MIN_PEAK_VALUE) if len(pk) else np.zeros(0, bool)

    if map_mode == "k":
        fused = sk.astype(np.float32).copy()
    elif map_mode == "union":
        fused = np.maximum(s0, sk).astype(np.float32)
    else:
        fused = s0.astype(np.float32).copy()
        if delete.any():
            region = np.isin(_basins(s0, p0), np.flatnonzero(delete) + 1)
            fused[region] = np.minimum(s0, sk)[region]
        if add.any():
            region = np.isin(_basins(sk, pk), np.flatnonzero(add) + 1)
            fused[region] = np.maximum(s0, sk)[region]
    points = np.concatenate([p0[~delete], pk[add]], axis=0) if len(p0) or len(pk) else np.zeros((0, 3))
    stats = {
        "orig_peaks": int(len(p0)),
        "k_peaks": int(len(pk)),
        "deleted": int(delete.sum()),
        "added": int(add.sum()),
        "delete_vetoed_on_text": vetoed,
    }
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
    )

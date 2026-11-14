"""Layout geometry of a manuscript, measured on its corrected pages.

Ported from the CRAFT recipe iteration 6 (2026-11-13,
``experiments/craft_recipe_iterations/it6/README.md``).

* ``pitch``: median distance from a corrected node to the nearest node of the
  same text line (the character pitch).
* ``line_gap``: median distance from a corrected node to the nearest node of
  another line; ``None`` when the pages have a single line.

Both are in heatmap px. They come from the pages corrected so far, so every rule
that uses them (anchored detection in ``fusion.py``, geometry-aware edit
selection in ``targets.py``) adapts to the manuscript without per-manuscript
settings.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

MIN_PITCH_SAMPLES = 10  # fewer same-line neighbours than this: no geometry


def layout_geometry(pages) -> dict | None:
    """``{"pitch", "line_gap", "n_nodes"}`` of ``pages`` (``PageAnnotation``-like:
    ``nodes_xy`` and ``node_line``), or None when there is too little text."""
    pitch, gap = [], []
    for page in pages:
        xy, lab = np.asarray(page.nodes_xy), np.asarray(page.node_line)
        for line in np.unique(lab):
            m = lab == line
            if m.sum() >= 2:
                pitch.extend(cKDTree(xy[m]).query(xy[m], k=2)[0][:, 1].tolist())
            if (~m).sum() and m.sum():
                gap.extend(cKDTree(xy[~m]).query(xy[m])[0].tolist())
    if len(pitch) < MIN_PITCH_SAMPLES:
        return None
    return {
        "pitch": float(np.median(pitch)),
        "line_gap": float(np.median(gap)) if gap else None,
        "n_nodes": int(len(pitch)),
    }

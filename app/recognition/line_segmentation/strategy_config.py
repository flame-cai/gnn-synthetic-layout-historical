"""The production text-line strategy.

Every Layout Mode save applies it (``app/gnn_inference.py``) and writes its name into the page's
``<page>_line_segmentation_metadata.json``; the OCR crop path reads the name back from there
(``ocr_crops.py``). A different strategy is a different method: compare it on the benchmark from its
own branch or worktree.
"""

from __future__ import annotations

PRODUCTION_STRATEGY_NAME = "local_polygons_stable_unwrap_v3"


def get_production_strategy_name() -> str:
    return PRODUCTION_STRATEGY_NAME


__all__ = ["PRODUCTION_STRATEGY_NAME", "get_production_strategy_name"]

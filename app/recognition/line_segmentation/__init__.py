"""Text-line segmentation: PAGE TextLine polygons from a corrected graph's baselines, and the OCR line
crops cut from them (``ocr_crops.py``)."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from .local_polygons_stable_unwrap import LocalPolygonsStableUnwrapStrategy
from .strategy_config import PRODUCTION_STRATEGY_NAME, get_production_strategy_name
from .types import TextLineSegmentationRequest, TextLineSegmentationResult


def apply_text_line_segmentation_strategy(
    page_image_path: Path,
    heatmap_path: Path,
    source_pagexml_path: Path,
    output_pagexml_path: Path,
    strategy_name: str,
    strategy_config: Mapping[str, object] | None = None,
    metadata_path: Path | None = None,
) -> TextLineSegmentationResult:
    """Write ``output_pagexml_path`` (the source PAGE-XML with each TextLine's Coords set to its polygon)
    and, given ``metadata_path``, the per-line metadata the OCR crops need. ``strategy_name`` must be
    the production strategy's."""
    if strategy_name != PRODUCTION_STRATEGY_NAME:
        raise ValueError(
            f"Unknown text-line segmentation strategy '{strategy_name}'. Available: {PRODUCTION_STRATEGY_NAME}"
        )
    request = TextLineSegmentationRequest(
        page_image_path=Path(page_image_path),
        heatmap_path=Path(heatmap_path),
        source_pagexml_path=Path(source_pagexml_path),
        output_pagexml_path=Path(output_pagexml_path),
        strategy_name=strategy_name,
        strategy_config=dict(strategy_config or {}),
        metadata_path=Path(metadata_path) if metadata_path is not None else None,
    )
    return LocalPolygonsStableUnwrapStrategy().apply(request)


__all__ = [
    "LocalPolygonsStableUnwrapStrategy",
    "PRODUCTION_STRATEGY_NAME",
    "TextLineSegmentationRequest",
    "TextLineSegmentationResult",
    "apply_text_line_segmentation_strategy",
    "get_production_strategy_name",
]

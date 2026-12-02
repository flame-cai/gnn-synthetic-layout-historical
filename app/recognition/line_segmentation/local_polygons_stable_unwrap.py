from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .geometry import (BaselineTopology, distance, nearest_point_on_polyline, normalize_baseline_topology, polyline_length,
                       research_topology_kwargs)
from .legacy_axis_bound import _segment_module
from .pagexml import (
    PAGE_XML_NAMESPACE,
    load_baseline_records,
    remove_textline_coords,
    set_textline_coords_by_numeric_id,
)
from .types import TextLineSegmentationRequest, TextLineSegmentationResult


# This module is intentionally a frozen, research-owned implementation. Do not
# import or delegate to local_polygons.py here; the promoted benchmark must not
# move when the production local_polygons_v1 strategy changes.
LOCAL_POLYGON_CROP_MODEL = "local_polygon_stable_unwrap"
CROP_ABLATION_MODEL = "stable_arclength_tangent"
COMPONENT_PROJECTION_MODEL = "heatmap_component_contour_mask"
COMPONENT_PROJECTION_FALLBACK_MODEL = "heatmap_component_rectangle_bounds"
AMBIGUOUS_COMPONENT_SPLIT_MODEL = "baseline_overlap_nearest_baseline_split"
ENDPOINT_ANCHOR_MODEL = "baseline_endpoint_component_anchor"
IMAGE_FALLBACK_MODEL = "local_image_adaptive_binarization_rect"
POINT_IMAGE_FALLBACK_MODEL = "point_seed_connected_component_expand"
ANCHOR_WINDOW_CLIP_MODEL = "baseline_anchor_window_rect_clip"

DEFAULT_LOCAL_POLYGON_CONFIG = {
    "BINARIZE_THRESHOLD": 0.45,
    "BBOX_PAD_V": 0.7,
    "BBOX_PAD_H": 0.5,
    "CC_SIZE_THRESHOLD_RATIO": 0.4,
    "include_empty_text_lines": False,
    "mirror_match_tolerance_px": 4.0,
    "closed_path_tolerance_px": 12.0,
    "min_mirror_pairs": 3,
    "straightness_chord_ratio": 0.985,
    "horizontal_angle_degrees": 12.0,
    "component_max_distance_px": 20.0,
    "component_distance_scale": 1.0,
    "minimum_half_width_px": 12.0,
    "maximum_half_width_px": 180.0,
    "normal_pad_px": 6.0,
    "minimum_along_pad_px": 2.0,
    "final_mask_normal_pad_px": 0.0,
    "closed_circular_final_mask_normal_pad_px": 10.0,
    "final_mask_station_pad_px": 1.0,
    "bridge_gap_px": 80.0,
    "bridge_all_component_groups": True,
    "simplify_epsilon_px": 1.5,
    "max_polygon_points": 240,
    "minimum_page_mapping_step_px": 8.0,
    "local_canvas_margin_px": 4.0,
    "reading_order": "left_to_right",
    "circular_direction": "clockwise",
    "ambiguous_component_split_enabled": True,
    "ambiguous_component_baseline_claim_distance_px": 18.0,
    "ambiguous_component_split_min_pixels": 8,
    "endpoint_baseline_anchor_enabled": True,
    "endpoint_anchor_min_gap_px": 2.0,
    "endpoint_anchor_outer_pad_px": 2.0,
    "endpoint_anchor_station_half_width_scale": 1.0,
    "endpoint_anchor_normal_half_width_scale": 1.0,
    "endpoint_anchor_max_normal_offset_ratio": 2.0,
    "image_fallback_when_no_heatmap_components": False,
    "image_fallback_search_half_width_px": 48.0,
    "image_fallback_search_station_pad_px": 32.0,
    "image_fallback_output_along_pad_px": 4.0,
    "image_fallback_output_normal_pad_px": 4.0,
    "image_fallback_baseline_overlap_half_width_px": 12.0,
    "image_fallback_adaptive_block_size_px": 25,
    "image_fallback_adaptive_c": 11.0,
    "image_fallback_min_component_area_px": 4,
    "image_fallback_min_foreground_pixels": 8,
    "image_fallback_max_foreground_fraction": 0.45,
    "point_image_fallback_seed_station_half_width_px": 6.0,
    "point_image_fallback_seed_normal_half_width_px": 8.0,
    "point_image_fallback_expand_step_px": 24.0,
    "point_image_fallback_max_half_width_px": 128.0,
    "point_image_fallback_max_component_span_px": 96.0,
    "point_image_fallback_max_component_area_fraction": 0.35,
    "point_image_fallback_border_margin_px": 1.0,
    "anchor_window_clip_enabled": False,
    "anchor_window_clip_max_anchor_count": 8,
    "anchor_window_clip_max_baseline_length_px": 140.0,
    "anchor_window_station_half_width_px": 18.0,
    "anchor_window_station_half_width_scale": 0.75,
    "anchor_window_min_station_half_width_px": 8.0,
    "anchor_window_normal_half_width_px": 26.0,
    "anchor_window_normal_half_width_scale": 1.0,
    "anchor_window_min_normal_half_width_px": 12.0,
    "anchor_window_point_station_half_width_px": 14.0,
    "anchor_window_point_normal_half_width_px": 18.0,
    "anchor_window_min_rect_area_px": 4.0,
    "debug_point_baseline_coords_enabled": False,
    "debug_point_baseline_coords_dir": None,
}


LOCAL_CLEANUP_MODEL = "legacy_remap_top_bottom_cc"


# Research-only opt-in keys (Experiment C recipe search, 2026-11-16). They are absent from
# DEFAULT_LOCAL_POLYGON_CONFIG on purpose: unless a caller sets one, the config, polygons,
# crops and metadata are exactly what they were. The harness's --crop-overrides accepts them.
# - non_horizontal_final_mask_normal_pad_px: final normal dilation (px) of every open line
#   that is not horizontal-straight (curved_open, vertical_straight, point); closed rings keep
#   closed_circular_final_mask_normal_pad_px and horizontal lines final_mask_normal_pad_px.
# - cleanup_ownership_gate (bool): the local cleanup trims a rect past a small edge-touching ink
#   component only when that component's centre lies nearer another line's baseline than this
#   line's (an intruder); the line's own matras and vowel signs are kept.
# - ink_completion_px (float): after the final padding, every dark-ink component (dark in all
#   three colour channels, so red rules and stains do not count) that touches the line's mask,
#   ends within this many px of it in the normal direction and is not nearer another line's
#   baseline is added to the mask whole (matras, vowel signs, anusvara).
# - column_envelope (bool; user's idea, 2026-11-16): the line's mask is rebuilt column by column
#   in its unwrapped frame (each column is orthogonal to the local baseline edge). The core is
#   the line's own CRAFT blobs (no pads; inter-word gaps get the line's median core band). Ink
#   (dark in every colour channel) is this line's when its whole 2D connected component touches
#   the core or lies nearer this line's baseline than any other (nearest-baseline ownership of
#   the page); tiny specks are ignored. Each column then reaches up and down to the farthest
#   own-ink pixel within column_envelope_extent_ratio (0.6) x the line's median core height,
#   gaps or not, since a dot, a reph or the loop of a matra is often a separate body in a
#   column. Where own ink runs on past that cap (it touches another line or a rule), the column
#   is cut at its lightest row (ink counted over a character-wide window) between the cap and
#   column_envelope_inner_ratio x core height from the core. All cuts are horizontal in the
#   unwrapped frame; the edge-component trim is skipped.
# - ink_end_pitch (float; round 3, 2026-11-17): ink completion along the line, for the
#   characters a crop loses at an open line's ends when CRAFT missed them (the crop stops at the
#   last detected node). The line's pitch is the median spacing of its rect centres (at least
#   3 rects). Beyond each end of the mask, a dark-ink component (as for ink_completion_px) is
#   added whole when it ends within ink_end_pitch x pitch of the mask's end column, stays within
#   the mask's rows (+-2 px, so the crop height and glyph scale do not change), is nearer this
#   line's polyline than any other's, and touches the mask or lies at most 0.5 pitch past it (a
#   danda after a space); such a gap is bridged over the rows the two share. Components are taken
#   outward from each end, so a second danda follows the first. Closed rings have no ends.
# - ink_completion_clip (bool; round 3, 2026-11-17; with ink_completion_px): a component that
#   touches the mask but runs on past the enlarged canvas (this line's matra joined to the
#   neighbouring line's ink, or a long stroke) is no longer skipped: its pixels nearer this
#   line's baseline than any other's (exact nearest-baseline ownership of the page), within the
#   canvas, are added where they connect to the mask. Components that end inside the canvas are
#   handled exactly as by ink_completion_px alone.
# - baseline_single_pass, ring_close_min_turns, ring_check_closed (round 4, 2026-11-17): baseline
#   topology repairs in geometry.normalize_baseline_topology, applied identically by this strategy
#   and by the unwrap (see research_topology_kwargs), never to a line with a reading annotation.
#   A walk that re-traverses itself (the GNN export's backtracking trace of a line with a spur) is
#   replaced by its longest simple path; an open walk that is a near-complete ring (circle fit, 7/8
#   to 1.15 turns at ring_close_min_turns 0.875) is closed so the ring code cuts it at the top; a
#   closed walk that is not ring-like is read as an open line.
# - native_scale_ink_core_ratio (float; round 4): the stable unwrap frames each strip to this
#   multiple of its ink-core band (3.79 = the OCR's pretraining crops), padding with page-median
#   rows or dropping ink-free rows, so glyphs reach the OCR at its pretraining scale
#   (unwrap._research_native_scale). Polygons are unchanged.
# Production (2026-11-18): local_polygons_stable_unwrap_v2 is this strategy with these keys in its
# runtime config (runtime_config.py), adopted from the Experiment C search (round-4 incumbent
# `rot_topo`; experiments/downstream_ocr/EXPERIMENT_C.md). v1 keeps none of them.
STABLE_UNWRAP_V2_CONFIG = {
    "ink_completion_px": 10.0,
    "baseline_single_pass": True,
    "ring_close_min_turns": 0.875,
    "ring_check_closed": True,
}
# Production (2026-12-01): local_polygons_stable_unwrap_v3 is v2 plus the character boxes the annotator
# drew in Layout Mode (character_box_mode "replace"). The boxes reach the strategy per page in
# config["character_boxes_by_line_id"] ({line numeric id: [[x0, y0, x1, y1], ...]} in page-image pixels;
# gnn_inference.generate_xml_and_images_for_page builds it from the saved graph). On a line with boxes:
# - each box is an exact component of its line (its outline projected into the line's frame, no pads),
#   and a heatmap component more than half of whose pixels lie inside the boxes is dropped: the box
#   supersedes it (one that only partly overlaps a box is kept for its unboxed part);
# - each box is linked to its neighbours along the line (centre to centre, no taller than the smaller
#   of the two), so it never becomes a separate piece of the mask (only the largest piece is kept);
# - over each box's span along the line, the mask is trimmed to the box's extent across the line and
#   the box is filled, so the heuristics (bridge bands, endpoint anchors, pads, ink completion) make a
#   boxed character's crop neither too small nor too big; detected neighbours keep their own shape.
# Lines without boxes, and every line under v1 and v2 (no character_box_mode), are unchanged.
STABLE_UNWRAP_V3_CONFIG = {**STABLE_UNWRAP_V2_CONFIG, "character_box_mode": "replace"}
CHARACTER_BOX_MODEL = "annotator_character_box"
# The topology repairs reshape a line's baseline, so every unwrap of the line must apply them as the
# strategy did. They are recorded per line ("baseline_topology_repairs" in the line metadata), and
# ocr_crops hands them to the unwrap: crops cut without the strategy config (Read Mode, OCR training)
# still match the polygon. A line without the record (v1, older pages) unwraps as before.
TOPOLOGY_REPAIR_KEYS = ("baseline_single_pass", "ring_close_min_turns", "ring_check_closed")
RESEARCH_OPT_IN_KEYS = ("non_horizontal_final_mask_normal_pad_px", "cleanup_ownership_gate", "ink_completion_px",
                        "column_envelope", "column_envelope_extent_ratio", "column_envelope_inner_ratio",
                        "column_envelope_min_area_px", "ink_end_pitch", "ink_completion_clip",
                        "baseline_single_pass", "ring_close_min_turns", "ring_check_closed",
                        "native_scale_ink_core_ratio")
_RESEARCH_OTHER_POLYLINES = "_research_other_polylines"  # private: set by apply() for the gate and completion
_RESEARCH_BRIGHT_IMAGE = "_research_bright_image"  # private: max over colour channels, set by apply() for completion
_RESEARCH_OWNER_MAP = "_research_owner_map"  # private: page pixel -> 1 + index of the nearest baseline (column_envelope)
_RESEARCH_OWNER_LABEL = "_research_owner_label"  # private: id(topology) -> its label in the owner map
_RESEARCH_BRIGHT_MEDIAN = "_research_bright_median"  # private: the bright image's page median (ink_end_pitch)


def _normalise_config(config: dict | None) -> dict:
    raw_config = dict(config or {})
    merged = dict(DEFAULT_LOCAL_POLYGON_CONFIG)
    merged.update(raw_config)
    for key in (
        "BINARIZE_THRESHOLD",
        "BBOX_PAD_V",
        "BBOX_PAD_H",
        "CC_SIZE_THRESHOLD_RATIO",
        "mirror_match_tolerance_px",
        "closed_path_tolerance_px",
        "straightness_chord_ratio",
        "horizontal_angle_degrees",
        "component_max_distance_px",
        "component_distance_scale",
        "minimum_half_width_px",
        "maximum_half_width_px",
        "normal_pad_px",
        "minimum_along_pad_px",
        "final_mask_normal_pad_px",
        "closed_circular_final_mask_normal_pad_px",
        "final_mask_station_pad_px",
        "bridge_gap_px",
        "simplify_epsilon_px",
        "minimum_page_mapping_step_px",
        "local_canvas_margin_px",
        "ambiguous_component_baseline_claim_distance_px",
        "endpoint_anchor_min_gap_px",
        "endpoint_anchor_outer_pad_px",
        "endpoint_anchor_station_half_width_scale",
        "endpoint_anchor_normal_half_width_scale",
        "endpoint_anchor_max_normal_offset_ratio",
        "image_fallback_search_half_width_px",
        "image_fallback_search_station_pad_px",
        "image_fallback_output_along_pad_px",
        "image_fallback_output_normal_pad_px",
        "image_fallback_baseline_overlap_half_width_px",
        "image_fallback_adaptive_c",
        "image_fallback_max_foreground_fraction",
        "point_image_fallback_seed_station_half_width_px",
        "point_image_fallback_seed_normal_half_width_px",
        "point_image_fallback_expand_step_px",
        "point_image_fallback_max_half_width_px",
        "point_image_fallback_max_component_span_px",
        "point_image_fallback_max_component_area_fraction",
        "point_image_fallback_border_margin_px",
        "anchor_window_clip_max_baseline_length_px",
        "anchor_window_station_half_width_px",
        "anchor_window_station_half_width_scale",
        "anchor_window_min_station_half_width_px",
        "anchor_window_normal_half_width_px",
        "anchor_window_normal_half_width_scale",
        "anchor_window_min_normal_half_width_px",
        "anchor_window_point_station_half_width_px",
        "anchor_window_point_normal_half_width_px",
        "anchor_window_min_rect_area_px",
    ):
        merged[key] = float(merged[key])
    merged["min_mirror_pairs"] = int(merged["min_mirror_pairs"])
    merged["max_polygon_points"] = int(merged["max_polygon_points"])
    merged["ambiguous_component_split_min_pixels"] = int(merged["ambiguous_component_split_min_pixels"])
    merged["image_fallback_adaptive_block_size_px"] = int(merged["image_fallback_adaptive_block_size_px"])
    merged["image_fallback_min_component_area_px"] = int(merged["image_fallback_min_component_area_px"])
    merged["image_fallback_min_foreground_pixels"] = int(merged["image_fallback_min_foreground_pixels"])
    merged["anchor_window_clip_max_anchor_count"] = int(merged["anchor_window_clip_max_anchor_count"])
    merged["include_empty_text_lines"] = bool(
        merged.get("include_empty_text_lines", merged.get("INCLUDE_EMPTY_TEXT_LINES", False))
    )
    merged["bridge_all_component_groups"] = bool(merged["bridge_all_component_groups"])
    merged["ambiguous_component_split_enabled"] = bool(merged["ambiguous_component_split_enabled"])
    merged["image_fallback_when_no_heatmap_components"] = bool(merged["image_fallback_when_no_heatmap_components"])
    merged["anchor_window_clip_enabled"] = bool(merged["anchor_window_clip_enabled"])
    merged["debug_point_baseline_coords_enabled"] = bool(merged["debug_point_baseline_coords_enabled"])
    if "endpoint_baseline_anchor_enabled" in raw_config:
        endpoint_anchor_enabled = raw_config["endpoint_baseline_anchor_enabled"]
    elif "endpoint_graph_node_anchor_enabled" in raw_config:
        endpoint_anchor_enabled = raw_config["endpoint_graph_node_anchor_enabled"]
    else:
        endpoint_anchor_enabled = merged["endpoint_baseline_anchor_enabled"]
    merged["endpoint_baseline_anchor_enabled"] = bool(endpoint_anchor_enabled)
    merged["reading_order"] = str(merged["reading_order"])
    merged["circular_direction"] = str(merged["circular_direction"])
    if not isinstance(merged.get("reading_direction_annotations_by_line_id"), dict):
        merged["reading_direction_annotations_by_line_id"] = {}
    return merged


def _load_image_shape(image_path: Path) -> tuple[int, int]:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read page image: {image_path}")
    return image.shape[:2]


def _load_processing_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read page image: {image_path}")
    return image



def _json_safe(value: Any):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items() if key not in {"contour_mask"}}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _debug_root(config: dict) -> Path | None:
    if not config.get("debug_point_baseline_coords_enabled"):
        return None
    raw_path = config.get("debug_point_baseline_coords_dir")
    if not raw_path:
        return None
    return Path(raw_path)


def _debug_line_dir(config: dict, line_numeric_id: int, topology: BaselineTopology) -> Path | None:
    root = _debug_root(config)
    if root is None or topology.line_kind != "point":
        return None
    line_dir = root / f"line_{int(line_numeric_id):04d}_point"
    line_dir.mkdir(parents=True, exist_ok=True)
    return line_dir


def _debug_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def _debug_color_image(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image.copy()


def _page_median_color(processing_image: np.ndarray, config: dict) -> int:
    if config.get("page_median_color") is not None:
        return int(config["page_median_color"])
    page_median_color = int(np.median(processing_image))
    config["page_median_color"] = page_median_color
    return page_median_color


def _debug_component_outline(component: dict) -> np.ndarray | None:
    contour_points = component.get("contour_points") or []
    if len(contour_points) >= 3:
        return np.asarray(contour_points, dtype=np.int32).reshape((-1, 1, 2))
    try:
        x_val = int(round(float(component["x"])))
        y_val = int(round(float(component["y"])))
        width = int(round(float(component["width"])))
        height = int(round(float(component["height"])))
    except Exception:
        return None
    return np.asarray(
        [[[x_val, y_val]], [[x_val + width, y_val]], [[x_val + width, y_val + height]], [[x_val, y_val + height]]],
        dtype=np.int32,
    )


def _debug_draw_components(canvas: np.ndarray, components: list[dict], color: tuple[int, int, int], thickness: int = 1) -> None:
    for component in components:
        outline = _debug_component_outline(component)
        if outline is not None:
            cv2.polylines(canvas, [outline], True, color, thickness, lineType=cv2.LINE_AA)
        center = component.get("center")
        if center is not None and len(center) >= 2:
            cv2.circle(canvas, (int(round(float(center[0]))), int(round(float(center[1])))), 2, color, -1)


def _debug_draw_baseline(canvas: np.ndarray, topology: BaselineTopology, color: tuple[int, int, int]) -> None:
    points = [[int(round(point[0])), int(round(point[1]))] for point in topology.normalized_points]
    if len(points) >= 2:
        cv2.polylines(canvas, [np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))], False, color, 2, lineType=cv2.LINE_AA)
    for point in points:
        cv2.circle(canvas, (point[0], point[1]), 4, color, -1, lineType=cv2.LINE_AA)


def _debug_write_page_assignment_overview(
    processing_image: np.ndarray,
    boxes: list[dict],
    topologies: dict[int, BaselineTopology],
    assignments: dict[int, list[dict]],
    config: dict,
) -> None:
    root = _debug_root(config)
    if root is None:
        return
    point_line_ids = [line_id for line_id, topology in topologies.items() if topology.line_kind == "point"]
    if not point_line_ids:
        return
    root.mkdir(parents=True, exist_ok=True)
    canvas = _debug_color_image(processing_image)
    _debug_draw_components(canvas, boxes, (160, 160, 160), thickness=1)
    for line_numeric_id in point_line_ids:
        topology = topologies[line_numeric_id]
        _debug_draw_components(canvas, assignments.get(line_numeric_id, []), (0, 220, 0), thickness=2)
        _debug_draw_baseline(canvas, topology, (0, 0, 255))
        if topology.normalized_points:
            point = topology.normalized_points[0]
            cv2.putText(
                canvas,
                f"line {line_numeric_id}",
                (int(round(point[0])) + 6, int(round(point[1])) - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
    cv2.imwrite(str(root / "00_page_heatmap_assignment_overview.jpg"), canvas)
    _debug_write_json(
        root / "00_page_heatmap_assignment_overview.json",
        {
            "heatmap_box_count": len(boxes),
            "point_line_ids": [int(value) for value in point_line_ids],
            "assigned_component_counts_by_point_line": {
                str(line_id): len(assignments.get(line_id, [])) for line_id in point_line_ids
            },
            "legend": {
                "gray": "all thresholded heatmap components",
                "green": "components assigned to point baselines",
                "red": "point baseline node",
            },
        },
    )


def _debug_local_rect_canvas(rects: list[dict], *, title: str | None = None) -> np.ndarray:
    if rects:
        min_s = min(float(rect["s_min"]) for rect in rects)
        max_s = max(float(rect["s_max"]) for rect in rects)
        min_n = min(float(rect["n_min"]) for rect in rects)
        max_n = max(float(rect["n_max"]) for rect in rects)
    else:
        min_s, max_s, min_n, max_n = -16.0, 16.0, -16.0, 16.0
    pad = 12.0
    min_s -= pad
    max_s += pad
    min_n -= pad
    max_n += pad
    scale = min(8.0, max(1.0, 280.0 / max(max_s - min_s, max_n - min_n, 1.0)))
    width = max(160, int(math.ceil((max_s - min_s) * scale)))
    height = max(120, int(math.ceil((max_n - min_n) * scale)))
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)

    def to_px(s_val: float, n_val: float) -> tuple[int, int]:
        x_val = int(round((float(s_val) - min_s) * scale))
        y_val = int(round((float(n_val) - min_n) * scale))
        return max(0, min(width - 1, x_val)), max(0, min(height - 1, y_val))

    if min_s <= 0.0 <= max_s:
        x_axis, _ = to_px(0.0, 0.0)
        cv2.line(canvas, (x_axis, 0), (x_axis, height - 1), (210, 210, 210), 1)
    if min_n <= 0.0 <= max_n:
        _, y_axis = to_px(0.0, 0.0)
        cv2.line(canvas, (0, y_axis), (width - 1, y_axis), (210, 210, 210), 1)
    for rect in rects:
        x0, y0 = to_px(float(rect["s_min"]), float(rect["n_min"]))
        x1, y1 = to_px(float(rect["s_max"]), float(rect["n_max"]))
        cv2.rectangle(canvas, (min(x0, x1), min(y0, y1)), (max(x0, x1), max(y0, y1)), (0, 170, 0), 2)
        cx, cy = to_px(float(rect.get("center_station", 0.0)), float(rect.get("center_normal", 0.0)))
        cv2.circle(canvas, (cx, cy), 3, (0, 0, 220), -1)
    ox, oy = to_px(0.0, 0.0)
    cv2.circle(canvas, (ox, oy), 4, (220, 0, 0), -1)
    if title:
        cv2.putText(canvas, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    return canvas


def _debug_write_local_rects(line_dir: Path | None, stage_name: str, rects: list[dict], extra: dict | None = None) -> None:
    if line_dir is None:
        return
    cv2.imwrite(str(line_dir / f"{stage_name}.png"), _debug_local_rect_canvas(rects, title=stage_name))
    _debug_write_json(line_dir / f"{stage_name}.json", {"rects": rects, **dict(extra or {})})


def _debug_write_image_fallback_artifacts(
    debug_line_dir: Path | None,
    local_crop: np.ndarray,
    binary_foreground: np.ndarray,
    filtered_mask: np.ndarray,
    selected_rects: list[dict],
    summary: dict,
) -> None:
    if debug_line_dir is None:
        return
    cv2.imwrite(str(debug_line_dir / "03_image_fallback_search_crop.png"), local_crop)
    cv2.imwrite(str(debug_line_dir / "03_image_fallback_binary_foreground.png"), binary_foreground)
    cv2.imwrite(str(debug_line_dir / "03_image_fallback_selected_mask.png"), filtered_mask)
    _debug_write_local_rects(debug_line_dir, "03_image_fallback_selected_rects", selected_rects, summary)


def _debug_write_final_local_mask(
    line_dir: Path | None,
    mask: np.ndarray,
    local_polygon: np.ndarray | None,
    bounds: dict,
) -> None:
    if line_dir is None:
        return
    canvas = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    if local_polygon is not None and len(local_polygon) >= 3:
        cv2.polylines(canvas, [local_polygon.astype(np.int32).reshape((-1, 1, 2))], True, (0, 0, 255), 1)
    cv2.imwrite(str(line_dir / "05_final_local_mask.png"), canvas)
    _debug_write_json(line_dir / "05_final_local_mask.json", bounds)


def _debug_write_final_page_coords(
    line_dir: Path | None,
    processing_image: np.ndarray,
    topology: BaselineTopology,
    page_points: list[list[int]],
    summary: dict,
) -> None:
    if line_dir is None:
        return
    canvas = _debug_color_image(processing_image)
    if len(page_points) >= 3:
        cv2.polylines(canvas, [np.asarray(page_points, dtype=np.int32).reshape((-1, 1, 2))], True, (0, 0, 255), 2)
    _debug_draw_baseline(canvas, topology, (255, 0, 0))
    cv2.imwrite(str(line_dir / "06_final_page_coords.jpg"), canvas)
    _debug_write_json(line_dir / "06_final_page_coords.json", {"coords_points": page_points, **summary})


def _heatmap_boxes(image_path: Path, heatmap_path: Path, threshold: float) -> tuple[list[dict], dict]:
    module = _segment_module()
    image = module.loadImage(str(image_path))
    heatmap = module.loadImage(str(heatmap_path))
    if heatmap.ndim == 3:
        heatmap = heatmap[:, :, 0]
    image_height, image_width = image.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (image_width, image_height), interpolation=cv2.INTER_LINEAR)
    boxes = []
    threshold_val = int(float(threshold) * 255)
    _, binary_heatmap = cv2.threshold(np.uint8(heatmap_resized), threshold_val, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary_heatmap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x_val, y_val, width, height = cv2.boundingRect(contour)
        local_contour = contour - np.asarray([[[x_val, y_val]]], dtype=contour.dtype)
        contour_mask = np.zeros((int(height), int(width)), dtype=np.uint8)
        cv2.fillPoly(contour_mask, [local_contour], 255)
        width = float(width)
        height = float(height)
        contour_points = contour.reshape(-1, 2).astype(float).tolist()
        boxes.append(
            {
                "x": float(x_val),
                "y": float(y_val),
                "width": width,
                "height": height,
                "center": (float(x_val) + width / 2.0, float(y_val) + height / 2.0),
                "max_side": max(width, height),
                "contour_points": contour_points,
                "contour_point_count": len(contour_points),
                "contour_mask": contour_mask,
                "contour_area_px": int(np.count_nonzero(contour_mask)),
            }
        )
    return boxes, {"heatmap_box_count": len(boxes)}


def _reading_annotation_for_line(config: dict, line_numeric_id: int) -> dict | None:
    annotations = config.get("reading_direction_annotations_by_line_id") or {}
    if not isinstance(annotations, dict):
        return None
    value = annotations.get(line_numeric_id)
    if value is None:
        value = annotations.get(str(line_numeric_id))
    return dict(value) if isinstance(value, dict) else None


def _topologies_for_records(records: list[dict], config: dict) -> dict[int, BaselineTopology]:
    topologies = {}
    for record in records:
        line_numeric_id = int(record["line_numeric_id"])
        reading_annotation = _reading_annotation_for_line(config, line_numeric_id)
        topologies[line_numeric_id] = normalize_baseline_topology(
            record["baseline_points"],
            mirror_match_tolerance=config["mirror_match_tolerance_px"],
            closed_path_tolerance=config["closed_path_tolerance_px"],
            min_mirror_pairs=config["min_mirror_pairs"],
            straightness_chord_ratio=config["straightness_chord_ratio"],
            horizontal_angle_degrees=config["horizontal_angle_degrees"],
            reading_order=config["reading_order"],
            circular_direction=config["circular_direction"],
            reading_direction=(reading_annotation or {}).get("reading_direction"),
            reading_cut_point=(reading_annotation or {}).get("cut_midpoint"),
            **research_topology_kwargs(config),
        )
    return topologies


def _clip_point(point: tuple[float, float], image_width: int, image_height: int) -> list[int]:
    x_val = int(round(min(max(point[0], 0.0), float(image_width - 1))))
    y_val = int(round(min(max(point[1], 0.0), float(image_height - 1))))
    return [x_val, y_val]


def _unit(vector_x: float, vector_y: float) -> tuple[float, float]:
    length = math.hypot(vector_x, vector_y)
    if length <= 1e-6:
        return 1.0, 0.0
    return vector_x / length, vector_y / length


def _point_baseline_tangent(topology: BaselineTopology) -> tuple[float, float]:
    direction = topology.reading_direction
    if direction is None or len(direction) < 2:
        return 1.0, 0.0
    return _unit(float(direction[0]), float(direction[1]))


def _point_at_station(points: list[list[float]], station: float, is_closed: bool) -> tuple[tuple[float, float], tuple[float, float]]:
    total_length = polyline_length(points)
    if not points:
        return (0.0, 0.0), (1.0, 0.0)
    if len(points) == 1 or total_length <= 1e-6:
        return (points[0][0] + station, points[0][1]), (1.0, 0.0)
    if is_closed:
        station = station % total_length

    first_tangent = _unit(points[1][0] - points[0][0], points[1][1] - points[0][1])
    if station <= 0.0:
        return (points[0][0] + first_tangent[0] * station, points[0][1] + first_tangent[1] * station), first_tangent

    arc_before = 0.0
    last_tangent = first_tangent
    for index in range(len(points) - 1):
        start = points[index]
        end = points[index + 1]
        segment_length = distance(start, end)
        if segment_length <= 1e-6:
            continue
        tangent = _unit(end[0] - start[0], end[1] - start[1])
        last_tangent = tangent
        if station <= arc_before + segment_length:
            ratio = (station - arc_before) / segment_length
            return (
                start[0] + ratio * (end[0] - start[0]),
                start[1] + ratio * (end[1] - start[1]),
            ), tangent
        arc_before += segment_length

    overflow = station - total_length
    end = points[-1]
    return (end[0] + last_tangent[0] * overflow, end[1] + last_tangent[1] * overflow), last_tangent


def _project_point_to_local(
    point: tuple[float, float],
    topology: BaselineTopology,
    *,
    reference_station: float | None = None,
) -> tuple[float, float]:
    if len(topology.normalized_points) == 1 or topology.baseline_length <= 1e-6:
        origin = topology.normalized_points[0] if topology.normalized_points else [0.0, 0.0]
        tangent = _point_baseline_tangent(topology)
        normal = (-float(tangent[1]), float(tangent[0]))
        offset_x = float(point[0]) - float(origin[0])
        offset_y = float(point[1]) - float(origin[1])
        return offset_x * tangent[0] + offset_y * tangent[1], offset_x * normal[0] + offset_y * normal[1]

    nearest = nearest_point_on_polyline(point, topology.normalized_points)
    station = float(nearest.arc_length)
    tangent = nearest.tangent
    if not topology.is_closed and len(topology.normalized_points) >= 2:
        points = topology.normalized_points
        if nearest.segment_index == 0 and nearest.ratio <= 1e-6:
            start = points[0]
            start_tangent = _unit(points[1][0] - start[0], points[1][1] - start[1])
            start_projection = (float(point[0]) - start[0]) * start_tangent[0] + (float(point[1]) - start[1]) * start_tangent[1]
            if start_projection < 0.0:
                station = float(start_projection)
                tangent = start_tangent
                normal = (-float(tangent[1]), float(tangent[0]))
                offset_x = float(point[0]) - start[0]
                offset_y = float(point[1]) - start[1]
                return station, offset_x * normal[0] + offset_y * normal[1]
        last_segment_index = len(points) - 2
        if nearest.segment_index == last_segment_index and nearest.ratio >= 1.0 - 1e-6:
            end = points[-1]
            prev = points[-2]
            end_tangent = _unit(end[0] - prev[0], end[1] - prev[1])
            end_projection = (float(point[0]) - end[0]) * end_tangent[0] + (float(point[1]) - end[1]) * end_tangent[1]
            if end_projection > 0.0:
                station = float(topology.baseline_length + end_projection)
                tangent = end_tangent
                normal = (-float(tangent[1]), float(tangent[0]))
                offset_x = float(point[0]) - end[0]
                offset_y = float(point[1]) - end[1]
                return station, offset_x * normal[0] + offset_y * normal[1]
    baseline_length = max(float(topology.baseline_length), 1e-6)
    if topology.is_closed and reference_station is not None:
        while station - reference_station > baseline_length / 2.0:
            station -= baseline_length
        while station - reference_station < -baseline_length / 2.0:
            station += baseline_length
    normal = (-float(tangent[1]), float(tangent[0]))
    offset_x = float(point[0]) - float(nearest.point[0])
    offset_y = float(point[1]) - float(nearest.point[1])
    normal_offset = offset_x * normal[0] + offset_y * normal[1]
    return station, normal_offset


def _component_local_rect(box: dict, topology: BaselineTopology, config: dict) -> dict:
    center_station, center_normal = _project_point_to_local(box["center"], topology)
    rectangle_corners = [
        (box["x"], box["y"]),
        (box["x"] + box["width"], box["y"]),
        (box["x"] + box["width"], box["y"] + box["height"]),
        (box["x"], box["y"] + box["height"]),
    ]
    contour_points = [
        (float(point[0]), float(point[1]))
        for point in box.get("contour_points", [])
        if len(point) >= 2
    ]
    projection_points = contour_points if len(contour_points) >= 3 else rectangle_corners
    projection_model = (
        COMPONENT_PROJECTION_MODEL
        if len(contour_points) >= 3
        else COMPONENT_PROJECTION_FALLBACK_MODEL
    )
    projected = [
        _project_point_to_local(corner, topology, reference_station=center_station)
        for corner in projection_points
    ]
    station_values = [item[0] for item in projected]
    normal_values = [item[1] for item in projected]
    station_half_extent = max(0.5, (max(station_values) - min(station_values)) / 2.0)
    normal_half_extent = max(0.5, (max(normal_values) - min(normal_values)) / 2.0)
    station_pad = max(float(config["minimum_along_pad_px"]), station_half_extent * float(config["BBOX_PAD_H"]))
    normal_pad = normal_half_extent * float(config["BBOX_PAD_V"]) + float(config["normal_pad_px"])
    local_outline_points = [[float(s_val), float(n_val)] for s_val, n_val in projected] if projection_model == COMPONENT_PROJECTION_MODEL else []
    return {
        **box,
        "center_station": center_station,
        "center_normal": center_normal,
        "s_min": min(station_values) - station_pad,
        "s_max": max(station_values) + station_pad,
        "n_min": min(normal_values) - normal_pad,
        "n_max": max(normal_values) + normal_pad,
        "station_half_extent": station_half_extent,
        "normal_half_extent": normal_half_extent,
        "station_pad": station_pad,
        "normal_pad": normal_pad,
        "local_outline_points": local_outline_points,
        "local_projection_point_count": len(projection_points),
        "component_projection_model": projection_model,
    }


def _split_closed_rect(rect: dict, baseline_length: float) -> list[dict]:
    if baseline_length <= 1e-6:
        return [rect]
    width = rect["s_max"] - rect["s_min"]
    if width >= baseline_length:
        return [{**rect, "s_min": 0.0, "s_max": baseline_length, "local_outline_points": []}]
    center = (rect["s_min"] + rect["s_max"]) / 2.0
    shift = math.floor(center / baseline_length) * baseline_length
    s_min = rect["s_min"] - shift
    s_max = rect["s_max"] - shift
    outline_points = [
        [float(point[0]) - shift, float(point[1])]
        for point in rect.get("local_outline_points", [])
    ]
    while s_min < 0.0:
        s_min += baseline_length
        s_max += baseline_length
        outline_points = [[point[0] + baseline_length, point[1]] for point in outline_points]
    while s_min >= baseline_length:
        s_min -= baseline_length
        s_max -= baseline_length
        outline_points = [[point[0] - baseline_length, point[1]] for point in outline_points]
    if s_max <= baseline_length:
        return [{**rect, "s_min": s_min, "s_max": s_max, "local_outline_points": outline_points}]
    return [
        {**rect, "s_min": s_min, "s_max": baseline_length, "local_outline_points": []},
        {**rect, "s_min": 0.0, "s_max": s_max - baseline_length, "local_outline_points": []},
    ]


def _normalised_rects_for_topology(rects: list[dict], topology: BaselineTopology) -> list[dict]:
    if not topology.is_closed:
        return rects
    split_rects = []
    for rect in rects:
        split_rects.extend(_split_closed_rect(rect, topology.baseline_length))
    return split_rects


def _line_character_boxes(config: dict, line_numeric_id: int) -> list[list[float]]:
    """The drawn character boxes of one line (v3), as valid ``[x0, y0, x1, y1]`` page-pixel boxes."""
    if config.get("character_box_mode") != "replace":
        return []
    by_line = config.get("character_boxes_by_line_id") or {}
    raw_boxes = by_line.get(int(line_numeric_id), by_line.get(str(line_numeric_id))) or []
    boxes = []
    for raw in raw_boxes:
        try:
            x0, y0, x1, y1 = (float(value) for value in raw)
        except (TypeError, ValueError):
            continue
        if all(math.isfinite(value) for value in (x0, y0, x1, y1)) and x1 > x0 and y1 > y0:
            boxes.append([x0, y0, x1, y1])
    return boxes


def _component_share_inside_boxes(component: dict, boxes: list[list[float]]) -> float:
    """Share of a heatmap component's pixels (its contour mask, else its rectangle) inside the drawn boxes."""
    x_origin, y_origin = int(round(float(component.get("x", 0.0)))), int(round(float(component.get("y", 0.0))))
    mask = component.get("contour_mask")
    if mask is None or not np.count_nonzero(mask):
        mask = np.ones((max(1, int(round(float(component.get("height", 1.0))))),
                        max(1, int(round(float(component.get("width", 1.0)))))), dtype=np.uint8)
    foreground = np.asarray(mask) > 0
    inside = np.zeros(foreground.shape, dtype=bool)
    for x0, y0, x1, y1 in boxes:
        col_start, col_end = max(0, int(math.floor(x0)) - x_origin), min(foreground.shape[1], int(math.ceil(x1)) - x_origin + 1)
        row_start, row_end = max(0, int(math.floor(y0)) - y_origin), min(foreground.shape[0], int(math.ceil(y1)) - y_origin + 1)
        if col_end > col_start and row_end > row_start:
            inside[row_start:row_end, col_start:col_end] = True
    return float(np.count_nonzero(foreground & inside)) / max(1, int(np.count_nonzero(foreground)))


def _character_box_rects(boxes: list[list[float]], topology: BaselineTopology) -> list[dict]:
    """Drawn character boxes as exact local components: the box outline (densified, so it follows a
    curved line's frame) projected into the line's frame, with no pads."""
    rects = []
    for x0, y0, x1, y1 in boxes:
        center = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
        center_station, center_normal = _project_point_to_local(center, topology)
        corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        outline = [
            (ax + (bx - ax) * t, ay + (by - ay) * t)
            for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1])
            for t in np.linspace(0.0, 1.0, 8, endpoint=False)
        ]
        projected = [_project_point_to_local(point, topology, reference_station=center_station) for point in outline]
        stations = [item[0] for item in projected]
        normals = [item[1] for item in projected]
        rects.append(
            {
                "x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0, "center": center,
                "max_side": max(x1 - x0, y1 - y0),
                "center_station": center_station, "center_normal": center_normal,
                "s_min": min(stations), "s_max": max(stations), "n_min": min(normals), "n_max": max(normals),
                "station_pad": 0.0, "normal_pad": 0.0,
                "local_outline_points": [[float(s_val), float(n_val)] for s_val, n_val in projected],
                "component_projection_model": CHARACTER_BOX_MODEL,
                "character_box": True,
            }
        )
    return rects


def _estimate_half_width(rects: list[dict], config: dict) -> float:
    if not rects:
        return float(config["minimum_half_width_px"])
    values = [max(abs(rect["n_min"]), abs(rect["n_max"])) for rect in rects]
    robust_width = float(np.percentile(np.asarray(values, dtype=float), 90))
    return float(np.clip(robust_width, config["minimum_half_width_px"], config["maximum_half_width_px"]))


def _draw_rect(mask: np.ndarray, rect: dict, origin_s: float, origin_n: float) -> None:
    x0 = int(math.floor(rect["s_min"] - origin_s))
    x1 = int(math.ceil(rect["s_max"] - origin_s))
    y0 = int(math.floor(rect["n_min"] - origin_n))
    y1 = int(math.ceil(rect["n_max"] - origin_n))
    x0 = max(0, min(mask.shape[1] - 1, x0))
    x1 = max(0, min(mask.shape[1] - 1, x1))
    y0 = max(0, min(mask.shape[0] - 1, y0))
    y1 = max(0, min(mask.shape[0] - 1, y1))
    if x1 >= x0 and y1 >= y0:
        cv2.rectangle(mask, (x0, y0), (x1, y1), 255, thickness=-1)


def _draw_component_mask(mask: np.ndarray, rect: dict, origin_s: float, origin_n: float) -> None:
    outline_points = rect.get("local_outline_points") or []
    if len(outline_points) < 3:
        _draw_rect(mask, rect, origin_s, origin_n)
        return

    x0 = int(math.floor(rect["s_min"] - origin_s))
    x1 = int(math.ceil(rect["s_max"] - origin_s)) + 1
    y0 = int(math.floor(rect["n_min"] - origin_n))
    y1 = int(math.ceil(rect["n_max"] - origin_n)) + 1
    x0 = max(0, min(mask.shape[1], x0))
    x1 = max(0, min(mask.shape[1], x1))
    y0 = max(0, min(mask.shape[0], y0))
    y1 = max(0, min(mask.shape[0], y1))
    if x1 <= x0 or y1 <= y0:
        return

    polygon = np.asarray(
        [
            [
                int(round(float(point[0]) - origin_s)) - x0,
                int(round(float(point[1]) - origin_n)) - y0,
            ]
            for point in outline_points
        ],
        dtype=np.int32,
    )
    component_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(component_mask, [polygon], 255)
    station_pad = max(0, int(round(float(rect.get("station_pad", 0.0)))))
    normal_pad = max(0, int(round(float(rect.get("normal_pad", 0.0)))))
    if station_pad > 0 or normal_pad > 0:
        kernel_width = max(1, station_pad * 2 + 1)
        kernel_height = max(1, normal_pad * 2 + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, kernel_height))
        component_mask = cv2.dilate(component_mask, kernel, iterations=1)
    mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], component_mask)


def _draw_bridge(
    mask: np.ndarray,
    left_rect: dict,
    right_rect: dict,
    *,
    origin_s: float,
    origin_n: float,
    half_width: float,
) -> None:
    bridge = {
        "s_min": left_rect["s_max"],
        "s_max": right_rect["s_min"],
        "n_min": min(left_rect["center_normal"], right_rect["center_normal"]) - half_width,
        "n_max": max(left_rect["center_normal"], right_rect["center_normal"]) + half_width,
    }
    _draw_rect(mask, bridge, origin_s, origin_n)


def _final_mask_padding_px(config: dict, topology: BaselineTopology) -> tuple[float, float]:
    if topology.line_kind == "closed_circular":
        normal_pad_key = "closed_circular_final_mask_normal_pad_px"
    else:
        normal_pad_key = "final_mask_normal_pad_px"
    normal_pad = float(config[normal_pad_key])
    research_pad = config.get("non_horizontal_final_mask_normal_pad_px")  # research opt-in, absent by default
    if research_pad is not None and topology.line_kind not in ("horizontal_straight", "closed_circular"):
        normal_pad = float(research_pad)
    return normal_pad, float(config["final_mask_station_pad_px"])


def _apply_final_mask_padding(
    mask: np.ndarray,
    *,
    origin_s: float,
    topology: BaselineTopology,
    baseline_length: float,
    config: dict,
) -> np.ndarray:
    normal_pad_px, station_pad_px = _final_mask_padding_px(config, topology)
    normal_pad = max(0, int(round(normal_pad_px)))
    station_pad = max(0, int(round(station_pad_px)))
    if normal_pad > 0 or station_pad > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (station_pad * 2 + 1, normal_pad * 2 + 1),
        )
        mask = cv2.dilate(mask, kernel, iterations=1)
    if topology.is_closed:
        left = max(0, int(math.floor(0.0 - origin_s)))
        right = min(mask.shape[1], int(math.ceil(baseline_length - origin_s)) + 1)
        if left > 0:
            mask[:, :left] = 0
        if right < mask.shape[1]:
            mask[:, right:] = 0
    return mask


def _mask_local_bounds(
    mask: np.ndarray,
    *,
    origin_s: float,
    origin_n: float,
    fallback_s_min: float,
    fallback_s_max: float,
    fallback_n_min: float,
    fallback_n_max: float,
    topology: BaselineTopology,
    baseline_length: float,
) -> tuple[float, float, float, float]:
    rows = np.where(mask.max(axis=1) > 0)[0]
    cols = np.where(mask.max(axis=0) > 0)[0]
    if rows.size == 0 or cols.size == 0:
        return fallback_s_min, fallback_s_max, fallback_n_min, fallback_n_max
    if topology.is_closed:
        local_s_min = 0.0
        local_s_max = baseline_length
    else:
        local_s_min = float(origin_s + int(cols[0]))
        local_s_max = float(origin_s + int(cols[-1]) + 1)
    local_n_min = float(origin_n + int(rows[0]))
    local_n_max = float(origin_n + int(rows[-1]) + 1)
    return local_s_min, local_s_max, local_n_min, local_n_max


def _remap_local_crop(
    processing_image: np.ndarray,
    topology: BaselineTopology,
    rect: dict,
    page_median_color: int,
) -> np.ndarray:
    width = max(2, int(math.ceil(rect["s_max"] - rect["s_min"])))
    height = max(2, int(math.ceil(rect["n_max"] - rect["n_min"])))
    normal_offsets = (float(rect["n_min"]) + np.arange(height, dtype=np.float32)).astype(np.float32)
    map_x = np.zeros((height, width), dtype=np.float32)
    map_y = np.zeros((height, width), dtype=np.float32)
    for column_index in range(width):
        station = float(rect["s_min"]) + float(column_index)
        if len(topology.normalized_points) == 1 or topology.baseline_length <= 1e-6:
            origin = topology.normalized_points[0] if topology.normalized_points else [0.0, 0.0]
            tangent = _point_baseline_tangent(topology)
            center = (
                float(origin[0]) + tangent[0] * station,
                float(origin[1]) + tangent[1] * station,
            )
        else:
            center, tangent = _point_at_station(topology.normalized_points, station, topology.is_closed)
        normal = (-float(tangent[1]), float(tangent[0]))
        map_x[:, column_index] = float(center[0]) + normal[0] * normal_offsets
        map_y[:, column_index] = float(center[1]) + normal[1] * normal_offsets
    return cv2.remap(
        processing_image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=page_median_color,
    )


def _clean_local_remap_crop(local_crop: np.ndarray, config: dict, owned_elsewhere=None) -> tuple[tuple[int, int, int, int] | None, dict]:
    """``owned_elsewhere`` (research ownership gate; None in production): called with a
    component's crop-local centre (x, y), True when it belongs to another line; only such
    components trim the crop."""
    if local_crop.size == 0:
        return None, {
            "removed_boundary_component_count": 0,
            "top_trim_px": 0,
            "bottom_trim_px": 0,
            "foreground_component_count": 0,
        }

    _, binary_foreground = cv2.threshold(local_crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_foreground, connectivity=8)
    crop_h, crop_w = local_crop.shape[:2]
    top = 0
    bottom = crop_h
    left = 0
    right = crop_w
    removed_boundary_component_count = 0

    if num_labels > 1:
        for label_index in range(1, num_labels):
            x_val, y_val, width, height, _ = stats[label_index]
            is_touching_boundary = y_val == 0 or y_val + height == crop_h
            is_size_constrained = height <= float(config["CC_SIZE_THRESHOLD_RATIO"]) * crop_h
            if not (is_touching_boundary and is_size_constrained):
                continue
            if owned_elsewhere is not None and not owned_elsewhere(x_val + width / 2.0, y_val + height / 2.0):
                continue
            removed_boundary_component_count += 1
            if y_val == 0:
                top = max(top, int(y_val + height))
            if y_val + height == crop_h:
                bottom = min(bottom, int(y_val))

    if top >= bottom or left >= right:
        return None, {
            "removed_boundary_component_count": removed_boundary_component_count,
            "top_trim_px": top,
            "bottom_trim_px": crop_h - bottom,
            "foreground_component_count": max(0, num_labels - 1),
        }
    return (top, bottom, left, right), {
        "removed_boundary_component_count": removed_boundary_component_count,
        "top_trim_px": top,
        "bottom_trim_px": crop_h - bottom,
        "foreground_component_count": max(0, num_labels - 1),
    }


def _clean_component_rects_in_local_space(
    processing_image: np.ndarray,
    topology: BaselineTopology,
    rects: list[dict],
    config: dict,
) -> tuple[list[dict], dict]:
    page_median_color = _page_median_color(processing_image, config)
    cleaned_rects: list[dict] = []
    removed_boundary_component_count = 0
    empty_component_count = 0
    top_trim_px_total = 0
    bottom_trim_px_total = 0
    foreground_component_count = 0

    others = config.get(_RESEARCH_OTHER_POLYLINES) if config.get("cleanup_ownership_gate") else None
    image_height, image_width = processing_image.shape[:2]
    if config.get("column_envelope"):  # research opt-in: the column envelope replaces the rect trim
        return [dict(rect) for rect in rects], {
            "local_cleanup_model": LOCAL_CLEANUP_MODEL + "+skipped_for_column_envelope",
            "local_cleanup_input_component_count": len(rects),
            "local_cleanup_output_component_count": len(rects),
            "local_cleanup_empty_component_count": 0,
            "local_cleanup_removed_boundary_component_count": 0,
            "local_cleanup_foreground_component_count": 0,
            "local_cleanup_top_trim_px_total": 0,
            "local_cleanup_bottom_trim_px_total": 0,
        }
    for rect in rects:
        local_crop = _remap_local_crop(processing_image, topology, rect, page_median_color)
        gate = None
        if others is not None:
            def gate(x_local, y_local, rect=rect):
                station = float(rect["s_min"]) + float(x_local)
                normal_offset = float(rect["n_min"]) + float(y_local)
                page_point = _local_to_page_point(topology, station, normal_offset, image_width, image_height)
                own = abs(normal_offset)
                return any(nearest_point_on_polyline(page_point, points).distance < own
                           for points in others.get(id(topology), ()))
        crop_coords, cleanup_summary = _clean_local_remap_crop(local_crop, config, owned_elsewhere=gate)
        removed_boundary_component_count += int(cleanup_summary["removed_boundary_component_count"])
        top_trim_px_total += int(cleanup_summary["top_trim_px"])
        bottom_trim_px_total += int(cleanup_summary["bottom_trim_px"])
        foreground_component_count += int(cleanup_summary["foreground_component_count"])
        if crop_coords is None:
            empty_component_count += 1
            continue
        top, bottom, left, right = crop_coords
        cleaned_rect = {
            **rect,
            "s_min": float(rect["s_min"]) + float(left),
            "s_max": float(rect["s_min"]) + float(right),
            "n_min": float(rect["n_min"]) + float(top),
            "n_max": float(rect["n_min"]) + float(bottom),
        }
        cleaned_rect["center_station"] = (cleaned_rect["s_min"] + cleaned_rect["s_max"]) / 2.0
        cleaned_rect["center_normal"] = (cleaned_rect["n_min"] + cleaned_rect["n_max"]) / 2.0
        cleaned_rects.append(cleaned_rect)

    return cleaned_rects, {
        "local_cleanup_model": LOCAL_CLEANUP_MODEL,
        "local_cleanup_input_component_count": len(rects),
        "local_cleanup_output_component_count": len(cleaned_rects),
        "local_cleanup_empty_component_count": empty_component_count,
        "local_cleanup_removed_boundary_component_count": removed_boundary_component_count,
        "local_cleanup_foreground_component_count": foreground_component_count,
        "local_cleanup_top_trim_px_total": top_trim_px_total,
        "local_cleanup_bottom_trim_px_total": bottom_trim_px_total,
    }


def _image_fallback_base_summary(config: dict) -> dict:
    return {
        "image_fallback_model": IMAGE_FALLBACK_MODEL,
        "image_fallback_enabled": bool(config["image_fallback_when_no_heatmap_components"]),
        "image_fallback_attempted": False,
        "image_fallback_used": False,
        "image_fallback_trigger_reason": None,
        "image_fallback_skip_reason": None,
        "image_fallback_search_half_width_px": float(config["image_fallback_search_half_width_px"]),
        "image_fallback_search_station_pad_px": float(config["image_fallback_search_station_pad_px"]),
        "image_fallback_output_along_pad_px": float(config["image_fallback_output_along_pad_px"]),
        "image_fallback_output_normal_pad_px": float(config["image_fallback_output_normal_pad_px"]),
        "image_fallback_baseline_overlap_half_width_px": float(
            config["image_fallback_baseline_overlap_half_width_px"]
        ),
        "image_fallback_raw_component_count": 0,
        "image_fallback_selected_component_count": 0,
        "image_fallback_rejected_small_component_count": 0,
        "image_fallback_rejected_far_component_count": 0,
        "image_fallback_anchor_count": 0,
        "image_fallback_anchor_assignment_count": 0,
        "image_fallback_candidate_component_count": 0,
        "image_fallback_foreground_pixel_count": 0,
        "image_fallback_foreground_fraction": None,
        "image_fallback_local_bbox": None,
        "image_fallback_cleanup_removed_all": False,
    }


def _odd_adaptive_block_size(value: int) -> int:
    block_size = max(3, int(value))
    if block_size % 2 == 0:
        block_size += 1
    return block_size


def _adaptive_local_foreground_mask(local_crop: np.ndarray, config: dict) -> np.ndarray:
    block_size = _odd_adaptive_block_size(int(config["image_fallback_adaptive_block_size_px"]))
    adaptive_c = float(config["image_fallback_adaptive_c"])
    blurred = cv2.GaussianBlur(local_crop, (3, 3), 0)
    return cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        adaptive_c,
    )


def _line_anchor_local_points(topology: BaselineTopology) -> list[tuple[float, float]]:
    anchors: list[tuple[float, float]] = []
    source_points = list(topology.normalized_points)
    if (
        topology.is_closed
        and len(source_points) > 1
        and distance(source_points[0], source_points[-1]) <= max(1e-6, topology.closed_path_tolerance)
    ):
        source_points = source_points[:-1]
    for point in source_points:
        station, normal = _project_point_to_local((float(point[0]), float(point[1])), topology)
        anchors.append((float(station), float(normal)))
    if not anchors:
        anchors.append((max(float(topology.baseline_length), 1.0) / 2.0, 0.0))
    return anchors


def _distance_from_anchor_to_local_rect(anchor: tuple[float, float], rect: dict) -> float:
    station, normal = anchor
    station_gap = max(float(rect["s_min"]) - station, 0.0, station - float(rect["s_max"]))
    normal_gap = max(float(rect["n_min"]) - normal, 0.0, normal - float(rect["n_max"]))
    return math.hypot(station_gap, normal_gap)


def _anchor_window_clip_base_summary(config: dict) -> dict:
    return {
        "anchor_window_clip_model": ANCHOR_WINDOW_CLIP_MODEL,
        "anchor_window_clip_enabled": bool(config["anchor_window_clip_enabled"]),
        "anchor_window_clip_attempted": False,
        "anchor_window_clip_used": False,
        "anchor_window_clip_skip_reason": None,
        "anchor_window_clip_input_rect_count": 0,
        "anchor_window_clip_output_rect_count": 0,
        "anchor_window_clip_anchor_count": 0,
        "anchor_window_clip_max_anchor_count": int(config["anchor_window_clip_max_anchor_count"]),
        "anchor_window_clip_max_baseline_length_px": float(config["anchor_window_clip_max_baseline_length_px"]),
        "anchor_window_station_half_width_px": float(config["anchor_window_station_half_width_px"]),
        "anchor_window_station_half_width_scale": float(config["anchor_window_station_half_width_scale"]),
        "anchor_window_normal_half_width_px": float(config["anchor_window_normal_half_width_px"]),
        "anchor_window_normal_half_width_scale": float(config["anchor_window_normal_half_width_scale"]),
        "anchor_window_min_normal_half_width_px": float(config["anchor_window_min_normal_half_width_px"]),
        "anchor_window_point_station_half_width_px": float(config["anchor_window_point_station_half_width_px"]),
        "anchor_window_point_normal_half_width_px": float(config["anchor_window_point_normal_half_width_px"]),
        "anchor_window_min_rect_area_px": float(config["anchor_window_min_rect_area_px"]),
        "anchor_window_min_spacing_px": None,
        "anchor_window_median_spacing_px": None,
        "anchor_window_max_spacing_px": None,
        "anchor_window_min_used_station_half_width_px": None,
        "anchor_window_max_used_station_half_width_px": None,
        "anchor_window_min_used_normal_half_width_px": None,
        "anchor_window_max_used_normal_half_width_px": None,
    }


def _local_rect_from_bounds(
    s_min: float,
    s_max: float,
    n_min: float,
    n_max: float,
    *,
    base_rect: dict | None = None,
    extra: dict | None = None,
) -> dict:
    rect = dict(base_rect or {})
    rect.update(
        {
            "s_min": float(s_min),
            "s_max": float(s_max),
            "n_min": float(n_min),
            "n_max": float(n_max),
            "center_station": float((s_min + s_max) / 2.0),
            "center_normal": float((n_min + n_max) / 2.0),
            "station_half_extent": float((s_max - s_min) / 2.0),
            "normal_half_extent": float((n_max - n_min) / 2.0),
            "station_pad": 0.0,
            "normal_pad": 0.0,
            "local_outline_points": [],
            "local_projection_point_count": 4,
        }
    )
    if extra:
        rect.update(extra)
    return rect


def _anchor_neighbor_station_spacing(anchor_index: int, anchors: list[tuple[float, float]]) -> float | None:
    station = float(anchors[anchor_index][0])
    neighbor_distances = [
        abs(float(other_anchor[0]) - station)
        for other_index, other_anchor in enumerate(anchors)
        if other_index != anchor_index and abs(float(other_anchor[0]) - station) > 1e-6
    ]
    if not neighbor_distances:
        return None
    return float(min(neighbor_distances))


def _scaled_anchor_half_width(
    spacing: float | None,
    *,
    scale: float,
    min_half_width: float,
    max_half_width: float,
) -> float:
    min_half_width = max(0.0, float(min_half_width))
    max_half_width = max(min_half_width, float(max_half_width))
    if spacing is None:
        return max_half_width
    adaptive_half_width = min(max_half_width, max(0.0, float(spacing)) * max(0.0, float(scale)))
    return max(min_half_width, adaptive_half_width)


def _anchor_station_half_width(
    anchor_index: int,
    anchors: list[tuple[float, float]],
    config: dict,
    spacing: float | None = None,
) -> float:
    if spacing is None:
        spacing = _anchor_neighbor_station_spacing(anchor_index, anchors)
    return _scaled_anchor_half_width(
        spacing,
        scale=float(config["anchor_window_station_half_width_scale"]),
        min_half_width=float(config["anchor_window_min_station_half_width_px"]),
        max_half_width=float(config["anchor_window_station_half_width_px"]),
    )


def _anchor_normal_half_width(
    anchor_index: int,
    anchors: list[tuple[float, float]],
    topology: BaselineTopology,
    config: dict,
    spacing: float | None = None,
) -> float:
    if topology.line_kind == "point":
        return max(0.0, float(config["anchor_window_point_normal_half_width_px"]))
    if spacing is None:
        spacing = _anchor_neighbor_station_spacing(anchor_index, anchors)
    return _scaled_anchor_half_width(
        spacing,
        scale=float(config["anchor_window_normal_half_width_scale"]),
        min_half_width=float(config["anchor_window_min_normal_half_width_px"]),
        max_half_width=float(config["anchor_window_normal_half_width_px"]),
    )


def _anchor_window_for_anchor(
    anchor: tuple[float, float],
    anchor_index: int,
    anchors: list[tuple[float, float]],
    topology: BaselineTopology,
    config: dict,
) -> dict:
    station, normal = anchor
    spacing = _anchor_neighbor_station_spacing(anchor_index, anchors)
    if topology.line_kind == "point":
        station_half_width = max(
            float(config["anchor_window_min_station_half_width_px"]),
            float(config["anchor_window_point_station_half_width_px"]),
        )
    else:
        station_half_width = _anchor_station_half_width(anchor_index, anchors, config, spacing)
    normal_half_width = _anchor_normal_half_width(anchor_index, anchors, topology, config, spacing)
    s_min = float(station) - station_half_width
    s_max = float(station) + station_half_width
    if topology.is_closed:
        s_min = max(0.0, s_min)
        s_max = min(max(float(topology.baseline_length), 1.0), s_max)
    return {
        "s_min": float(s_min),
        "s_max": float(s_max),
        "n_min": float(normal) - normal_half_width,
        "n_max": float(normal) + normal_half_width,
        "neighbor_station_spacing": spacing,
        "station_half_width": float(station_half_width),
        "normal_half_width": float(normal_half_width),
    }


def _clip_rects_to_anchor_windows(
    rects: list[dict],
    topology: BaselineTopology,
    config: dict,
) -> tuple[list[dict], dict]:
    summary = _anchor_window_clip_base_summary(config)
    summary["anchor_window_clip_input_rect_count"] = len(rects)
    if not config["anchor_window_clip_enabled"]:
        summary["anchor_window_clip_skip_reason"] = "disabled"
        return [], summary
    if not rects:
        summary["anchor_window_clip_skip_reason"] = "empty_rects"
        return [], summary
    if topology.is_closed:
        summary["anchor_window_clip_skip_reason"] = "closed_topology"
        return [], summary

    anchors = _line_anchor_local_points(topology)
    summary["anchor_window_clip_anchor_count"] = len(anchors)
    max_anchor_count = max(1, int(config["anchor_window_clip_max_anchor_count"]))
    if len(anchors) > max_anchor_count:
        summary["anchor_window_clip_skip_reason"] = "too_many_anchors"
        return [], summary

    baseline_length = max(float(topology.baseline_length), 1.0)
    max_baseline_length = max(0.0, float(config["anchor_window_clip_max_baseline_length_px"]))
    if topology.line_kind != "point" and baseline_length > max_baseline_length:
        summary["anchor_window_clip_skip_reason"] = "baseline_too_long"
        return [], summary

    summary["anchor_window_clip_attempted"] = True
    min_area = max(0.0, float(config["anchor_window_min_rect_area_px"]))
    clipped_rects: list[dict] = []
    seen_keys: set[tuple[int, int, int, int, int]] = set()
    station_half_widths = []
    normal_half_widths = []
    spacings = []
    for anchor_index, anchor in enumerate(anchors):
        nearest_rect_index, nearest_rect = min(
            enumerate(rects),
            key=lambda item: (
                _distance_from_anchor_to_local_rect(anchor, item[1]),
                -float(item[1]["s_max"] - item[1]["s_min"]) * float(item[1]["n_max"] - item[1]["n_min"]),
            ),
        )
        window = _anchor_window_for_anchor(anchor, anchor_index, anchors, topology, config)
        station_half_widths.append(float(window["station_half_width"]))
        normal_half_widths.append(float(window["normal_half_width"]))
        if window["neighbor_station_spacing"] is not None:
            spacings.append(float(window["neighbor_station_spacing"]))
        s_min = max(float(nearest_rect["s_min"]), float(window["s_min"]))
        s_max = min(float(nearest_rect["s_max"]), float(window["s_max"]))
        n_min = max(float(nearest_rect["n_min"]), float(window["n_min"]))
        n_max = min(float(nearest_rect["n_max"]), float(window["n_max"]))
        if s_max <= s_min or n_max <= n_min:
            continue
        if (s_max - s_min) * (n_max - n_min) < min_area:
            continue
        key = (
            int(nearest_rect_index),
            int(round(s_min * 10.0)),
            int(round(s_max * 10.0)),
            int(round(n_min * 10.0)),
            int(round(n_max * 10.0)),
        )
        if key in seen_keys:
            continue
        seen_keys.add(key)
        clipped_rects.append(
            _local_rect_from_bounds(
                s_min,
                s_max,
                n_min,
                n_max,
                base_rect=nearest_rect,
                extra={
                    "anchor_window_clipped": True,
                    "anchor_window_source_rect_index": int(nearest_rect_index),
                    "anchor_window_anchor_index": int(anchor_index),
                    "anchor_window_clip_model": ANCHOR_WINDOW_CLIP_MODEL,
                },
            )
        )

    summary["anchor_window_clip_output_rect_count"] = len(clipped_rects)
    if spacings:
        spacing_values = np.asarray(spacings, dtype=float)
        summary["anchor_window_min_spacing_px"] = float(np.min(spacing_values))
        summary["anchor_window_median_spacing_px"] = float(np.median(spacing_values))
        summary["anchor_window_max_spacing_px"] = float(np.max(spacing_values))
    if station_half_widths:
        station_values = np.asarray(station_half_widths, dtype=float)
        summary["anchor_window_min_used_station_half_width_px"] = float(np.min(station_values))
        summary["anchor_window_max_used_station_half_width_px"] = float(np.max(station_values))
    if normal_half_widths:
        normal_values = np.asarray(normal_half_widths, dtype=float)
        summary["anchor_window_min_used_normal_half_width_px"] = float(np.min(normal_values))
        summary["anchor_window_max_used_normal_half_width_px"] = float(np.max(normal_values))
    if not clipped_rects:
        summary["anchor_window_clip_skip_reason"] = "empty_clipped_rects"
        return [], summary
    summary["anchor_window_clip_used"] = True
    return clipped_rects, summary

def _point_image_fallback_search_rect(anchor: tuple[float, float], half_width: float) -> dict:
    station, normal = anchor
    return {
        "s_min": float(station) - float(half_width),
        "s_max": float(station) + float(half_width),
        "n_min": float(normal) - float(half_width),
        "n_max": float(normal) + float(half_width),
    }


def _label_indices_touching_seed(
    labels: np.ndarray,
    search_rect: dict,
    anchor: tuple[float, float],
    config: dict,
) -> list[int]:
    station, normal = anchor
    seed_station_half_width = max(0.0, float(config["point_image_fallback_seed_station_half_width_px"]))
    seed_normal_half_width = max(0.0, float(config["point_image_fallback_seed_normal_half_width_px"]))
    x0 = max(0, int(math.floor(float(station) - seed_station_half_width - float(search_rect["s_min"]))))
    x1 = min(labels.shape[1], int(math.ceil(float(station) + seed_station_half_width - float(search_rect["s_min"]))) + 1)
    y0 = max(0, int(math.floor(float(normal) - seed_normal_half_width - float(search_rect["n_min"]))))
    y1 = min(labels.shape[0], int(math.ceil(float(normal) + seed_normal_half_width - float(search_rect["n_min"]))) + 1)
    if x1 <= x0 or y1 <= y0:
        return []
    seed_labels = labels[y0:y1, x0:x1]
    values = sorted({int(value) for value in np.unique(seed_labels) if int(value) > 0})
    return values


def _component_touches_crop_border(
    x_val: int,
    y_val: int,
    width: int,
    height: int,
    crop_width: int,
    crop_height: int,
    border_margin_px: float,
) -> bool:
    margin = max(0, int(math.ceil(float(border_margin_px))))
    return (
        x_val <= margin
        or y_val <= margin
        or x_val + width >= crop_width - margin
        or y_val + height >= crop_height - margin
    )


def _point_image_fallback_rects_from_seeded_component(
    processing_image: np.ndarray,
    topology: BaselineTopology,
    config: dict,
    *,
    trigger_reason: str,
    debug_line_dir: Path | None = None,
) -> tuple[list[dict], dict]:
    summary = _image_fallback_base_summary(config)
    summary.update(
        {
            "image_fallback_model": POINT_IMAGE_FALLBACK_MODEL,
            "point_image_fallback_model": POINT_IMAGE_FALLBACK_MODEL,
            "image_fallback_trigger_reason": trigger_reason,
            "point_image_fallback_seed_hit": False,
            "point_image_fallback_expansion_count": 0,
            "point_image_fallback_component_touched_border": False,
            "point_image_fallback_safety_clipped": False,
            "point_image_fallback_reject_reason": None,
            "point_image_fallback_seed_station_half_width_px": float(
                config["point_image_fallback_seed_station_half_width_px"]
            ),
            "point_image_fallback_seed_normal_half_width_px": float(
                config["point_image_fallback_seed_normal_half_width_px"]
            ),
            "point_image_fallback_max_half_width_px": float(config["point_image_fallback_max_half_width_px"]),
            "point_image_fallback_max_component_span_px": float(config["point_image_fallback_max_component_span_px"]),
            "point_image_fallback_max_component_area_fraction": float(
                config["point_image_fallback_max_component_area_fraction"]
            ),
        }
    )
    if not config["image_fallback_when_no_heatmap_components"]:
        summary["image_fallback_skip_reason"] = "disabled"
        return [], summary
    if not topology.normalized_points:
        summary["image_fallback_skip_reason"] = "missing_baseline"
        return [], summary

    anchors = _line_anchor_local_points(topology)
    anchor = anchors[0] if anchors else (0.0, 0.0)
    summary["image_fallback_attempted"] = True
    summary["image_fallback_anchor_count"] = len(anchors)

    initial_half_width = max(
        float(config["minimum_half_width_px"]),
        float(config["image_fallback_search_half_width_px"]),
    )
    max_half_width = max(initial_half_width, float(config["point_image_fallback_max_half_width_px"]))
    expand_step = max(1.0, float(config["point_image_fallback_expand_step_px"]))
    min_area = max(1, int(config["image_fallback_min_component_area_px"]))
    max_span = max(1.0, float(config["point_image_fallback_max_component_span_px"]))
    max_area_fraction = max(0.0, float(config["point_image_fallback_max_component_area_fraction"]))
    border_margin = max(0.0, float(config["point_image_fallback_border_margin_px"]))
    along_pad = max(0.0, float(config["image_fallback_output_along_pad_px"]))
    normal_pad = max(0.0, float(config["image_fallback_output_normal_pad_px"]))
    page_median_color = _page_median_color(processing_image, config)

    half_width = initial_half_width
    expansion_count = 0
    last_artifacts = None
    while True:
        search_rect = _point_image_fallback_search_rect(anchor, half_width)
        local_crop = _remap_local_crop(processing_image, topology, search_rect, page_median_color)
        if local_crop.size == 0:
            summary["image_fallback_skip_reason"] = "empty_search_crop"
            return [], summary

        binary_foreground = _adaptive_local_foreground_mask(local_crop, config)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_foreground, connectivity=8)
        summary["image_fallback_raw_component_count"] = max(0, int(num_labels) - 1)
        seed_label_indices = [
            label_index
            for label_index in _label_indices_touching_seed(labels, search_rect, anchor, config)
            if int(stats[label_index, cv2.CC_STAT_AREA]) >= min_area
        ]
        summary["image_fallback_candidate_component_count"] = len(seed_label_indices)
        filtered_mask = np.zeros(binary_foreground.shape, dtype=np.uint8)
        last_artifacts = (local_crop, binary_foreground, filtered_mask, search_rect)
        if not seed_label_indices:
            summary["image_fallback_skip_reason"] = "point_seed_no_component"
            summary["point_image_fallback_reject_reason"] = "point_seed_no_component"
            break

        summary["point_image_fallback_seed_hit"] = True
        selected_label_index = max(
            seed_label_indices,
            key=lambda label_index: int(stats[label_index, cv2.CC_STAT_AREA]),
        )
        filtered_mask[labels == selected_label_index] = 255
        x_val = int(stats[selected_label_index, cv2.CC_STAT_LEFT])
        y_val = int(stats[selected_label_index, cv2.CC_STAT_TOP])
        width = int(stats[selected_label_index, cv2.CC_STAT_WIDTH])
        height = int(stats[selected_label_index, cv2.CC_STAT_HEIGHT])
        area = int(stats[selected_label_index, cv2.CC_STAT_AREA])
        foreground_fraction = float(area / filtered_mask.size) if filtered_mask.size else None
        touches_border = _component_touches_crop_border(
            x_val,
            y_val,
            width,
            height,
            filtered_mask.shape[1],
            filtered_mask.shape[0],
            border_margin,
        )
        summary.update(
            {
                "image_fallback_selected_component_count": 1,
                "image_fallback_anchor_assignment_count": 1,
                "image_fallback_foreground_pixel_count": area,
                "image_fallback_foreground_fraction": foreground_fraction,
                "point_image_fallback_component_touched_border": touches_border,
                "point_image_fallback_expansion_count": expansion_count,
            }
        )

        if max(width, height) > max_span:
            summary["image_fallback_skip_reason"] = "point_seed_component_too_large"
            summary["point_image_fallback_reject_reason"] = "component_span_too_large"
            summary["point_image_fallback_safety_clipped"] = True
            break
        if foreground_fraction is not None and foreground_fraction > max_area_fraction:
            summary["image_fallback_skip_reason"] = "point_seed_component_area_fraction_too_large"
            summary["point_image_fallback_reject_reason"] = "component_area_fraction_too_large"
            summary["point_image_fallback_safety_clipped"] = True
            break
        if touches_border:
            if half_width >= max_half_width:
                summary["image_fallback_skip_reason"] = "point_seed_component_touches_border_at_max_crop"
                summary["point_image_fallback_reject_reason"] = "component_touches_border_at_max_crop"
                summary["point_image_fallback_safety_clipped"] = True
                break
            half_width = min(max_half_width, half_width + expand_step)
            expansion_count += 1
            continue

        s_min = float(search_rect["s_min"]) + float(x_val) - along_pad
        s_max = float(search_rect["s_min"]) + float(x_val + width) + along_pad
        n_min = float(search_rect["n_min"]) + float(y_val) - normal_pad
        n_max = float(search_rect["n_min"]) + float(y_val + height) + normal_pad
        if s_max <= s_min or n_max <= n_min:
            summary["image_fallback_skip_reason"] = "degenerate_bbox"
            summary["point_image_fallback_reject_reason"] = "degenerate_bbox"
            break

        rect = _local_rect_from_bounds(
            s_min,
            s_max,
            n_min,
            n_max,
            extra={
                "component_projection_model": POINT_IMAGE_FALLBACK_MODEL,
                "image_fallback": True,
                "point_image_fallback": True,
                "image_fallback_label_index": int(selected_label_index),
            },
        )
        summary["image_fallback_local_bbox"] = [float(s_min), float(n_min), float(s_max), float(n_max)]
        _debug_write_image_fallback_artifacts(debug_line_dir, local_crop, binary_foreground, filtered_mask, [rect], summary)
        return [rect], summary

    if last_artifacts is not None:
        local_crop, binary_foreground, filtered_mask, _ = last_artifacts
        _debug_write_image_fallback_artifacts(debug_line_dir, local_crop, binary_foreground, filtered_mask, [], summary)
    return [], summary


def _image_fallback_rects_from_local_binarization(
    processing_image: np.ndarray,
    topology: BaselineTopology,
    config: dict,
    *,
    trigger_reason: str,
    debug_line_dir: Path | None = None,
) -> tuple[list[dict], dict]:
    if topology.line_kind == "point":
        point_rects, point_summary = _point_image_fallback_rects_from_seeded_component(
            processing_image,
            topology,
            config,
            trigger_reason=trigger_reason,
            debug_line_dir=debug_line_dir,
        )
        if point_rects or point_summary.get("image_fallback_skip_reason") in {"disabled", "missing_baseline"}:
            return point_rects, point_summary
        generic_rects, generic_summary = _generic_image_fallback_rects_from_local_binarization(
            processing_image,
            topology,
            config,
            trigger_reason=trigger_reason,
            debug_line_dir=debug_line_dir,
        )
        generic_summary["point_image_fallback_model"] = POINT_IMAGE_FALLBACK_MODEL
        generic_summary["point_image_fallback_reject_reason"] = point_summary.get("point_image_fallback_reject_reason")
        generic_summary["point_image_fallback_safety_clipped"] = bool(
            point_summary.get("point_image_fallback_safety_clipped")
        )
        generic_summary["point_image_fallback_fell_back_to_generic"] = True
        return generic_rects, generic_summary
    return _generic_image_fallback_rects_from_local_binarization(
        processing_image,
        topology,
        config,
        trigger_reason=trigger_reason,
        debug_line_dir=debug_line_dir,
    )

def _generic_image_fallback_rects_from_local_binarization(
    processing_image: np.ndarray,
    topology: BaselineTopology,
    config: dict,
    *,
    trigger_reason: str,
    debug_line_dir: Path | None = None,
) -> tuple[list[dict], dict]:
    summary = _image_fallback_base_summary(config)
    summary["image_fallback_trigger_reason"] = trigger_reason
    if not config["image_fallback_when_no_heatmap_components"]:
        summary["image_fallback_skip_reason"] = "disabled"
        return [], summary
    if not topology.normalized_points:
        summary["image_fallback_skip_reason"] = "missing_baseline"
        return [], summary

    summary["image_fallback_attempted"] = True
    baseline_length = max(float(topology.baseline_length), 1.0)
    search_half_width = max(
        float(config["minimum_half_width_px"]),
        float(config["image_fallback_search_half_width_px"]),
    )
    station_pad = max(
        float(config["minimum_along_pad_px"]),
        float(config["image_fallback_search_station_pad_px"]),
    )
    if topology.line_kind == "point" or baseline_length <= station_pad:
        station_pad = max(station_pad, search_half_width)

    search_rect = {
        "s_min": 0.0 if topology.is_closed else -station_pad,
        "s_max": baseline_length if topology.is_closed else baseline_length + station_pad,
        "n_min": -search_half_width,
        "n_max": search_half_width,
    }
    page_median_color = _page_median_color(processing_image, config)
    local_crop = _remap_local_crop(processing_image, topology, search_rect, page_median_color)
    if local_crop.size == 0:
        summary["image_fallback_skip_reason"] = "empty_search_crop"
        return [], summary

    binary_foreground = _adaptive_local_foreground_mask(local_crop, config)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_foreground, connectivity=8)
    summary["image_fallback_raw_component_count"] = max(0, int(num_labels) - 1)

    filtered_mask = np.zeros(binary_foreground.shape, dtype=np.uint8)
    min_area = max(1, int(config["image_fallback_min_component_area_px"]))
    central_half_width = max(
        float(config["minimum_half_width_px"]),
        float(config["image_fallback_baseline_overlap_half_width_px"]),
    )
    selected_component_count = 0
    rejected_small_count = 0
    rejected_far_count = 0
    candidate_components = []
    for label_index in range(1, num_labels):
        x_val = int(stats[label_index, cv2.CC_STAT_LEFT])
        y_val = int(stats[label_index, cv2.CC_STAT_TOP])
        width = int(stats[label_index, cv2.CC_STAT_WIDTH])
        height = int(stats[label_index, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_index, cv2.CC_STAT_AREA])
        if area < min_area:
            rejected_small_count += 1
            continue
        component_n_min = float(search_rect["n_min"]) + float(y_val)
        component_n_max = float(search_rect["n_min"]) + float(y_val + height)
        if component_n_max < -central_half_width or component_n_min > central_half_width:
            rejected_far_count += 1
            continue
        candidate_components.append(
            {
                "label_index": int(label_index),
                "area": int(area),
                "s_min": float(search_rect["s_min"]) + float(x_val),
                "s_max": float(search_rect["s_min"]) + float(x_val + width),
                "n_min": component_n_min,
                "n_max": component_n_max,
            }
        )

    anchors = _line_anchor_local_points(topology)
    selected_label_indices: set[int] = set()
    anchor_assignment_count = 0
    if candidate_components:
        for anchor in anchors:
            nearest_component = min(
                candidate_components,
                key=lambda component: (
                    _distance_from_anchor_to_local_rect(anchor, component),
                    -int(component["area"]),
                ),
            )
            selected_label_indices.add(int(nearest_component["label_index"]))
            anchor_assignment_count += 1
    for label_index in selected_label_indices:
        filtered_mask[labels == label_index] = 255
    selected_component_count = len(selected_label_indices)

    foreground_pixel_count = int(np.count_nonzero(filtered_mask))
    foreground_fraction = float(foreground_pixel_count / filtered_mask.size) if filtered_mask.size else None
    summary.update(
        {
            "image_fallback_selected_component_count": selected_component_count,
            "image_fallback_rejected_small_component_count": rejected_small_count,
            "image_fallback_rejected_far_component_count": rejected_far_count,
            "image_fallback_anchor_count": len(anchors),
            "image_fallback_anchor_assignment_count": anchor_assignment_count,
            "image_fallback_candidate_component_count": len(candidate_components),
            "image_fallback_foreground_pixel_count": foreground_pixel_count,
            "image_fallback_foreground_fraction": foreground_fraction,
        }
    )

    if not candidate_components:
        summary["image_fallback_skip_reason"] = "no_candidate_components"
        _debug_write_image_fallback_artifacts(debug_line_dir, local_crop, binary_foreground, filtered_mask, [], summary)
        return [], summary
    if foreground_pixel_count < int(config["image_fallback_min_foreground_pixels"]):
        summary["image_fallback_skip_reason"] = "insufficient_foreground"
        _debug_write_image_fallback_artifacts(debug_line_dir, local_crop, binary_foreground, filtered_mask, [], summary)
        return [], summary
    if foreground_fraction is not None and foreground_fraction > float(config["image_fallback_max_foreground_fraction"]):
        summary["image_fallback_skip_reason"] = "excessive_foreground_fraction"
        _debug_write_image_fallback_artifacts(debug_line_dir, local_crop, binary_foreground, filtered_mask, [], summary)
        return [], summary

    along_pad = max(0.0, float(config["image_fallback_output_along_pad_px"]))
    normal_pad = max(0.0, float(config["image_fallback_output_normal_pad_px"]))

    selected_rects: list[dict] = []
    union_s_min = math.inf
    union_s_max = -math.inf
    union_n_min = math.inf
    union_n_max = -math.inf
    for label_index in sorted(selected_label_indices):
        x_val = int(stats[label_index, cv2.CC_STAT_LEFT])
        y_val = int(stats[label_index, cv2.CC_STAT_TOP])
        width = int(stats[label_index, cv2.CC_STAT_WIDTH])
        height = int(stats[label_index, cv2.CC_STAT_HEIGHT])
        s_min = float(search_rect["s_min"]) + float(x_val) - along_pad
        s_max = float(search_rect["s_min"]) + float(x_val + width) + along_pad
        n_min = float(search_rect["n_min"]) + float(y_val) - normal_pad
        n_max = float(search_rect["n_min"]) + float(y_val + height) + normal_pad
        if topology.is_closed:
            s_min = max(0.0, s_min)
            s_max = min(baseline_length, s_max)
        if s_max <= s_min or n_max <= n_min:
            continue
        union_s_min = min(union_s_min, s_min)
        union_s_max = max(union_s_max, s_max)
        union_n_min = min(union_n_min, n_min)
        union_n_max = max(union_n_max, n_max)
        selected_rects.append(
            _local_rect_from_bounds(
                s_min,
                s_max,
                n_min,
                n_max,
                extra={
                    "component_projection_model": IMAGE_FALLBACK_MODEL,
                    "image_fallback": True,
                    "image_fallback_label_index": int(label_index),
                },
            )
        )

    if not selected_rects:
        summary["image_fallback_skip_reason"] = "degenerate_bbox"
        _debug_write_image_fallback_artifacts(debug_line_dir, local_crop, binary_foreground, filtered_mask, [], summary)
        return [], summary

    summary["image_fallback_local_bbox"] = [
        float(union_s_min),
        float(union_n_min),
        float(union_s_max),
        float(union_n_max),
    ]
    _debug_write_image_fallback_artifacts(debug_line_dir, local_crop, binary_foreground, filtered_mask, selected_rects, summary)
    return selected_rects, summary


def _contour_to_local_polygon(mask: np.ndarray, config: dict) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    epsilon = float(config["simplify_epsilon_px"])
    max_points = max(8, int(config["max_polygon_points"]))
    simplified = cv2.approxPolyDP(contour, epsilon, True)
    while len(simplified) > max_points and epsilon < 64.0:
        epsilon *= 1.5
        simplified = cv2.approxPolyDP(contour, epsilon, True)
    return simplified.reshape(-1, 2)


def _dedupe_adjacent(points: list[list[int]]) -> list[list[int]]:
    deduped: list[list[int]] = []
    for point in points:
        if not deduped or point != deduped[-1]:
            deduped.append(point)
    if len(deduped) > 1 and deduped[0] == deduped[-1]:
        deduped.pop()
    return deduped


def _densify_local_polygon(points: np.ndarray, max_step_px: float) -> list[tuple[float, float]]:
    if len(points) == 0:
        return []
    densified: list[tuple[float, float]] = []
    for index, point in enumerate(points):
        next_point = points[(index + 1) % len(points)]
        x0, y0 = float(point[0]), float(point[1])
        x1, y1 = float(next_point[0]), float(next_point[1])
        if not densified:
            densified.append((x0, y0))
        segment_length = math.hypot(x1 - x0, y1 - y0)
        step_count = max(1, int(math.ceil(segment_length / max(max_step_px, 1.0))))
        for step_index in range(1, step_count):
            ratio = step_index / step_count
            densified.append((x0 + (x1 - x0) * ratio, y0 + (y1 - y0) * ratio))
        if index < len(points) - 1:
            densified.append((x1, y1))
    return densified


def _bounds_fallback_polygon(
    topology: BaselineTopology,
    half_width: float,
    image_width: int,
    image_height: int,
) -> list[list[int]]:
    xs = [point[0] for point in topology.normalized_points] or [0.0]
    ys = [point[1] for point in topology.normalized_points] or [0.0]
    min_x = max(0.0, min(xs) - half_width)
    max_x = min(float(image_width - 1), max(xs) + half_width)
    min_y = max(0.0, min(ys) - half_width)
    max_y = min(float(image_height - 1), max(ys) + half_width)
    return [
        [int(round(min_x)), int(round(min_y))],
        [int(round(max_x)), int(round(min_y))],
        [int(round(max_x)), int(round(max_y))],
        [int(round(min_x)), int(round(max_y))],
    ]


def _fallback_band_polygon(
    topology: BaselineTopology,
    half_width: float,
    image_width: int,
    image_height: int,
) -> list[list[int]]:
    length = max(topology.baseline_length, 1.0)
    if topology.is_closed:
        return _bounds_fallback_polygon(topology, half_width, image_width, image_height)
    local_points = [(0.0, -half_width), (length, -half_width), (length, half_width), (0.0, half_width)]
    polygon = _dedupe_adjacent(
        [
            _local_to_page_point(topology, s_val, n_val, image_width, image_height)
            for s_val, n_val in local_points
        ]
    )
    return polygon if len(polygon) >= 4 else _bounds_fallback_polygon(topology, half_width, image_width, image_height)


def _local_to_page_point(
    topology: BaselineTopology,
    station: float,
    normal_offset: float,
    image_width: int,
    image_height: int,
) -> list[int]:
    if len(topology.normalized_points) == 1 or topology.baseline_length <= 1e-6:
        origin = topology.normalized_points[0] if topology.normalized_points else [0.0, 0.0]
        tangent = _point_baseline_tangent(topology)
        center = (
            float(origin[0]) + tangent[0] * float(station),
            float(origin[1]) + tangent[1] * float(station),
        )
    else:
        center, tangent = _point_at_station(topology.normalized_points, station, topology.is_closed)
    normal = (-tangent[1], tangent[0])
    return _clip_point(
        (center[0] + normal[0] * normal_offset, center[1] + normal[1] * normal_offset),
        image_width,
        image_height,
    )


def _squared_distances_to_topology(
    x_values: np.ndarray,
    y_values: np.ndarray,
    topology: BaselineTopology,
) -> np.ndarray:
    points = topology.normalized_points
    if not points:
        return np.full_like(x_values, np.inf, dtype=float)
    if len(points) == 1:
        point = points[0]
        return (x_values - float(point[0])) ** 2 + (y_values - float(point[1])) ** 2

    best = np.full(x_values.shape, np.inf, dtype=float)
    for start, end in zip(points, points[1:]):
        start_x = float(start[0])
        start_y = float(start[1])
        vector_x = float(end[0]) - start_x
        vector_y = float(end[1]) - start_y
        denom = vector_x * vector_x + vector_y * vector_y
        if denom <= 1e-6:
            dist2 = (x_values - start_x) ** 2 + (y_values - start_y) ** 2
        else:
            t_val = ((x_values - start_x) * vector_x + (y_values - start_y) * vector_y) / denom
            t_val = np.clip(t_val, 0.0, 1.0)
            projection_x = start_x + t_val * vector_x
            projection_y = start_y + t_val * vector_y
            dist2 = (x_values - projection_x) ** 2 + (y_values - projection_y) ** 2
        best = np.minimum(best, dist2)
    return best


def _expanded_bounds_for_points(points: list[list[float]], expansion_px: float) -> tuple[float, float, float, float] | None:
    if not points:
        return None
    points_array = np.asarray(points, dtype=float)
    if points_array.size == 0:
        return None
    expansion = max(0.0, float(expansion_px))
    return (
        float(np.min(points_array[:, 0]) - expansion),
        float(np.min(points_array[:, 1]) - expansion),
        float(np.max(points_array[:, 0]) + expansion),
        float(np.max(points_array[:, 1]) + expansion),
    )


def _component_box_bounds(box: dict) -> tuple[float, float, float, float]:
    x_val = float(box["x"])
    y_val = float(box["y"])
    return x_val, y_val, x_val + float(box["width"]), y_val + float(box["height"])


def _bounds_contain_point(bounds: tuple[float, float, float, float], point: tuple[float, float]) -> bool:
    min_x, min_y, max_x, max_y = bounds
    return min_x <= float(point[0]) <= max_x and min_y <= float(point[1]) <= max_y


def _bounds_intersect(a_bounds: tuple[float, float, float, float], b_bounds: tuple[float, float, float, float]) -> bool:
    a_min_x, a_min_y, a_max_x, a_max_y = a_bounds
    b_min_x, b_min_y, b_max_x, b_max_y = b_bounds
    return a_min_x <= b_max_x and a_max_x >= b_min_x and a_min_y <= b_max_y and a_max_y >= b_min_y


def _baseline_candidate_index(
    topologies: dict[int, BaselineTopology],
    config: dict,
) -> dict[int, dict]:
    assignment_distance_px = float(config["component_max_distance_px"])
    claim_distance_px = float(config["ambiguous_component_baseline_claim_distance_px"])
    candidates = {}
    for line_numeric_id, topology in topologies.items():
        if not topology.normalized_points:
            continue
        assignment_bounds = _expanded_bounds_for_points(topology.normalized_points, assignment_distance_px)
        ambiguous_claim_bounds = _expanded_bounds_for_points(topology.normalized_points, claim_distance_px)
        if assignment_bounds is None or ambiguous_claim_bounds is None:
            continue
        candidates[int(line_numeric_id)] = {
            "assignment_bounds": assignment_bounds,
            "ambiguous_claim_bounds": ambiguous_claim_bounds,
            "topology": topology,
        }
    return candidates


def _assignment_candidate_line_ids(
    box: dict,
    baseline_candidates: dict[int, dict],
) -> list[int]:
    center = box["center"]
    return [
        line_numeric_id
        for line_numeric_id, candidate in baseline_candidates.items()
        if _bounds_contain_point(candidate["assignment_bounds"], center)
    ]


def _ambiguous_overlap_candidate_line_ids(
    box: dict,
    baseline_candidates: dict[int, dict],
) -> list[int]:
    box_bounds = _component_box_bounds(box)
    return [
        line_numeric_id
        for line_numeric_id, candidate in baseline_candidates.items()
        if _bounds_intersect(candidate["ambiguous_claim_bounds"], box_bounds)
    ]


def _split_box_by_nearest_baseline(
    box: dict,
    baseline_candidates: dict[int, dict],
    config: dict,
) -> tuple[list[int], list[tuple[int, dict]]]:
    mask = box.get("contour_mask")
    if mask is None or mask.size == 0 or len(baseline_candidates) < 2:
        return [], []

    y_coords, x_coords = np.where(mask > 0)
    min_pixels = max(1, int(config["ambiguous_component_split_min_pixels"]))
    if len(x_coords) < min_pixels:
        return [], []

    x0 = int(round(float(box["x"])))
    y0 = int(round(float(box["y"])))
    absolute_x = x_coords.astype(float) + float(x0)
    absolute_y = y_coords.astype(float) + float(y0)

    valid_line_ids = _ambiguous_overlap_candidate_line_ids(box, baseline_candidates)
    if len(valid_line_ids) < 2:
        return [], []

    distance_stack = np.vstack(
        [
            _squared_distances_to_topology(
                absolute_x,
                absolute_y,
                baseline_candidates[line_id]["topology"],
            )
            for line_id in valid_line_ids
        ]
    )
    nearest_indices = np.argmin(distance_stack, axis=0)
    nearest_distances = np.min(distance_stack, axis=0)
    claim_distance_px = max(0.0, float(config["ambiguous_component_baseline_claim_distance_px"]))
    max_claim_distance_squared = claim_distance_px * claim_distance_px

    candidate_line_ids = []
    for candidate_index, line_numeric_id in enumerate(valid_line_ids):
        selected = (nearest_indices == candidate_index) & (nearest_distances <= max_claim_distance_squared)
        if int(np.count_nonzero(selected)) >= min_pixels:
            candidate_line_ids.append(int(line_numeric_id))
    if len(candidate_line_ids) < 2:
        return candidate_line_ids, []

    candidate_indices = [valid_line_ids.index(line_numeric_id) for line_numeric_id in candidate_line_ids]
    candidate_distance_stack = distance_stack[candidate_indices, :]
    winners = np.argmin(candidate_distance_stack, axis=0)
    split_boxes: list[tuple[int, dict]] = []
    for candidate_index, line_numeric_id in enumerate(candidate_line_ids):
        selected = winners == candidate_index
        selected_count = int(np.count_nonzero(selected))
        if selected_count < min_pixels:
            continue

        submask = np.zeros(mask.shape, dtype=np.uint8)
        submask[y_coords[selected], x_coords[selected]] = 255
        contours, _ = cv2.findContours(submask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            local_x, local_y, width, height = cv2.boundingRect(contour)
            contour_roi = submask[local_y : local_y + height, local_x : local_x + width]
            pixel_count = int(np.count_nonzero(contour_roi))
            if pixel_count < min_pixels:
                continue
            split_box = _box_from_split_contour(
                box,
                submask,
                contour,
                line_numeric_id,
                candidate_line_ids,
                pixel_count,
            )
            if split_box is not None:
                split_boxes.append((line_numeric_id, split_box))
    return candidate_line_ids, split_boxes


def _box_from_split_contour(
    source_box: dict,
    submask: np.ndarray,
    contour: np.ndarray,
    line_numeric_id: int,
    candidate_line_ids: list[int],
    pixel_count: int,
) -> dict | None:
    x0 = int(round(float(source_box["x"])))
    y0 = int(round(float(source_box["y"])))
    local_x, local_y, width, height = cv2.boundingRect(contour)
    if width <= 0 or height <= 0:
        return None

    contour_points = (contour.reshape(-1, 2) + np.asarray([x0, y0])).astype(float).tolist()
    x_val = float(x0 + local_x)
    y_val = float(y0 + local_y)
    width_val = float(width)
    height_val = float(height)
    roi = submask[local_y : local_y + height, local_x : local_x + width].copy()
    return {
        "x": x_val,
        "y": y_val,
        "width": width_val,
        "height": height_val,
        "center": (x_val + width_val / 2.0, y_val + height_val / 2.0),
        "max_side": max(width_val, height_val),
        "contour_points": contour_points,
        "contour_point_count": len(contour_points),
        "contour_mask": roi,
        "contour_area_px": int(pixel_count),
        "split_from_ambiguous_component": True,
        "split_model": AMBIGUOUS_COMPONENT_SPLIT_MODEL,
        "split_line_numeric_id": int(line_numeric_id),
        "split_candidate_line_ids": [int(value) for value in candidate_line_ids],
        "split_source_bbox": [
            float(source_box["x"]),
            float(source_box["y"]),
            float(source_box["width"]),
            float(source_box["height"]),
        ],
        "split_source_contour_area_px": int(source_box.get("contour_area_px", 0)),
    }


def _component_assignment_distance_threshold(box: dict, topology: BaselineTopology, config: dict) -> float:
    return float(config["component_max_distance_px"])

def _baseline_endpoint_anchor_rects(
    topology: BaselineTopology,
    rects: list[dict],
    config: dict,
) -> tuple[list[dict], dict]:
    summary = {
        "endpoint_anchor_model": ENDPOINT_ANCHOR_MODEL,
        "endpoint_anchor_input_baseline_point_count": len(topology.normalized_points),
        "endpoint_anchor_input_node_count": 0,
        "endpoint_anchor_added_count": 0,
        "endpoint_anchor_leading_count": 0,
        "endpoint_anchor_trailing_count": 0,
    }
    if not config["endpoint_baseline_anchor_enabled"] or topology.is_closed or not rects:
        return [], summary

    coverage_s_min = min(float(rect["s_min"]) for rect in rects)
    coverage_s_max = max(float(rect["s_max"]) for rect in rects)
    baseline_length = max(float(topology.baseline_length), 1.0)
    station_half_widths = [
        max(0.5, (float(rect["s_max"]) - float(rect["s_min"])) / 2.0)
        for rect in rects
        if float(rect["s_max"]) > float(rect["s_min"])
    ]
    if not station_half_widths:
        return [], summary

    station_half_width = max(
        float(config["minimum_along_pad_px"]),
        float(np.median(np.asarray(station_half_widths, dtype=float)))
        * float(config["endpoint_anchor_station_half_width_scale"]),
    )
    normal_half_width = max(
        float(config["minimum_half_width_px"]),
        _estimate_half_width(rects, config) * float(config["endpoint_anchor_normal_half_width_scale"]),
    )
    center_normal = float(
        np.median(np.asarray([float(rect["center_normal"]) for rect in rects], dtype=float))
    )
    min_gap = float(config["endpoint_anchor_min_gap_px"])
    outer_pad = max(0.0, float(config["endpoint_anchor_outer_pad_px"]))

    anchors = []
    anchor_specs = []
    if coverage_s_min > min_gap:
        anchor_specs.append(("leading", 0.0, -outer_pad, station_half_width))
    if coverage_s_max < baseline_length - min_gap:
        anchor_specs.append(
            (
                "trailing",
                baseline_length,
                baseline_length - station_half_width,
                baseline_length + outer_pad,
            )
        )

    for side, station, s_min, s_max in anchor_specs:
        anchors.append(
            {
                "s_min": float(s_min),
                "s_max": float(s_max),
                "n_min": float(center_normal - normal_half_width),
                "n_max": float(center_normal + normal_half_width),
                "center_station": float(station),
                "center_normal": float(center_normal),
                "station_half_extent": float(station_half_width),
                "normal_half_extent": float(normal_half_width),
                "station_pad": 0.0,
                "normal_pad": 0.0,
                "local_outline_points": [],
                "component_projection_model": ENDPOINT_ANCHOR_MODEL,
                "endpoint_anchor": True,
                "endpoint_anchor_source": "page_baseline_endpoint",
                "endpoint_anchor_side": side,
            }
        )
        summary["endpoint_anchor_added_count"] += 1
        summary[f"endpoint_anchor_{side}_count"] += 1

    return anchors, summary


def _rect_fits_window(rect: dict, window: dict, tolerance_px: float = 1.0) -> bool:
    return (
        float(rect["s_min"]) >= float(window["s_min"]) - tolerance_px
        and float(rect["s_max"]) <= float(window["s_max"]) + tolerance_px
        and float(rect["n_min"]) >= float(window["n_min"]) - tolerance_px
        and float(rect["n_max"]) <= float(window["n_max"]) + tolerance_px
    )


def _should_apply_anchor_window_clip(
    topology: BaselineTopology,
    rects: list[dict],
    used_image_fallback: bool,
    config: dict,
) -> tuple[bool, str | None]:
    if topology.line_kind != "point":
        return True, None
    if used_image_fallback:
        if any(bool(rect.get("point_image_fallback")) for rect in rects):
            return False, "point_image_fallback_component_preserved"
        return True, None
    if len(rects) != 1:
        return False, "point_heatmap_components_preserved"
    anchors = _line_anchor_local_points(topology)
    if len(anchors) != 1:
        return False, "point_heatmap_components_preserved"
    window = _anchor_window_for_anchor(anchors[0], 0, anchors, topology, config)
    if _rect_fits_window(rects[0], window):
        return True, None
    return False, "point_heatmap_components_preserved"


def _research_local_maps(topology: BaselineTopology, origin_s: float, origin_n: float, width: int, height: int):
    """Page coordinates (map_x, map_y) of every pixel of a local (s, n) canvas, the way
    ``_remap_local_crop`` samples them (research helper; production code unchanged)."""
    normal_offsets = (float(origin_n) + np.arange(height, dtype=np.float32)).astype(np.float32)
    map_x = np.zeros((height, width), dtype=np.float32)
    map_y = np.zeros((height, width), dtype=np.float32)
    single = len(topology.normalized_points) == 1 or topology.baseline_length <= 1e-6
    tangent0 = _point_baseline_tangent(topology) if single else None
    for column_index in range(width):
        station = float(origin_s) + float(column_index)
        if single:
            origin = topology.normalized_points[0] if topology.normalized_points else [0.0, 0.0]
            center = (float(origin[0]) + tangent0[0] * station, float(origin[1]) + tangent0[1] * station)
            tangent = tangent0
        else:
            center, tangent = _point_at_station(topology.normalized_points, station, topology.is_closed)
        normal = (-float(tangent[1]), float(tangent[0]))
        map_x[:, column_index] = float(center[0]) + normal[0] * normal_offsets
        map_y[:, column_index] = float(center[1]) + normal[1] * normal_offsets
    return map_x, map_y


def _research_owner_map(topologies: dict, shape: tuple[int, int]) -> tuple[np.ndarray, dict]:
    """Page pixel -> 1 + index of the nearest baseline polyline (exact Euclidean distance
    transform), and id(topology) -> label (research helper for column_envelope)."""
    from scipy.ndimage import distance_transform_edt

    seeds = np.zeros(shape, dtype=np.uint16)
    label_of = {}
    for index, topology in enumerate(topologies.values(), start=1):
        points = np.asarray(topology.normalized_points, dtype=np.float64).reshape(-1, 2)
        if not len(points):
            continue
        label_of[id(topology)] = index
        pts = np.rint(points).astype(np.int32)
        pts[:, 0] = np.clip(pts[:, 0], 0, shape[1] - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, shape[0] - 1)
        if len(pts) == 1:
            seeds[pts[0, 1], pts[0, 0]] = index
        else:
            cv2.polylines(seeds, [pts.reshape(-1, 1, 2)], bool(topology.is_closed), int(index), 1)
    if not seeds.any():
        return np.zeros(shape, dtype=np.uint16), label_of
    _, (iy, ix) = distance_transform_edt(seeds == 0, return_indices=True)
    return seeds[iy, ix], label_of


def _research_column_envelope(
    rects: list[dict],
    *,
    origin_s: float,
    width: int,
    topology: BaselineTopology,
    baseline_length: float,
    config: dict,
) -> tuple[np.ndarray | None, float, dict]:
    """Research opt-in ``column_envelope`` (see RESEARCH_OPT_IN_KEYS): the per-column mask on a
    canvas of ``width`` columns starting at ``origin_s``, its ``origin_n``, and a summary; (None,
    0, summary) when it cannot be built (no colour image, no core)."""
    from scipy.ndimage import maximum_filter1d, median_filter, minimum_filter1d, uniform_filter1d

    summary = {"column_envelope_used": False}
    bright = config.get(_RESEARCH_BRIGHT_IMAGE)
    if bright is None or not rects or width < 2:
        return None, 0.0, summary
    extent_ratio = float(config.get("column_envelope_extent_ratio", 0.6))
    min_area = int(config.get("column_envelope_min_area_px", 6))
    inner_ratio = float(config.get("column_envelope_inner_ratio", 0.25))
    # unpadded core extents (n) of the line's CRAFT blobs. A line with no outlined blob (anchor-
    # window-clipped short lines, image fallbacks) keeps the strategy's own mask: a clip window
    # is not a character core (review 2026-11-17: such cores swallowed the neighbouring lines).
    outlined = [rect for rect in rects if len(rect.get("local_outline_points") or []) >= 3]
    if not outlined:
        summary["column_envelope_skipped"] = "no_craft_outline"
        return None, 0.0, summary
    core_n = [(min(p[1] for p in rect["local_outline_points"]), max(p[1] for p in rect["local_outline_points"]))
              for rect in outlined]
    core_height = max(float(np.median([hi - lo for lo, hi in core_n])), 4.0)
    band_lo = float(np.median([lo for lo, _ in core_n]))
    band_hi = float(np.median([hi for _, hi in core_n]))
    reach = int(math.ceil(extent_ratio * core_height)) + 3
    origin_n = math.floor(min(lo for lo, _ in core_n)) - reach
    height = int(math.ceil(max(hi for _, hi in core_n))) - origin_n + reach + 1
    # the core: outlined blobs without pads; an outline-less rect inside an outlined line (an
    # endpoint anchor) adds only the line's median core band over its own stations
    core = np.zeros((height, width), dtype=np.uint8)
    for rect in rects:
        if len(rect.get("local_outline_points") or []) >= 3:
            _draw_component_mask(core, {**rect, "station_pad": 0.0, "normal_pad": 0.0}, origin_s, origin_n)
        else:
            station_pad = float(rect.get("station_pad", 0.0) or 0.0)
            s_lo, s_hi = float(rect["s_min"]) + station_pad, float(rect["s_max"]) - station_pad
            if s_hi < s_lo:
                s_lo = s_hi = (float(rect["s_min"]) + float(rect["s_max"])) / 2.0
            _draw_rect(core, {**rect, "s_min": s_lo, "s_max": s_hi, "n_min": band_lo, "n_max": band_hi},
                       origin_s, origin_n)
    core = core > 0
    has_core = core.any(axis=0)
    if not has_core.any():
        return None, 0.0, summary
    rows = np.arange(height)
    top = np.where(has_core, np.argmax(core, axis=0), 0)
    bottom = np.where(has_core, height - 1 - np.argmax(core[::-1], axis=0), 0)
    med_top, med_bottom = int(np.median(top[has_core])), int(np.median(bottom[has_core]))
    top = np.where(has_core, top, med_top)  # inter-word gaps take the line's median core band
    bottom = np.where(has_core, bottom, med_bottom)
    # dark-in-every-channel ink in the unwrapped frame (columns orthogonal to the baseline)
    map_x, map_y = _research_local_maps(topology, origin_s, origin_n, width, height)
    local = cv2.remap(bright, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                      borderValue=int(np.median(bright)))
    _, ink_u8 = cv2.threshold(local, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = ink_u8 > 0
    # this line's ink: whole connected components that touch its core, or whose centre lies
    # nearer its baseline than any other baseline (a neighbour's matra, attached to its own
    # character, stays out and stops the expansion)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(ink_u8, connectivity=8)
    own_component = np.zeros(count, dtype=bool)
    if count > 1:
        touches_core = np.zeros(count, dtype=bool)
        touches_core[np.unique(labels[core & ink])] = True
        owner_map = config.get(_RESEARCH_OWNER_MAP)
        mine = (config.get(_RESEARCH_OWNER_LABEL) or {}).get(id(topology))
        if owner_map is not None and mine is not None:
            cx = np.clip(np.rint(centroids[:, 0]).astype(int), 0, width - 1)
            cy = np.clip(np.rint(centroids[:, 1]).astype(int), 0, height - 1)
            px = np.clip(np.rint(map_x[cy, cx]).astype(int), 0, owner_map.shape[1] - 1)
            py = np.clip(np.rint(map_y[cy, cx]).astype(int), 0, owner_map.shape[0] - 1)
            own_component = owner_map[py, px] == mine
        else:
            own_component[:] = True  # no ownership available: every component counts
        own_component &= stats[:, cv2.CC_STAT_AREA] >= min_area  # specks
        # a component reaching the canvas edge runs on past the cap and is cut off here, so its
        # visible centre is biased towards this line: it counts only when it touches the core
        edge_rows = set(np.unique(labels[0])) | set(np.unique(labels[-1]))
        own_component[list(edge_rows)] = False
        own_component |= touches_core
        own_component[0] = False
    own_ink = own_component[labels] & ink
    limit = int(math.ceil(extent_ratio * core_height))
    inner = int(math.ceil(inner_ratio * core_height))
    up_limit, down_limit = np.maximum(top - limit, 0), np.minimum(bottom + limit, height - 1)
    # farthest own ink within the cap, per column, whatever the gaps in that column
    above = own_ink & (rows[:, None] < top[None, :]) & (rows[:, None] >= up_limit[None, :])
    below = own_ink & (rows[:, None] > bottom[None, :]) & (rows[:, None] <= down_limit[None, :])
    new_top = np.where(above.any(axis=0), np.argmax(above, axis=0), top)
    new_bottom = np.where(below.any(axis=0), height - 1 - np.argmax(below[::-1], axis=0), bottom)
    # own ink that runs on past the cap (touching another line, a rule): cut at the lightest row,
    # ink counted over a character-wide window, between the cap and inner x core height from the core
    columns = np.arange(width)
    cut_up = (new_top == up_limit) & (up_limit > 0) & own_ink[np.maximum(up_limit - 1, 0), columns]
    cut_down = (new_bottom == down_limit) & (down_limit < height - 1) & own_ink[np.minimum(down_limit + 1, height - 1), columns]
    counts = uniform_filter1d(ink.astype(np.float32), size=max(3, int(round(core_height)) | 1), axis=1, mode="nearest")
    for column in np.flatnonzero(cut_up):
        lo, hi = up_limit[column], max(up_limit[column], top[column] - inner)
        new_top[column] = lo + int(np.argmin(counts[lo:hi + 1, column])) + 1
    for column in np.flatnonzero(cut_down):
        lo, hi = min(down_limit[column], bottom[column] + inner), down_limit[column]
        new_bottom[column] = lo + int(np.argmin(counts[lo:hi + 1, column])) - 1
    new_top = np.minimum(new_top, top)
    new_bottom = np.maximum(new_bottom, bottom)
    # drop single-column spikes (a 3-column median keeps any stroke 2+ px wide), then widen by
    # 2 columns each side to cover stroke edges, plus a 2 px margin
    new_top = minimum_filter1d(median_filter(new_top, size=3, mode="nearest"), size=5, mode="nearest") - 2
    new_bottom = maximum_filter1d(median_filter(new_bottom, size=3, mode="nearest"), size=5, mode="nearest") + 2
    new_top, new_bottom = np.clip(new_top, 0, height - 1), np.clip(new_bottom, 0, height - 1)
    mask = ((rows[:, None] >= new_top[None, :]) & (rows[:, None] <= new_bottom[None, :])).astype(np.uint8) * 255
    if topology.is_closed:
        left = max(0, int(math.floor(0.0 - origin_s)))
        right = min(width, int(math.ceil(baseline_length - origin_s)) + 1)
        mask[:, :left] = 0
        mask[:, right:] = 0
    summary = {
        "column_envelope_used": True,
        "column_envelope_core_height_px": round(core_height, 2),
        "column_envelope_min_area_px": min_area,
        "column_envelope_cut_up_columns": int(cut_up.sum()),
        "column_envelope_cut_down_columns": int(cut_down.sum()),
        "column_envelope_mean_height_px": round(float((new_bottom - new_top + 1).mean()), 2),
        "column_envelope_ink_components": int(max(0, count - 1)),
        "column_envelope_own_components": int(own_component.sum()),
    }
    return mask, float(origin_n), summary


def _research_ink_completion(
    mask: np.ndarray,
    *,
    origin_s: float,
    origin_n: float,
    topology: BaselineTopology,
    config: dict,
    extent_px: float,
    image_width: int,
    image_height: int,
) -> tuple[np.ndarray, float, dict]:
    """Research opt-in ``ink_completion_px`` (see RESEARCH_OPT_IN_KEYS): returns the mask on a
    canvas enlarged by ``extent_px`` above and below, with the accepted ink components added,
    its new ``origin_n``, and a summary."""
    summary = {"ink_completion_px": float(extent_px), "ink_completion_added_components": 0,
               "ink_completion_added_px": 0}
    clip = bool(config.get("ink_completion_clip"))
    if clip:
        summary.update({"ink_completion_clipped_components": 0, "ink_completion_clipped_px": 0})
    bright = config.get(_RESEARCH_BRIGHT_IMAGE)
    if bright is None or extent_px <= 0 or not mask.any():
        return mask, origin_n, summary
    pad = int(math.ceil(extent_px))
    height, width = mask.shape
    rect = {"s_min": float(origin_s), "s_max": float(origin_s) + width,
            "n_min": float(origin_n) - pad, "n_max": float(origin_n) + height + pad}
    local = _remap_local_crop(bright, topology, rect, int(np.median(bright)))
    canvas = np.zeros(local.shape, dtype=np.uint8)
    rows = min(height, local.shape[0] - pad)
    cols = min(width, local.shape[1])
    canvas[pad:pad + rows, :cols] = mask[:rows, :cols]
    _, ink = cv2.threshold(local, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    others = (config.get(_RESEARCH_OTHER_POLYLINES) or {}).get(id(topology), ())
    owner_map = config.get(_RESEARCH_OWNER_MAP) if clip else None
    mine = (config.get(_RESEARCH_OWNER_LABEL) or {}).get(id(topology)) if clip else None
    owned_px = None  # canvas pixel -> nearer this line's baseline (computed when first needed)
    for label_index in range(1, count):
        x_val, y_val, w_val, h_val, _ = (int(v) for v in stats[label_index])
        reaches_edge = y_val == 0 or y_val + h_val >= local.shape[0]
        if reaches_edge and (owner_map is None or mine is None):
            continue  # reaches the enlarged canvas's edge: more than extent_px beyond the mask
        own = labels[y_val:y_val + h_val, x_val:x_val + w_val] == label_index
        window = canvas[y_val:y_val + h_val, x_val:x_val + w_val]
        inside = window[own] > 0
        if not inside.any() or inside.all():
            continue  # does not touch the mask, or is already in it
        if reaches_edge:  # ink_completion_clip: this line's side of the component, where it joins the mask
            if owned_px is None:
                map_x, map_y = _research_local_maps(topology, origin_s, float(origin_n) - pad, local.shape[1], local.shape[0])
                px = np.clip(np.rint(map_x).astype(np.int32), 0, owner_map.shape[1] - 1)
                py = np.clip(np.rint(map_y).astype(np.int32), 0, owner_map.shape[0] - 1)
                owned_px = owner_map[py, px] == mine
            part = own & owned_px[y_val:y_val + h_val, x_val:x_val + w_val] & (window == 0)
            if not part.any():
                continue
            pieces, piece_labels = cv2.connectedComponents(part.astype(np.uint8), connectivity=8)
            near_mask = cv2.dilate((window > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            keep = np.isin(piece_labels, np.unique(piece_labels[near_mask & part]))
            keep &= part
            if not keep.any():
                continue
            summary["ink_completion_clipped_px"] += int(keep.sum())
            window[keep] = 255
            summary["ink_completion_clipped_components"] += 1
            continue
        if others:
            station = float(origin_s) + float(centroids[label_index][0])
            normal_offset = float(origin_n) - pad + float(centroids[label_index][1])
            page_point = _local_to_page_point(topology, station, normal_offset, image_width, image_height)
            if any(nearest_point_on_polyline(page_point, points).distance < abs(normal_offset) for points in others):
                continue  # nearer another line: not this line's ink
        summary["ink_completion_added_px"] += int((~inside).sum())
        window[own] = 255
        summary["ink_completion_added_components"] += 1
    return canvas, float(origin_n) - pad, summary


def _research_ink_end(
    mask: np.ndarray,
    *,
    rects: list[dict],
    origin_s: float,
    origin_n: float,
    topology: BaselineTopology,
    config: dict,
    pitch_ratio: float,
    image_width: int,
    image_height: int,
) -> tuple[np.ndarray, float, dict]:
    """Research opt-in ``ink_end_pitch`` (see RESEARCH_OPT_IN_KEYS): returns the mask, on a canvas
    reaching ``pitch_ratio`` x the line's pitch past both ends of the mask when ink was added (else
    the mask unchanged), the canvas's ``origin_s``, and a summary. Rows are not changed."""
    summary = {"ink_end_pitch": float(pitch_ratio), "ink_end_added_components": 0,
               "ink_end_bridged_components": 0, "ink_end_added_px": 0, "ink_end_skipped": None}

    def unchanged(reason: str | None) -> tuple[np.ndarray, float, dict]:
        summary["ink_end_skipped"] = reason
        return mask, origin_s, summary

    bright = config.get(_RESEARCH_BRIGHT_IMAGE)
    if bright is None or pitch_ratio <= 0 or not mask.any():
        return unchanged("no_image_or_mask")
    if topology.is_closed or len(topology.normalized_points) < 2 or topology.baseline_length <= 1e-6:
        return unchanged("no_open_ends")
    centres = np.sort(np.asarray([(float(r["s_min"]) + float(r["s_max"])) / 2.0 for r in rects], dtype=np.float64))
    steps = np.diff(centres)
    steps = steps[steps > 1.0]
    if len(rects) < 3 or steps.size < 2:
        return unchanged("too_few_rects")
    pitch = float(np.median(steps))
    reach = int(math.ceil(pitch_ratio * pitch))
    max_gap = 0.5 * pitch
    min_area = max(6.0, (0.1 * pitch) ** 2)
    columns = np.flatnonzero(mask.max(axis=0) > 0)
    mask_rows = np.flatnonzero(mask.max(axis=1) > 0)
    c0, c1 = int(columns[0]), int(columns[-1])
    row_lo, row_hi = int(mask_rows[0]) - 2, int(mask_rows[-1]) + 2
    height = mask.shape[0]
    span = c1 - c0 + 1
    new_origin_s = float(origin_s) + c0 - reach
    new_width = span + 2 * reach
    median = config.get(_RESEARCH_BRIGHT_MEDIAN)
    if median is None:
        median = int(np.median(bright))
    local = _remap_local_crop(bright, topology, {"s_min": new_origin_s, "s_max": new_origin_s + new_width,
                                                 "n_min": float(origin_n), "n_max": float(origin_n) + height}, median)
    canvas = np.zeros(local.shape, dtype=np.uint8)
    canvas[:height, reach:reach + span] = mask[:, c0:c1 + 1]
    _, ink = cv2.threshold(local, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    own_points = [list(map(float, point)) for point in topology.normalized_points]
    others = (config.get(_RESEARCH_OTHER_POLYLINES) or {}).get(id(topology), ())
    first, last = reach, reach + span - 1  # canvas columns of the mask's first and last column
    kernel = np.ones((3, 3), np.uint8)
    sides: dict[str, list[int]] = {"right": [], "left": []}
    for label_index in range(1, count):
        x_val, _, w_val, _, _ = (int(v) for v in stats[label_index])
        beyond_right, beyond_left = x_val + w_val - 1 > last, x_val < first
        if beyond_right != beyond_left:  # else inside the span (ink completion's business) or spanning it
            sides["right" if beyond_right else "left"].append(label_index)
    for side, group in sides.items():
        parts = []
        for label_index in group:  # only the part beyond the mask's end: the span stays as it is
            x_val, y_val, w_val, h_val, _ = (int(v) for v in stats[label_index])
            lo_col, hi_col = (last + 1, x_val + w_val) if side == "right" else (x_val, first)
            part = labels[y_val:y_val + h_val, lo_col:hi_col] == label_index
            rows, cols = np.flatnonzero(part.any(axis=1)), np.flatnonzero(part.any(axis=0))
            top, left = y_val + int(rows[0]), lo_col + int(cols[0])
            sub = part[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
            parts.append((label_index, top, left, sub))
        parts.sort(key=lambda item: item[2] if side == "right" else -(item[2] + item[3].shape[1]))
        edge = last if side == "right" else first
        for label_index, top, left, sub in parts:
            bottom, right = top + sub.shape[0] - 1, left + sub.shape[1] - 1
            if left <= 0 or right >= canvas.shape[1] - 1:
                continue  # runs on to the canvas's end: further than the reach
            if top <= 0 or bottom >= canvas.shape[0] - 1 or top < row_lo or bottom > row_hi:
                continue  # leaves the mask's rows
            around = cv2.dilate(np.pad(sub.astype(np.uint8), 1), kernel) > 0
            touching = bool((canvas[top - 1:bottom + 2, left - 1:right + 2][around] > 0).any())
            shared = None
            if not touching:
                gap = left - edge - 1 if side == "right" else edge - right - 1
                if gap < 0 or gap > max_gap or int(sub.sum()) < min_area:
                    continue
                band = canvas[:, max(0, edge - int(math.ceil(pitch)) + 1):edge + 1] if side == "right" \
                    else canvas[:, edge:edge + int(math.ceil(pitch))]
                band_rows = np.flatnonzero(band.max(axis=1) > 0)
                if band_rows.size == 0:
                    continue
                shared = (max(int(band_rows[0]), top), min(int(band_rows[-1]), bottom))
                if shared[0] > shared[1]:
                    continue  # no rows in common with the line's end: not its continuation
            ys, xs = np.nonzero(sub)
            station = new_origin_s + left + float(xs.mean())
            normal_offset = float(origin_n) + top + float(ys.mean())
            page_point = _local_to_page_point(topology, station, normal_offset, image_width, image_height)
            own_distance = nearest_point_on_polyline(page_point, own_points).distance
            if any(nearest_point_on_polyline(page_point, points).distance < own_distance for points in others):
                continue  # nearer another line: not this line's ink
            window = canvas[top:bottom + 1, left:right + 1]
            summary["ink_end_added_px"] += int((window[sub] == 0).sum())
            window[sub] = 255
            if shared is not None:
                if side == "right":
                    canvas[shared[0]:shared[1] + 1, edge + 1:left] = 255
                else:
                    canvas[shared[0]:shared[1] + 1, right + 1:edge] = 255
                summary["ink_end_bridged_components"] += 1
            summary["ink_end_added_components"] += 1
            edge = max(edge, right) if side == "right" else min(edge, left)
    if summary["ink_end_added_components"] == 0:
        return unchanged(None)
    return canvas, new_origin_s, summary


def _build_local_polygon(
    topology: BaselineTopology,
    rects: list[dict],
    config: dict,
    processing_image: np.ndarray,
    image_width: int,
    image_height: int,
    debug_line_dir: Path | None = None,
    character_boxes: list[list[float]] | None = None,
) -> tuple[list[list[int]], dict]:
    baseline_length = max(float(topology.baseline_length), 1.0)
    # v3: drawn character boxes. Empty for v1/v2 and for lines without boxes: then nothing below changes.
    box_rects = _character_box_rects(character_boxes or [], topology)
    character_box_summary = {}
    if box_rects:
        # A heatmap component mostly inside the drawn boxes is the detector's version of a boxed
        # character (or a blob the annotator replaced): the box supersedes it. A component that only
        # partly overlaps a box (one blob over several characters) is kept for its unboxed part.
        kept_rects = [rect for rect in rects if _component_share_inside_boxes(rect, character_boxes) <= 0.5]
        character_box_summary = {
            "character_box_mode": config.get("character_box_mode"),
            "character_box_count": len(box_rects),
            "character_box_superseded_component_count": len(rects) - len(kept_rects),
        }
        rects = kept_rects
        box_rects = _normalised_rects_for_topology(box_rects, topology)
        for rect in box_rects:
            # A closed ring's seam splits a box in two pieces that keep the box's centre station; each
            # piece's centre (used to link it to its neighbours) must lie within the piece.
            middle = (rect["s_min"] + rect["s_max"]) / 2.0
            center = float(rect["center_station"])
            if topology.is_closed and baseline_length > 0:
                center -= round((center - middle) / baseline_length) * baseline_length
            rect["center_station"] = min(max(center, rect["s_min"]), rect["s_max"])
    rects = _normalised_rects_for_topology(rects, topology)
    _debug_write_local_rects(debug_line_dir, "01_assigned_local_rects", rects, {"baseline_length_px": baseline_length})
    anchor_rects, endpoint_anchor_summary = _baseline_endpoint_anchor_rects(topology, rects, config)
    if anchor_rects:
        rects = [*rects, *anchor_rects]
    cleanup_summary = {
        "local_cleanup_model": LOCAL_CLEANUP_MODEL,
        "local_cleanup_input_component_count": len(rects),
        "local_cleanup_output_component_count": 0,
        "local_cleanup_empty_component_count": 0,
        "local_cleanup_removed_boundary_component_count": 0,
        "local_cleanup_foreground_component_count": 0,
        "local_cleanup_top_trim_px_total": 0,
        "local_cleanup_bottom_trim_px_total": 0,
    }
    if rects:
        rects, cleanup_summary = _clean_component_rects_in_local_space(
            processing_image,
            topology,
            rects,
            config,
        )
    _debug_write_local_rects(debug_line_dir, "02_after_local_cleanup_rects", rects, cleanup_summary)
    image_fallback_summary = _image_fallback_base_summary(config)
    anchor_window_clip_summary = _anchor_window_clip_base_summary(config)
    used_image_fallback = False
    used_minimum_band_fallback = False
    fallback_used = False
    # v3: where drawn boxes replaced all of a line's detected components, the boxes are its content; a
    # line that had no detected component of its own (or lost them to the cleanup) falls back as in v2.
    boxes_replaced_detection = bool(character_box_summary.get("character_box_superseded_component_count"))
    if not rects and not (box_rects and boxes_replaced_detection):
        trigger_reason = (
            "no_assigned_heatmap_components"
            if int(cleanup_summary["local_cleanup_input_component_count"]) == 0
            else "heatmap_components_removed_by_cleanup"
        )
        image_fallback_rects, image_fallback_summary = _image_fallback_rects_from_local_binarization(
            processing_image,
            topology,
            config,
            trigger_reason=trigger_reason,
            debug_line_dir=debug_line_dir,
        )
        if image_fallback_rects:
            rects = image_fallback_rects
            used_image_fallback = True
            fallback_used = True

    if rects:
        should_clip, clip_skip_reason = _should_apply_anchor_window_clip(topology, rects, used_image_fallback, config)
        if should_clip:
            clipped_rects, anchor_window_clip_summary = _clip_rects_to_anchor_windows(rects, topology, config)
            if clipped_rects:
                rects = clipped_rects
        else:
            anchor_window_clip_summary["anchor_window_clip_input_rect_count"] = len(rects)
            anchor_window_clip_summary["anchor_window_clip_anchor_count"] = len(_line_anchor_local_points(topology))
            anchor_window_clip_summary["anchor_window_clip_skip_reason"] = clip_skip_reason
    _debug_write_local_rects(debug_line_dir, "04_after_anchor_window_clip_rects", rects, anchor_window_clip_summary)
    # v3: the detected components (not the heuristic endpoint anchors) keep their shape inside a box's
    # span; the boxes join the components after the cleanup and the clip, which never alter them.
    detected_rects = [rect for rect in rects if rect.get("component_projection_model") != ENDPOINT_ANCHOR_MODEL]
    rects = [*rects, *box_rects]

    if not rects:
        half_width = float(config["minimum_half_width_px"])
        rects = [
            {
                "s_min": 0.0,
                "s_max": baseline_length,
                "n_min": -half_width,
                "n_max": half_width,
                "center_station": baseline_length / 2.0,
                "center_normal": 0.0,
            }
        ]
        fallback_used = True
        used_minimum_band_fallback = True
    _debug_write_local_rects(debug_line_dir, "04b_minimum_band_or_final_rects", rects, {"minimum_band_fallback_used": used_minimum_band_fallback})

    # The line's band height comes from its detected components (boxes only when there are none), so a
    # drawn box changes the polygon over its own span only.
    half_width = _estimate_half_width([rect for rect in rects if not rect.get("character_box")] or rects, config)
    final_normal_pad_px, final_station_pad_px = _final_mask_padding_px(config, topology)
    margin_s = float(config["local_canvas_margin_px"]) + max(0.0, final_station_pad_px)
    margin_n = float(config["local_canvas_margin_px"]) + max(0.0, final_normal_pad_px)
    if topology.is_closed:
        min_s = 0.0
        max_s = baseline_length
    else:
        min_s = min(rect["s_min"] for rect in rects)
        max_s = max(rect["s_max"] for rect in rects)
    min_n = min(rect["n_min"] for rect in rects)
    max_n = max(rect["n_max"] for rect in rects)
    origin_s = math.floor(min_s - margin_s)
    origin_n = math.floor(min_n - margin_n)
    width = max(2, int(math.ceil(max_s - origin_s + margin_s)))
    height = max(2, int(math.ceil(max_n - origin_n + margin_n)))
    mask = np.zeros((height, width), dtype=np.uint8)

    ordered_rects = sorted(rects, key=lambda item: ((item["s_min"] + item["s_max"]) / 2.0, item["center_normal"]))
    for rect in ordered_rects:
        _draw_component_mask(mask, rect, origin_s, origin_n)
    # v3: bridges join the detected components (and anchors) exactly as in v2; a drawn box sits on
    # top of the bridge that crosses its span, and is linked to its neighbours below.
    bridge_rects = [rect for rect in ordered_rects if not rect.get("character_box")] or ordered_rects
    for left_rect, right_rect in zip(bridge_rects, bridge_rects[1:]):
        gap = right_rect["s_min"] - left_rect["s_max"]
        if gap <= 0.0:
            continue
        if config["bridge_all_component_groups"] or gap <= float(config["bridge_gap_px"]):
            _draw_bridge(mask, left_rect, right_rect, origin_s=origin_s, origin_n=origin_n, half_width=half_width)
    if box_rects:
        # v3: each box is linked to its neighbours along the line, from its centre to the neighbour's
        # near edge (a neighbouring box's centre), at the heights both share, so it never ends up a
        # separate piece of the mask (two boxes on a tilted line can overlap in station, get no bridge,
        # and yet not touch) and the link is never taller than either.
        for index, rect in enumerate(ordered_rects):
            if not rect.get("character_box"):
                continue
            for other_index in (index - 1, index + 1):
                if not 0 <= other_index < len(ordered_rects):
                    continue
                other = ordered_rects[other_index]
                if other.get("character_box"):
                    station_edge = other["center_station"]
                else:
                    station_edge = other["s_min"] if other_index > index else other["s_max"]
                low, high = max(rect["n_min"], other["n_min"]), min(rect["n_max"], other["n_max"])
                if high <= low:  # no shared height: a thin connector between the two centres' heights
                    low = min(rect["center_normal"], other["center_normal"]) - 1.0
                    high = max(rect["center_normal"], other["center_normal"]) + 1.0
                link = {
                    "s_min": min(rect["center_station"], station_edge),
                    "s_max": max(rect["center_station"], station_edge),
                    "n_min": low,
                    "n_max": high,
                }
                _draw_rect(mask, link, origin_s, origin_n)
    if topology.is_closed and len(bridge_rects) >= 2:
        first_rect = bridge_rects[0]
        last_rect = bridge_rects[-1]
        seam_gap = (first_rect["s_min"] + baseline_length) - last_rect["s_max"]
        if seam_gap > 0.0 and (config["bridge_all_component_groups"] or seam_gap <= float(config["bridge_gap_px"])):
            left_bridge = {
                **last_rect,
                "s_min": last_rect["s_max"],
                "s_max": baseline_length,
                "center_normal": (last_rect["center_normal"] + first_rect["center_normal"]) / 2.0,
            }
            right_bridge = {
                **first_rect,
                "s_min": 0.0,
                "s_max": first_rect["s_min"],
                "center_normal": (last_rect["center_normal"] + first_rect["center_normal"]) / 2.0,
            }
            _draw_rect(mask, left_bridge, origin_s, origin_n)
            _draw_rect(mask, right_bridge, origin_s, origin_n)

    mask = _apply_final_mask_padding(
        mask,
        origin_s=origin_s,
        topology=topology,
        baseline_length=baseline_length,
        config=config,
    )
    ink_completion_summary = {}
    envelope_summary = {}
    if config.get("column_envelope"):  # research opt-in, absent by default
        envelope, envelope_origin_n, envelope_summary = _research_column_envelope(
            rects, origin_s=origin_s, width=width, topology=topology, baseline_length=baseline_length, config=config,
        )
        if envelope is not None and envelope.any():
            mask, origin_n = envelope, envelope_origin_n
    if config.get("ink_completion_px"):  # research opt-in, absent by default
        mask, origin_n, ink_completion_summary = _research_ink_completion(
            mask, origin_s=origin_s, origin_n=origin_n, topology=topology, config=config,
            extent_px=float(config["ink_completion_px"]), image_width=image_width, image_height=image_height,
        )
    ink_end_summary = {}
    if config.get("ink_end_pitch"):  # research opt-in, absent by default
        mask, origin_s, ink_end_summary = _research_ink_end(
            mask, rects=rects, origin_s=origin_s, origin_n=origin_n, topology=topology, config=config,
            pitch_ratio=float(config["ink_end_pitch"]), image_width=image_width, image_height=image_height,
        )
    if box_rects:
        # v3 "replace": over each box's span along the line, the mask is the box (filled), the part of
        # the mask within the box's extent across the line (bridges and links stay connected), and the
        # detected components' own shapes; heuristic pads, anchors and ink above or below are cut.
        boxes_mask = np.zeros_like(mask)
        detected_mask = np.zeros_like(mask)
        for rect in box_rects:
            _draw_component_mask(boxes_mask, rect, origin_s, origin_n)
        for rect in detected_rects:
            _draw_component_mask(detected_mask, {**rect, "station_pad": 0.0, "normal_pad": 0.0}, origin_s, origin_n)
        row_normals = np.arange(mask.shape[0], dtype=float)[:, None] + float(origin_n)
        for rect in box_rects:
            col_start = max(0, int(math.floor(rect["s_min"] - origin_s)))
            col_end = min(mask.shape[1], int(math.ceil(rect["s_max"] - origin_s)) + 1)
            if col_end <= col_start:
                continue
            within_box_rows = (row_normals >= rect["n_min"]) & (row_normals <= rect["n_max"])
            span = np.where(within_box_rows, mask[:, col_start:col_end], 0)
            span = np.maximum(span, boxes_mask[:, col_start:col_end])
            mask[:, col_start:col_end] = np.maximum(span, detected_mask[:, col_start:col_end])
    local_s_min, local_s_max, local_n_min, local_n_max = _mask_local_bounds(
        mask,
        origin_s=origin_s,
        origin_n=origin_n,
        fallback_s_min=min_s,
        fallback_s_max=max_s,
        fallback_n_min=min_n,
        fallback_n_max=max_n,
        topology=topology,
        baseline_length=baseline_length,
    )

    local_polygon = _contour_to_local_polygon(mask, config)
    _debug_write_final_local_mask(
        debug_line_dir,
        mask,
        local_polygon,
        {
            "local_s_min": float(local_s_min),
            "local_s_max": float(local_s_max),
            "local_n_min": float(local_n_min),
            "local_n_max": float(local_n_max),
            "origin_s": float(origin_s),
            "origin_n": float(origin_n),
        },
    )
    if local_polygon is None or len(local_polygon) < 3:
        polygon = _fallback_band_polygon(topology, half_width, image_width, image_height)
        fallback_used = True
        _debug_write_final_page_coords(debug_line_dir, processing_image, topology, polygon, {"fallback_used": True, "fallback_reason": "empty_local_mask"})
        return polygon, {
            **cleanup_summary,
            **character_box_summary,
            **endpoint_anchor_summary,
            **image_fallback_summary,
            **anchor_window_clip_summary,
            **ink_completion_summary,
            **envelope_summary,
            **ink_end_summary,
            "fallback_used": fallback_used,
            "fallback_reason": "empty_local_mask",
            "component_projection_model": IMAGE_FALLBACK_MODEL if used_image_fallback else COMPONENT_PROJECTION_MODEL,
            "image_fallback_used": used_image_fallback,
            "minimum_band_fallback_used": used_minimum_band_fallback,
            "local_canvas_width_px": width,
            "local_canvas_height_px": height,
            "local_polygon_point_count": 0,
            "page_polygon_point_count": len(polygon),
            "line_half_width_px": half_width,
            "final_mask_normal_pad_px": float(final_normal_pad_px),
            "final_mask_station_pad_px": float(final_station_pad_px),
        }

    max_polygon_points = max(8, int(config["max_polygon_points"]))
    adaptive_step = max(
        float(config["minimum_page_mapping_step_px"]),
        baseline_length / max(max_polygon_points / 2.0, 1.0),
    )
    mapped_local_polygon = _densify_local_polygon(local_polygon, adaptive_step)
    page_points = []
    for x_val, y_val in mapped_local_polygon:
        page_points.append(
            _local_to_page_point(
                topology,
                float(origin_s + x_val),
                float(origin_n + y_val),
                image_width,
                image_height,
            )
        )
    page_points = _dedupe_adjacent(page_points)
    if len(page_points) < 4:
        page_points = _fallback_band_polygon(topology, half_width, image_width, image_height)
        fallback_used = True
        used_minimum_band_fallback = True

    _debug_write_final_page_coords(
        debug_line_dir,
        processing_image,
        topology,
        page_points,
        {
            "fallback_used": fallback_used,
            "image_fallback_used": used_image_fallback,
            "minimum_band_fallback_used": used_minimum_band_fallback,
            "local_s_min": float(local_s_min),
            "local_s_max": float(local_s_max),
            "local_n_min": float(local_n_min),
            "local_n_max": float(local_n_max),
        },
    )
    return page_points, {
        **cleanup_summary,
        **character_box_summary,
        **endpoint_anchor_summary,
        **image_fallback_summary,
        **anchor_window_clip_summary,
        **ink_completion_summary,
        **envelope_summary,
        **ink_end_summary,
        "fallback_used": fallback_used,
        "fallback_reason": (
            "image_adaptive_binarization_no_assigned_components"
            if used_image_fallback
            else "no_assigned_components"
            if used_minimum_band_fallback
            else None
        ),
        "component_projection_model": IMAGE_FALLBACK_MODEL if used_image_fallback else COMPONENT_PROJECTION_MODEL,
        "image_fallback_used": used_image_fallback,
        "minimum_band_fallback_used": used_minimum_band_fallback,
        "local_canvas_width_px": width,
        "local_canvas_height_px": height,
        "local_polygon_point_count": int(len(local_polygon)),
        "mapped_local_polygon_point_count": int(len(mapped_local_polygon)),
        "page_polygon_point_count": int(len(page_points)),
        "line_half_width_px": half_width,
        "final_mask_normal_pad_px": float(final_normal_pad_px),
        "final_mask_station_pad_px": float(final_station_pad_px),
        "local_mask_foreground_pixel_count": int(np.count_nonzero(mask)),
        "local_mask_background_fraction": float(1.0 - (np.count_nonzero(mask) / mask.size)) if mask.size else None,
        "local_s_min": float(local_s_min),
        "local_s_max": float(local_s_max),
        "local_n_min": float(local_n_min),
        "local_n_max": float(local_n_max),
    }


def _assign_components_to_lines(
    boxes: list[dict],
    topologies: dict[int, BaselineTopology],
    config: dict,
) -> tuple[dict[int, list[dict]], dict]:
    assignments = {line_numeric_id: [] for line_numeric_id in topologies}
    rejected_counts = {"too_far_from_baseline": 0, "no_baseline": 0}
    assigned_distances = []
    ambiguous_component_count = 0
    split_component_count = 0
    ambiguous_component_unsplit_count = 0
    baseline_candidates = _baseline_candidate_index(topologies, config)
    for box in boxes:
        if config["ambiguous_component_split_enabled"]:
            ambiguous_candidate_line_ids = _ambiguous_overlap_candidate_line_ids(box, baseline_candidates)
            if len(ambiguous_candidate_line_ids) > 1:
                candidate_line_ids, split_boxes = _split_box_by_nearest_baseline(box, baseline_candidates, config)
            else:
                candidate_line_ids, split_boxes = [], []
            if len(candidate_line_ids) > 1:
                ambiguous_component_count += 1
                if split_boxes:
                    split_component_count += len(split_boxes)
                    source_best_distance = float("inf")
                    for line_numeric_id, split_box in split_boxes:
                        nearest = nearest_point_on_polyline(split_box["center"], topologies[line_numeric_id].normalized_points)
                        threshold = _component_assignment_distance_threshold(
                            split_box,
                            topologies[line_numeric_id],
                            config,
                        )
                        if nearest.distance > threshold:
                            rejected_counts["too_far_from_baseline"] += 1
                            continue
                        component = _component_local_rect(split_box, topologies[line_numeric_id], config)
                        component["baseline_distance"] = float(nearest.distance)
                        component["ambiguous_component_split_model"] = AMBIGUOUS_COMPONENT_SPLIT_MODEL
                        assignments[line_numeric_id].append(component)
                        source_best_distance = min(source_best_distance, float(nearest.distance))
                    if math.isfinite(source_best_distance):
                        assigned_distances.append(source_best_distance)
                    else:
                        rejected_counts["too_far_from_baseline"] += 1
                    continue
                ambiguous_component_unsplit_count += 1

        best_line_id = None
        best_distance = float("inf")
        assignment_candidate_line_ids = _assignment_candidate_line_ids(box, baseline_candidates)
        if not assignment_candidate_line_ids:
            if baseline_candidates:
                rejected_counts["too_far_from_baseline"] += 1
            else:
                rejected_counts["no_baseline"] += 1
            continue
        for line_numeric_id in assignment_candidate_line_ids:
            topology = topologies[line_numeric_id]
            nearest = nearest_point_on_polyline(box["center"], topology.normalized_points)
            if nearest.distance < best_distance:
                best_distance = float(nearest.distance)
                best_line_id = line_numeric_id
        if best_line_id is None:
            rejected_counts["no_baseline"] += 1
            continue
        threshold = _component_assignment_distance_threshold(box, topologies[best_line_id], config)
        if best_distance > threshold:
            rejected_counts["too_far_from_baseline"] += 1
            continue
        component = _component_local_rect(box, topologies[best_line_id], config)
        component["baseline_distance"] = best_distance
        assignments[best_line_id].append(component)
        assigned_distances.append(best_distance)

    summary = {
        "assigned_box_count": len(assigned_distances),
        "rejected_box_count": int(sum(rejected_counts.values())),
        "rejected_box_counts_by_reason": rejected_counts,
        "heatmap_box_assignment_rate": (len(assigned_distances) / len(boxes)) if boxes else None,
        "max_assignment_distance": max(assigned_distances) if assigned_distances else None,
        "mean_assignment_distance": float(np.mean(assigned_distances)) if assigned_distances else None,
        "ambiguous_component_split_model": AMBIGUOUS_COMPONENT_SPLIT_MODEL,
        "ambiguous_component_count": ambiguous_component_count,
        "ambiguous_component_split_output_count": split_component_count,
        "ambiguous_component_unsplit_count": ambiguous_component_unsplit_count,
    }
    return assignments, summary


def _write_result_xml(
    *,
    source_xml_path: Path,
    output_xml_path: Path,
    polygons_by_line_numeric_id: dict[int, list[list[int]]],
) -> tuple[ET.ElementTree, list[dict]]:
    tree = ET.parse(source_xml_path)
    root = tree.getroot()
    ET.register_namespace("", PAGE_XML_NAMESPACE)
    remove_textline_coords(root)
    line_metadata = set_textline_coords_by_numeric_id(root, polygons_by_line_numeric_id)
    if hasattr(ET, "indent"):
        ET.indent(tree, space="\t", level=0)
    output_xml_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_xml_path, encoding="utf-8", xml_declaration=True)
    return tree, line_metadata


class LocalPolygonsStableUnwrapStrategy:
    name = "local_polygons_stable_unwrap_v1"
    research_role_independent = True
    production_role_independent = True

    def apply(self, request: TextLineSegmentationRequest) -> TextLineSegmentationResult:
        config = _normalise_config(dict(request.strategy_config or {}))
        source_xml_path = Path(request.source_pagexml_path)
        output_xml_path = Path(request.output_pagexml_path)
        metadata_path = Path(request.metadata_path) if request.metadata_path is not None else None
        output_xml_path.parent.mkdir(parents=True, exist_ok=True)

        records = load_baseline_records(source_xml_path, include_empty_text_lines=config["include_empty_text_lines"])
        topologies = _topologies_for_records(records, config)
        source_line_count = len(records)
        processing_image = _load_processing_image(Path(request.page_image_path))
        config["page_median_color"] = _page_median_color(processing_image, config)
        image_height, image_width = processing_image.shape[:2]
        boxes, box_summary = _heatmap_boxes(
            Path(request.page_image_path),
            Path(request.heatmap_path),
            config["BINARIZE_THRESHOLD"],
        )
        assignments, assignment_summary = _assign_components_to_lines(boxes, topologies, config)
        _debug_write_page_assignment_overview(processing_image, boxes, topologies, assignments, config)
        if config.get("column_envelope") or config.get("ink_completion_clip"):
            # research opt-in: nearest-baseline ownership of every page pixel
            config[_RESEARCH_OWNER_MAP], config[_RESEARCH_OWNER_LABEL] = _research_owner_map(
                topologies, processing_image.shape[:2])
        if config.get("ink_completion_px") or config.get("column_envelope") or config.get("ink_end_pitch"):
            # research opt-in: dark-in-every-channel image
            colour = cv2.imread(str(request.page_image_path), cv2.IMREAD_COLOR)
            config[_RESEARCH_BRIGHT_IMAGE] = colour.max(axis=2) if colour is not None else None
            if config.get("ink_end_pitch") and colour is not None:
                config[_RESEARCH_BRIGHT_MEDIAN] = int(np.median(config[_RESEARCH_BRIGHT_IMAGE]))
        if config.get("cleanup_ownership_gate") or config.get("ink_completion_px") or config.get("ink_end_pitch"):
            # research opt-in: other lines' polylines
            polylines = {line_id: [list(map(float, p)) for p in t.normalized_points] for line_id, t in topologies.items()}
            config[_RESEARCH_OTHER_POLYLINES] = {
                id(t): [pts for other_id, pts in polylines.items() if other_id != line_id and pts]
                for line_id, t in topologies.items()
            }

        polygons_by_line_numeric_id = {}
        line_details: dict[int, dict] = {}
        repairs = {key: config[key] for key in TOPOLOGY_REPAIR_KEYS if config.get(key)}
        topology_repairs_metadata = {"baseline_topology_repairs": repairs} if repairs else {}
        for line_numeric_id, topology in topologies.items():
            components = assignments.get(line_numeric_id, [])
            debug_line_dir = _debug_line_dir(config, line_numeric_id, topology)
            if debug_line_dir is not None:
                _debug_write_json(
                    debug_line_dir / "00_line_inputs.json",
                    {
                        "line_numeric_id": int(line_numeric_id),
                        "line_kind": topology.line_kind,
                        "topology": topology.to_metadata(),
                        "assigned_component_count": len(components),
                        "assigned_components": components,
                    },
                )
            polygon, polygon_summary = _build_local_polygon(
                topology,
                components,
                config,
                processing_image,
                image_width,
                image_height,
                debug_line_dir=debug_line_dir,
                character_boxes=_line_character_boxes(config, line_numeric_id),
            )
            polygons_by_line_numeric_id[line_numeric_id] = polygon
            line_details[line_numeric_id] = {
                "line_kind": topology.line_kind,
                "topology": topology.to_metadata(),
                "reading_direction_annotation": _reading_annotation_for_line(config, line_numeric_id),
                "debug_artifact_dir": str(debug_line_dir.resolve()) if debug_line_dir is not None else None,
                "crop_model": LOCAL_POLYGON_CROP_MODEL,
                "crop_ablation_model": CROP_ABLATION_MODEL,
                "component_projection_model": COMPONENT_PROJECTION_MODEL,
                "local_cleanup_model": LOCAL_CLEANUP_MODEL,
                "assigned_component_count": len(components),
                "rejected_component_counts_by_reason": assignment_summary["rejected_box_counts_by_reason"],
                **polygon_summary,
                **topology_repairs_metadata,
            }

        tree, line_metadata = _write_result_xml(
            source_xml_path=source_xml_path,
            output_xml_path=output_xml_path,
            polygons_by_line_numeric_id=polygons_by_line_numeric_id,
        )
        for item in line_metadata:
            item.update(line_details.get(int(item["line_numeric_id"]), {}))
        prepared_line_count = sum(1 for item in line_metadata if item["coords_points"])
        image_fallback_line_count = sum(1 for item in line_metadata if item.get("image_fallback_used"))
        minimum_band_fallback_line_count = sum(
            1 for item in line_metadata if item.get("minimum_band_fallback_used")
        )
        anchor_window_clip_line_count = sum(1 for item in line_metadata if item.get("anchor_window_clip_used"))
        character_box_line_count = sum(1 for item in line_metadata if item.get("character_box_count"))
        topology_counts = {}
        normalization_counts = {}
        for topology in topologies.values():
            topology_counts[topology.line_kind] = topology_counts.get(topology.line_kind, 0) + 1
            for action in topology.normalization_actions:
                normalization_counts[action] = normalization_counts.get(action, 0) + 1
        geometry_summary = {
            "geometry_source": "baseline_heatmap",
            "line_segmentation_strategy_name": self.name,
            "prepared_line_count": prepared_line_count,
            "source_text_line_count": source_line_count,
            "source_line_coverage": (prepared_line_count / source_line_count) if source_line_count else None,
            "used_legacy_axis_bound_delegate": False,
            "implementation_lineage": "frozen_from_local_polygons_v1_on_2026_05_30",
            "production_coupled": False,
            "crop_ablation_model": CROP_ABLATION_MODEL,
            "crop_model_counts": {LOCAL_POLYGON_CROP_MODEL: prepared_line_count},
            "component_projection_model": COMPONENT_PROJECTION_MODEL,
            "local_cleanup_model": LOCAL_CLEANUP_MODEL,
            "image_fallback_model": IMAGE_FALLBACK_MODEL,
            "image_fallback_enabled": bool(config["image_fallback_when_no_heatmap_components"]),
            "image_fallback_line_count": int(image_fallback_line_count),
            "anchor_window_clip_model": ANCHOR_WINDOW_CLIP_MODEL,
            "anchor_window_clip_enabled": bool(config["anchor_window_clip_enabled"]),
            "anchor_window_clip_line_count": int(anchor_window_clip_line_count),
            "minimum_band_fallback_line_count": int(minimum_band_fallback_line_count),
            **({"character_box_mode": config.get("character_box_mode"),
                "character_box_line_count": int(character_box_line_count)} if config.get("character_box_mode") else {}),
            "topology_counts": topology_counts,
            "normalization_action_counts": normalization_counts,
            "orientation_policy": {
                "reading_order": config["reading_order"],
                "circular_direction": config["circular_direction"],
            },
        }
        geometry_summary.update(box_summary)
        geometry_summary.update(assignment_summary)

        if hasattr(ET, "indent"):
            ET.indent(tree, space="\t", level=0)
        tree.write(output_xml_path, encoding="utf-8", xml_declaration=True)

        result = TextLineSegmentationResult(
            strategy_name=self.name,
            source_pagexml_path=str(source_xml_path.resolve()),
            output_pagexml_path=str(output_xml_path.resolve()),
            page_image_path=str(Path(request.page_image_path).resolve()),
            heatmap_path=str(Path(request.heatmap_path).resolve()),
            metadata_path=str(metadata_path.resolve()) if metadata_path is not None else None,
            line_count=source_line_count,
            prepared_line_count=prepared_line_count,
            line_metadata=line_metadata,
            geometry_summary=geometry_summary,
        )
        if metadata_path is not None:
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            metadata_path.write_text(json.dumps(asdict(result), indent=2, ensure_ascii=False), encoding="utf-8")
        return result


class LocalPolygonsStableUnwrapV2Strategy(LocalPolygonsStableUnwrapStrategy):
    """The production strategy from 2026-11-18 to 2026-12-01: v1's code, run with STABLE_UNWRAP_V2_CONFIG
    in its runtime config. A name of its own, so a page's metadata says which crops it has, and the
    research benchmark and the experiment harnesses stay on v1."""

    name = "local_polygons_stable_unwrap_v2"


class LocalPolygonsStableUnwrapV3Strategy(LocalPolygonsStableUnwrapStrategy):
    """The production strategy since 2026-12-01: v2 plus the annotator's drawn character boxes
    (STABLE_UNWRAP_V3_CONFIG; the boxes come per page in config["character_boxes_by_line_id"]).
    Identical to v2 on every line without a drawn box."""

    name = "local_polygons_stable_unwrap_v3"


__all__ = ["LocalPolygonsStableUnwrapStrategy", "LocalPolygonsStableUnwrapV2Strategy", "LocalPolygonsStableUnwrapV3Strategy"]

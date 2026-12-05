"""The runtime config of the production text-line strategy.

``app/gnn_inference.py`` applies the strategy with this config at every Layout Mode save (plus the
manuscript's ``BINARIZE_THRESHOLD`` override, if any, and the page's reading-direction annotations and
drawn character boxes), and cuts the app's line images with the same dict: keys the unwrap shares with
the strategy (``minimum_half_width_px``, the topology repairs, ...) take these values there too.
"""

from __future__ import annotations

from typing import Mapping

from .strategy_config import PRODUCTION_STRATEGY_NAME

PRODUCTION_STRATEGY_RUNTIME_CONFIG: dict = {
    # Heatmap components and baseline topology.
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
    # Component assignment and the line mask in the line's local frame.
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
    # Image fallback for lines without heatmap components.
    "image_fallback_when_no_heatmap_components": True,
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
    # Anchor-window clipping of short lines.
    "anchor_window_clip_enabled": True,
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
    # Ink completion and the baseline-topology repairs (recorded per line, so every crop of the line
    # unwraps the repaired baseline).
    "ink_completion_px": 10.0,
    "baseline_single_pass": True,
    "ring_close_min_turns": 0.875,
    "ring_check_closed": True,
    # Over a character the annotator drew a box around, the line polygon follows the box; the boxes
    # come per page in config["character_boxes_by_line_id"].
    "character_box_mode": "replace",
}


def get_strategy_runtime_config(
    strategy_name: str = PRODUCTION_STRATEGY_NAME,
    *,
    overrides: Mapping[str, object] | None = None,
    include_empty_text_lines: bool | None = None,
) -> dict:
    if strategy_name != PRODUCTION_STRATEGY_NAME:
        raise ValueError(
            f"Unknown text-line segmentation strategy {strategy_name!r}; the app runs {PRODUCTION_STRATEGY_NAME!r}."
        )
    config = dict(PRODUCTION_STRATEGY_RUNTIME_CONFIG)
    for key, value in dict(overrides or {}).items():
        if value is not None:
            config[key] = value
    if include_empty_text_lines is not None:
        config["include_empty_text_lines"] = bool(include_empty_text_lines)
    return config


__all__ = ["PRODUCTION_STRATEGY_RUNTIME_CONFIG", "get_strategy_runtime_config"]

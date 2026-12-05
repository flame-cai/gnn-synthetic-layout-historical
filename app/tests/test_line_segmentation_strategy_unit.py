from __future__ import annotations

import json
import shutil
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np


TESTS_ROOT = Path(__file__).resolve().parent
APP_ROOT = TESTS_ROOT.parent
REPO_ROOT = APP_ROOT.parent

if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recognition.line_segmentation import (
    apply_text_line_segmentation_strategy,
    get_production_strategy_name,
)
from recognition.line_segmentation.runtime_config import (
    PRODUCTION_STRATEGY_RUNTIME_CONFIG,
    get_strategy_runtime_config,
)
from recognition.pagexml_line_dataset import prepare_page_line_dataset
from gnn_inference import create_page_xml


class LineSegmentationStrategyUnitTest(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        tmp_root = TESTS_ROOT / "_tmp_line_segmentation_strategy_unit"
        if tmp_root.exists():
            shutil.rmtree(tmp_root)

    def _make_synthetic_page(self, name: str):
        tmp_root = TESTS_ROOT / "_tmp_line_segmentation_strategy_unit" / name
        if tmp_root.exists():
            shutil.rmtree(tmp_root)
        tmp_root.mkdir(parents=True, exist_ok=True)

        page_id = "unit_page"
        image_path = tmp_root / f"{page_id}.jpg"
        heatmap_path = tmp_root / f"{page_id}_heatmap.jpg"
        xml_path = tmp_root / f"{page_id}.xml"

        image = np.full((64, 96), 240, dtype=np.uint8)
        image[28:36, 24:72] = 20
        heatmap = np.zeros((32, 48), dtype=np.uint8)
        heatmap[14:18, 12:36] = 255
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(heatmap_path), heatmap)

        ns = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15"
        ET.register_namespace("", ns)
        xml_path.write_text(
            f"""<?xml version="1.0" encoding="UTF-8"?>
<PcGts xmlns="{ns}">
  <Page imageFilename="{page_id}.jpg" imageWidth="96" imageHeight="64">
    <TextRegion id="region_0" custom="textbox_label_0">
      <Coords points="10,10 80,10 80,50 10,50" />
      <TextLine id="region_0_line_0" custom="structure_line_id_7">
        <TextEquiv><Unicode>test</Unicode></TextEquiv>
        <Baseline points="24,36 72,36" />
      </TextLine>
    </TextRegion>
  </Page>
</PcGts>
""",
            encoding="utf-8",
        )
        return tmp_root, page_id, xml_path, image_path, heatmap_path

    def test_create_page_xml_assigns_unique_regions_to_unlabeled_lines(self):
        tmp_root = TESTS_ROOT / "_tmp_line_segmentation_strategy_unit" / "unlabeled_regions"
        if tmp_root.exists():
            shutil.rmtree(tmp_root)
        tmp_root.mkdir(parents=True, exist_ok=True)

        output_xml_path = tmp_root / "unit_page.xml"
        points_unnormalized = np.array(
            [
                [5.0, 5.0, 0.0],
                [15.0, 5.0, 0.0],
                [5.0, 20.0, 0.0],
                [15.0, 20.0, 0.0],
            ]
        )

        create_page_xml(
            "unit_page",
            {(0, 1), (2, 3)},
            points_unnormalized,
            {"width": 30, "height": 50},
            output_xml_path,
            np.array([0, 0, 1, 1]),
            {},
            textbox_labels=np.array([-1, -1, -1, -1]),
            save_vis=False,
        )

        ns = {"p": "http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15"}
        root = ET.parse(output_xml_path).getroot()
        regions = root.findall(".//p:TextRegion", ns)
        self.assertEqual(len(regions), 2)
        self.assertEqual([region.get("custom") for region in regions], ["textbox_label_0", "textbox_label_1"])
        self.assertEqual([len(region.findall("./p:TextLine", ns)) for region in regions], [1, 1])

    def test_unknown_strategy_error_names_request(self):
        tmp_root, _, xml_path, image_path, heatmap_path = self._make_synthetic_page("unknown_strategy")
        for name in ("does_not_exist", "local_polygons_stable_unwrap_v2"):
            with self.assertRaisesRegex(ValueError, name):
                apply_text_line_segmentation_strategy(
                    page_image_path=image_path,
                    heatmap_path=heatmap_path,
                    source_pagexml_path=xml_path,
                    output_pagexml_path=tmp_root / "out" / "unit_page.xml",
                    strategy_name=name,
                )
            with self.assertRaisesRegex(ValueError, name):
                get_strategy_runtime_config(name)
        self.assertFalse((tmp_root / "out").exists())

    def test_strategy_writes_coords_without_reading_pagexml_coords(self):
        tmp_root, _, xml_path, image_path, heatmap_path = self._make_synthetic_page("direct_apply")
        output_xml_path = tmp_root / "out" / "unit_page.xml"
        metadata_path = tmp_root / "out" / "metadata.json"

        result = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=output_xml_path,
            strategy_name=get_production_strategy_name(),
            metadata_path=metadata_path,
        )

        self.assertEqual(result.strategy_name, "local_polygons_stable_unwrap_v3")
        self.assertEqual(result.line_count, 1)
        self.assertEqual(result.prepared_line_count, 1)
        self.assertTrue(output_xml_path.exists())
        self.assertTrue(metadata_path.exists())
        self.assertEqual(result.geometry_summary["source_line_coverage"], 1.0)
        self.assertEqual(result.geometry_summary["heatmap_box_assignment_rate"], 1.0)

        ns = {"p": "http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15"}
        root = ET.parse(output_xml_path).getroot()
        page = root.find(".//p:Page", ns)
        region = root.find(".//p:TextRegion", ns)
        line = root.find(".//p:TextLine", ns)
        coords = line.find("./p:Coords", ns)
        baseline = line.find("./p:Baseline", ns)
        unicode_elem = line.find("./p:TextEquiv/p:Unicode", ns)

        self.assertEqual(page.get("imageFilename"), "unit_page.jpg")
        self.assertEqual(region.get("id"), "region_0")
        self.assertEqual(line.get("id"), "region_0_line_0")
        self.assertEqual(line.get("custom"), "structure_line_id_7")
        self.assertEqual(baseline.get("points"), "24,36 72,36")
        self.assertEqual(unicode_elem.text, "test")
        self.assertIsNotNone(coords)
        self.assertNotEqual(coords.get("points"), "10,10 80,10 80,50 10,50")

    def test_baseline_heatmap_alias_and_explicit_strategy_match(self):
        tmp_root, _, xml_path, image_path, heatmap_path = self._make_synthetic_page("dataset_alias")
        implicit = prepare_page_line_dataset(
            xml_path,
            image_path,
            tmp_root / "implicit",
            heatmap_path=heatmap_path,
            geometry_source="baseline_heatmap",
        )
        explicit = prepare_page_line_dataset(
            xml_path,
            image_path,
            tmp_root / "explicit",
            heatmap_path=heatmap_path,
            geometry_source="baseline_heatmap",
            line_segmentation_strategy_name="local_polygons_stable_unwrap_v3",
        )

        self.assertEqual(implicit.line_segmentation_strategy_name, get_production_strategy_name())
        self.assertEqual(implicit.line_segmentation_strategy_name, "local_polygons_stable_unwrap_v3")
        self.assertEqual(explicit.line_segmentation_strategy_name, "local_polygons_stable_unwrap_v3")
        self.assertEqual(len(implicit.records), len(explicit.records))
        self.assertEqual(
            implicit.geometry_summary["heatmap_box_assignment_rate"],
            explicit.geometry_summary["heatmap_box_assignment_rate"],
        )
        self.assertEqual(
            implicit.geometry_summary["source_line_coverage"],
            explicit.geometry_summary["source_line_coverage"],
        )
        self.assertEqual(implicit.records[0].crop_metadata["crop_model"], "local_polygon_stable_unwrap")

    def test_app_save_module_uses_the_production_strategy(self):
        source = (APP_ROOT / "gnn_inference.py").read_text(encoding="utf-8")
        pagexml_source = (APP_ROOT / "recognition" / "pagexml_line_dataset.py").read_text(encoding="utf-8")

        self.assertIn("get_production_strategy_name", source)
        self.assertIn("get_production_strategy_name", pagexml_source)
        self.assertIn("apply_text_line_segmentation_strategy", source)
        self.assertIn("get_strategy_runtime_config", source)
        self.assertNotIn("graph_nodes_by_line_id", source)
        self.assertEqual(get_production_strategy_name(), "local_polygons_stable_unwrap_v3")

    def test_production_runtime_config(self):
        config = get_strategy_runtime_config(get_production_strategy_name(), include_empty_text_lines=True)
        self.assertEqual(get_strategy_runtime_config(), PRODUCTION_STRATEGY_RUNTIME_CONFIG)
        self.assertIsNot(get_strategy_runtime_config(), PRODUCTION_STRATEGY_RUNTIME_CONFIG)
        self.assertFalse(PRODUCTION_STRATEGY_RUNTIME_CONFIG["include_empty_text_lines"])
        overridden = get_strategy_runtime_config(overrides={"BINARIZE_THRESHOLD": 0.3, "bridge_gap_px": None})
        self.assertEqual(overridden["BINARIZE_THRESHOLD"], 0.3)
        self.assertEqual(overridden["bridge_gap_px"], PRODUCTION_STRATEGY_RUNTIME_CONFIG["bridge_gap_px"])
        self.assertEqual(config["ink_completion_px"], 10.0)
        self.assertEqual(config["character_box_mode"], "replace")
        self.assertEqual(
            {key: config[key] for key in ("baseline_single_pass", "ring_close_min_turns", "ring_check_closed")},
            {"baseline_single_pass": True, "ring_close_min_turns": 0.875, "ring_check_closed": True},
        )

        self.assertEqual(get_production_strategy_name(), "local_polygons_stable_unwrap_v3")
        self.assertEqual(float(config["BINARIZE_THRESHOLD"]), 0.45)
        self.assertTrue(config["include_empty_text_lines"])
        self.assertEqual(float(config["final_mask_normal_pad_px"]), 0.0)
        self.assertTrue(config["image_fallback_when_no_heatmap_components"])
        self.assertTrue(config["anchor_window_clip_enabled"])

    def _make_single_line_page(self, name: str, baseline_points: str, ink_rects: list[tuple[int, int, int, int]]):
        tmp_root = TESTS_ROOT / "_tmp_line_segmentation_strategy_unit" / name
        if tmp_root.exists():
            shutil.rmtree(tmp_root)
        tmp_root.mkdir(parents=True, exist_ok=True)

        page_id = "unit_page"
        image_path = tmp_root / f"{page_id}.jpg"
        heatmap_path = tmp_root / f"{page_id}_heatmap.jpg"
        xml_path = tmp_root / f"{page_id}.xml"

        image = np.full((96, 96), 240, dtype=np.uint8)
        heatmap = np.zeros((96, 96), dtype=np.uint8)
        for x_val, y_val, width, height in ink_rects:
            image[y_val : y_val + height, x_val : x_val + width] = 20
            heatmap[y_val : y_val + height, x_val : x_val + width] = 255
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(heatmap_path), heatmap)

        ns = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15"
        ET.register_namespace("", ns)
        xml_path.write_text(
            f"""<?xml version="1.0" encoding="UTF-8"?>
<PcGts xmlns="{ns}">
  <Page imageFilename="{page_id}.jpg" imageWidth="96" imageHeight="96">
    <TextRegion id="region_0" custom="textbox_label_0">
      <TextLine id="region_0_line_0" custom="structure_line_id_7">
        <TextEquiv><Unicode>test</Unicode></TextEquiv>
        <Baseline points="{baseline_points}" />
      </TextLine>
    </TextRegion>
  </Page>
</PcGts>
""",
            encoding="utf-8",
        )
        return tmp_root, xml_path, image_path, heatmap_path

    def test_stable_unwrap_strategy_adds_unwrap_crops(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "stable_unwrap_circular",
            "48,16 78,48 48,80 18,48 48,16 18,48 48,80 78,48",
            [(16, 16, 64, 64)],
        )
        proposed = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "proposed" / "unit_page.xml",
            strategy_name="local_polygons_stable_unwrap_v3",
            metadata_path=tmp_root / "proposed" / "metadata.json",
        )

        self.assertEqual(proposed.strategy_name, "local_polygons_stable_unwrap_v3")
        proposed_coords = proposed.line_metadata[0]["coords_points"]
        self.assertGreaterEqual(len(proposed_coords), 4)
        self.assertTrue(all(len(point) == 2 for point in proposed_coords))
        self.assertEqual(proposed.line_metadata[0]["crop_model"], "local_polygon_stable_unwrap")
        self.assertNotIn("geometry_delegate_strategy_name", proposed.geometry_summary)
        # constant fields of the stored metadata format
        self.assertFalse(proposed.geometry_summary["production_coupled"])
        self.assertEqual(
            proposed.geometry_summary["implementation_lineage"],
            "frozen_from_local_polygons_v1_on_2026_05_30",
        )

        prepared = prepare_page_line_dataset(
            xml_path,
            image_path,
            tmp_root / "prepared",
            heatmap_path=heatmap_path,
            geometry_source="baseline_heatmap",
            line_segmentation_strategy_name="local_polygons_stable_unwrap_v3",
        )
        crop_metadata = prepared.records[0].crop_metadata
        self.assertTrue(crop_metadata["used_unwrap"])
        self.assertEqual(crop_metadata["crop_model"], "local_polygon_stable_unwrap")
        self.assertEqual(crop_metadata["unwrap_strategy"], "stable_arclength_tangent")
        self.assertTrue(crop_metadata["stable_unwrap"]["used_stable_path"])
        self.assertTrue(crop_metadata["stable_unwrap"]["vectorized_station_sampling"])
        self.assertEqual(crop_metadata["stable_unwrap"]["station_sampling"], "endpoint_exclusive_closed")

    def test_stable_unwrap_splits_ambiguous_heatmap_component_by_baselines(self):
        tmp_root = TESTS_ROOT / "_tmp_line_segmentation_strategy_unit" / "stable_split_ambiguous_component"
        if tmp_root.exists():
            shutil.rmtree(tmp_root)
        tmp_root.mkdir(parents=True, exist_ok=True)

        image_path = tmp_root / "unit_page.jpg"
        heatmap_path = tmp_root / "unit_page_heatmap.jpg"
        xml_path = tmp_root / "unit_page.xml"
        image = np.full((96, 96), 240, dtype=np.uint8)
        heatmap = np.zeros((96, 96), dtype=np.uint8)
        image[24:66, 32:70] = 20
        heatmap[24:66, 32:70] = 255
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(heatmap_path), heatmap)

        ns = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15"
        ET.register_namespace("", ns)
        xml_path.write_text(
            f"""<?xml version="1.0" encoding="UTF-8"?>
<PcGts xmlns="{ns}">
  <Page imageFilename="unit_page.jpg" imageWidth="96" imageHeight="96">
    <TextRegion id="region_0" custom="textbox_label_0">
      <TextLine id="region_0_line_0" custom="structure_line_id_1">
        <TextEquiv><Unicode>top</Unicode></TextEquiv>
        <Baseline points="24,30 80,30" />
      </TextLine>
      <TextLine id="region_0_line_1" custom="structure_line_id_2">
        <TextEquiv><Unicode>bottom</Unicode></TextEquiv>
        <Baseline points="24,60 80,60" />
      </TextLine>
    </TextRegion>
  </Page>
</PcGts>
""",
            encoding="utf-8",
        )

        metadata_path = tmp_root / "out" / "metadata.json"
        result = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_polygons_stable_unwrap_v3",
            strategy_config={
                "include_empty_text_lines": True,
            },
            metadata_path=metadata_path,
        )

        self.assertEqual(
            result.geometry_summary["ambiguous_component_split_model"],
            "baseline_overlap_nearest_baseline_split",
        )
        self.assertEqual(result.geometry_summary["ambiguous_component_count"], 1)
        self.assertEqual(result.geometry_summary["ambiguous_component_split_output_count"], 2)
        top_line = next(item for item in result.line_metadata if item["line_numeric_id"] == 1)
        bottom_line = next(item for item in result.line_metadata if item["line_numeric_id"] == 2)
        self.assertLess(top_line["local_n_max"] - top_line["local_n_min"], 50.0)
        self.assertLess(bottom_line["local_n_max"] - bottom_line["local_n_min"], 50.0)

    def test_stable_unwrap_extends_endpoint_to_uncovered_baseline_end(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "stable_endpoint_anchor",
            "16,48 80,48",
            [(16, 42, 34, 12)],
        )
        metadata_path = tmp_root / "out" / "metadata.json"

        result = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_polygons_stable_unwrap_v3",
            strategy_config={
                "include_empty_text_lines": True,
            },
            metadata_path=metadata_path,
        )

        line = result.line_metadata[0]
        self.assertEqual(line["endpoint_anchor_model"], "baseline_endpoint_component_anchor")
        self.assertEqual(line["endpoint_anchor_added_count"], 1)
        self.assertEqual(line["endpoint_anchor_trailing_count"], 1)
        x_values = [point[0] for point in line["coords_points"]]
        self.assertGreaterEqual(max(x_values), 78)

    def test_stable_unwrap_uses_image_fallback_when_heatmap_has_no_components(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "stable_image_fallback_no_heatmap",
            "24,48 72,48",
            [],
        )
        image = np.full((96, 96), 240, dtype=np.uint8)
        image[32:64, 32:66] = 20
        heatmap = np.zeros((96, 96), dtype=np.uint8)
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(heatmap_path), heatmap)
        metadata_path = tmp_root / "out" / "metadata.json"

        result = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_polygons_stable_unwrap_v3",
            strategy_config={
                "image_fallback_when_no_heatmap_components": True,
                "include_empty_text_lines": True,
            },
            metadata_path=metadata_path,
        )

        line = result.line_metadata[0]
        y_values = [point[1] for point in line["coords_points"]]
        self.assertEqual(result.geometry_summary["heatmap_box_count"], 0)
        self.assertEqual(result.geometry_summary["image_fallback_line_count"], 1)
        self.assertEqual(result.geometry_summary["minimum_band_fallback_line_count"], 0)
        self.assertEqual(line["assigned_component_count"], 0)
        self.assertTrue(line["image_fallback_used"])
        self.assertFalse(line["minimum_band_fallback_used"])
        self.assertEqual(line["component_projection_model"], "local_image_adaptive_binarization_rect")
        self.assertEqual(line["image_fallback_model"], "local_image_adaptive_binarization_rect")
        self.assertEqual(line["fallback_reason"], "image_adaptive_binarization_no_assigned_components")
        self.assertGreater(max(y_values) - min(y_values), 28)
        self.assertGreater(line["local_n_max"] - line["local_n_min"], 28.0)

    def test_stable_unwrap_point_baseline_writes_debug_visualizations(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "stable_point_debug_visualizations",
            "48,48",
            [(30, 40, 36, 16)],
        )
        debug_dir = tmp_root / "debug" / "layout_coords" / "unit_page"

        result = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_polygons_stable_unwrap_v3",
            strategy_config={
                "include_empty_text_lines": True,
                "debug_point_baseline_coords_enabled": True,
                "debug_point_baseline_coords_dir": str(debug_dir),
            },
            metadata_path=tmp_root / "out" / "metadata.json",
        )

        line = result.line_metadata[0]
        line_debug_dir = debug_dir / "line_0007_point"
        self.assertEqual(line["line_kind"], "point")
        self.assertEqual(Path(line["debug_artifact_dir"]), line_debug_dir.resolve())
        self.assertTrue((debug_dir / "00_page_heatmap_assignment_overview.jpg").exists())
        self.assertTrue((debug_dir / "00_page_heatmap_assignment_overview.json").exists())
        self.assertTrue((line_debug_dir / "00_line_inputs.json").exists())
        self.assertTrue((line_debug_dir / "01_assigned_local_rects.png").exists())
        self.assertTrue((line_debug_dir / "02_after_local_cleanup_rects.png").exists())
        self.assertTrue((line_debug_dir / "04_after_anchor_window_clip_rects.png").exists())
        self.assertTrue((line_debug_dir / "05_final_local_mask.png").exists())
        self.assertTrue((line_debug_dir / "06_final_page_coords.jpg").exists())
        summary = json.loads((line_debug_dir / "06_final_page_coords.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["fallback_used"], line["fallback_used"])
        self.assertEqual(summary["coords_points"], line["coords_points"])

    def test_stable_unwrap_single_node_reading_direction_sets_local_frame(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "stable_single_node_reading_direction",
            "48,48",
            [(42, 28, 12, 40)],
        )
        metadata_path = tmp_root / "out" / "metadata.json"
        strategy_config = {
            "include_empty_text_lines": True,
            "reading_direction_annotations_by_line_id": {
                7: {
                    "reading_direction": [0, -1],
                    "cut_midpoint": [48, 48],
                    "source": "user_cross_cut",
                },
            },
        }

        result = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_polygons_stable_unwrap_v3",
            strategy_config=strategy_config,
            metadata_path=metadata_path,
        )

        line = result.line_metadata[0]
        station_span = line["local_s_max"] - line["local_s_min"]
        normal_span = line["local_n_max"] - line["local_n_min"]
        self.assertEqual(line["line_kind"], "point")
        self.assertEqual(line["topology"]["orientation_action"], "annotated_point_direction")
        self.assertEqual(line["reading_direction_annotation"]["reading_direction"], [0, -1])
        self.assertGreater(station_span, 30.0)
        self.assertGreater(station_span, normal_span)

        prepared = prepare_page_line_dataset(
            xml_path,
            image_path,
            tmp_root / "prepared",
            heatmap_path=heatmap_path,
            geometry_source="baseline_heatmap",
            line_segmentation_strategy_name="local_polygons_stable_unwrap_v3",
            segmentation_args=strategy_config,
        )
        crop_metadata = prepared.records[0].crop_metadata
        self.assertTrue(crop_metadata["used_unwrap"])
        self.assertTrue(crop_metadata["stable_unwrap"]["used_stable_path"])
        self.assertEqual(crop_metadata["topology"]["line_kind"], "point")
        self.assertEqual(crop_metadata["orientation"]["reason"], "annotated_point_direction")
        self.assertGreater(crop_metadata["output_width_px"], crop_metadata["output_height_px"])

    def test_stable_unwrap_point_heatmap_component_skips_anchor_clip(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "stable_point_heatmap_preserves_component",
            "48,48",
            [(24, 32, 48, 32)],
        )

        result = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_polygons_stable_unwrap_v3",
            strategy_config={
                "anchor_window_clip_enabled": True,
                "include_empty_text_lines": True,
            },
            metadata_path=tmp_root / "out" / "metadata.json",
        )

        line = result.line_metadata[0]
        x_values = [point[0] for point in line["coords_points"]]
        self.assertEqual(line["line_kind"], "point")
        self.assertEqual(line["assigned_component_count"], 1)
        self.assertFalse(line["image_fallback_used"])
        self.assertFalse(line["anchor_window_clip_used"])
        self.assertEqual(line["anchor_window_clip_skip_reason"], "point_heatmap_components_preserved")
        self.assertGreater(max(x_values) - min(x_values), 40)
        self.assertGreater(line["local_s_max"] - line["local_s_min"], 40.0)

    def test_stable_unwrap_image_fallback_single_node_selects_nearest_island(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "stable_image_fallback_single_node_island",
            "24,48",
            [],
        )
        image = np.full((96, 96), 240, dtype=np.uint8)
        image[36:58, 20:34] = 20
        image[36:58, 58:76] = 20
        heatmap = np.zeros((96, 96), dtype=np.uint8)
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(heatmap_path), heatmap)

        result = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_polygons_stable_unwrap_v3",
            strategy_config={
                "image_fallback_when_no_heatmap_components": True,
                "anchor_window_clip_enabled": True,
                "include_empty_text_lines": True,
            },
            metadata_path=tmp_root / "out" / "metadata.json",
        )

        line = result.line_metadata[0]
        x_values = [point[0] for point in line["coords_points"]]
        self.assertTrue(line["image_fallback_used"])
        self.assertEqual(line["line_kind"], "point")
        self.assertEqual(line["image_fallback_anchor_count"], 1)
        self.assertEqual(line["image_fallback_model"], "point_seed_connected_component_expand")
        self.assertTrue(line["point_image_fallback_seed_hit"])
        self.assertEqual(line["image_fallback_candidate_component_count"], 1)
        self.assertEqual(line["image_fallback_selected_component_count"], 1)
        self.assertFalse(line["anchor_window_clip_used"])
        self.assertEqual(line["anchor_window_clip_skip_reason"], "point_image_fallback_component_preserved")
        self.assertLess(max(x_values), 45)
        self.assertGreaterEqual(min(x_values), 12)
        self.assertLess(max(x_values) - min(x_values), 30)

    def test_stable_unwrap_point_image_fallback_preserves_seed_component(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "stable_image_fallback_anchor_clip_touching_noise",
            "30,48",
            [],
        )
        image = np.full((96, 96), 240, dtype=np.uint8)
        image[36:58, 8:40] = 20
        heatmap = np.zeros((96, 96), dtype=np.uint8)
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(heatmap_path), heatmap)

        result = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_polygons_stable_unwrap_v3",
            strategy_config={
                "image_fallback_when_no_heatmap_components": True,
                "anchor_window_clip_enabled": True,
                "anchor_window_station_half_width_px": 12.0,
                "anchor_window_normal_half_width_px": 16.0,
                "anchor_window_point_station_half_width_px": 12.0,
                "anchor_window_point_normal_half_width_px": 16.0,
                "include_empty_text_lines": True,
            },
            metadata_path=tmp_root / "out" / "metadata.json",
        )

        line = result.line_metadata[0]
        x_values = [point[0] for point in line["coords_points"]]
        self.assertTrue(line["image_fallback_used"])
        self.assertEqual(line["image_fallback_model"], "point_seed_connected_component_expand")
        self.assertTrue(line["point_image_fallback_seed_hit"])
        self.assertFalse(line["anchor_window_clip_used"])
        self.assertEqual(line["anchor_window_clip_skip_reason"], "point_image_fallback_component_preserved")
        self.assertGreaterEqual(min(x_values), 3)
        self.assertGreater(line["local_s_max"] - line["local_s_min"], 36.0)
        self.assertLessEqual(line["local_n_max"] - line["local_n_min"], 34.0)

    def test_stable_unwrap_point_image_fallback_safety_falls_back_to_anchor_clip(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "stable_point_image_fallback_border_safety",
            "30,48",
            [],
        )
        image = np.full((96, 96), 240, dtype=np.uint8)
        image[40:56, 0:80] = 20
        heatmap = np.zeros((96, 96), dtype=np.uint8)
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(heatmap_path), heatmap)

        result = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_polygons_stable_unwrap_v3",
            strategy_config={
                "image_fallback_when_no_heatmap_components": True,
                "anchor_window_clip_enabled": True,
                "point_image_fallback_max_half_width_px": 48.0,
                "point_image_fallback_max_component_span_px": 160.0,
                "point_image_fallback_max_component_area_fraction": 0.95,
                "include_empty_text_lines": True,
            },
            metadata_path=tmp_root / "out" / "metadata.json",
        )

        line = result.line_metadata[0]
        self.assertTrue(line["image_fallback_used"])
        self.assertEqual(line["image_fallback_model"], "local_image_adaptive_binarization_rect")
        self.assertEqual(line["point_image_fallback_reject_reason"], "component_touches_border_at_max_crop")
        self.assertTrue(line["point_image_fallback_safety_clipped"])
        self.assertTrue(line["point_image_fallback_fell_back_to_generic"])
        self.assertTrue(line["anchor_window_clip_used"])
        self.assertLessEqual(line["local_s_max"] - line["local_s_min"], 32.0)

    def test_stable_unwrap_point_image_fallback_respects_reading_direction(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "stable_point_image_fallback_reading_direction",
            "48,48",
            [],
        )
        image = np.full((96, 96), 240, dtype=np.uint8)
        image[28:62, 42:54] = 20
        heatmap = np.zeros((96, 96), dtype=np.uint8)
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(heatmap_path), heatmap)

        result = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_polygons_stable_unwrap_v3",
            strategy_config={
                "image_fallback_when_no_heatmap_components": True,
                "anchor_window_clip_enabled": True,
                "include_empty_text_lines": True,
                "reading_direction_annotations_by_line_id": {
                    7: {
                        "reading_direction": [0, -1],
                        "cut_midpoint": [48, 48],
                        "source": "user_cross_cut",
                    },
                },
            },
            metadata_path=tmp_root / "out" / "metadata.json",
        )

        line = result.line_metadata[0]
        station_span = line["local_s_max"] - line["local_s_min"]
        normal_span = line["local_n_max"] - line["local_n_min"]
        self.assertEqual(line["image_fallback_model"], "point_seed_connected_component_expand")
        self.assertFalse(line["anchor_window_clip_used"])
        self.assertGreater(station_span, normal_span)

    def test_stable_unwrap_anchor_window_clips_heatmap_component_touching_noise(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "stable_heatmap_anchor_clip_touching_noise",
            "40,48 56,48",
            [],
        )
        image = np.full((96, 96), 240, dtype=np.uint8)
        heatmap = np.zeros((96, 96), dtype=np.uint8)
        image[36:60, 8:56] = 20
        heatmap[36:60, 8:56] = 255
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(heatmap_path), heatmap)

        result = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_polygons_stable_unwrap_v3",
            strategy_config={
                "anchor_window_clip_enabled": True,
                "anchor_window_station_half_width_px": 12.0,
                "anchor_window_normal_half_width_px": 14.0,
                "include_empty_text_lines": True,
            },
            metadata_path=tmp_root / "out" / "metadata.json",
        )

        line = result.line_metadata[0]
        x_values = [point[0] for point in line["coords_points"]]
        self.assertEqual(line["assigned_component_count"], 1)
        self.assertFalse(line["image_fallback_used"])
        self.assertTrue(line["anchor_window_clip_used"])
        self.assertEqual(result.geometry_summary["anchor_window_clip_line_count"], 1)
        self.assertGreaterEqual(min(x_values), 25)
        self.assertGreaterEqual(line["local_s_min"], -14.0)
        self.assertLessEqual(line["local_n_max"] - line["local_n_min"], 30.0)

    def test_stable_unwrap_anchor_window_normal_size_follows_anchor_spacing(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "stable_anchor_clip_normal_from_spacing",
            "48,36 48,49",
            [],
        )
        image = np.full((96, 96), 240, dtype=np.uint8)
        image[28:58, 18:70] = 20
        heatmap = np.zeros((96, 96), dtype=np.uint8)
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(heatmap_path), heatmap)

        result = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_polygons_stable_unwrap_v3",
            strategy_config={
                "image_fallback_when_no_heatmap_components": True,
                "anchor_window_clip_enabled": True,
                "anchor_window_normal_half_width_px": 26.0,
                "include_empty_text_lines": True,
            },
            metadata_path=tmp_root / "out" / "metadata.json",
        )

        line = result.line_metadata[0]
        self.assertTrue(line["image_fallback_used"])
        self.assertTrue(line["anchor_window_clip_used"])
        self.assertEqual(line["line_kind"], "vertical_straight")
        self.assertAlmostEqual(line["anchor_window_median_spacing_px"], 13.0, delta=0.5)
        self.assertLessEqual(line["anchor_window_max_used_normal_half_width_px"], 13.5)
        self.assertLessEqual(line["local_n_max"] - line["local_n_min"], 30.0)

class StableUnwrapTopologyAndInkTest(unittest.TestCase):
    """The baseline-topology repairs and ink completion of the production runtime config, and the
    crops of pages saved under local_polygons_stable_unwrap_v2 (the same code without drawn boxes)."""

    def test_stored_strategy_names_that_unwrap(self):
        from recognition.line_segmentation.unwrap import should_unwrap_strategy

        self.assertTrue(should_unwrap_strategy("local_polygons_stable_unwrap_v3"))
        self.assertTrue(should_unwrap_strategy("local_polygons_stable_unwrap_v2"))
        for name in (None, "", "local_polygons_stable_unwrap_v1", "local_polygons_v1", "legacy_axis_bound_v1"):
            self.assertFalse(should_unwrap_strategy(name), name)

    def test_read_mode_crops_follow_the_repaired_baseline(self):
        """A curved line the GNN export walked twice (backtracking from a spur): the strategy records
        the topology repairs per line, so a crop cut without the strategy config (Read Mode, OCR
        training) unwraps the same repaired baseline the polygon and stations were built on, under
        the production name and under the v2 name of pages saved before drawn boxes."""
        import math

        from recognition.line_segmentation.ocr_crops import (
            crop_line_record_for_ocr,
            load_line_segmentation_metadata_by_numeric_id,
        )
        from recognition.line_segmentation.pagexml import load_baseline_records

        import tempfile

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp_root = Path(tmp.name)
        width, height = 420, 300
        arc = [(210 + 150 * math.cos(math.radians(a)), 230 + 150 * math.sin(math.radians(a))) for a in range(200, 345, 15)]
        spur = (arc[5][0], arc[5][1] - 24.0)
        walk = [spur] + arc[5:] + arc[8:4:-1] + arc[4::-1]
        image = np.full((height, width), 235, np.uint8)
        heatmap = np.zeros((height // 2, width // 2), np.uint8)
        for x, y in arc + [spur]:
            cv2.circle(image, (int(x), int(y)), 7, 25, -1)
            cv2.circle(heatmap, (int(x / 2), int(y / 2)), 4, 230, -1)
        image_path, heatmap_path = tmp_root / "page.jpg", tmp_root / "page_heatmap.jpg"
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(heatmap_path), heatmap)
        baseline = " ".join(f"{int(round(x))},{int(round(y))}" for x, y in walk)
        ns = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15"
        xml_path = tmp_root / "page.xml"
        xml_path.write_text(
            f"""<?xml version="1.0" encoding="UTF-8"?>
<PcGts xmlns="{ns}">
  <Page imageFilename="page.jpg" imageWidth="{width}" imageHeight="{height}">
    <TextRegion id="region_0" custom="textbox_label_0">
      <Coords points="0,0 {width},0 {width},{height} 0,{height}" />
      <TextLine id="region_0_line_0" custom="structure_line_id_0">
        <Baseline points="{baseline}" />
      </TextLine>
    </TextRegion>
  </Page>
</PcGts>
""",
            encoding="utf-8",
        )
        out_xml, metadata_path = tmp_root / "out" / "page.xml", tmp_root / "out" / "page_meta.json"
        config = get_strategy_runtime_config(include_empty_text_lines=True)
        apply_text_line_segmentation_strategy(
            page_image_path=image_path, heatmap_path=heatmap_path, source_pagexml_path=xml_path,
            output_pagexml_path=out_xml, strategy_name=get_production_strategy_name(),
            strategy_config=config, metadata_path=metadata_path,
        )
        line_meta = load_line_segmentation_metadata_by_numeric_id(metadata_path)[0]
        self.assertEqual(line_meta["baseline_topology_repairs"],
                         {"baseline_single_pass": True, "ring_close_min_turns": 0.875, "ring_check_closed": True})
        self.assertIn("research_single_pass_spine", line_meta["topology"]["normalization_actions"])
        record = load_baseline_records(out_xml, include_empty_text_lines=True)[0]
        processing_image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        def unwrap_topology(metadata, strategy_name="local_polygons_stable_unwrap_v3"):
            crop = crop_line_record_for_ocr(processing_image, record, strategy_name=strategy_name,
                                            strategy_line_metadata=metadata, crop_config=None)
            self.assertTrue(crop.metadata.get("used_unwrap"), crop.metadata.get("fallback_reason"))
            return crop.metadata["topology"]

        read_mode = unwrap_topology(line_meta)
        self.assertEqual(unwrap_topology(line_meta, "local_polygons_stable_unwrap_v2"), read_mode)
        for key in ("normalization_actions", "normalized_point_count", "line_kind", "is_closed"):
            self.assertEqual(read_mode[key], line_meta["topology"][key], key)
        self.assertAlmostEqual(read_mode["baseline_length"], line_meta["topology"]["baseline_length"], places=3)
        # without the per-line record the unwrap would walk the line twice, against the polygon
        stripped = {k: v for k, v in line_meta.items() if k != "baseline_topology_repairs"}
        self.assertGreater(unwrap_topology(stripped)["baseline_length"], read_mode["baseline_length"] * 1.3)

    def test_ink_completion_adds_touching_ink_of_this_line_only(self):
        from recognition.line_segmentation.geometry import normalize_baseline_topology
        from recognition.line_segmentation.local_polygons_stable_unwrap import (
            _BRIGHT_IMAGE,
            _ink_completion,
        )

        bright = np.full((200, 300), 230, np.uint8)
        bright[95:106, 50:250] = 20  # the line's ink around its baseline y=100
        bright[84:95, 120:126] = 20  # a matra touching it from above
        bright[60:70, 200:206] = 20  # a detached mark 25+ px above: beyond the extent
        bright[110:150, 80:86] = 20  # a long stroke reaching the canvas edge
        topology = normalize_baseline_topology([[50.0, 100.0], [250.0, 100.0]])
        mask = np.zeros((14, 200), np.uint8)  # local canvas: s 50..250, n -7..+7
        mask[2:12, :] = 255
        config = {_BRIGHT_IMAGE: bright}
        out, origin_n, summary = _ink_completion(
            mask, origin_s=0.0, origin_n=-7.0, topology=topology, config=config, extent_px=12.0,
            image_width=300, image_height=200)
        self.assertEqual(origin_n, -19.0)
        self.assertEqual(out.shape, (38, 200))
        # canvas row = page y - 100 - origin_n (the normal points down for this baseline); the band
        # (the old mask) is rows 14..23
        self.assertTrue(out[5:14, 70:76].all())  # the matra (page y 84..94, x 120..125) is added
        self.assertFalse(out[0:14, 150:156].any())  # nothing above the band where the detached mark is
        self.assertFalse(out[26:, 30:36].any())  # the stroke that reaches the canvas edge is not added
        self.assertTrue(out[24, 30:36].all())  # while the line's own ink below the band (page y 105) is
        self.assertEqual(summary["ink_completion_added_components"], 1)
        unchanged, same_origin, _ = _ink_completion(
            mask, origin_s=0.0, origin_n=-7.0, topology=topology, config={}, extent_px=12.0,
            image_width=300, image_height=200)  # no image: nothing changes
        self.assertIs(unchanged, mask)
        self.assertEqual(same_origin, -7.0)


    def test_topology_repairs_are_off_by_default_and_fix_rewalks_and_rings(self):
        import math

        from recognition.line_segmentation.geometry import normalize_baseline_topology, topology_repair_kwargs

        self.assertEqual(topology_repair_kwargs({}), {})
        # (1) a curved line traced by the GNN export's backtracking walk from a one-node spur at its
        # middle: spur, junction, out to one end, back over that arm, then out to the other end
        arc = [[300 + 200 * math.cos(math.radians(a)), 300 + 200 * math.sin(math.radians(a))] for a in range(200, 345, 15)]
        spur = [arc[5][0], arc[5][1] - 30.0]
        walk = [spur] + arc[5:] + arc[8:4:-1] + arc[4::-1]
        plain = normalize_baseline_topology(walk)
        spine = normalize_baseline_topology(walk, baseline_single_pass=True)
        self.assertNotIn("research_single_pass_spine", plain.normalization_actions)
        self.assertIn("research_single_pass_spine", spine.normalization_actions)
        self.assertEqual(len(spine.normalized_points), len(arc))  # the arc once, the spur dropped
        self.assertAlmostEqual(spine.baseline_length, sum(math.dist(a, b) for a, b in zip(arc, arc[1:])), places=3)
        self.assertLess(spine.baseline_length, plain.baseline_length)
        # (2) an open walk around 0.93 of a circle: closed and cut at its top
        ring = [[300 + 150 * math.cos(math.radians(a)), 300 + 150 * math.sin(math.radians(a))] for a in range(40, 375, 21)]
        open_arc = normalize_baseline_topology(ring)
        closed = normalize_baseline_topology(ring, ring_close_min_turns=0.875)
        self.assertFalse(open_arc.is_closed)
        self.assertTrue(closed.is_closed)
        self.assertIn("research_ring_closed", closed.normalization_actions)
        top_y = min(p[1] for p in ring)
        self.assertAlmostEqual(closed.normalized_points[0][1], top_y, places=6)
        half = normalize_baseline_topology(ring[:9], ring_close_min_turns=0.875)  # about half a turn
        self.assertFalse(half.is_closed)
        # an annotated line is never touched
        annotated = normalize_baseline_topology(ring, ring_close_min_turns=0.875, reading_direction=[1.0, 0.0])
        self.assertFalse(annotated.is_closed)
        # (3) a "ring" over four collinear nodes is read as an open line; a real ring stays closed
        cycle = [[100.0, 100.0], [120.0, 100.0], [140.0, 100.0], [160.0, 100.0], [100.0, 100.0]]
        self.assertTrue(normalize_baseline_topology(cycle).is_closed)
        opened = normalize_baseline_topology(cycle, ring_check_closed=True)
        self.assertFalse(opened.is_closed)
        self.assertIn("research_ring_check_opened", opened.normalization_actions)
        self.assertAlmostEqual(opened.baseline_length, 60.0, places=6)
        real = ring + [ring[0]]
        full = [[300 + 150 * math.cos(math.radians(a)), 300 + 150 * math.sin(math.radians(a))] for a in range(0, 360, 30)]
        kept = normalize_baseline_topology(full + [full[0]], ring_check_closed=True)
        self.assertTrue(kept.is_closed)
        self.assertNotIn("research_ring_check_opened", kept.normalization_actions)
        self.assertTrue(normalize_baseline_topology(real).is_closed)

class StableUnwrapCharacterBoxTest(unittest.TestCase):
    """character_box_mode "replace": the annotator's drawn character boxes define the polygon over a
    boxed character's span; every other line, and the strategy without the mode ("v2"), are unchanged."""

    PAGE_NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15"

    def _page(self):
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        width, height = 700, 300
        image = np.full((height, width), 235, np.uint8)
        heatmap = np.zeros((height // 2, width // 2), np.uint8)
        # line 0: seven characters; the fourth (x=320) is tall and CRAFT missed it (no heatmap blob)
        line0 = [(80, 120), (160, 120), (240, 120), (320, 110), (400, 120), (480, 120), (560, 120)]
        for x, y in line0:
            if x == 320:
                cv2.rectangle(image, (305, 50), (335, 170), 25, -1)
            else:
                cv2.rectangle(image, (x - 15, 100), (x + 15, 140), 25, -1)
                cv2.circle(heatmap, (x // 2, y // 2), 10, 230, -1)
        # line 1: four detected characters, no box
        line1 = [(100, 250), (180, 250), (260, 250), (340, 250)]
        for x, y in line1:
            cv2.rectangle(image, (x - 15, 235), (x + 15, 265), 25, -1)
            cv2.circle(heatmap, (x // 2, y // 2), 9, 230, -1)
        image_path, heatmap_path = root / "page.jpg", root / "page_heatmap.jpg"
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(heatmap_path), heatmap)

        def baseline(points):
            return " ".join(f"{x},{y}" for x, y in points)

        xml_path = root / "page.xml"
        xml_path.write_text(
            f"""<?xml version="1.0" encoding="UTF-8"?>
<PcGts xmlns="{self.PAGE_NS}">
  <Page imageFilename="page.jpg" imageWidth="{width}" imageHeight="{height}">
    <TextRegion id="region_0" custom="textbox_label_0">
      <Coords points="0,0 {width},0 {width},{height} 0,{height}" />
      <TextLine id="region_0_line_0" custom="structure_line_id_0"><Baseline points="{baseline(line0)}" /></TextLine>
      <TextLine id="region_0_line_1" custom="structure_line_id_1"><Baseline points="{baseline(line1)}" /></TextLine>
    </TextRegion>
  </Page>
</PcGts>
""",
            encoding="utf-8",
        )
        return root, image_path, heatmap_path, xml_path

    def _run(self, root, image_path, heatmap_path, xml_path, variant, boxes, tag):
        """``variant`` "v3" is the production runtime config; "v2" is it without character_box_mode."""
        from recognition.line_segmentation.pagexml import load_baseline_records

        config = get_strategy_runtime_config(include_empty_text_lines=True)
        if variant == "v2":
            del config["character_box_mode"]
        if boxes is not None:
            config["character_boxes_by_line_id"] = boxes
        out_xml, metadata_path = root / tag / "page.xml", root / tag / "meta.json"
        result = apply_text_line_segmentation_strategy(
            page_image_path=image_path, heatmap_path=heatmap_path, source_pagexml_path=xml_path,
            output_pagexml_path=out_xml, strategy_name=get_production_strategy_name(), strategy_config=config,
            metadata_path=metadata_path,
        )
        records = {int(r["line_numeric_id"]): r for r in load_baseline_records(out_xml, include_empty_text_lines=True)}
        polygons = {}
        for line in ET.parse(out_xml).getroot().iter(f"{{{self.PAGE_NS}}}TextLine"):
            numeric = int(line.get("custom").split("structure_line_id_")[1])
            coords = line.find(f"{{{self.PAGE_NS}}}Coords").get("points")
            polygons[numeric] = [tuple(int(v) for v in point.split(",")) for point in coords.split()]
        return result, polygons, records

    def test_box_defines_the_boxed_character_and_nothing_else_changes(self):
        from shapely.geometry import Polygon, box as shapely_box

        page = self._page()
        box = [303.0, 48.0, 337.0, 172.0]
        v2_plain, v2_polygons, _ = self._run(*page, "v2", None, "v2")
        _, v2_boxed_polygons, _ = self._run(*page, "v2", {0: [box]}, "v2_boxes")
        v3_result, v3_polygons, _ = self._run(*page, "v3", {0: [box]}, "v3")
        _, v3_plain_polygons, _ = self._run(*page, "v3", None, "v3_plain")

        # v2 ignores boxes; v3 without boxes is v2
        self.assertEqual(v2_boxed_polygons, v2_polygons)
        self.assertEqual(v3_plain_polygons, v2_polygons)
        # the line without a box is unchanged
        self.assertEqual(v3_polygons[1], v2_polygons[1])

        drawn = shapely_box(*box)

        def coverage(points):
            return Polygon(points).buffer(0).intersection(drawn).area / drawn.area

        self.assertLess(coverage(v2_polygons[0]), 0.9)  # the heuristic band cuts the tall glyph
        self.assertGreater(coverage(v3_polygons[0]), 0.98)
        # over the box's span the polygon stays within the box's rows (trimmed, not padded)
        inner = Polygon(v3_polygons[0]).buffer(0).intersection(shapely_box(box[0] + 3, 0, box[2] - 3, 300))
        self.assertGreaterEqual(inner.bounds[1], box[1] - 2)
        self.assertLessEqual(inner.bounds[3], box[3] + 2)
        line0 = next(item for item in v3_result.line_metadata if int(item["line_numeric_id"]) == 0)
        self.assertEqual(line0["character_box_count"], 1)
        self.assertEqual(line0["character_box_mode"], "replace")
        self.assertEqual(v3_result.geometry_summary["character_box_line_count"], 1)

    # ---- the box changes the polygon over its own span only ----------
    def _synthetic(self, width, height, lines, glyphs, blobs, ellipses=()):
        import tempfile

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        image = np.full((height, width), 235, np.uint8)
        for x0, y0, x1, y1 in glyphs:
            cv2.rectangle(image, (int(x0), int(y0)), (int(x1), int(y1)), 25, -1)
        heatmap = np.zeros((height // 2, width // 2), np.uint8)
        for x, y, r in blobs:
            cv2.circle(heatmap, (int(x // 2), int(y // 2)), int(r), 230, -1)
        for x, y, ax, ay in ellipses:
            cv2.ellipse(heatmap, (int(x // 2), int(y // 2)), (int(ax // 2), int(ay // 2)), 0, 0, 360, 230, -1)
        image_path, heatmap_path, xml_path = root / "page.jpg", root / "page_heatmap.jpg", root / "page.xml"
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(heatmap_path), heatmap)
        text_lines = "\n".join(
            f'<TextLine id="l{i}" custom="structure_line_id_{i}"><Baseline points="'
            + " ".join(f"{int(round(x))},{int(round(y))}" for x, y in pts) + '" /></TextLine>'
            for i, pts in lines.items()
        )
        xml_path.write_text(
            f'<?xml version="1.0" encoding="UTF-8"?>\n<PcGts xmlns="{self.PAGE_NS}"><Page imageFilename="page.jpg" '
            f'imageWidth="{width}" imageHeight="{height}"><TextRegion id="r0"><Coords points="0,0 {width},0 '
            f'{width},{height} 0,{height}" />{text_lines}</TextRegion></Page></PcGts>\n',
            encoding="utf-8",
        )
        return root, image_path, heatmap_path, xml_path

    @staticmethod
    def _rows_at(points, x):
        from shapely.geometry import Polygon, box as shapely_box

        part = Polygon(points).buffer(0).intersection(shapely_box(x - 2, 0, x + 2, 10_000))
        return None if part.is_empty else (round(part.bounds[1]), round(part.bounds[3]))

    @staticmethod
    def _cover(points, rect):
        from shapely.geometry import Polygon, box as shapely_box

        return Polygon(points).buffer(0).intersection(shapely_box(*rect)).area / shapely_box(*rect).area

    def test_tall_box_changes_only_its_own_span(self):
        xs = [140, 220, 260, 380, 460, 540]
        glyphs = [(x - 15, 100, x + 15, 140) for x in xs if x != 260] + [(245, 90, 275, 190)]
        page = self._synthetic(700, 260, {0: [(x, 120) for x in xs]}, glyphs, [(x, 120, 9) for x in xs if x != 260])
        v2, v2_polygons, _ = self._run(*page, "v2", None, "v2")
        v3, v3_polygons, _ = self._run(*page, "v3", {0: [[243, 88, 277, 192]]}, "v3")
        for x in (380, 460, 540):
            self.assertEqual(self._rows_at(v3_polygons[0], x), self._rows_at(v2_polygons[0], x), x)
        self.assertEqual(v3.line_metadata[0]["line_half_width_px"], v2.line_metadata[0]["line_half_width_px"])
        self.assertGreater(self._cover(v3_polygons[0], (245, 90, 275, 190)), 0.98)

    def test_component_partly_inside_a_box_is_kept(self):
        xs = [100, 170, 240, 310, 380]
        glyphs = [(x - 15, 115, x + 15, 185) for x in xs]
        page = self._synthetic(600, 300, {0: [(x, 150) for x in xs]}, glyphs, [],
                               ellipses=[(170, 150, 90, 30), (345, 150, 50, 30)])  # one blob over three characters
        _, v2_polygons, _ = self._run(*page, "v2", None, "v2")
        v3, v3_polygons, _ = self._run(*page, "v3", {0: [[153, 113, 187, 187]]}, "v3")
        self.assertEqual(v3.line_metadata[0]["character_box_superseded_component_count"], 0)
        for glyph in (glyphs[0], glyphs[2]):  # the unboxed neighbours under the same blob
            self.assertGreaterEqual(self._cover(v3_polygons[0], glyph), self._cover(v2_polygons[0], glyph) - 0.01)

    def test_box_at_a_ring_seam_stays_local(self):
        import math

        from shapely.geometry import Polygon

        cx, cy, radius, count = 300, 300, 200, 24
        angles = [-math.pi / 2 + 2 * math.pi * k / count for k in range(count)]
        points = [(cx + radius * math.cos(a), cy + radius * math.sin(a)) for a in angles]
        page = self._synthetic(600, 600, {0: points + [points[0]]},
                               [(x - 12, y - 12, x + 12, y + 12) for x, y in points], [(x, y, 7) for x, y in points])
        _, v2_polygons, _ = self._run(*page, "v2", None, "v2")
        x, y = points[0]  # the top character: the ring is cut there
        _, v3_polygons, _ = self._run(*page, "v3", {0: [[x - 14, y - 59, x + 14, y + 14]]}, "v3")
        area_v2, area_v3 = (Polygon(p).buffer(0).area for p in (v2_polygons[0], v3_polygons[0]))
        self.assertLess(area_v3, area_v2 * 1.1)  # the box adds its own area, not a band round the ring
        # far from the box only the polygon simplification (a fixed point budget) can move the outline
        far_v2, far_v3 = self._rows_at(v2_polygons[0], cx + radius), self._rows_at(v3_polygons[0], cx + radius)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(far_v2, far_v3)), 8)

    def test_line_without_detected_components_still_falls_back(self):
        xs = [100, 170, 240, 310]
        glyphs = [(x - 15, 130, x + 15, 170) for x in xs]
        page = self._synthetic(600, 300, {0: [(x, 150) for x in xs]}, glyphs, [])  # CRAFT found nothing on the line
        v2, v2_polygons, _ = self._run(*page, "v2", None, "v2")
        v3, v3_polygons, _ = self._run(*page, "v3", {0: [[154, 128, 186, 172]]}, "v3")
        self.assertTrue(v2.line_metadata[0]["image_fallback_used"])
        self.assertTrue(v3.line_metadata[0]["image_fallback_used"])
        for glyph in glyphs:
            self.assertGreater(self._cover(v3_polygons[0], glyph), 0.95)

    def test_a_one_character_line_whose_blob_the_box_replaced_is_the_box(self):
        page = self._synthetic(400, 300, {0: [(200, 150)]}, [(170, 110, 230, 190), (232, 140, 330, 160)],
                               [(200, 150, 12)])  # a long ink stroke touches the character
        v3, v3_polygons, _ = self._run(*page, "v3", {0: [[168, 108, 232, 192]]}, "v3")
        self.assertFalse(v3.line_metadata[0]["image_fallback_used"])
        self.assertGreater(self._cover(v3_polygons[0], (168, 108, 232, 192)), 0.97)
        self.assertLess(self._cover(v3_polygons[0], (240, 140, 330, 160)), 0.05)  # the stroke is not grown in

    def test_save_passes_each_lines_boxes_in_page_pixels(self):
        import tempfile

        from gnn_inference import _character_boxes_by_line_id
        from layout_node_boxes import write_node_boxes_sidecar

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        nodes = [{"x": 100.0, "y": 50.0}, {"x": 140.0, "y": 52.0, "box": [128.0, 30.0, 152.0, 74.0]},
                 {"x": 300.0, "y": 200.0, "box": [290.0, 185.0, 310.0, 215.0]}]
        write_node_boxes_sidecar(tmp.name, "p", nodes, 0.5)
        points = np.array([[n["x"] * 0.5, n["y"] * 0.5, 0.0] for n in nodes])
        boxes = _character_boxes_by_line_id(tmp.name, "p", points, np.array([0, 0, 1]))
        self.assertEqual(boxes, {0: [[128.0, 30.0, 152.0, 74.0]], 1: [[290.0, 185.0, 310.0, 215.0]]})
        self.assertEqual(_character_boxes_by_line_id(tmp.name, "missing", points, np.array([0, 0, 1])), {})


if __name__ == "__main__":
    unittest.main()

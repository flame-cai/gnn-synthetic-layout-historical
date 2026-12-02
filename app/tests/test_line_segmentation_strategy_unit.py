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
    get_text_line_segmentation_strategy,
    list_text_line_segmentation_strategies,
)
from recognition.line_segmentation.runtime_config import get_strategy_runtime_config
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

    def test_registry_returns_legacy_strategy(self):
        strategy = get_text_line_segmentation_strategy("legacy_axis_bound_v1")

        self.assertEqual(strategy.name, "legacy_axis_bound_v1")
        self.assertIn("legacy_axis_bound_v1", list_text_line_segmentation_strategies())
        self.assertIn("local_tangent_band_v1", list_text_line_segmentation_strategies())
        self.assertIn("local_polygons_v1", list_text_line_segmentation_strategies())
        self.assertIn("local_polygons_hstraight_smooth_unwrap_v1", list_text_line_segmentation_strategies())
        self.assertIn("local_polygons_stable_unwrap_v1", list_text_line_segmentation_strategies())

    def test_registry_returns_local_tangent_strategy(self):
        strategy = get_text_line_segmentation_strategy("local_tangent_band_v1")

        self.assertEqual(strategy.name, "local_tangent_band_v1")

    def test_registry_returns_local_polygons_strategy(self):
        strategy = get_text_line_segmentation_strategy("local_polygons_v1")

        self.assertEqual(strategy.name, "local_polygons_v1")

    def test_registry_returns_horizontal_straight_smooth_unwrap_strategy(self):
        strategy = get_text_line_segmentation_strategy("local_polygons_hstraight_smooth_unwrap_v1")

        self.assertEqual(strategy.name, "local_polygons_hstraight_smooth_unwrap_v1")

    def test_registry_returns_stable_unwrap_strategy(self):
        strategy = get_text_line_segmentation_strategy("local_polygons_stable_unwrap_v1")

        self.assertEqual(strategy.name, "local_polygons_stable_unwrap_v1")

    def test_unknown_strategy_error_names_request(self):
        with self.assertRaisesRegex(ValueError, "does_not_exist"):
            get_text_line_segmentation_strategy("does_not_exist")

    def test_legacy_strategy_writes_coords_without_reading_pagexml_coords(self):
        tmp_root, _, xml_path, image_path, heatmap_path = self._make_synthetic_page("direct_apply")
        output_xml_path = tmp_root / "out" / "unit_page.xml"
        metadata_path = tmp_root / "out" / "metadata.json"

        result = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=output_xml_path,
            strategy_name="legacy_axis_bound_v1",
            metadata_path=metadata_path,
        )

        self.assertEqual(result.strategy_name, "legacy_axis_bound_v1")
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
            line_segmentation_strategy_name="local_polygons_v1",
        )

        self.assertEqual(implicit.line_segmentation_strategy_name, get_production_strategy_name())
        self.assertEqual(implicit.line_segmentation_strategy_name, "local_polygons_stable_unwrap_v3")
        self.assertEqual(explicit.line_segmentation_strategy_name, "local_polygons_v1")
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

    def test_app_save_module_uses_named_strategy_registry(self):
        source = (APP_ROOT / "gnn_inference.py").read_text(encoding="utf-8")
        pagexml_source = (APP_ROOT / "recognition" / "pagexml_line_dataset.py").read_text(encoding="utf-8")

        self.assertIn("get_production_strategy_name", source)
        self.assertNotIn("get_benchmark_strategy_name", source)
        self.assertIn("get_production_strategy_name", pagexml_source)
        self.assertNotIn("get_benchmark_strategy_name", pagexml_source)
        self.assertIn("apply_text_line_segmentation_strategy", source)
        self.assertIn("get_strategy_runtime_config", source)
        self.assertNotIn("graph_nodes_by_line_id", source)
        self.assertEqual(get_production_strategy_name(), "local_polygons_stable_unwrap_v3")

    def test_production_stable_unwrap_runtime_config_uses_benchmark_threshold(self):
        config = get_strategy_runtime_config(get_production_strategy_name(), include_empty_text_lines=True)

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

    def test_local_tangent_vertical_line_unwraps_to_horizontal_crop(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "local_vertical",
            "48,18 48,78",
            [(42, 18, 12, 60)],
        )

        prepared = prepare_page_line_dataset(
            xml_path,
            image_path,
            tmp_root / "prepared",
            heatmap_path=heatmap_path,
            geometry_source="baseline_heatmap",
            line_segmentation_strategy_name="local_tangent_band_v1",
        )

        self.assertEqual(prepared.line_segmentation_strategy_name, "local_tangent_band_v1")
        self.assertEqual(len(prepared.records), 1)
        crop = cv2.imread(str(Path(prepared.finetune_dataset_dir) / prepared.records[0].flat_image_rel_path), cv2.IMREAD_GRAYSCALE)
        self.assertGreater(crop.shape[1], crop.shape[0])
        self.assertEqual(prepared.records[0].crop_metadata["topology"]["line_kind"], "vertical_straight")
        self.assertEqual(prepared.records[0].crop_metadata["orientation"]["selected_transform"], "identity")

    def test_local_tangent_curved_line_writes_band_metadata(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "local_curved",
            "18,70 32,44 48,30 64,44 78,70",
            [(18, 64, 60, 12), (30, 42, 36, 12)],
        )
        metadata_path = tmp_root / "out" / "metadata.json"

        result = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_tangent_band_v1",
            metadata_path=metadata_path,
        )

        self.assertEqual(result.strategy_name, "local_tangent_band_v1")
        self.assertEqual(result.prepared_line_count, 1)
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        line = payload["line_metadata"][0]
        self.assertEqual(line["line_kind"], "curved_open")
        self.assertEqual(line["crop_model"], "local_tangent_band")
        self.assertGreater(len(line["coords_points"]), 4)

    def test_local_tangent_circular_out_and_back_normalizes_topology(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "local_circular",
            "48,16 78,48 48,80 18,48 48,16 18,48 48,80 78,48",
            [(16, 16, 64, 64)],
        )
        metadata_path = tmp_root / "out" / "metadata.json"

        apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_tangent_band_v1",
            metadata_path=metadata_path,
        )

        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        topology = payload["line_metadata"][0]["topology"]
        self.assertTrue(topology["was_out_and_back"])
        self.assertTrue(topology["is_closed"])
        self.assertEqual(payload["line_metadata"][0]["line_kind"], "closed_circular")
        self.assertEqual(payload["line_metadata"][0]["crop_model"], "local_tangent_band")

    def test_local_polygons_page_preparation_and_ocr_unwrap_are_separate(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "local_polygons_horizontal",
            "18,48 78,48",
            [(18, 42, 60, 12)],
        )
        metadata_path = tmp_root / "out" / "metadata.json"

        result = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_polygons_v1",
            metadata_path=metadata_path,
        )

        self.assertEqual(result.strategy_name, "local_polygons_v1")
        self.assertEqual(result.prepared_line_count, 1)
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        line = payload["line_metadata"][0]
        self.assertEqual(line["crop_model"], "local_polygon_unwrap")
        self.assertEqual(line["component_projection_model"], "heatmap_component_contour_mask")
        self.assertEqual(line["local_cleanup_model"], "legacy_remap_top_bottom_cc")
        self.assertEqual(line["final_mask_normal_pad_px"], 0.0)
        self.assertEqual(line["final_mask_station_pad_px"], 1.0)
        self.assertFalse(payload["geometry_summary"]["used_legacy_axis_bound_delegate"])
        self.assertEqual(payload["geometry_summary"]["local_cleanup_model"], "legacy_remap_top_bottom_cc")
        self.assertNotIn("unwrap_strategy", line)

        prepared = prepare_page_line_dataset(
            xml_path,
            image_path,
            tmp_root / "prepared",
            heatmap_path=heatmap_path,
            geometry_source="baseline_heatmap",
            line_segmentation_strategy_name="local_polygons_v1",
        )

        self.assertEqual(prepared.line_segmentation_strategy_name, "local_polygons_v1")
        self.assertEqual(len(prepared.records), 1)
        crop_metadata = prepared.records[0].crop_metadata
        self.assertTrue(crop_metadata["used_unwrap"])
        self.assertEqual(crop_metadata["crop_model"], "local_polygon_unwrap")
        self.assertEqual(crop_metadata["unwrap_strategy"], "baseline_local_tangent")
        self.assertEqual(
            crop_metadata["strategy_line_metadata"]["component_projection_model"],
            "heatmap_component_contour_mask",
        )
        self.assertEqual(
            crop_metadata["strategy_line_metadata"]["local_cleanup_model"],
            "legacy_remap_top_bottom_cc",
        )

    def test_horizontal_straight_smooth_unwrap_strategy_changes_only_horizontal_crop_model(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "hstraight_smooth_unwrap",
            "18,48 48,47 78,48",
            [(18, 42, 60, 12)],
        )
        benchmark_metadata_path = tmp_root / "benchmark" / "metadata.json"
        proposed_metadata_path = tmp_root / "proposed" / "metadata.json"
        benchmark = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "benchmark" / "unit_page.xml",
            strategy_name="local_polygons_v1",
            metadata_path=benchmark_metadata_path,
        )
        proposed = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "proposed" / "unit_page.xml",
            strategy_name="local_polygons_hstraight_smooth_unwrap_v1",
            metadata_path=proposed_metadata_path,
        )

        self.assertEqual(proposed.strategy_name, "local_polygons_hstraight_smooth_unwrap_v1")
        self.assertEqual(
            proposed.geometry_summary["geometry_delegate_strategy_name"],
            "local_polygons_v1",
        )
        self.assertEqual(
            benchmark.line_metadata[0]["coords_points"],
            proposed.line_metadata[0]["coords_points"],
        )
        self.assertEqual(
            proposed.line_metadata[0]["crop_model"],
            "local_polygon_horizontal_straight_fit_unwrap",
        )

        prepared = prepare_page_line_dataset(
            xml_path,
            image_path,
            tmp_root / "prepared",
            heatmap_path=heatmap_path,
            geometry_source="baseline_heatmap",
            line_segmentation_strategy_name="local_polygons_hstraight_smooth_unwrap_v1",
        )
        crop_metadata = prepared.records[0].crop_metadata
        self.assertTrue(crop_metadata["used_unwrap"])
        self.assertEqual(crop_metadata["crop_model"], "local_polygon_horizontal_straight_fit_unwrap")
        self.assertEqual(crop_metadata["unwrap_strategy"], "horizontal_straight_fit_tangent")
        self.assertTrue(crop_metadata["horizontal_straight_fit"]["eligible"])

    def test_stable_unwrap_strategy_is_independent_and_adds_unwrap_crops(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "stable_unwrap_circular",
            "48,16 78,48 48,80 18,48 48,16 18,48 48,80 78,48",
            [(16, 16, 64, 64)],
        )
        benchmark = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "benchmark" / "unit_page.xml",
            strategy_name="local_polygons_v1",
            metadata_path=tmp_root / "benchmark" / "metadata.json",
        )
        proposed = apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "proposed" / "unit_page.xml",
            strategy_name="local_polygons_stable_unwrap_v1",
            metadata_path=tmp_root / "proposed" / "metadata.json",
        )

        self.assertEqual(proposed.strategy_name, "local_polygons_stable_unwrap_v1")

        # This used to assert the two strategies emit identical Coords, which
        # was true when local_polygons_stable_unwrap_v1 was frozen out of
        # local_polygons_v1 on 2026-05-30. It stopped being true once the
        # frozen copy took geometry fixes that local_polygons_v1 never got
        # (f3bf6c5 heatmap assignment, f11af33 heatmap/baseline interception).
        # The freeze is a provenance statement, not a promise of ongoing
        # equality, so assert what still has to hold: both build a real polygon
        # from the same inputs, and the frozen copy is nobody's delegate.
        benchmark_coords = benchmark.line_metadata[0]["coords_points"]
        proposed_coords = proposed.line_metadata[0]["coords_points"]
        for coords in (benchmark_coords, proposed_coords):
            self.assertGreaterEqual(len(coords), 4)
            self.assertTrue(all(len(point) == 2 for point in coords))
        self.assertEqual(proposed.line_metadata[0]["crop_model"], "local_polygon_stable_unwrap")
        self.assertNotIn("geometry_delegate_strategy_name", proposed.geometry_summary)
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
            line_segmentation_strategy_name="local_polygons_stable_unwrap_v1",
        )
        crop_metadata = prepared.records[0].crop_metadata
        self.assertTrue(crop_metadata["used_unwrap"])
        self.assertEqual(crop_metadata["crop_model"], "local_polygon_stable_unwrap")
        self.assertEqual(crop_metadata["unwrap_strategy"], "stable_arclength_tangent")
        self.assertTrue(crop_metadata["stable_unwrap"]["used_stable_path"])
        self.assertTrue(crop_metadata["stable_unwrap"]["vectorized_station_sampling"])
        self.assertEqual(crop_metadata["stable_unwrap"]["station_sampling"], "endpoint_exclusive_closed")

    def test_stable_unwrap_benchmark_does_not_import_production_strategy(self):
        source = (APP_ROOT / "recognition" / "line_segmentation" / "local_polygons_stable_unwrap.py").read_text(
            encoding="utf-8"
        )

        self.assertNotIn("from .local_polygons", source)
        self.assertNotIn("LocalPolygonsStrategy", source)
        self.assertNotIn("geometry_delegate_strategy_name", source)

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
            strategy_name="local_polygons_stable_unwrap_v1",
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
            strategy_name="local_polygons_stable_unwrap_v1",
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
            strategy_name="local_polygons_stable_unwrap_v1",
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
            strategy_name="local_polygons_stable_unwrap_v1",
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
            strategy_name="local_polygons_stable_unwrap_v1",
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
            line_segmentation_strategy_name="local_polygons_stable_unwrap_v1",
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
            strategy_name="local_polygons_stable_unwrap_v1",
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
            strategy_name="local_polygons_stable_unwrap_v1",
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
            strategy_name="local_polygons_stable_unwrap_v1",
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
            strategy_name="local_polygons_stable_unwrap_v1",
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
            strategy_name="local_polygons_stable_unwrap_v1",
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
            strategy_name="local_polygons_stable_unwrap_v1",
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
            strategy_name="local_polygons_stable_unwrap_v1",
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

    def test_local_polygons_vertical_line_keeps_open_final_mask_tight(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "local_polygons_vertical",
            "48,18 48,78",
            [(42, 18, 12, 60)],
        )
        metadata_path = tmp_root / "out" / "metadata.json"

        apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_polygons_v1",
            metadata_path=metadata_path,
        )

        line = json.loads(metadata_path.read_text(encoding="utf-8"))["line_metadata"][0]
        self.assertEqual(line["line_kind"], "vertical_straight")
        self.assertEqual(line["crop_model"], "local_polygon_unwrap")
        self.assertEqual(line["final_mask_normal_pad_px"], 0.0)

    def test_local_polygons_remapped_local_cleanup_trims_top_boundary_noise(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "local_polygons_cleanup",
            "18,48 78,48",
            [(18, 42, 60, 12)],
        )
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        image[32:36, 18:78] = 20
        cv2.imwrite(str(image_path), image)
        metadata_path = tmp_root / "out" / "metadata.json"

        apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_polygons_v1",
            metadata_path=metadata_path,
        )

        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        line = payload["line_metadata"][0]
        self.assertEqual(line["local_cleanup_model"], "legacy_remap_top_bottom_cc")
        self.assertGreater(line["local_cleanup_removed_boundary_component_count"], 0)
        self.assertGreater(line["local_cleanup_top_trim_px_total"], 0)
        self.assertEqual(line["crop_model"], "local_polygon_unwrap")

    def test_local_polygons_open_baseline_projects_beyond_short_endpoints(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "local_polygons_short_baseline",
            "40,48 60,48",
            [(18, 42, 14, 12), (68, 42, 16, 12)],
        )
        metadata_path = tmp_root / "out" / "metadata.json"

        apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_polygons_v1",
            metadata_path=metadata_path,
        )

        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        coords = payload["line_metadata"][0]["coords_points"]
        x_values = [point[0] for point in coords]
        self.assertLessEqual(min(x_values), 20)
        self.assertGreaterEqual(max(x_values), 80)
        self.assertEqual(payload["line_metadata"][0]["crop_model"], "local_polygon_unwrap")

        prepared = prepare_page_line_dataset(
            xml_path,
            image_path,
            tmp_root / "prepared",
            heatmap_path=heatmap_path,
            geometry_source="baseline_heatmap",
            line_segmentation_strategy_name="local_polygons_v1",
        )
        crop_metadata = prepared.records[0].crop_metadata
        self.assertLess(crop_metadata["station_min_px"], 0.0)
        self.assertGreater(crop_metadata["station_max_px"], 20.0)
        self.assertGreater(crop_metadata["output_width_px"], 40)

    def test_local_polygons_point_baseline_preserves_component_width(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "local_polygons_point_baseline",
            "48,48",
            [(30, 40, 36, 16)],
        )
        metadata_path = tmp_root / "out" / "metadata.json"

        apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_polygons_v1",
            metadata_path=metadata_path,
        )

        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        line_metadata = payload["line_metadata"][0]
        coords = line_metadata["coords_points"]
        x_values = [point[0] for point in coords]
        y_values = [point[1] for point in coords]
        self.assertEqual(line_metadata["line_kind"], "point")
        self.assertGreater(max(x_values) - min(x_values), 25)
        self.assertGreater(max(y_values) - min(y_values), 12)
        self.assertLess(line_metadata["local_s_min"], 0.0)
        self.assertGreater(line_metadata["local_s_max"], 0.0)

        prepared = prepare_page_line_dataset(
            xml_path,
            image_path,
            tmp_root / "prepared",
            heatmap_path=heatmap_path,
            geometry_source="baseline_heatmap",
            line_segmentation_strategy_name="local_polygons_v1",
        )
        crop_metadata = prepared.records[0].crop_metadata
        crop = cv2.imread(
            str(Path(prepared.finetune_dataset_dir) / prepared.records[0].flat_image_rel_path),
            cv2.IMREAD_GRAYSCALE,
        )
        self.assertTrue(crop_metadata["used_unwrap"])
        self.assertIsNone(crop_metadata["fallback_reason"])
        self.assertEqual(crop_metadata["topology"]["line_kind"], "point")
        self.assertGreater(crop_metadata["output_width_px"], 25)
        self.assertGreater(crop.shape[1], 25)
        self.assertGreater(crop.shape[0], 12)

    def test_local_polygons_circular_line_uses_normalized_closed_baseline(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "local_polygons_circular",
            "48,16 78,48 48,80 18,48 48,16 18,48 48,80 78,48",
            [(16, 16, 64, 64)],
        )

        prepared = prepare_page_line_dataset(
            xml_path,
            image_path,
            tmp_root / "prepared",
            heatmap_path=heatmap_path,
            geometry_source="baseline_heatmap",
            line_segmentation_strategy_name="local_polygons_v1",
        )

        self.assertEqual(prepared.line_segmentation_strategy_name, "local_polygons_v1")
        self.assertEqual(len(prepared.records), 1)
        crop_metadata = prepared.records[0].crop_metadata
        self.assertTrue(crop_metadata["used_unwrap"])
        self.assertEqual(crop_metadata["crop_model"], "local_polygon_unwrap")
        self.assertEqual(crop_metadata["topology"]["line_kind"], "closed_circular")
        self.assertTrue(crop_metadata["strategy_line_metadata"]["topology"]["is_closed"])
        self.assertGreater(crop_metadata["output_width_px"], crop_metadata["output_height_px"])

    def test_local_polygons_circular_line_uses_heatmap_contour_not_axis_bbox_height(self):
        tmp_root, xml_path, image_path, heatmap_path = self._make_single_line_page(
            "local_polygons_circular_contour_bounds",
            "64,24 104,64 64,104 24,64 64,24 24,64 64,104 104,64",
            [],
        )
        image = np.full((128, 128), 240, dtype=np.uint8)
        heatmap = np.zeros((128, 128), dtype=np.uint8)
        cv2.line(image, (78, 22), (110, 54), 20, thickness=5)
        cv2.line(heatmap, (78, 22), (110, 54), 255, thickness=5)
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(heatmap_path), heatmap)

        metadata_path = tmp_root / "out" / "metadata.json"
        apply_text_line_segmentation_strategy(
            page_image_path=image_path,
            heatmap_path=heatmap_path,
            source_pagexml_path=xml_path,
            output_pagexml_path=tmp_root / "out" / "unit_page.xml",
            strategy_name="local_polygons_v1",
            metadata_path=metadata_path,
        )

        line = json.loads(metadata_path.read_text(encoding="utf-8"))["line_metadata"][0]
        self.assertEqual(line["component_projection_model"], "heatmap_component_contour_mask")
        self.assertEqual(line["line_kind"], "closed_circular")
        self.assertEqual(line["final_mask_normal_pad_px"], 10.0)
        self.assertLess(line["local_n_max"] - line["local_n_min"], 55.0)


class StableUnwrapResearchOptInTest(unittest.TestCase):
    """Experiment C recipe search (2026-11-16): research keys of the stable-unwrap strategy
    are absent from every production config and change nothing unless set."""

    def test_research_keys_are_absent_from_production_configs(self):
        """Only v2 and v3 carry research keys: exactly the four adopted on 2026-11-18."""
        from recognition.line_segmentation.local_polygons_stable_unwrap import (
            DEFAULT_LOCAL_POLYGON_CONFIG,
            RESEARCH_OPT_IN_KEYS,
            STABLE_UNWRAP_V2_CONFIG,
            _normalise_config,
        )
        from recognition.line_segmentation.runtime_config import PRODUCTION_STRATEGY_RUNTIME_CONFIGS

        for key in RESEARCH_OPT_IN_KEYS:
            self.assertNotIn(key, DEFAULT_LOCAL_POLYGON_CONFIG)
            self.assertNotIn(key, _normalise_config({}))
            for name, config in PRODUCTION_STRATEGY_RUNTIME_CONFIGS.items():
                if name in ("local_polygons_stable_unwrap_v2", "local_polygons_stable_unwrap_v3") \
                        and key in STABLE_UNWRAP_V2_CONFIG:
                    self.assertEqual(config[key], STABLE_UNWRAP_V2_CONFIG[key])
                else:
                    self.assertNotIn(key, config, name)

    def test_v2_is_v1_with_the_adopted_keys_and_stays_registered(self):
        from recognition.line_segmentation.local_polygons_stable_unwrap import (
            STABLE_UNWRAP_V2_CONFIG,
            LocalPolygonsStableUnwrapV2Strategy,
        )
        from recognition.line_segmentation.registry import validate_production_role_strategy
        from recognition.line_segmentation.runtime_config import PRODUCTION_STRATEGY_RUNTIME_CONFIGS
        from recognition.line_segmentation.strategy_config import get_production_strategy_name
        from recognition.line_segmentation.unwrap import should_unwrap_strategy

        configs = PRODUCTION_STRATEGY_RUNTIME_CONFIGS
        self.assertEqual(configs["local_polygons_stable_unwrap_v2"],
                         {**configs["local_polygons_stable_unwrap_v1"], **STABLE_UNWRAP_V2_CONFIG})
        strategy = get_text_line_segmentation_strategy("local_polygons_stable_unwrap_v2")
        self.assertIsInstance(strategy, LocalPolygonsStableUnwrapV2Strategy)
        self.assertEqual(strategy.name, "local_polygons_stable_unwrap_v2")
        validate_production_role_strategy("local_polygons_stable_unwrap_v2")
        self.assertTrue(should_unwrap_strategy("local_polygons_stable_unwrap_v2"))
        self.assertEqual(get_production_strategy_name(), "local_polygons_stable_unwrap_v3")  # since 2026-12-01

    def test_v2_read_mode_crops_follow_the_repaired_baseline(self):
        """A curved line the GNN export walked twice (backtracking from a spur): v2 records the
        topology repairs per line, so a crop cut without the strategy config (Read Mode, OCR
        training) unwraps the same repaired baseline the polygon and stations were built on."""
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
        config = get_strategy_runtime_config("local_polygons_stable_unwrap_v2", include_empty_text_lines=True)
        apply_text_line_segmentation_strategy(
            page_image_path=image_path, heatmap_path=heatmap_path, source_pagexml_path=xml_path,
            output_pagexml_path=out_xml, strategy_name="local_polygons_stable_unwrap_v2",
            strategy_config=config, metadata_path=metadata_path,
        )
        line_meta = load_line_segmentation_metadata_by_numeric_id(metadata_path)[0]
        self.assertEqual(line_meta["baseline_topology_repairs"],
                         {"baseline_single_pass": True, "ring_close_min_turns": 0.875, "ring_check_closed": True})
        self.assertIn("research_single_pass_spine", line_meta["topology"]["normalization_actions"])
        record = load_baseline_records(out_xml, include_empty_text_lines=True)[0]
        processing_image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        def unwrap_topology(metadata):
            crop = crop_line_record_for_ocr(processing_image, record, strategy_name="local_polygons_stable_unwrap_v2",
                                            strategy_line_metadata=metadata, crop_config=None)
            self.assertTrue(crop.metadata.get("used_unwrap"), crop.metadata.get("fallback_reason"))
            return crop.metadata["topology"]

        read_mode = unwrap_topology(line_meta)
        for key in ("normalization_actions", "normalized_point_count", "line_kind", "is_closed"):
            self.assertEqual(read_mode[key], line_meta["topology"][key], key)
        self.assertAlmostEqual(read_mode["baseline_length"], line_meta["topology"]["baseline_length"], places=3)
        # without the per-line record the unwrap would walk the line twice, against the polygon
        stripped = {k: v for k, v in line_meta.items() if k != "baseline_topology_repairs"}
        self.assertGreater(unwrap_topology(stripped)["baseline_length"], read_mode["baseline_length"] * 1.3)

    def test_non_horizontal_final_pad_applies_to_open_non_horizontal_kinds_only(self):
        from types import SimpleNamespace

        from recognition.line_segmentation.local_polygons_stable_unwrap import _final_mask_padding_px, _normalise_config

        kinds = ("horizontal_straight", "vertical_straight", "curved_open", "point", "closed_circular")
        default = _normalise_config({})
        for kind in kinds:  # unset: the production values
            expected = default["closed_circular_final_mask_normal_pad_px"] if kind == "closed_circular" else default["final_mask_normal_pad_px"]
            self.assertEqual(_final_mask_padding_px(default, SimpleNamespace(line_kind=kind)),
                             (expected, default["final_mask_station_pad_px"]))
        research = _normalise_config({"non_horizontal_final_mask_normal_pad_px": 7.0})
        got = {kind: _final_mask_padding_px(research, SimpleNamespace(line_kind=kind))[0] for kind in kinds}
        self.assertEqual(got, {"horizontal_straight": default["final_mask_normal_pad_px"], "vertical_straight": 7.0,
                               "curved_open": 7.0, "point": 7.0,
                               "closed_circular": default["closed_circular_final_mask_normal_pad_px"]})


    def test_cleanup_ownership_gate_only_trims_components_owned_elsewhere(self):
        from recognition.line_segmentation.local_polygons_stable_unwrap import _clean_local_remap_crop, _normalise_config

        crop = np.full((40, 60), 220, np.uint8)
        crop[12:28, 5:55] = 20  # the line's own ink
        crop[0:6, 20:26] = 20  # a small component touching the top edge
        config = _normalise_config({})
        default = _clean_local_remap_crop(crop, config)
        self.assertEqual(default[0][0], 6)  # production trims the top past it
        self.assertEqual(_clean_local_remap_crop(crop, config, owned_elsewhere=None), default)
        self.assertEqual(_clean_local_remap_crop(crop, config, owned_elsewhere=lambda x, y: True), default)
        kept = _clean_local_remap_crop(crop, config, owned_elsewhere=lambda x, y: False)
        self.assertEqual(kept[0][0], 0)  # the line's own mark: no trim
        self.assertEqual(kept[1]["removed_boundary_component_count"], 0)


    def test_ink_completion_adds_touching_ink_of_this_line_only(self):
        from recognition.line_segmentation.geometry import normalize_baseline_topology
        from recognition.line_segmentation.local_polygons_stable_unwrap import (
            _RESEARCH_BRIGHT_IMAGE,
            _research_ink_completion,
        )

        bright = np.full((200, 300), 230, np.uint8)
        bright[95:106, 50:250] = 20  # the line's ink around its baseline y=100
        bright[84:95, 120:126] = 20  # a matra touching it from above
        bright[60:70, 200:206] = 20  # a detached mark 25+ px above: beyond the extent
        bright[110:150, 80:86] = 20  # a long stroke reaching the canvas edge
        topology = normalize_baseline_topology([[50.0, 100.0], [250.0, 100.0]])
        mask = np.zeros((14, 200), np.uint8)  # local canvas: s 50..250, n -7..+7
        mask[2:12, :] = 255
        config = {_RESEARCH_BRIGHT_IMAGE: bright}
        out, origin_n, summary = _research_ink_completion(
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
        unchanged, same_origin, _ = _research_ink_completion(
            mask, origin_s=0.0, origin_n=-7.0, topology=topology, config={}, extent_px=12.0,
            image_width=300, image_height=200)  # no image: nothing changes
        self.assertIs(unchanged, mask)
        self.assertEqual(same_origin, -7.0)


    def test_topology_research_repairs_are_off_by_default_and_fix_rewalks_and_rings(self):
        import math

        from recognition.line_segmentation.geometry import normalize_baseline_topology, research_topology_kwargs

        self.assertEqual(research_topology_kwargs({}), {})
        # (1) a curved line traced by the GNN export's backtracking walk from a one-node spur at its
        # middle: spur, junction, out to one end, back over that arm, then out to the other end
        arc = [[300 + 200 * math.cos(math.radians(a)), 300 + 200 * math.sin(math.radians(a))] for a in range(200, 345, 15)]
        spur = [arc[5][0], arc[5][1] - 30.0]
        walk = [spur] + arc[5:] + arc[8:4:-1] + arc[4::-1]
        plain = normalize_baseline_topology(walk)
        spine = normalize_baseline_topology(walk, research_single_pass=True)
        self.assertNotIn("research_single_pass_spine", plain.normalization_actions)
        self.assertIn("research_single_pass_spine", spine.normalization_actions)
        self.assertEqual(len(spine.normalized_points), len(arc))  # the arc once, the spur dropped
        self.assertAlmostEqual(spine.baseline_length, sum(math.dist(a, b) for a, b in zip(arc, arc[1:])), places=3)
        self.assertLess(spine.baseline_length, plain.baseline_length)
        # (2) an open walk around 0.93 of a circle: closed and cut at its top
        ring = [[300 + 150 * math.cos(math.radians(a)), 300 + 150 * math.sin(math.radians(a))] for a in range(40, 375, 21)]
        open_arc = normalize_baseline_topology(ring)
        closed = normalize_baseline_topology(ring, research_ring_close_min_turns=0.875)
        self.assertFalse(open_arc.is_closed)
        self.assertTrue(closed.is_closed)
        self.assertIn("research_ring_closed", closed.normalization_actions)
        top_y = min(p[1] for p in ring)
        self.assertAlmostEqual(closed.normalized_points[0][1], top_y, places=6)
        half = normalize_baseline_topology(ring[:9], research_ring_close_min_turns=0.875)  # about half a turn
        self.assertFalse(half.is_closed)
        # an annotated line is never touched
        annotated = normalize_baseline_topology(ring, research_ring_close_min_turns=0.875, reading_direction=[1.0, 0.0])
        self.assertFalse(annotated.is_closed)
        # (3) a "ring" over four collinear nodes is read as an open line; a real ring stays closed
        cycle = [[100.0, 100.0], [120.0, 100.0], [140.0, 100.0], [160.0, 100.0], [100.0, 100.0]]
        self.assertTrue(normalize_baseline_topology(cycle).is_closed)
        opened = normalize_baseline_topology(cycle, research_ring_check_closed=True)
        self.assertFalse(opened.is_closed)
        self.assertIn("research_ring_check_opened", opened.normalization_actions)
        self.assertAlmostEqual(opened.baseline_length, 60.0, places=6)
        real = ring + [ring[0]]
        full = [[300 + 150 * math.cos(math.radians(a)), 300 + 150 * math.sin(math.radians(a))] for a in range(0, 360, 30)]
        kept = normalize_baseline_topology(full + [full[0]], research_ring_check_closed=True)
        self.assertTrue(kept.is_closed)
        self.assertNotIn("research_ring_check_opened", kept.normalization_actions)
        self.assertTrue(normalize_baseline_topology(real).is_closed)

    def test_native_scale_frames_strips_to_the_pretraining_band_ratio(self):
        from recognition.line_segmentation.unwrap import _research_native_scale

        fill = 200
        strip = np.full((20, 400), fill, np.uint8)
        strip[5:15, 20:380] = 30  # 10 ink rows; the core band (central 60% of the ink) is 7 rows
        mask = np.full(strip.shape, 255, np.uint8)
        padded, padded_mask, meta = _research_native_scale(strip, mask, fill, 3.79)
        self.assertEqual(meta["native_scale_band_px"], 7)
        self.assertEqual(meta["native_scale_action"], "pad")
        self.assertEqual(padded.shape, (27, 400))  # round(3.79 x 7)
        self.assertTrue((padded[:3] == fill).all() and (padded[-4:] == fill).all())
        self.assertTrue((padded_mask[:3] == 0).all())
        self.assertTrue((padded[8:18, 20:380] == 30).all())  # the ink is untouched, centred
        tall = np.full((60, 400), fill, np.uint8)
        tall[20:30, 20:380] = 30
        trimmed, _, meta = _research_native_scale(tall, np.full(tall.shape, 255, np.uint8), fill, 3.79)
        self.assertEqual(meta["native_scale_action"], "trim")
        self.assertEqual(trimmed.shape[0], 27)
        self.assertEqual(int((trimmed == 30).sum()), 10 * 360)  # only ink-free rows were dropped
        short = np.full((30, 60), fill, np.uint8)
        short[10:20, 5:55] = 30
        same, _, meta = _research_native_scale(short, np.full(short.shape, 255, np.uint8), fill, 3.79)
        self.assertIs(same, short)
        self.assertEqual(meta["native_scale_action"], "skip_shape")

    def test_ink_completion_clip_adds_this_lines_side_of_joined_ink(self):
        from recognition.line_segmentation.geometry import normalize_baseline_topology
        from recognition.line_segmentation.local_polygons_stable_unwrap import (
            _RESEARCH_BRIGHT_IMAGE,
            _RESEARCH_OWNER_LABEL,
            _RESEARCH_OWNER_MAP,
            _research_ink_completion,
            _research_owner_map,
        )

        bright = np.full((200, 300), 230, np.uint8)
        bright[95:106, 50:250] = 20  # this line's ink around its baseline y=100
        bright[125:136, 50:250] = 20  # the next line's ink around y=130
        bright[105:126, 80:87] = 20  # a stroke joining the two: one component reaching past the canvas
        own = normalize_baseline_topology([[50.0, 100.0], [250.0, 100.0]])
        neighbour = normalize_baseline_topology([[50.0, 130.0], [250.0, 130.0]])
        owner_map, labels = _research_owner_map({0: own, 1: neighbour}, bright.shape)
        mask = np.zeros((14, 200), np.uint8)  # local canvas: s 50..250, n -7..+6
        mask[2:12, :] = 255  # page y 95..104
        base = {_RESEARCH_BRIGHT_IMAGE: bright, _RESEARCH_OWNER_MAP: owner_map, _RESEARCH_OWNER_LABEL: labels}
        kwargs = dict(origin_s=0.0, origin_n=-7.0, topology=own, extent_px=12.0, image_width=300, image_height=200)
        plain, _, plain_summary = _research_ink_completion(mask, config=base, **kwargs)
        clipped, origin_n, summary = _research_ink_completion(mask, config={**base, "ink_completion_clip": True}, **kwargs)
        row = lambda y: int(y - 100 - origin_n)  # canvas rows: page y 81..118
        self.assertEqual(plain_summary["ink_completion_added_components"], 0)  # the joined component is skipped
        self.assertFalse(plain[row(105):, :].any())
        self.assertEqual(summary["ink_completion_clipped_components"], 1)
        self.assertTrue(clipped[row(105), :].all())  # this line's own ink at y=105
        self.assertTrue(clipped[row(106):row(115), 30:37].all())  # the stroke on this line's side of y=115
        self.assertFalse(clipped[row(116):, :].any())  # nothing on the neighbour's side
        self.assertFalse(clipped[row(106):, :30].any())
        self.assertTrue((clipped[:row(105)] == plain[:row(105)]).all())  # above: as without the clip

    def test_column_envelope_keeps_own_marks_and_stops_at_neighbours(self):
        from recognition.line_segmentation.geometry import normalize_baseline_topology
        from recognition.line_segmentation.local_polygons_stable_unwrap import (
            _RESEARCH_BRIGHT_IMAGE,
            _RESEARCH_OWNER_LABEL,
            _RESEARCH_OWNER_MAP,
            _research_column_envelope,
            _research_owner_map,
        )

        bright = np.full((260, 420), 230, np.uint8)
        bright[85:116, 50:350] = 20  # this line's body, baseline y=100
        bright[73:85, 120:126] = 20  # its matra, 12 px above the body (attached)
        bright[165:196, 50:350] = 20  # the next line's body, baseline y=180
        bright[125:165, 200:206] = 20  # the next line's tall matra rising towards this line (attached to it)
        bright[115:165, 300:305] = 20  # a stroke that touches both lines
        own = normalize_baseline_topology([[50.0, 100.0], [350.0, 100.0]])
        neighbour = normalize_baseline_topology([[50.0, 180.0], [350.0, 180.0]])
        owner_map, labels = _research_owner_map({0: own, 1: neighbour}, bright.shape)
        config = {_RESEARCH_BRIGHT_IMAGE: bright, _RESEARCH_OWNER_MAP: owner_map, _RESEARCH_OWNER_LABEL: labels}
        # the CRAFT core: one blob per 50 px, n from -13 to +13 around the baseline (s = x - 50)
        rects = [{"s_min": float(s0), "s_max": float(s0 + 46), "n_min": -13.0, "n_max": 13.0, "station_pad": 0.0,
                  "normal_pad": 0.0, "local_outline_points": [[s0, -13.0], [s0 + 46, -13.0], [s0 + 46, 13.0], [s0, 13.0]]}
                 for s0 in range(0, 300, 50)]
        mask, origin_n, summary = _research_column_envelope(rects, origin_s=0.0, width=300, topology=own,
                                                            baseline_length=300.0, config=config)
        self.assertTrue(summary["column_envelope_used"])
        n_of = lambda row: origin_n + row
        top = {s_: n_of(int(np.argmax(mask[:, s_] > 0))) for s_ in (72, 100, 152, 252)}
        bottom = {s_: n_of(mask.shape[0] - 1 - int(np.argmax(mask[::-1, s_] > 0))) for s_ in (100, 152, 252)}
        self.assertLessEqual(top[72], -26.0)  # the own matra (y 73-85 -> n -27..-16) is inside
        self.assertGreater(top[100], -20.0)  # elsewhere the top stays near the body
        self.assertLess(bottom[152], 25.0)  # the neighbour's matra (from n=+25) stays out
        cap = 13.0 + 0.6 * 26.0 + 2 + 2  # core edge + line-statistics cap + widening + margin
        self.assertLessEqual(bottom[252], cap)  # touching ink is cut within the cap
        self.assertGreater(summary["column_envelope_cut_down_columns"], 0)
        none, _, unused = _research_column_envelope(rects, origin_s=0.0, width=300, topology=own,
                                                    baseline_length=300.0, config={})
        self.assertIsNone(none)  # no colour image: no envelope, the strategy keeps its own mask
        self.assertFalse(unused["column_envelope_used"])
        # a line whose rects carry no CRAFT outline (anchor-window clip, image fallback) keeps
        # the strategy's own mask: a clip window is not a character core
        bare = [{k: v for k, v in rect.items() if k != "local_outline_points"} for rect in rects]
        skipped, _, info = _research_column_envelope(bare, origin_s=0.0, width=300, topology=own,
                                                     baseline_length=300.0, config=config)
        self.assertIsNone(skipped)
        self.assertEqual(info["column_envelope_skipped"], "no_craft_outline")
        # an outline-less rect inside an outlined line (an endpoint anchor, here a tall one at the
        # line end) contributes only the line's median core band
        anchor_rect = {"s_min": 290.0, "s_max": 300.0, "n_min": -60.0, "n_max": 60.0, "station_pad": 0.0, "normal_pad": 0.0}
        mixed, mixed_origin, _ = _research_column_envelope(rects + [anchor_rect], origin_s=0.0, width=300, topology=own,
                                                           baseline_length=300.0, config=config)
        self.assertIsNotNone(mixed)
        column = mixed[:, 295] > 0
        top_n = mixed_origin + int(np.argmax(column))
        self.assertGreater(top_n, -13.0 - 0.6 * 26.0 - 6)  # not the anchor's -60


    def test_ink_end_adds_missed_end_characters_of_this_line_only(self):
        from recognition.line_segmentation.geometry import normalize_baseline_topology
        from recognition.line_segmentation.local_polygons_stable_unwrap import (
            _RESEARCH_BRIGHT_IMAGE,
            _RESEARCH_OTHER_POLYLINES,
            _research_ink_end,
        )

        bright = np.full((200, 400), 230, np.uint8)
        bright[95:106, 50:250] = 20  # the detected part of the line (baseline y=100, s = x - 50)
        bright[96:105, 250:263] = 20  # a character CRAFT missed, attached to the last one
        bright[95:106, 268:271] = 20  # a danda after a space
        bright[95:106, 274:277] = 20  # the second danda
        bright[96:105, 300:306] = 20  # a mark 23 px further on: beyond half a pitch
        bright[96:105, 33:38] = 20  # before the start, but nearer the line that ends at x=30
        bright[60:104, 120:123] = 20  # a tall stroke inside the span: ink completion's business
        bright[80:106, 285:288] = 20  # a tall stroke after the dandas: leaves the line's rows
        topology = normalize_baseline_topology([[50.0, 100.0], [250.0, 100.0]])
        others = {id(topology): [[[0.0, 100.0], [30.0, 100.0]]]}
        config = {_RESEARCH_BRIGHT_IMAGE: bright, _RESEARCH_OTHER_POLYLINES: others}
        rects = [{"s_min": float(c - 15), "s_max": float(c + 15)} for c in (20, 60, 100, 140, 180)]  # pitch 40
        mask = np.zeros((14, 208), np.uint8)  # canvas: s -4..203, n -7..+6 (page y 93..106)
        mask[2:13, 4:204] = 255  # s 0..199, i.e. page x 50..249, y 95..105
        out, origin_s, summary = _research_ink_end(
            mask, rects=rects, origin_s=-4.0, origin_n=-7.0, topology=topology, config=config,
            pitch_ratio=1.5, image_width=400, image_height=200)
        self.assertEqual(origin_s, -60.0)  # reach = 1.5 x 40 px before the mask's first column
        self.assertEqual(out.shape, (14, 200 + 2 * 60))
        col = lambda x: x - 50 - int(origin_s)  # canvas column of page x
        row = lambda y: y - 93
        self.assertTrue(out[row(96):row(105), col(250):col(263)].all())  # the missed character
        self.assertTrue(out[row(95):row(106), col(268):col(271)].all())  # both dandas,
        self.assertTrue(out[row(95):row(106), col(274):col(277)].all())
        self.assertTrue(out[row(96):row(105), col(263):col(268)].all())  # bridged over the shared rows
        self.assertFalse(out[:, col(278):].any())  # nothing past the second danda
        self.assertFalse(out[:, :col(50)].any())  # the other line's character stays out
        self.assertEqual(summary["ink_end_added_components"], 3)
        self.assertEqual(summary["ink_end_bridged_components"], 2)
        self.assertTrue((out[:, col(50):col(250)] == mask[:, 4:204]).all())  # the span is unchanged
        # without the other line, the character before the start is this line's (gap 12 < 20 px)
        alone, _, alone_summary = _research_ink_end(
            mask, rects=rects, origin_s=-4.0, origin_n=-7.0, topology=topology,
            config={_RESEARCH_BRIGHT_IMAGE: bright}, pitch_ratio=1.5, image_width=400, image_height=200)
        self.assertTrue(alone[row(96):row(105), col(33):col(38)].all())
        self.assertEqual(alone_summary["ink_end_added_components"], 4)
        # no image, a closed ring, or too few rects: the mask and its origin are returned unchanged
        for kwargs, reason in (({"config": {}}, "no_image_or_mask"),
                               ({"rects": rects[:2]}, "too_few_rects"),
                               ({"topology": normalize_baseline_topology(
                                   [[50.0, 100.0], [150.0, 50.0], [250.0, 100.0], [150.0, 150.0], [50.0, 100.0]])},
                                "no_open_ends")):
            call = {"rects": rects, "topology": topology, "config": config, **kwargs}
            same, same_origin, info = _research_ink_end(
                mask, origin_s=-4.0, origin_n=-7.0, pitch_ratio=1.5, image_width=400, image_height=200, **call)
            self.assertIs(same, mask)
            self.assertEqual(same_origin, -4.0)
            self.assertEqual(info["ink_end_skipped"], reason)


class StableUnwrapV3CharacterBoxTest(unittest.TestCase):
    """local_polygons_stable_unwrap_v3 (2026-12-01): the annotator's drawn character boxes define the
    polygon over a boxed character's span; every other line, and v1/v2, are unchanged."""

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

    def _run(self, root, image_path, heatmap_path, xml_path, strategy_name, boxes, tag):
        from recognition.line_segmentation.pagexml import load_baseline_records

        config = get_strategy_runtime_config(strategy_name, include_empty_text_lines=True)
        if boxes is not None:
            config["character_boxes_by_line_id"] = boxes
        out_xml, metadata_path = root / tag / "page.xml", root / tag / "meta.json"
        result = apply_text_line_segmentation_strategy(
            page_image_path=image_path, heatmap_path=heatmap_path, source_pagexml_path=xml_path,
            output_pagexml_path=out_xml, strategy_name=strategy_name, strategy_config=config,
            metadata_path=metadata_path,
        )
        records = {int(r["line_numeric_id"]): r for r in load_baseline_records(out_xml, include_empty_text_lines=True)}
        polygons = {}
        for line in ET.parse(out_xml).getroot().iter(f"{{{self.PAGE_NS}}}TextLine"):
            numeric = int(line.get("custom").split("structure_line_id_")[1])
            coords = line.find(f"{{{self.PAGE_NS}}}Coords").get("points")
            polygons[numeric] = [tuple(int(v) for v in point.split(",")) for point in coords.split()]
        return result, polygons, records

    def test_v3_is_registered_and_is_production(self):
        from recognition.line_segmentation.local_polygons_stable_unwrap import (
            STABLE_UNWRAP_V3_CONFIG,
            LocalPolygonsStableUnwrapV3Strategy,
        )
        from recognition.line_segmentation.registry import validate_production_role_strategy
        from recognition.line_segmentation.runtime_config import PRODUCTION_STRATEGY_RUNTIME_CONFIGS
        from recognition.line_segmentation.strategy_config import get_production_strategy_name
        from recognition.line_segmentation.unwrap import should_unwrap_strategy

        configs = PRODUCTION_STRATEGY_RUNTIME_CONFIGS
        self.assertEqual(configs["local_polygons_stable_unwrap_v3"],
                         {**configs["local_polygons_stable_unwrap_v2"], "character_box_mode": "replace"})
        self.assertEqual(STABLE_UNWRAP_V3_CONFIG["character_box_mode"], "replace")
        self.assertIsInstance(get_text_line_segmentation_strategy("local_polygons_stable_unwrap_v3"),
                              LocalPolygonsStableUnwrapV3Strategy)
        validate_production_role_strategy("local_polygons_stable_unwrap_v3")
        self.assertTrue(should_unwrap_strategy("local_polygons_stable_unwrap_v3"))
        self.assertEqual(get_production_strategy_name(), "local_polygons_stable_unwrap_v3")

    def test_box_defines_the_boxed_character_and_nothing_else_changes(self):
        from shapely.geometry import Polygon, box as shapely_box

        page = self._page()
        box = [303.0, 48.0, 337.0, 172.0]
        v2_plain, v2_polygons, _ = self._run(*page, "local_polygons_stable_unwrap_v2", None, "v2")
        _, v2_boxed_polygons, _ = self._run(*page, "local_polygons_stable_unwrap_v2", {0: [box]}, "v2_boxes")
        v3_result, v3_polygons, _ = self._run(*page, "local_polygons_stable_unwrap_v3", {0: [box]}, "v3")
        _, v3_plain_polygons, _ = self._run(*page, "local_polygons_stable_unwrap_v3", None, "v3_plain")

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

    # ---- the box changes the polygon over its own span only (pre-merge review, 2026-12-01) ----------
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
        v2, v2_polygons, _ = self._run(*page, "local_polygons_stable_unwrap_v2", None, "v2")
        v3, v3_polygons, _ = self._run(*page, "local_polygons_stable_unwrap_v3", {0: [[243, 88, 277, 192]]}, "v3")
        for x in (380, 460, 540):
            self.assertEqual(self._rows_at(v3_polygons[0], x), self._rows_at(v2_polygons[0], x), x)
        self.assertEqual(v3.line_metadata[0]["line_half_width_px"], v2.line_metadata[0]["line_half_width_px"])
        self.assertGreater(self._cover(v3_polygons[0], (245, 90, 275, 190)), 0.98)

    def test_component_partly_inside_a_box_is_kept(self):
        xs = [100, 170, 240, 310, 380]
        glyphs = [(x - 15, 115, x + 15, 185) for x in xs]
        page = self._synthetic(600, 300, {0: [(x, 150) for x in xs]}, glyphs, [],
                               ellipses=[(170, 150, 90, 30), (345, 150, 50, 30)])  # one blob over three characters
        _, v2_polygons, _ = self._run(*page, "local_polygons_stable_unwrap_v2", None, "v2")
        v3, v3_polygons, _ = self._run(*page, "local_polygons_stable_unwrap_v3", {0: [[153, 113, 187, 187]]}, "v3")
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
        _, v2_polygons, _ = self._run(*page, "local_polygons_stable_unwrap_v2", None, "v2")
        x, y = points[0]  # the top character: the ring is cut there
        _, v3_polygons, _ = self._run(*page, "local_polygons_stable_unwrap_v3", {0: [[x - 14, y - 59, x + 14, y + 14]]}, "v3")
        area_v2, area_v3 = (Polygon(p).buffer(0).area for p in (v2_polygons[0], v3_polygons[0]))
        self.assertLess(area_v3, area_v2 * 1.1)  # the box adds its own area, not a band round the ring
        # far from the box only the polygon simplification (a fixed point budget) can move the outline
        far_v2, far_v3 = self._rows_at(v2_polygons[0], cx + radius), self._rows_at(v3_polygons[0], cx + radius)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(far_v2, far_v3)), 8)

    def test_line_without_detected_components_still_falls_back(self):
        xs = [100, 170, 240, 310]
        glyphs = [(x - 15, 130, x + 15, 170) for x in xs]
        page = self._synthetic(600, 300, {0: [(x, 150) for x in xs]}, glyphs, [])  # CRAFT found nothing on the line
        v2, v2_polygons, _ = self._run(*page, "local_polygons_stable_unwrap_v2", None, "v2")
        v3, v3_polygons, _ = self._run(*page, "local_polygons_stable_unwrap_v3", {0: [[154, 128, 186, 172]]}, "v3")
        self.assertTrue(v2.line_metadata[0]["image_fallback_used"])
        self.assertTrue(v3.line_metadata[0]["image_fallback_used"])
        for glyph in glyphs:
            self.assertGreater(self._cover(v3_polygons[0], glyph), 0.95)

    def test_a_one_character_line_whose_blob_the_box_replaced_is_the_box(self):
        page = self._synthetic(400, 300, {0: [(200, 150)]}, [(170, 110, 230, 190), (232, 140, 330, 160)],
                               [(200, 150, 12)])  # a long ink stroke touches the character
        v3, v3_polygons, _ = self._run(*page, "local_polygons_stable_unwrap_v3", {0: [[168, 108, 232, 192]]}, "v3")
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

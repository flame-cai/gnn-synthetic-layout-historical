"""Production PAGE-XML line-dataset preparation (`recognition/pagexml_line_dataset.py`).

`baseline_heatmap` is the geometry source the production text-line strategies emit:
the line polygons come from the baseline and the CRAFT heatmap, not from PAGE `Coords`.
"""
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

from recognition.line_segmentation.strategy_config import get_production_strategy_name
from recognition.pagexml_line_dataset import prepare_page_line_dataset


class PageXmlLineDatasetUnitTest(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        tmp_root = TESTS_ROOT / "_tmp_pagexml_line_dataset_unit"
        if tmp_root.exists():
            shutil.rmtree(tmp_root)

    def test_baseline_heatmap_geometry_prepares_without_pagexml_coords(self):
        tmp_root = TESTS_ROOT / "_tmp_pagexml_line_dataset_unit" / "baseline_heatmap_geometry"
        if tmp_root.exists():
            shutil.rmtree(tmp_root)
        tmp_root.mkdir(parents=True, exist_ok=True)

        page_id = "unit_page"
        image_path = tmp_root / f"{page_id}.jpg"
        heatmap_path = tmp_root / f"{page_id}_heatmap.jpg"
        xml_path = tmp_root / f"{page_id}.xml"
        output_root = tmp_root / "prepared"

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

        prepared = prepare_page_line_dataset(
            xml_path,
            image_path,
            output_root,
            heatmap_path=heatmap_path,
            geometry_source="baseline_heatmap",
        )

        self.assertEqual(prepared.geometry_source, "baseline_heatmap")
        self.assertEqual(prepared.line_segmentation_strategy_name, get_production_strategy_name())
        self.assertTrue(Path(prepared.line_segmentation_metadata_path).exists())
        self.assertEqual(len(prepared.records), 1)
        xs = [point[0] for point in prepared.records[0].polygon_points]
        ys = [point[1] for point in prepared.records[0].polygon_points]
        self.assertGreater(max(xs), 70)
        self.assertGreater(max(ys), 40)
        self.assertGreater(prepared.geometry_summary["assigned_box_count"], 0)
        self.assertEqual(prepared.geometry_summary["source_line_coverage"], 1.0)
        self.assertEqual(prepared.geometry_summary["heatmap_box_assignment_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()

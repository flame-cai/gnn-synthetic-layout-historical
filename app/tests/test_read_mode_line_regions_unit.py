import shutil
import sys
import unittest
from pathlib import Path


TESTS_ROOT = Path(__file__).resolve().parent
APP_ROOT = TESTS_ROOT.parent
REPO_ROOT = APP_ROOT.parent

if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.backend_app_import import backend_app_module


PAGE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15">
  <Page imageFilename="p.jpg" imageWidth="200" imageHeight="200">
    <TextRegion id="region_0" custom="textbox_label_6">
      <Coords points="0,0 100,0 100,40 0,40"/>
      <TextLine id="region_0_line_0" custom="structure_line_id_2"><Coords points="0,0 100,0 100,10 0,10"/></TextLine>
      <TextLine id="region_0_line_1" custom="structure_line_id_0"><Coords points="0,20 100,20 100,30 0,30"/></TextLine>
    </TextRegion>
    <TextRegion custom="textbox_label_7">
      <Coords points="120,0 180,0 180,10 120,10"/>
      <TextLine id="region_1_line_0" custom="structure_line_id_1"><Coords points="120,0 180,0 180,10 120,10"/></TextLine>
      <TextLine id="no_structure_id"><Coords points="120,20 180,20 180,30 120,30"/></TextLine>
    </TextRegion>
    <TextLine id="loose" custom="structure_line_id_9"><Coords points="0,90 50,90 50,99 0,99"/></TextLine>
  </Page>
</PcGts>
"""


class ReadModeLineRegionsUnitTest(unittest.TestCase):
    """Text Review's Tab order groups lines by the PAGE-XML TextRegion holding them."""

    def setUp(self):
        self.tmp_root = TESTS_ROOT / "_tmp_read_mode_line_regions"
        if self.tmp_root.exists():
            shutil.rmtree(self.tmp_root)
        self.tmp_root.mkdir(parents=True)
        self.xml_path = self.tmp_root / "page.xml"
        self.xml_path.write_text(PAGE_XML, encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp_root, ignore_errors=True)

    def test_maps_each_line_to_its_region(self):
        regions = backend_app_module.parse_page_xml_line_regions(str(self.xml_path))
        self.assertEqual(regions, {"2": "region_0", "0": "region_0", "1": "region_1"})

    def test_keys_match_polygon_line_ids(self):
        polygons = backend_app_module.parse_page_xml_polygons(str(self.xml_path))
        regions = backend_app_module.parse_page_xml_line_regions(str(self.xml_path))
        # every line inside a region is keyed exactly as its polygon; a line outside
        # every region is left out and Text Review treats it as a region of its own
        self.assertEqual(set(regions), set(polygons) - {"9"})

    def test_missing_or_broken_file_gives_empty_map(self):
        self.assertEqual(backend_app_module.parse_page_xml_line_regions(str(self.tmp_root / "nope.xml")), {})
        broken = self.tmp_root / "broken.xml"
        broken.write_text("<PcGts", encoding="utf-8")
        self.assertEqual(backend_app_module.parse_page_xml_line_regions(str(broken)), {})


if __name__ == "__main__":
    unittest.main()

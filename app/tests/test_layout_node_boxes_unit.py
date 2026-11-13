"""Unit tests for character boxes drawn in Layout Mode.

A node added by dragging a box carries ``box = [x0, y0, x1, y1]`` in GUI image
coordinates. A layout save must write ``<page>_node_boxes.json`` in heatmap
pixels (image * 0.5) indexed like ``_inputs_unnormalized.txt``; a page load must
reattach the boxes to the right nodes, and a page without boxes must behave as
before. The PAGE-XML and line-image stages of the save are stubbed: they do not
touch the node files or the sidecar, and they need a real page image.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np


TESTS_ROOT = Path(__file__).resolve().parent
APP_ROOT = TESTS_ROOT.parent
REPO_ROOT = APP_ROOT.parent

if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gnn_inference
import layout_active_learning_runtime as runtime
from layout_node_boxes import load_node_boxes_sidecar, node_boxes_sidecar_path
from manuscript_layout_registry import GRAPH_FORMAT_SUFFIXES, load_registry


PAGE_ID = "page_1"
# Heatmap dims as CRAFT writes them; the GUI image is twice this size.
HEATMAP_DIMS = (400.0, 300.0)

# Image-space nodes as the frontend sends them: nodes 1 and 3 were drawn as boxes.
FRONTEND_NODES = [
    {"x": 100.0, "y": 50.0, "s": 0},
    {"x": 210.0, "y": 60.0, "s": 0, "box": [200.0, 40.0, 220.0, 80.0]},
    {"x": 300.0, "y": 52.5, "s": 0},
    {"x": 405.25, "y": 70.75, "s": 0, "box": [398.5, 61.0, 412.0, 80.5]},
]
FRONTEND_EDGES = [
    {"source": 0, "target": 1, "label": 1},
    {"source": 1, "target": 2, "label": 1},
    {"source": 2, "target": 3, "label": 1},
]


def _stub_strategy_result(**_kwargs):
    return SimpleNamespace(prepared_line_count=1, strategy_name="stub", metadata_path=None)


class LayoutNodeBoxesUnitTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.manuscript_root = Path(self._tmp.name) / "manuscript"
        raw_dir = self.manuscript_root / "gnn-dataset"
        raw_dir.mkdir(parents=True)
        np.savetxt(raw_dir / f"{PAGE_ID}_dims.txt", np.array(HEATMAP_DIMS), fmt="%f")
        self.graph_dir = self.manuscript_root / "layout_analysis_output" / "gnn-format"
        self.sidecar = node_boxes_sidecar_path(self.graph_dir, PAGE_ID)

    def tearDown(self):
        self._tmp.cleanup()

    def _save(self, nodes, edges=FRONTEND_EDGES):
        with mock.patch.object(gnn_inference, "create_page_xml"), mock.patch.object(
            gnn_inference, "apply_text_line_segmentation_strategy", side_effect=_stub_strategy_result
        ), mock.patch.object(gnn_inference, "_write_app_line_images_from_pagexml", return_value=0):
            return gnn_inference.generate_xml_and_images_for_page(
                str(self.manuscript_root),
                PAGE_ID,
                [-1] * len(nodes),
                edges,
                {},
                textbox_labels=[0] * len(nodes),
                nodes=nodes,
                text_content={},
                reading_direction_annotations=[],
            )

    def _load(self):
        # A page with saved edges is returned from disk; the model is never loaded.
        return gnn_inference.run_gnn_prediction_for_page(
            str(self.manuscript_root), PAGE_ID, "unused-model.pt", "unused-config.yaml"
        )

    def test_save_writes_heatmap_boxes_for_boxed_nodes_only(self):
        self._save(FRONTEND_NODES)

        payload = json.loads(self.sidecar.read_text(encoding="utf-8"))
        self.assertEqual(
            payload,
            {
                "schema_version": 1,
                "coordinate_space": "heatmap",
                "boxes": {
                    "1": [100.0, 20.0, 110.0, 40.0],
                    "3": [199.25, 30.5, 206.0, 40.25],
                },
            },
        )
        # Same index and the same image -> heatmap factor as the saved node rows.
        saved_nodes = np.loadtxt(self.graph_dir / f"{PAGE_ID}_inputs_unnormalized.txt")
        for key, (x0, y0, x1, y1) in payload["boxes"].items():
            node_x, node_y = saved_nodes[int(key)][:2]
            self.assertAlmostEqual(node_x, (x0 + x1) / 2, places=5)
            self.assertAlmostEqual(node_y, (y0 + y1) / 2, places=5)

    def test_load_reattaches_image_space_boxes_and_resave_round_trips(self):
        self._save(FRONTEND_NODES)
        first_sidecar = self.sidecar.read_text(encoding="utf-8")

        loaded = self._load()
        self.assertTrue(loaded["from_saved_graph"])
        self.assertEqual(len(loaded["nodes"]), len(FRONTEND_NODES))
        for sent, received in zip(FRONTEND_NODES, loaded["nodes"]):
            self.assertAlmostEqual(received["x"], sent["x"], places=2)
            self.assertAlmostEqual(received["y"], sent["y"], places=2)
            if "box" in sent:
                self.assertEqual(received["box"], sent["box"])
            else:
                self.assertNotIn("box", received)

        # Saving the loaded graph unchanged rewrites the same sidecar.
        self._save(loaded["nodes"], loaded["edges"])
        self.assertEqual(self.sidecar.read_text(encoding="utf-8"), first_sidecar)

    def test_deleting_a_node_moves_its_neighbours_box_index_with_it(self):
        self._save(FRONTEND_NODES)
        # The GUI splices the node list, so node 3's box now sits at index 2.
        nodes = [dict(node) for node in FRONTEND_NODES]
        del nodes[0]
        self._save(nodes, [{"source": 0, "target": 1, "label": 1}])

        boxes = json.loads(self.sidecar.read_text(encoding="utf-8"))["boxes"]
        self.assertEqual(sorted(boxes), ["0", "2"])
        self.assertEqual(self._load()["nodes"][2]["box"], FRONTEND_NODES[3]["box"])

    def test_save_without_boxes_removes_stale_sidecar(self):
        self._save(FRONTEND_NODES)
        self.assertTrue(self.sidecar.is_file())

        unboxed = [{key: value for key, value in node.items() if key != "box"} for node in FRONTEND_NODES]
        self._save(unboxed)
        self.assertFalse(self.sidecar.exists())
        self.assertTrue(all("box" not in node for node in self._load()["nodes"]))

    def test_page_without_sidecar_loads_exactly_as_before(self):
        self._save([{"x": node["x"], "y": node["y"], "s": 0} for node in FRONTEND_NODES])
        self.assertFalse(self.sidecar.exists())
        loaded = self._load()
        self.assertTrue(all(set(node) == {"x", "y", "s"} for node in loaded["nodes"]))

    def test_malformed_and_mismatched_boxes_are_dropped(self):
        nodes = [dict(node) for node in FRONTEND_NODES]
        nodes[0]["box"] = [1.0, 2.0, 1.0, 5.0]  # zero width
        nodes[2]["box"] = ["a", 0, 1, 2]
        self._save(nodes)
        self.assertEqual(
            sorted(json.loads(self.sidecar.read_text(encoding="utf-8"))["boxes"]), ["1", "3"]
        )

        # A sidecar that no longer matches the saved nodes must not misattach.
        self.sidecar.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "coordinate_space": "heatmap",
                    "boxes": {"0": [0.0, 0.0, 5.0, 5.0], "1": [100.0, 20.0, 110.0, 40.0], "9": [1, 1, 2, 2]},
                }
            ),
            encoding="utf-8",
        )
        loaded = self._load()
        self.assertNotIn("box", loaded["nodes"][0])
        self.assertEqual(loaded["nodes"][1]["box"], FRONTEND_NODES[1]["box"])

        self.sidecar.write_text("{not json", encoding="utf-8")
        self.assertEqual(load_node_boxes_sidecar(self.graph_dir, PAGE_ID, [(50.0, 25.0)] * 4), {})
        self.assertTrue(all("box" not in node for node in self._load()["nodes"]))

    def test_layout_revision_snapshot_copies_sidecar_when_present(self):
        base_checkpoint = Path(self._tmp.name) / "base_gnn.pt"
        base_checkpoint.write_bytes(b"not-a-real-checkpoint")
        registry = load_registry(self.manuscript_root, base_checkpoint_path=base_checkpoint)

        self._save([{"x": node["x"], "y": node["y"], "s": 0} for node in FRONTEND_NODES])
        snapshot = runtime._snapshot_page_revision(registry, PAGE_ID, 1) / "gnn-format"
        for suffix in GRAPH_FORMAT_SUFFIXES:
            self.assertTrue((snapshot / f"{PAGE_ID}{suffix}").is_file(), suffix)
        self.assertFalse(node_boxes_sidecar_path(snapshot, PAGE_ID).exists())

        self._save(FRONTEND_NODES)
        snapshot = runtime._snapshot_page_revision(registry, PAGE_ID, 2) / "gnn-format"
        self.assertEqual(
            node_boxes_sidecar_path(snapshot, PAGE_ID).read_text(encoding="utf-8"),
            self.sidecar.read_text(encoding="utf-8"),
        )


if __name__ == "__main__":
    unittest.main()

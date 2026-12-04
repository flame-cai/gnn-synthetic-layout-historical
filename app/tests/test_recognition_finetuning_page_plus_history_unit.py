import shutil
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image


TESTS_ROOT = Path(__file__).resolve().parent
APP_ROOT = TESTS_ROOT.parent
REPO_ROOT = APP_ROOT.parent

if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recognition.active_learning import prepare_incremental_finetune_dataset
from recognition.pagexml_line_dataset import PreparedLineRecord, PreparedPageDataset


def _make_workspace_tmp(name: str) -> Path:
    root = TESTS_ROOT / "_tmp_page_history_unit" / name
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _make_prepared_page(root: Path, page_id: str, line_count: int) -> PreparedPageDataset:
    dataset_dir = root / page_id / "finetune_dataset"
    test_dir = dataset_dir / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    image = np.full((16, 32), 200, dtype=np.uint8)

    records = []
    for line_index in range(1, line_count + 1):
        filename = f"word_{line_index:04d}.png"
        Image.fromarray(image).save(test_dir / filename)
        records.append(
            PreparedLineRecord(
                page_id=page_id,
                region_id="r1",
                region_custom="textbox_label_0",
                line_id=f"line_{line_index}",
                line_custom=f"structure_line_id_{line_index}",
                line_numeric_id=line_index,
                text=f"{page_id}_{line_index}",
                polygon_points=[[0, 0], [10, 0], [10, 10]],
                y_center=float(line_index),
                x_min=0.0,
                flat_image_rel_path=f"test/{filename}",
            )
        )

    return PreparedPageDataset(
        page_id=page_id,
        image_filename=f"{page_id}.jpg",
        source_xml_path=str(root / f"{page_id}.xml"),
        source_image_path=str(root / f"{page_id}.jpg"),
        output_root=str(root / page_id),
        image_format_dir=str(root / page_id / "image-format"),
        finetune_dataset_dir=str(dataset_dir),
        gt_path=str(dataset_dir / "gt.txt"),
        manifest_path=str(root / page_id / "manifest.json"),
        records=records,
    )


class RecognitionFineTuningPagePlusHistoryUnitTest(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        tmp_root = TESTS_ROOT / "_tmp_page_history_unit"
        if tmp_root.exists():
            shutil.rmtree(tmp_root)

    def test_prepare_incremental_dataset_uses_current_page_plus_ten_history_lines_and_shuffles(self):
        root = _make_workspace_tmp("dataset_mix")
        current_page = _make_prepared_page(root, "page_03", 4)
        history_pages = [
            _make_prepared_page(root, "page_01", 6),
            _make_prepared_page(root, "page_02", 6),
        ]

        dataset_bundle = prepare_incremental_finetune_dataset(
            [current_page],
            root / "materialized",
            base_checkpoint=root / "dummy.pth",
            validation_ratio=0.0,
            oversampling_policy="none",
            augmentation_policy="none",
            history_source_pages=history_pages,
            history_sample_line_count=10,
            split_seed=17,
            optimizer_name="adam",
            shuffle_train_each_epoch=True,
        )

        manifest = dataset_bundle["manifest"]
        self.assertEqual(manifest["current_page_ids"], ["page_03"])
        self.assertEqual(manifest["history_source_page_ids"], ["page_01", "page_02"])
        self.assertEqual(manifest["current_page_line_count"], 4)
        self.assertEqual(manifest["history_sample_requested_count"], 10)
        self.assertEqual(manifest["history_sample_line_count"], 10)
        self.assertEqual(manifest["num_samples"], 14)
        self.assertEqual(dataset_bundle["logical_train_sample_count"], 14)
        self.assertTrue(set(manifest["history_sample_page_ids"]).issubset({"page_01", "page_02"}))

        current_target_names = [
            f"{current_page.page_id}__{Path(record.flat_image_rel_path).name}"
            for record in current_page.records
        ]
        selected_order = current_target_names + [
            sample_ref["target_name"] for sample_ref in manifest["history_sample_line_refs"]
        ]
        train_gt_order = [
            Path(line.split("\t", 1)[0]).name
            for line in dataset_bundle["train_gt_path"].read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(train_gt_order), 14)
        self.assertNotEqual(train_gt_order, selected_order)

    def test_prepare_incremental_dataset_handles_first_page_without_history(self):
        root = _make_workspace_tmp("dataset_edge")
        current_page = _make_prepared_page(root, "page_01", 3)

        dataset_bundle = prepare_incremental_finetune_dataset(
            [current_page],
            root / "materialized",
            base_checkpoint=root / "dummy.pth",
            validation_ratio=0.0,
            oversampling_policy="none",
            augmentation_policy="none",
            history_source_pages=[],
            history_sample_line_count=10,
            split_seed=17,
            optimizer_name="adadelta",
            shuffle_train_each_epoch=True,
        )

        manifest = dataset_bundle["manifest"]
        self.assertEqual(manifest["page_ids"], ["page_01"])
        self.assertEqual(manifest["history_source_page_ids"], [])
        self.assertEqual(manifest["history_sample_line_count"], 0)
        self.assertEqual(manifest["history_sample_page_ids"], [])
        self.assertEqual(manifest["num_samples"], 3)

if __name__ == "__main__":
    unittest.main()

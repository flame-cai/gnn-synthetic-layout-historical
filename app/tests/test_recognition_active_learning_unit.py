import shutil
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

TESTS_ROOT = Path(__file__).resolve().parent
APP_ROOT = TESTS_ROOT.parent
REPO_ROOT = APP_ROOT.parent

if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recognition.active_learning import prepare_incremental_finetune_dataset
from recognition.dataset import AlignCollate, Batch_Balanced_Dataset
from recognition.lmdb_tools import create_lmdb_dataset
from recognition.pagexml_line_dataset import (
    FINETUNE_SKIP_REASON_SHORT_BASELINE,
    PreparedLineRecord,
    PreparedPageDataset,
    load_prepared_page_dataset,
    prepare_page_line_dataset,
)


def _make_workspace_tmp(name: str) -> Path:
    root = TESTS_ROOT / "_tmp_unit" / name
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _make_prepared_page(root: Path, page_id: str, line_specs: list[tuple]) -> PreparedPageDataset:
    dataset_dir = root / page_id / "finetune_dataset"
    test_dir = dataset_dir / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    image = np.full((16, 32), 200, dtype=np.uint8)

    records = []
    for line_index, line_spec in enumerate(line_specs, start=1):
        line_suffix, text = line_spec[:2]
        baseline_node_count = int(line_spec[2]) if len(line_spec) >= 3 else 3
        filename = f"word_{line_suffix}.png"
        Image.fromarray(image).save(test_dir / filename)
        baseline_points = [[point_index * 5, line_index] for point_index in range(baseline_node_count)]
        records.append(
            PreparedLineRecord(
                page_id=page_id,
                region_id="r1",
                region_custom="textbox_label_0",
                line_id=f"line_{line_index}",
                line_custom=f"structure_line_id_{line_index}",
                line_numeric_id=line_index,
                text=text,
                polygon_points=[[0, 0], [10, 0], [10, 10]],
                y_center=float(line_index),
                x_min=0.0,
                baseline_points=baseline_points,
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


def _build_batch_balanced_dataset(root: Path, labels: list[str]) -> Batch_Balanced_Dataset:
    source_root = root / "source"
    source_root.mkdir(parents=True, exist_ok=True)
    gt_lines = []
    for index, label in enumerate(labels, start=1):
        image_path = source_root / f"sample_{index:02d}.png"
        Image.fromarray(np.full((16, 32), 200 - index, dtype=np.uint8)).save(image_path)
        gt_lines.append(f"{image_path.name}\t{label}")

    gt_path = source_root / "gt.txt"
    gt_path.write_text("\n".join(gt_lines) + "\n", encoding="utf-8")

    lmdb_root = root / "lmdb"
    create_lmdb_dataset(source_root, gt_path, lmdb_root, check_valid=False)

    opt = SimpleNamespace(
        experiment_dir=str(root / "experiment"),
        exp_name="unit_shuffle",
        train_data=str(lmdb_root),
        select_data=["/"],
        batch_ratio=["1"],
        batch_size=1,
        total_data_usage_ratio="1.0",
        workers=0,
        imgH=32,
        imgW=2000,
        PAD=True,
        width_policy="batch_max_pad",
        online_augmentation="random_affine_warp",
        manualSeed=1111,
        shuffle_train_each_epoch=True,
        data_filtering_off=True,
        rgb=False,
        sensitive=False,
        character="abcdefghijklmnopqrstuvwxyz",
        batch_max_length=25,
    )
    return Batch_Balanced_Dataset(opt)


class RecognitionActiveLearningUnitTest(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        tmp_root = TESTS_ROOT / "_tmp_unit"
        if tmp_root.exists():
            shutil.rmtree(tmp_root)

    def test_align_collate_pads_each_batch_to_its_widest_line(self):
        image_a = Image.fromarray(np.full((20, 40), 200, dtype=np.uint8), mode="L")
        image_b = Image.fromarray(np.full((20, 80), 200, dtype=np.uint8), mode="L")
        batch = [(image_a, "a"), (image_b, "b")]

        with self.assertRaises(ValueError):
            AlignCollate(imgH=50, imgW=2000, keep_ratio_with_pad=True, width_policy="global_2000_pad")
        batch_collate = AlignCollate(
            imgH=50,
            imgW=2000,
            keep_ratio_with_pad=True,
            width_policy="batch_max_pad",
            return_metadata=True,
        )

        batch_tensors, _, batch_meta = batch_collate(batch)

        self.assertEqual(batch_tensors.shape[-1], 200)
        self.assertEqual([item["resized_width"] for item in batch_meta], [100, 200])
        self.assertEqual([item["padded_width"] for item in batch_meta], [200, 200])

        narrow_image = Image.fromarray(np.full((1000, 40), 200, dtype=np.uint8), mode="L")
        narrow_tensors, _, narrow_meta = batch_collate([(narrow_image, "narrow")])
        self.assertEqual(narrow_tensors.shape[-1], 32)
        self.assertEqual(narrow_meta[0]["padded_width"], 32)

    def test_incremental_finetune_dataset_skips_one_and_two_node_lines(self):
        root = _make_workspace_tmp("skip_short_baseline_lines")
        prepared_page = _make_prepared_page(
            root,
            "p1",
            [
                ("0001", "one", 1),
                ("0002", "two", 2),
                ("0003", "three", 3),
                ("0004", "unknown_baseline", 0),
            ],
        )

        dataset_bundle = prepare_incremental_finetune_dataset(
            [prepared_page],
            root / "materialized",
            validation_ratio=0.0,
        )

        self.assertTrue((Path(prepared_page.finetune_dataset_dir) / "test" / "word_0001.png").exists())
        self.assertTrue((Path(prepared_page.finetune_dataset_dir) / "test" / "word_0002.png").exists())
        train_gt = dataset_bundle["train_gt_path"].read_text(encoding="utf-8")
        self.assertNotIn("word_0001.png", train_gt)
        self.assertNotIn("word_0002.png", train_gt)
        self.assertIn("word_0003.png", train_gt)
        self.assertIn("word_0004.png", train_gt)

        manifest = dataset_bundle["manifest"]
        self.assertEqual(manifest["current_page_source_line_count"], 4)
        self.assertEqual(manifest["current_page_line_count"], 2)
        self.assertEqual(manifest["current_page_skipped_finetune_line_count"], 2)
        self.assertEqual(
            {row["reason"] for row in manifest["current_page_skipped_finetune_line_refs"]},
            {FINETUNE_SKIP_REASON_SHORT_BASELINE},
        )

    def test_pagexml_preparation_marks_short_baseline_lines_ineligible_but_keeps_crops(self):
        root = _make_workspace_tmp("prepare_short_baseline_filter")
        xml_path = root / "page.xml"
        image_path = root / "page.jpg"
        output_root = root / "prepared"
        Image.fromarray(np.full((90, 140), 240, dtype=np.uint8)).save(image_path)
        xml_path.write_text(
            """<?xml version="1.0" encoding="UTF-8"?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15">
  <Page imageFilename="page.jpg" imageWidth="140" imageHeight="90">
    <TextRegion id="region_0" custom="textbox_label_0">
      <TextLine id="line_1" custom="structure_line_id_1">
        <Coords points="10,10 90,10 90,22 10,22" />
        <Baseline points="20,16" />
        <TextEquiv><Unicode>one</Unicode></TextEquiv>
      </TextLine>
      <TextLine id="line_2" custom="structure_line_id_2">
        <Coords points="10,34 90,34 90,46 10,46" />
        <Baseline points="20,40 80,40" />
        <TextEquiv><Unicode>two</Unicode></TextEquiv>
      </TextLine>
      <TextLine id="line_3" custom="structure_line_id_3">
        <Coords points="10,58 110,58 110,70 10,70" />
        <Baseline points="20,64 60,64 100,64" />
        <TextEquiv><Unicode>three</Unicode></TextEquiv>
      </TextLine>
    </TextRegion>
  </Page>
</PcGts>
""",
            encoding="utf-8",
        )

        prepared = prepare_page_line_dataset(xml_path, image_path, output_root)

        self.assertEqual([len(record.baseline_points) for record in prepared.records], [1, 2, 3])
        self.assertEqual([record.finetune_eligible for record in prepared.records], [False, False, True])
        self.assertEqual(
            [record.finetune_skip_reason for record in prepared.records],
            [FINETUNE_SKIP_REASON_SHORT_BASELINE, FINETUNE_SKIP_REASON_SHORT_BASELINE, None],
        )
        self.assertEqual(prepared.finetune_filter["total_line_count"], 3)
        self.assertEqual(prepared.finetune_filter["eligible_line_count"], 1)
        self.assertEqual(prepared.finetune_filter["skipped_line_count"], 2)

        test_root = Path(prepared.finetune_dataset_dir) / "test"
        self.assertTrue((test_root / "word_0001.png").exists())
        self.assertTrue((test_root / "word_0002.png").exists())
        self.assertTrue((test_root / "word_0003.png").exists())

        loaded = load_prepared_page_dataset(prepared.manifest_path)
        self.assertEqual(loaded.finetune_filter["skipped_line_count"], 2)
        self.assertEqual(
            [record.finetune_skip_reason for record in loaded.records],
            [FINETUNE_SKIP_REASON_SHORT_BASELINE, FINETUNE_SKIP_REASON_SHORT_BASELINE, None],
        )

    def test_loader_shuffle_contract_recreates_iterator_with_seeded_generator(self):
        root = _make_workspace_tmp("loader_shuffle")
        dataset = _build_batch_balanced_dataset(root, ["a", "b", "c", "d"])

        first_pass = []
        for _ in range(4):
            _, labels = dataset.get_batch()
            first_pass.extend(labels)

        second_pass = []
        for _ in range(4):
            _, labels = dataset.get_batch()
            second_pass.extend(labels)

        self.assertEqual(sorted(first_pass), sorted(second_pass))
        self.assertNotEqual(first_pass, second_pass)
        self.assertTrue(dataset.train_loader_metadata[0]["shuffle"])
        self.assertEqual(dataset.train_loader_metadata[0]["generator_seed"], 1111)
        self.assertIsInstance(dataset.train_loader_generators[0], torch.Generator)
        self.assertGreaterEqual(dataset.iterator_recreation_counts[0], 1)


if __name__ == "__main__":
    unittest.main()

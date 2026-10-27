from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from experiments.downstream_ocr.reporting import (
    ANNOTATION_GAIN_METHOD_PAIRS,
    EFFORT_GROUP_LABELS,
    EFFORT_LEVEL_COLORS,
    EFFORT_LEVELS,
    FIGURE_METHOD_LABELS,
    METHOD_LABELS,
    METHOD_ORDER,
    _build_annotation_gains_table_rows,
)
from experiments.downstream_ocr.runners import METHODS, method_by_id
from experiments.downstream_ocr.splits import (
    DEFAULT_TRAIN_SIZE,
    EXTENDED_FINETUNE_PAGE_COUNTS,
    load_or_create_folds_json,
    make_three_folds,
)

DVADASHA_PAGE_IDS = tuple(
    f"2148_{number:04d}"
    for number in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                   22, 23, 25, 26, 27, 28, 38, 39, 40, 41, 42)
)
EXTENDED_METHOD_IDS = tuple(
    f"annotation_tool_{layout}_ft_{pages}"
    for pages in EXTENDED_FINETUNE_PAGE_COUNTS
    for layout in ("pred_layout", "gt_layout")
)


class ExtendedFinetuningFoldTests(unittest.TestCase):
    def test_default_train_size_is_three(self):
        self.assertEqual(DEFAULT_TRAIN_SIZE, 3)

    def test_24_page_folds_match_the_specification(self):
        # OCTOBER_2026_RUN.md, Experiment B fold table.
        folds = make_three_folds(DVADASHA_PAGE_IDS, train_size=24, seed=42)
        self.assertEqual(len(DVADASHA_PAGE_IDS), 31)
        self.assertEqual(
            folds[0].train_page_ids[:4],
            ("2148_0022", "2148_0005", "2148_0002", "2148_0026"),
        )
        self.assertEqual(
            folds[0].test_page_ids,
            ("2148_0007", "2148_0008", "2148_0012", "2148_0016", "2148_0021", "2148_0027", "2148_0039"),
        )
        self.assertEqual(
            folds[4].train_page_ids[:4],
            ("2148_0009", "2148_0038", "2148_0003", "2148_0028"),
        )
        tested = {page_id for fold in folds for page_id in fold.test_page_ids}
        self.assertEqual(sum(len(fold.test_page_ids) for fold in folds), 35)
        self.assertEqual(len(tested), 24)
        self.assertEqual(
            sorted(set(DVADASHA_PAGE_IDS) - tested),
            ["2148_0006", "2148_0010", "2148_0013", "2148_0017", "2148_0022", "2148_0025", "2148_0038"],
        )

    def test_train_size_is_written_and_a_mismatch_is_refused(self):
        page_ids = tuple(f"p{i}" for i in range(31))
        with tempfile.TemporaryDirectory() as tmp_dir:
            folds_path = Path(tmp_dir) / "folds.json"
            folds = load_or_create_folds_json(
                folds_path, manuscript_id="m", page_ids=page_ids, train_size=24
            )
            self.assertTrue(all(len(fold.train_page_ids) == 24 for fold in folds))
            payload = json.loads(folds_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["train_size"], 24)
            self.assertEqual(
                load_or_create_folds_json(
                    folds_path, manuscript_id="m", page_ids=page_ids, train_size=24
                ),
                folds,
            )
            with self.assertRaisesRegex(ValueError, "train_size=24"):
                load_or_create_folds_json(folds_path, manuscript_id="m", page_ids=page_ids)

    def test_folds_json_without_train_size_is_still_reused(self):
        page_ids = tuple(f"p{i}" for i in range(8))
        with tempfile.TemporaryDirectory() as tmp_dir:
            folds_path = Path(tmp_dir) / "folds.json"
            folds = load_or_create_folds_json(folds_path, manuscript_id="m", page_ids=page_ids)
            payload = json.loads(folds_path.read_text(encoding="utf-8"))
            del payload["train_size"]
            folds_path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(
                load_or_create_folds_json(folds_path, manuscript_id="m", page_ids=page_ids),
                folds,
            )


class ExtendedFinetuningMethodTests(unittest.TestCase):
    def test_extended_methods_are_registered_with_their_depth(self):
        for pages in EXTENDED_FINETUNE_PAGE_COUNTS:
            pred = method_by_id(f"annotation_tool_pred_layout_ft_{pages}")
            gt = method_by_id(f"annotation_tool_gt_layout_ft_{pages}")
            self.assertEqual((pred.finetune_page_count, gt.finetune_page_count), (pages, pages))
            self.assertTrue(pred.uses_finetuning and gt.uses_finetuning)
            self.assertFalse(pred.uses_gt_layout)
            self.assertTrue(gt.uses_gt_layout)
        self.assertEqual(len({method.method_id for method in METHODS}), len(METHODS))

    def test_every_reporting_table_knows_the_extended_methods(self):
        for method_id in EXTENDED_METHOD_IDS:
            self.assertIn(method_id, METHOD_ORDER)
            self.assertIn(method_id, METHOD_LABELS)
            self.assertIn(method_id, FIGURE_METHOD_LABELS)
            self.assertIn(EFFORT_LEVELS[method_id], EFFORT_LEVEL_COLORS)
            self.assertIn(EFFORT_LEVELS[method_id], EFFORT_GROUP_LABELS)
        for pages in EXTENDED_FINETUNE_PAGE_COUNTS:
            self.assertEqual(
                ANNOTATION_GAIN_METHOD_PAIRS[pages],
                (f"annotation_tool_pred_layout_ft_{pages}", f"annotation_tool_gt_layout_ft_{pages}"),
            )

    def test_existing_order_and_levels_are_unchanged(self):
        existing = [
            "annotation_tool_e2e",
            "annotation_tool_pred_layout_ft_1",
            "annotation_tool_pred_layout_ft_2",
            "annotation_tool_pred_layout_ft_3",
            "annotation_tool_gt_layout",
            "annotation_tool_gt_layout_ft_1",
            "annotation_tool_gt_layout_ft_2",
            "annotation_tool_gt_layout_ft_3",
        ]
        positions = [METHOD_ORDER.index(method_id) for method_id in existing]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual([EFFORT_LEVELS[method_id] for method_id in existing], list(range(8)))

    def test_gains_table_skips_depths_the_run_did_not_evaluate(self):
        summary_rows = [
            {"manuscript_id": "m", "method_id": method_id, "micro_page_cer": 0.2, "textedit_all_page_avg": 0.3}
            for method_id in ANNOTATION_GAIN_METHOD_PAIRS[0] + ANNOTATION_GAIN_METHOD_PAIRS[3]
        ]
        rows = _build_annotation_gains_table_rows(summary_rows, [])
        self.assertEqual(sorted({int(row["finetune_pages"]) for row in rows}), [0, 3])


if __name__ == "__main__":
    unittest.main()

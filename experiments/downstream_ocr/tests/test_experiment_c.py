"""Experiment C plumbing checks (CPU, real manuscripts, no training)."""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.downstream_ocr import experiment_c as C
from experiments.downstream_ocr.splits import Fold, default_manuscript_paths

REPO = Path(__file__).resolve().parents[3]
MS = REPO / "app" / "input_manuscripts"


class CellTableTest(unittest.TestCase):
    def test_cells(self):
        rows = C.cell_table()
        self.assertEqual(len(rows), 3 + 3 * (3 + 7 + 3 + 3))
        self.assertEqual(len({r["method_id"] for r in rows}), len(rows))
        self.assertEqual({r["cell"] for r in rows if r["arm"] == "pred"}, {"none", *C.PRED_CELLS})
        for row in rows:
            self.assertEqual(C.parse_method_id(row["method_id"]), {k: row[k] for k in ("arm", "cell", "depth")})
            if row["depth"] == 0:
                self.assertEqual(row["cell"], "none")

    def test_flags(self):
        self.assertEqual(C.cell_flags("CGO"), {"craft": True, "gnn": True, "ocr": True})
        self.assertEqual(C.cell_flags("O"), {"craft": False, "gnn": False, "ocr": True})
        self.assertEqual(C.cell_flags("none"), {"craft": False, "gnn": False, "ocr": False})


class CouplingTest(unittest.TestCase):
    """The 2x2 cells, and that the main design's cells read the same models as before."""

    @staticmethod
    def _old_selection(cell, k):  # run_fold's selection before the 2x2 existed
        f = C.cell_flags(cell)
        if not f["craft"] and not f["gnn"]:
            layout = ("base", "pre", 0)
        else:
            layout = ("craft" if f["craft"] else "base", "gnn" if f["gnn"] else "pre", k)
        ocr = None if not f["ocr"] else ("recut" if f["craft"] else "base")
        return layout, ocr

    def test_main_design_unchanged(self):
        rows = C.cell_table()
        self.assertEqual(len(rows), 51)
        for row in rows:
            if row["arm"] != "pred":
                continue
            (det, gnn, k), ocr = self._old_selection(row["cell"], row["depth"])
            # the old "gnn" key was the unsynced GNN on CRAFT_0 and the synced GNN on CRAFT_k
            new_gnn = gnn if gnn == "pre" else ("gnns" if det == "craft" else "gnnu")
            self.assertEqual(C.pred_layout_key(row["cell"], row["depth"]), (det, new_gnn, k))
            self.assertEqual(C.ocr_ladder_name(row["cell"]), ocr)
        names = {C.pred_layout_name(C.pred_layout_key(r["cell"], r["depth"])) for r in rows if r["arm"] == "pred"}
        self.assertEqual(names, {"pred_base_pre"} | {f"pred_{x}" for k in (1, 2, 3)
                                                     for x in (f"craft{k}_pre", f"base_gnnu{k}", f"craft{k}_gnns{k}")})

    def test_2x2_cells(self):
        rows = C.cell_table(coupling_2x2=True)
        self.assertEqual(len(rows), 1 + 3 * 13)
        self.assertEqual({r["arm"] for r in rows}, {"pred"})
        self.assertEqual({r["cell"] for r in rows}, {"none", *C.PRED_CELLS, *C.COUPLING_CELLS})
        expect = {  # cell: (test detection, GNN, OCR ladder)
            "CGO": ("craft", "gnns", "recut"), "CGO_sync": ("craft", "gnns", "base"),
            "CGO_recut": ("craft", "gnnu", "recut"), "CGO_indep": ("craft", "gnnu", "base"),
            "CGO_recut_basecut": ("craft_basecut", "gnnu", "recut"), "CGO_indep_basecut": ("craft_basecut", "gnnu", "base")}
        for cell, (det, gnn, ocr) in expect.items():
            self.assertEqual(C.cell_flags(cell), {"craft": True, "gnn": True, "ocr": True})
            self.assertEqual(C.pred_layout_key(cell, 2), (det, gnn, 2))
            self.assertEqual(C.ocr_ladder_name(cell), ocr)
            self.assertEqual(C.parse_method_id(C.method_id("pred", cell, 2))["cell"], cell)
        self.assertEqual(C.pred_layout_name(("craft", "gnnu", 3)), "pred_craft3_gnnu3")
        self.assertEqual(C.pred_layout_name(("craft_basecut", "gnnu", 3)), "pred_craft3basecut_gnnu3")
        self.assertEqual(C.cell_coupling("CO"), {"recut": True, "sync": False, "basecut": False})
        self.assertEqual(C.cell_coupling("CG"), {"recut": False, "sync": True, "basecut": False})
        self.assertEqual(C.cell_coupling("GO"), {"recut": False, "sync": False, "basecut": False})
        self.assertEqual(C.cell_coupling("CGO_recut_basecut"), {"recut": True, "sync": False, "basecut": True})
        for bad in ("CO_indep", "CGO_x", "GO_sync", "CGO_sync_basecut", "CGO_basecut"):
            with self.assertRaises(ValueError):
                C.cell_coupling(bad)

    def test_basecut_artifacts_take_nodes_from_craft_k_and_heatmap_from_craft_0(self):
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from craft_finetuning.artifacts import ARTIFACT_FILES

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name in ("step_00", "step_03"):
                for pattern in ARTIFACT_FILES:
                    f = tmp / name / pattern.format(p="7")
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(name)
            out = C.build_basecut_artifacts(tmp / "step_00", tmp / "step_03", tmp / "basecut_03", ["7"])
            got = {pattern: (out / pattern.format(p="7")).read_text() for pattern in ARTIFACT_FILES}
            self.assertEqual(got["heatmaps/{p}.jpg"], "step_00")
            self.assertEqual({v for k, v in got.items() if k.startswith("gnn-dataset/")}, {"step_03"})

    def test_designs_never_share_a_root(self):
        for argv in (["--coupling-2x2", "--output-root", str(C.OUTPUT_ROOT)],
                     ["--output-root", str(C.COUPLING_OUTPUT_ROOT)]):
            with self.assertRaises(SystemExit):
                C.main(["--manuscript", "circular_layout", "--seed", "1111", "--fold-id", "fold_none", *argv])


class SnapshotTest(unittest.TestCase):
    """expc_snapshot.py copies code (uncommitted and untracked included) and links data."""

    @classmethod
    def setUpClass(cls):
        import importlib.util
        spec = importlib.util.spec_from_file_location("expc_snapshot", Path(C.__file__).parent / "scripts" / "expc_snapshot.py")
        cls.S = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.S)
        cls.copies, cls.links = cls.S.plan()

    def test_code_is_copied(self):
        for rel in ("experiments/downstream_ocr/experiment_c.py", "experiments/downstream_ocr/runners.py",
                    "app/gnn_inference.py", "app/recognition/active_learning.py", "src/craft_finetuning/recipes.py",
                    "experiments/ocr_recipe_iterations/folds/circular_layout.json"):
            self.assertIn(rel, self.copies)

    def test_data_and_weights_are_linked_not_copied(self):
        for rel in ("app/input_manuscripts", "app/tests/logs", "app/recognition/pretrained_model/vadakautuhala.pth",
                    "app/pretrained_gnn/v2.pt"):
            self.assertIn(rel, self.links)
        self.assertFalse([c for c in self.copies if Path(c).suffix in self.S.MODEL_SUFFIXES])
        self.assertFalse([c for c in self.copies if c.startswith(("app/input_manuscripts/", "app/tests/logs/",
                                                                   "app/old_manuscripts_ignore/"))])
        self.assertFalse([c for c in self.copies if Path(c).name == ".env" or c.endswith(".log")])

    def test_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                self.S.make_snapshot(Path(tmp))


class ProvenanceTest(unittest.TestCase):
    def test_input_hashes_change_with_any_input_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "layout_analysis_output" / "page-xml-format").mkdir(parents=True)
            (root / "layout_analysis_output" / "page-xml-format" / "1.xml").write_text("a")
            (root / "processing_settings.json").write_text("{}")
            before = C.input_hashes(root)
            self.assertIsNone(before["images_resized"])
            self.assertEqual(before["layout_analysis_output/page-xml-format"]["files"], 1)
            (root / "layout_analysis_output" / "page-xml-format" / "1.xml").write_text("b")
            after = C.input_hashes(root)
            self.assertNotEqual(before["layout_analysis_output/page-xml-format"], after["layout_analysis_output/page-xml-format"])
            self.assertEqual(before["processing_settings.json"], after["processing_settings.json"])

    def test_loaded_code_covers_this_module(self):
        code = C.loaded_code_sha256()
        self.assertIn("experiments/downstream_ocr/experiment_c.py", code)
        self.assertTrue(all(k.endswith(".py") for k in code))

    def test_orientation_summary(self):
        lines = [{"page_id": "1", "line_custom": "a", "auto_orientation": None},
                 {"page_id": "1", "line_custom": "b", "auto_orientation": {"selected_transform": "identity", "reason": "tie"}},
                 {"page_id": "2", "line_custom": "c", "auto_orientation": {"selected_transform": "rotate_180", "reason": "more"}}]
        self.assertEqual(C.orientation_summary(lines), {"checked": 2, "rotated": 1, "rotated_lines": [["2", "c", "more"]]})


class RevisionTwoTest(unittest.TestCase):
    """2026-11-15 faithfulness fixes: the GUI's CRAFT gate, the full design, root guard."""

    def test_craft_training_plan_follows_the_gui_gate(self):
        self.assertEqual(C.craft_training_plan([1, 1, 1]), [[0], [1, 0], [2, 1, 0]])  # newest first
        self.assertEqual(C.craft_training_plan([0, 5, 0]), [None, [1], None])  # zero-edit saves train nothing
        self.assertEqual(C.craft_training_plan([3, 0, 2]), [[0], None, [2, 0]])  # zero-edit pages never replayed
        self.assertEqual(C.craft_training_plan([0, 0, 0]), [None, None, None])

    def test_full_design_has_every_arm_and_coupling_cell(self):
        rows = C.cell_table(design="full")
        self.assertEqual(len(rows), 3 + 3 * (3 + 7 + 5 + 6))
        self.assertEqual({r["method_id"] for r in C.cell_table()} | {r["method_id"] for r in C.cell_table(design="coupling_2x2")},
                         {r["method_id"] for r in rows})

    def test_root_design_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            C.root_design_guard(root, "full", smoke=False)
            C.root_design_guard(root, "full", smoke=False)  # the same design may continue
            with self.assertRaises(SystemExit):
                C.root_design_guard(root, "coupling_2x2", smoke=False)
            with self.assertRaises(SystemExit):
                C.root_design_guard(Path(tmp) / "other", "main", smoke=False)
        with self.assertRaises(SystemExit):
            C.root_design_guard(C.OUTPUT_ROOT, "full", smoke=False)


class SeedTest(unittest.TestCase):
    def test_reference_seed_is_each_recipe_as_configured(self):
        s = C.seed_settings(1111)
        self.assertEqual((s["craft_seed"], s["gnn_random_seed"], s["gnn_augmentation_base_seed"],
                          s["ocr_manual_seed"], s["ocr_split_seed"]), (1111, 43, 42, 1111, 42))

    def test_other_seeds_shift_every_model(self):
        s = C.seed_settings(2222)
        self.assertEqual((s["gnn_random_seed"], s["gnn_augmentation_base_seed"], s["ocr_split_seed"]), (43 + 1111, 42 + 1111, 43))
        self.assertNotEqual(C.seed_settings(3333)["ocr_split_seed"], s["ocr_split_seed"])

    def test_seeded_gnn_config_changes_only_seeds_and_workers(self):
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from gnn_training.gnn_finetuning import load_gnn_finetuning_recipe

        with tempfile.TemporaryDirectory() as tmp:
            canonical = load_gnn_finetuning_recipe(C.CANONICAL_GNN_CONFIG)
            seeded = load_gnn_finetuning_recipe(C.write_seeded_gnn_config(1111, Path(tmp)))
            self.assertEqual(seeded.training_config, canonical.training_config)
            a = canonical.augmentation_config.model_dump() if hasattr(canonical.augmentation_config, "model_dump") else canonical.augmentation_config.dict()
            b = seeded.augmentation_config.model_dump() if hasattr(seeded.augmentation_config, "model_dump") else seeded.augmentation_config.dict()
            a["general"].pop("num_workers"); b["general"].pop("num_workers")
            self.assertEqual(a, b)
            self.assertEqual(seeded.history_replay_ratio, canonical.history_replay_ratio)
            other = load_gnn_finetuning_recipe(C.write_seeded_gnn_config(3333, Path(tmp) / "s3"))
            self.assertEqual(other.training_config["random_seed"], 43 + 2222)


class FoldTest(unittest.TestCase):
    def test_experiment_a_folds(self):
        for manuscript in C.MANUSCRIPTS:
            folds = C.load_experiment_a_folds(default_manuscript_paths(MS / manuscript))
            self.assertEqual(len(folds), 5)
            for fold in folds:
                self.assertEqual(len(fold.train_page_ids), 3)
                self.assertFalse(set(fold.train_page_ids) & set(fold.test_page_ids))
        mahavakyartha = C.load_experiment_a_folds(default_manuscript_paths(MS / "mahavakyartha"))
        self.assertEqual(mahavakyartha[0].train_page_ids, ("1312_0012", "1312_0003", "1312_0002"))


class _FakeStep:
    def __init__(self, checkpoint):
        self.calls, self.checkpoint = [], Path(checkpoint)

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(output_checkpoint=self.checkpoint, metadata_path=self.checkpoint, selected_epoch=0, selected_metric=0.0)


class GnnLadderEquivalenceTest(unittest.TestCase):
    """Without sync, Experiment C's GNN ladder plans exactly the canonical ladder."""

    def test_same_plan_and_data_as_canonical_ladder(self):
        import sys
        sys.path.insert(0, str(REPO / "src"))
        import torch
        from gnn_training.gnn_finetuning import run_gnn_finetuning_ladder

        root = MS / "mahavakyartha"
        train = ("1312_0012", "1312_0003")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            config = C.write_seeded_gnn_config(1111, tmp / "cfg")
            canonical, ours = _FakeStep(C.PRETRAINED_GNN_MODEL), _FakeStep(C.PRETRAINED_GNN_MODEL)
            run_gnn_finetuning_ladder(manuscript_root=root, train_page_ids=train, base_checkpoint=C.PRETRAINED_GNN_MODEL,
                                      output_root=tmp / "canonical", config_path=config, fine_tune_step_fn=canonical)
            corrected = root / "layout_analysis_output" / "gnn-format"
            C.run_gnn_ladder(train_ids=train, source_dir_for_step=lambda k: corrected, config_path=config,
                             base_checkpoint=C.PRETRAINED_GNN_MODEL, out_dir=tmp / "ours", fine_tune_step_fn=ours)
        self.assertEqual(len(canonical.calls), len(ours.calls))
        for a, b in zip(canonical.calls, ours.calls):
            for key in ("step_index", "current_page_id", "history_page_ids", "training_sample_ids", "validation_page_ids"):
                self.assertEqual(tuple(a[key]) if isinstance(a[key], (list, tuple)) else a[key],
                                 tuple(b[key]) if isinstance(b[key], (list, tuple)) else b[key], key)
            self.assertEqual(len(a["training_data"]), len(b["training_data"]))
            for da, db in zip(a["training_data"] + a["validation_data"], b["training_data"] + b["validation_data"]):
                for attr in ("x", "edge_index", "edge_attr", "y"):
                    ta, tb = getattr(da, attr, None), getattr(db, attr, None)
                    if ta is not None:
                        self.assertTrue(torch.equal(ta, tb), attr)


class OcrKwargsEquivalenceTest(unittest.TestCase):
    """Experiment C's OCR step sends the harness's own arguments (plus the seed)."""

    def test_same_step_arguments_as_harness_ladder(self):
        from experiments.downstream_ocr import runners

        paths = default_manuscript_paths(MS / "mahavakyartha")
        fold = Fold(fold_id="fold_1", train_page_ids=("1312_0012", "1312_0003"), test_page_ids=("1312_0004",))
        runners.select_ocr_recipe_revision(C.OCR_RECIPE)
        recipe = runners._load_gui_runtime_ocr_recipe()
        harness_calls, our_calls = [], []

        def fake(store):
            def fine_tune(pages, checkpoint, output_root, **kwargs):
                kwargs["history_source_pages"] = list(kwargs.get("history_source_pages") or [])  # snapshot: the harness appends to its list later
                store.append({"pages": [p.page_id for p in pages], "checkpoint": str(checkpoint), **kwargs})
                return SimpleNamespace(output_checkpoint=checkpoint, served_checkpoint=checkpoint)
            return fine_tune

        def fake_predict(*args, **kwargs):
            return SimpleNamespace(prediction_folder=str(kwargs.get("output_root", "")))

        methods = [runners.method_by_id("annotation_tool_gt_layout_ft_1"), runners.method_by_id("annotation_tool_gt_layout_ft_2")]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            runners.run_local_finetuning_ladder(paths=paths, fold=fold, methods=methods, output_root=tmp / "h",
                                                fine_tune_fn=fake(harness_calls), predict_fn=fake_predict, finetune_gnn=False)
            prepared = C.prepare_human_layout_pages(paths, fold.train_page_ids, tmp / "c")
            C.run_ocr_ladder(train_ids=fold.train_page_ids, prepared_for_step=lambda k: prepared, recipe=recipe,
                             settings=C.seed_settings(1111), out_dir=tmp / "o", fine_tune_fn=fake(our_calls))
        self.assertEqual(len(harness_calls), 2)
        for h, o in zip(harness_calls, our_calls):
            self.assertEqual(o.pop("manualSeed"), 1111)
            self.assertEqual([p.page_id for p in h.pop("history_source_pages")], [p.page_id for p in o.pop("history_source_pages")])
            self.assertEqual(h, o)


class PerfectGnnTest(unittest.TestCase):
    def test_base_nodes_get_their_corrected_labels(self):
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from craft_finetuning.pages import load_page

        for manuscript, page_id in (("circular_layout", "65"), ("dense_layout", "10"), ("mahavakyartha", "1312_0004")):
            page = load_page(MS / manuscript, page_id)
            labels, stats = C.transfer_line_labels(page, page.raw_xy)
            kept = page.raw_to_node >= 0
            self.assertTrue(np.array_equal(labels[kept], page.node_line[page.raw_to_node[kept]]), manuscript)
            # kept nodes match their own corrected node; a node the annotator moved a little
            # (deleted and re-added nearby) also matches, so matched >= kept
            self.assertGreaterEqual(stats["matched"], int(kept.sum()))
            self.assertLessEqual(stats["corrected_nodes_missed"], page.n_added)
            edges = C.perfect_gnn_edges(page.raw_xy, labels)
            for e in edges:
                self.assertEqual(labels[e["source"]], labels[e["target"]])
                self.assertGreaterEqual(labels[e["source"]], 0)
            for line in set(labels[labels >= 0].tolist()):
                n = int((labels == line).sum())
                self.assertEqual(sum(1 for e in edges if labels[e["source"]] == line), n - 1)

    def test_cuts_follow_their_line(self):
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from craft_finetuning.pages import load_page

        page = load_page(MS / "circular_layout", "65")
        labels, _ = C.transfer_line_labels(page, page.raw_xy)
        cuts, stats = C.transfer_cuts(MS / "circular_layout" / "layout_analysis_output" / "page-xml-format" / "65.xml",
                                      labels, page.node_line)
        self.assertGreater(stats["human_cuts"], 0)
        self.assertEqual(stats["cuts_line_id_mismatch"], 0)
        for cut in cuts:
            self.assertTrue(cut["component_node_indices"])
            self.assertEqual(len({int(labels[i]) for i in cut["component_node_indices"]}), 1)


class CleanupTest(unittest.TestCase):
    def test_refuses_outside_zones(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                C.cleanup_fold(Path(tmp))

    def test_deletes_checkpoints_and_lmdbs_but_keeps_listed(self):
        root = REPO / "app" / "tests" / "logs" / "_expC_cleanup_unit"
        shutil.rmtree(root, ignore_errors=True)
        try:
            (root / "a" / "lmdb" / "train").mkdir(parents=True)
            (root / "a" / "lmdb" / "train" / "data.mdb").write_bytes(b"x" * 10)
            (root / "a" / "m1.pth").write_bytes(b"1")
            (root / "b").mkdir()
            (root / "b" / "m2.pt").write_bytes(b"2")
            (root / "b" / "keep.pth").write_bytes(b"3")
            (root / "b" / "notes.json").write_text("{}")
            out = C.cleanup_fold(root, keep={root / "b" / "keep.pth"})
            self.assertFalse((root / "a" / "m1.pth").exists())
            self.assertFalse((root / "b" / "m2.pt").exists())
            self.assertFalse((root / "a" / "lmdb").exists())
            self.assertTrue((root / "b" / "keep.pth").exists())
            self.assertTrue((root / "b" / "notes.json").exists())
            self.assertEqual(len(out["deleted_checkpoints"]), 2)
            self.assertEqual(len(out["kept_checkpoints"]), 1)
            self.assertTrue(all(len(d["sha256"]) == 64 for d in out["deleted_checkpoints"]))
        finally:
            shutil.rmtree(root, ignore_errors=True)


def _candidate_gnn_config(tmp: Path, epochs_delta: int = 0) -> Path:
    import yaml

    payload = yaml.safe_load(C.CANONICAL_GNN_CONFIG.read_text(encoding="utf-8"))
    payload["training_params"]["epochs"] += epochs_delta
    path = tmp / f"gnn_candidate_{epochs_delta}.yaml"
    if epochs_delta == 0:
        shutil.copy2(C.CANONICAL_GNN_CONFIG, path)  # byte-identical copy
    else:
        path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


class RecipeSwitchTest(unittest.TestCase):
    """The recipe switches of the autonomous search: defaults are revision 2 exactly."""

    def test_defaults_are_revision_two(self):
        r = C.DEFAULT_RECIPES
        self.assertEqual((r.craft, r.ocr, Path(r.gnn_config), r.crop_dict()),
                         ("craft_recipe_2", "improved_recipe_6", C.CANONICAL_GNN_CONFIG, {}))
        self.assertTrue(r.is_default())
        self.assertEqual(C.Recipes.build().identity(), r.identity())
        args = SimpleNamespace(craft_recipe=None, gnn_config=None, ocr_recipe=None, crop_overrides=None)
        self.assertTrue(C.recipes_from_args(args).is_default())
        C.validate_recipes(r)

    def test_identity_follows_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            same = C.Recipes.build(gnn_config=_candidate_gnn_config(Path(tmp)))
            self.assertTrue(same.is_default(), "a byte-identical GNN config copy is the same recipe")
            other = C.Recipes.build(gnn_config=_candidate_gnn_config(Path(tmp), 1))
            self.assertFalse(other.is_default())
        crop = C.Recipes.build(crop_overrides={"BINARIZE_THRESHOLD": 0.4})
        self.assertFalse(crop.is_default())
        self.assertEqual(crop.crop_dict(), {"BINARIZE_THRESHOLD": 0.4})
        self.assertFalse(C.Recipes.build(ocr="improved_recipe_5").is_default())

    def test_validation_rejects_unknown_names(self):
        for bad in (dict(craft="no_such_recipe"), dict(ocr="no_such_recipe"), dict(crop_overrides={"NOPE": 1})):
            with self.assertRaises((ValueError, KeyError)):
                C.validate_recipes(C.Recipes.build(**bad))
        with self.assertRaises(ValueError):
            C.load_crop_overrides('{"NOPE": 1}')
        with self.assertRaises(ValueError):
            C.load_crop_overrides("[1, 2]")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "crop.json"
            path.write_text('{"BINARIZE_THRESHOLD": 0.35}')
            self.assertEqual(C.load_crop_overrides(str(path)), {"BINARIZE_THRESHOLD": 0.35})
        self.assertEqual(C.load_crop_overrides(None), {})

    def test_crop_overrides_reach_every_cut(self):
        from experiments.downstream_ocr import runners

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "processing_settings.json").write_text(
                '{"line_segmentation_args": {"BBOX_PAD_H": 5, "BINARIZE_THRESHOLD": 0.5}}')
            self.assertEqual(runners._load_manuscript_line_segmentation_args(root), {"BBOX_PAD_H": 5, "BINARIZE_THRESHOLD": 0.5})
            try:
                runners.select_crop_overrides({"BINARIZE_THRESHOLD": 0.3})
                self.assertEqual(runners._load_manuscript_line_segmentation_args(root),
                                 {"BBOX_PAD_H": 5, "BINARIZE_THRESHOLD": 0.3})
                # experiment_c's perfect-GNN arm calls the same function object
                self.assertIs(C._load_manuscript_line_segmentation_args, runners._load_manuscript_line_segmentation_args)
            finally:
                runners.select_crop_overrides(None)
            self.assertEqual(runners.active_crop_overrides(), {})

    def test_crop_overrides_reach_the_test_crop_unwrap(self):
        """Harness audit 2026-11-16: test crops cut from PAGE-XML Coords unwrap with the
        overrides too (keys such as minimum_half_width_px or closed_path_tolerance_px act at
        unwrap time); with no overrides the call is exactly today's (crop_config None)."""
        from unittest import mock

        from experiments.downstream_ocr import runners

        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "layout_analysis_output" / "page-xml-format").mkdir(parents=True)
            (root / "images_resized").mkdir()
            (root / "images_resized" / "p1.jpg").write_bytes(b"")
            fake_dataset = mock.MagicMock(side_effect=lambda *a, **k: calls.append(k) or {"ok": True})
            with mock.patch("recognition.pagexml_line_dataset.prepare_page_line_dataset", fake_dataset), \
                    mock.patch.object(runners, "_write_placeholder_text_pagexml", lambda *a, **k: None):
                for overrides, expected in (({}, None), ({"closed_path_tolerance_px": 40.0}, {"closed_path_tolerance_px": 40.0})):
                    runners.select_crop_overrides(overrides)
                    try:
                        runners._prepare_generated_layout_page(manuscript_root=root, page_id="p1", source_xml_dir=root,
                                                               prepared_root=root / "prepared")
                    finally:
                        runners.select_crop_overrides(None)
                    self.assertEqual(calls[-1]["crop_config"], expected)
                    self.assertEqual(calls[-1]["geometry_source"], "pagexml_coords")

    def test_validation_refuses_silent_recipe_settings(self):
        import sys
        sys.path.insert(0, str(REPO / "src"))
        from craft_finetuning import recipes as R

        with self.assertRaises(ValueError):  # a value the runtime config would drop or force
            C.load_crop_overrides('{"include_empty_text_lines": false}')
        with self.assertRaises(ValueError):
            C.load_crop_overrides('{"BINARIZE_THRESHOLD": null}')
        R.CRAFT_RECIPE_REVISIONS["zz_test_typo"] = {**R.CRAFT_RECIPE_REVISIONS["craft_recipe_2"], "aug_prb": 0.5}
        R.CRAFT_RECIPE_FUSION["zz_test_typo"] = dict(R.CRAFT_RECIPE_FUSION["craft_recipe_2"])
        R.CRAFT_RECIPE_REVISIONS["zz_test_geo"] = dict(R.CRAFT_RECIPE_REVISIONS["craft_recipe_2"])
        R.CRAFT_RECIPE_FUSION["zz_test_geo"] = {**R.CRAFT_RECIPE_FUSION["craft_recipe_2"], "geometry": True}
        try:
            with self.assertRaises(ValueError):  # a typo would otherwise be ignored by setattr
                C.validate_recipes(C.Recipes.build(craft="zz_test_typo"))
            with self.assertRaises(ValueError):  # Experiment C fuses without layout geometry
                C.validate_recipes(C.Recipes.build(craft="zz_test_geo"))
            # the identity resolves the recipe's settings, so a redefined name is a new recipe
            before = C.Recipes.build(craft="zz_test_geo").identity()
            R.CRAFT_RECIPE_REVISIONS["zz_test_geo"] = {**R.CRAFT_RECIPE_REVISIONS["zz_test_geo"], "steps": 7}
            self.assertNotEqual(before, C.Recipes.build(craft="zz_test_geo").identity())
        finally:
            for name in ("zz_test_typo", "zz_test_geo"):
                R.CRAFT_RECIPE_REVISIONS.pop(name, None)
                R.CRAFT_RECIPE_FUSION.pop(name, None)

    def test_seeded_gnn_config_follows_the_candidate(self):
        import yaml

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            default = yaml.safe_load(C.write_seeded_gnn_config(2222, tmp / "d").read_text())
            explicit = yaml.safe_load(C.write_seeded_gnn_config(2222, tmp / "e", gnn_config=C.CANONICAL_GNN_CONFIG).read_text())
            self.assertEqual({k: v for k, v in default.items() if k != "augmentation_config"},
                             {k: v for k, v in explicit.items() if k != "augmentation_config"})
            cand = yaml.safe_load(C.write_seeded_gnn_config(2222, tmp / "c", gnn_config=_candidate_gnn_config(tmp, 1)).read_text())
            self.assertEqual(cand["training_params"]["epochs"], default["training_params"]["epochs"] + 1)
            self.assertEqual(cand["random_seed"], default["random_seed"])
            self.assertEqual(C.seed_settings(2222, _candidate_gnn_config(tmp, 1)), C.seed_settings(2222))

    def test_root_holds_one_recipe_set(self):
        crop = C.Recipes.build(crop_overrides={"BINARIZE_THRESHOLD": 0.4})
        with tempfile.TemporaryDirectory() as tmp:
            a, b, legacy = Path(tmp) / "a", Path(tmp) / "b", Path(tmp) / "legacy"
            C.root_recipes_guard(a, C.DEFAULT_RECIPES, smoke=False)
            C.root_recipes_guard(a, C.DEFAULT_RECIPES, smoke=False)
            with self.assertRaises(SystemExit):
                C.root_recipes_guard(a, crop, smoke=False)
            C.root_recipes_guard(b, crop, smoke=False)
            with self.assertRaises(SystemExit):
                C.root_recipes_guard(b, C.DEFAULT_RECIPES, smoke=False)
            (legacy / "circular_layout" / "seed_1111" / "fold_1").mkdir(parents=True)
            (legacy / "circular_layout" / "seed_1111" / "fold_1" / "DONE.json").write_text("{}")
            with self.assertRaises(SystemExit):
                C.root_recipes_guard(legacy, crop, smoke=False)
        with self.assertRaises(SystemExit):
            C.root_recipes_guard(C.OUTPUT_ROOT, crop, smoke=False)


class SearchContrastsTest(unittest.TestCase):
    def test_new_contrasts_only_in_full_design(self):
        import sys
        sys.path.insert(0, str(REPO / "experiments" / "downstream_ocr" / "scripts"))
        import expc_aggregate as agg

        labels = {c[0] for c in agg.CONTRASTS_SEARCH}
        self.assertTrue(labels <= {c[0] for c in agg.DESIGNS["full"][1]})
        self.assertFalse(labels & {c[0] for c in agg.DESIGNS["main"][1]})
        self.assertFalse(labels & {c[0] for c in agg.DESIGNS["coupling_2x2"][1]})


class CompareTest(unittest.TestCase):
    """expc_compare.py on two synthetic roots (one test page per fold)."""

    CELLS = ("none", "O", "GO", "CO", "CGO", "CGO_indep", "CGO_indep_basecut")

    def _root(self, base: Path, name: str, distance, seeds=(1111, 2222, 3333)) -> Path:
        import json
        root = base / name
        for ms in ("mahavakyartha", "dvadasha_mahavakyartha_vicara", "moderate_layout", "dense_layout", "circular_layout"):
            for seed in seeds:
                for f in range(1, 6):
                    d = root / ms / f"seed_{seed}" / f"fold_{f}"
                    d.mkdir(parents=True)
                    (d / "manifest.json").write_text(json.dumps({"manuscript": ms, "seed": seed, "fold_id": f"fold_{f}",
                                                                 "design": "full", "smoke": False}))
                    (d / "DONE.json").write_text("{}")
                    rows = []
                    for depth in (0, 1, 2, 3):
                        for cell in (("none",) if depth == 0 else self.CELLS):
                            dist = distance(ms, seed, cell)
                            rows.append({"manuscript_id": ms, "fold_id": f"fold_{f}", "page_id": str(f),
                                         "method_id": C.method_id("pred", cell, depth), "page_cer": dist / 100,
                                         "page_cer_distance": dist, "page_cer_gt_chars": 100,
                                         "textedit": dist / 100, "textedit_all_page_avg": dist / 100})
                    (d / "records.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return root

    def _compare(self, cand, inc, out, *extra):
        import contextlib
        import io
        import json
        import sys
        sys.path.insert(0, str(REPO / "experiments" / "downstream_ocr" / "scripts"))
        import expc_compare
        with contextlib.redirect_stdout(io.StringIO()):
            expc_compare.main([str(cand), str(inc), "--out", str(out), "--resamples", "50", *extra])
        return json.loads((out / "compare.json").read_text())

    def test_verdicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            inc = self._root(tmp, "inc", lambda ms, seed, cell: 10.0)
            # candidate: CGO better than the incumbent's CGO and than its own CGO_indep (C - A < 0)
            cand = self._root(tmp, "cand", lambda ms, seed, cell: 8.0 if cell == "CGO" else 10.0)
            v = self._compare(cand, inc, tmp / "out")
            self.assertEqual(v["stage"], "confirm")
            self.assertTrue(v["winner"])
            self.assertAlmostEqual(v["delta_cgo_pooled_d3"]["page_cer"], -0.02)
            self.assertTrue(v["compounding_spotted"]["circular_layout"])
            self.assertTrue(v["compounding_carrier"])
            self.assertEqual(v["controls_max_abs_delta_untuned"], 0.0)
            screen = self._compare(cand, inc, tmp / "out_s", "--seeds", "1111")
            self.assertEqual(screen["stage"], "screen")
            self.assertTrue(screen["screen_pass"])
            self.assertIsNone(screen["winner"])
            # one seed worse: the 3-seed mean still wins (anything better counts), but C - A
            # is not spotted, since seed 3333's C - A is above 0
            mixed = self._root(tmp, "mixed", lambda ms, seed, cell: (8.0 if seed != 3333 else 10.5) if cell == "CGO" else 10.0)
            m = self._compare(mixed, inc, tmp / "out_m")
            self.assertTrue(m["winner"])
            self.assertFalse(m["compounding_spotted"]["circular_layout"])
            worse = self._root(tmp, "worse", lambda ms, seed, cell: 10.5 if cell == "CGO" else 10.0)
            self.assertFalse(self._compare(worse, inc, tmp / "out_w")["winner"])


class HarnessStrategyPinTest(unittest.TestCase):
    def test_harness_cuts_with_v1_whatever_the_app_adopts(self):
        from experiments.downstream_ocr import experiment_c, runners

        experiment_c._ensure_app_import_path()
        from recognition.line_segmentation.local_polygons_stable_unwrap import RESEARCH_OPT_IN_KEYS
        from recognition.line_segmentation.runtime_config import PRODUCTION_STRATEGY_RUNTIME_CONFIGS

        self.assertEqual(runners.HARNESS_TEXT_LINE_STRATEGY, "local_polygons_stable_unwrap_v1")
        self.assertEqual(
            experiment_c.production_crop_config_keys(),
            set(PRODUCTION_STRATEGY_RUNTIME_CONFIGS["local_polygons_stable_unwrap_v1"]) | set(RESEARCH_OPT_IN_KEYS),
        )


class GpuQueueTest(unittest.TestCase):
    """The queue's GPU allowlist (2026-11-16): a GPU outside the list is never tried."""

    def test_gpu_order(self):
        import sys
        sys.path.insert(0, str(REPO / "experiments" / "downstream_ocr" / "scripts"))
        import expc_gpu_queue as Q

        self.assertEqual(Q.gpu_order({0: {}, 1: {}, 2: {}}, []), [0, 1, 2])  # no list: every GPU
        self.assertEqual(Q.gpu_order({0: {}, 1: {}, 2: {}}, [2, 1]), [2, 1])  # preference order, never 0
        self.assertEqual(Q.gpu_order({0: {}, 1: {}}, [2, 1]), [1])  # a listed GPU that does not exist
        self.assertEqual(Q.gpu_order({0: {}, 1: {}, 2: {}}, [2]), [2])

    def test_start_gap_is_shared_across_queues(self):
        import sys
        import time
        sys.path.insert(0, str(REPO / "experiments" / "downstream_ocr" / "scripts"))
        import expc_gpu_queue as Q

        with tempfile.TemporaryDirectory() as tmp:
            old = Q.SHARED_DIR
            Q.SHARED_DIR = Path(tmp)
            try:
                now = time.time()
                self.assertTrue(Q.claim_start(2, now))
                self.assertFalse(Q.claim_start(2, now + Q.START_GAP_SECONDS - 1))  # any queue, same GPU
                self.assertTrue(Q.claim_start(1, now + 1))  # another GPU is independent
                self.assertTrue(Q.claim_start(2, now + Q.START_GAP_SECONDS + 1))
            finally:
                Q.SHARED_DIR = old


if __name__ == "__main__":
    unittest.main()

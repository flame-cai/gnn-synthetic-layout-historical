import os
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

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

from manuscript_ocr_registry import load_registry
from recognition.active_learning import choose_sibling_checkpoint, fine_tune_checkpoint_on_pages, retain_checkpoint_update
from recognition.active_learning_recipe import (
    DEFAULT_OCR_ACTIVE_LEARNING_RECIPE,
    OCR_RECIPE_REVISIONS,
    OcrActiveLearningRecipe,
    apply_ocr_recipe_revision,
    history_scaled_num_iter,
)
from recognition import active_learning
from recognition.ctc_lm_decoder import CtcCharLmDecoder
from recognition.dataset import AlignCollate, RandomLineAffine
from recognition.train import IterateAverage, _train_mode
from recognition.utils import CTCLabelConverter


class OcrRecipeRevisionTests(unittest.TestCase):
    def test_default_recipe_keeps_the_current_behaviour(self):
        self.assertFalse(DEFAULT_OCR_ACTIVE_LEARNING_RECIPE.freeze_batchnorm)
        self.assertEqual(DEFAULT_OCR_ACTIVE_LEARNING_RECIPE.update_retention, 1.0)

    def test_current_recipe_revision_changes_nothing(self):
        recipe = replace(DEFAULT_OCR_ACTIVE_LEARNING_RECIPE, sibling_checkpoint_strategy="best_norm_ed")
        self.assertEqual(apply_ocr_recipe_revision(recipe, "current_recipe"), recipe)

    def test_improved_recipe_1_changes_only_its_two_fields(self):
        recipe = replace(DEFAULT_OCR_ACTIVE_LEARNING_RECIPE, sibling_checkpoint_strategy="best_norm_ed")
        improved = apply_ocr_recipe_revision(recipe, "improved_recipe_1")
        self.assertTrue(improved.freeze_batchnorm)
        self.assertEqual(improved.update_retention, 0.75)
        changed = {k for k, v in improved.to_dict().items() if recipe.to_dict()[k] != v}
        self.assertEqual(changed, {"freeze_batchnorm", "update_retention"})
        self.assertEqual(set(OCR_RECIPE_REVISIONS["improved_recipe_1"]), changed)

    def test_improved_recipe_2_is_recipe_1_with_more_iterations(self):
        recipe = replace(DEFAULT_OCR_ACTIVE_LEARNING_RECIPE, sibling_checkpoint_strategy="best_norm_ed")
        one = apply_ocr_recipe_revision(recipe, "improved_recipe_1")
        two = apply_ocr_recipe_revision(recipe, "improved_recipe_2")
        changed = {k for k, v in two.to_dict().items() if one.to_dict()[k] != v}
        self.assertEqual(changed, {"num_iter"})
        self.assertEqual(two.num_iter, 180)

    def test_improved_recipe_3_is_recipe_2_with_a_larger_learning_rate(self):
        recipe = replace(DEFAULT_OCR_ACTIVE_LEARNING_RECIPE, sibling_checkpoint_strategy="best_norm_ed")
        two = apply_ocr_recipe_revision(recipe, "improved_recipe_2")
        three = apply_ocr_recipe_revision(recipe, "improved_recipe_3")
        self.assertEqual({k for k, v in three.to_dict().items() if two.to_dict()[k] != v}, {"lr"})
        self.assertEqual(three.lr, 0.4)

    def test_improved_recipe_4_is_recipe_3_with_averaged_iterates_and_a_served_half_update(self):
        recipe = replace(DEFAULT_OCR_ACTIVE_LEARNING_RECIPE, sibling_checkpoint_strategy="best_norm_ed")
        three = apply_ocr_recipe_revision(recipe, "improved_recipe_3")
        four = apply_ocr_recipe_revision(recipe, "improved_recipe_4")
        changed = {k for k, v in four.to_dict().items() if three.to_dict()[k] != v}
        self.assertEqual(changed, {"num_iter", "sibling_checkpoint_strategy", "serve_retention"})
        self.assertEqual((four.num_iter, four.sibling_checkpoint_strategy, four.serve_retention), (360, "iterate_average", 0.5))
        self.assertEqual((four.update_retention, four.average_iterates_from), (0.75, 0.5))

    def test_improved_recipe_5_is_recipe_4_with_augmentation_full_replay_and_text_decoding(self):
        recipe = replace(DEFAULT_OCR_ACTIVE_LEARNING_RECIPE, sibling_checkpoint_strategy="best_norm_ed")
        four = apply_ocr_recipe_revision(recipe, "improved_recipe_4")
        five = apply_ocr_recipe_revision(recipe, "improved_recipe_5")
        changed = {k for k, v in five.to_dict().items() if four.to_dict()[k] != v}
        self.assertEqual(changed, {"validate_at_checks", "augmentation_policy", "replay_all_history",
                                   "newest_page_share", "decoder"})
        self.assertEqual((five.augmentation_policy, five.newest_page_share, five.decoder),
                         ("random_affine", 0.5, "char_lm_beam"))
        self.assertTrue(five.replay_all_history)
        self.assertFalse(five.validate_at_checks)

    def test_improved_recipe_6_is_recipe_5_with_the_grid_warp_and_history_scaled_iterations(self):
        recipe = replace(DEFAULT_OCR_ACTIVE_LEARNING_RECIPE, sibling_checkpoint_strategy="best_norm_ed")
        five = apply_ocr_recipe_revision(recipe, "improved_recipe_5")
        six = apply_ocr_recipe_revision(recipe, "improved_recipe_6")
        self.assertEqual({k for k, v in six.to_dict().items() if five.to_dict()[k] != v},
                         {"augmentation_policy", "num_iter_per_history_line", "max_num_iter"})
        self.assertEqual((six.augmentation_policy, six.num_iter, six.num_iter_per_history_line, six.max_num_iter),
                         ("random_affine_warp", 360, 10, 2880))

    def test_unknown_revision_and_bad_retention_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Unknown OCR recipe revision"):
            apply_ocr_recipe_revision(DEFAULT_OCR_ACTIVE_LEARNING_RECIPE, "improved_recipe_0")
        for retention in (0.0, 1.5, -0.1):
            with self.assertRaises(ValueError):
                OcrActiveLearningRecipe(update_retention=retention)

    def test_recipe_payload_without_new_fields_still_loads(self):
        payload = DEFAULT_OCR_ACTIVE_LEARNING_RECIPE.to_dict()
        for field in ("freeze_batchnorm", "update_retention", "average_iterates_from", "serve_retention",
                      "replay_all_history", "newest_page_share", "validate_at_checks", "decoder",
                      "num_iter_per_history_line", "max_num_iter"):
            payload.pop(field)
        self.assertEqual(OcrActiveLearningRecipe(**payload), DEFAULT_OCR_ACTIVE_LEARNING_RECIPE)

    def test_default_recipe_serves_its_own_checkpoint(self):
        self.assertIsNone(DEFAULT_OCR_ACTIVE_LEARNING_RECIPE.serve_retention)
        self.assertNotEqual(DEFAULT_OCR_ACTIVE_LEARNING_RECIPE.sibling_checkpoint_strategy, "iterate_average")

    def test_bad_serve_retention_and_average_start_are_refused(self):
        for serve in (0.0, 1.5, -0.1):
            with self.assertRaises(ValueError):
                OcrActiveLearningRecipe(serve_retention=serve)
        for start in (-0.1, 1.0, 2.0):
            with self.assertRaises(ValueError):
                OcrActiveLearningRecipe(average_iterates_from=start)
        self.assertEqual(OcrActiveLearningRecipe(sibling_checkpoint_strategy="iterate_average").sibling_checkpoint_strategy, "iterate_average")

    def test_bad_newest_page_share_and_unneeded_validation_skip_are_refused(self):
        for share in (0.0, 1.0, -0.5):
            with self.assertRaises(ValueError):
                OcrActiveLearningRecipe(newest_page_share=share)
        # without iterate averaging the validation pass selects the step's checkpoint
        with self.assertRaisesRegex(ValueError, "iterate_average"):
            OcrActiveLearningRecipe(validate_at_checks=False)
        recipe = OcrActiveLearningRecipe(sibling_checkpoint_strategy="iterate_average", validate_at_checks=False)
        self.assertFalse(recipe.validate_at_checks)

    def test_history_scaled_iterations_need_both_fields_and_a_cap_of_at_least_num_iter(self):
        self.assertIsNone(DEFAULT_OCR_ACTIVE_LEARNING_RECIPE.num_iter_per_history_line)
        for bad in ({"num_iter_per_history_line": 10}, {"max_num_iter": 2880},
                    {"num_iter_per_history_line": 0, "max_num_iter": 2880},
                    {"num_iter": 360, "num_iter_per_history_line": 10, "max_num_iter": 300}):
            with self.assertRaises(ValueError):
                OcrActiveLearningRecipe(**bad)

    def test_history_scaled_num_iter_rounds_up_to_5_and_clamps(self):
        self.assertEqual(history_scaled_num_iter(360, 1000, None, None), 360)
        self.assertEqual(
            [history_scaled_num_iter(360, n, 10, 2880) for n in (0, 23, 36, 47, 121, 287, 288, 1000)],
            [360, 360, 360, 470, 1210, 2870, 2880, 2880],
        )
        self.assertEqual(history_scaled_num_iter(60, 21, 3, 600), 65)

    def test_decoder_is_greedy_by_default_and_must_be_known(self):
        self.assertEqual(DEFAULT_OCR_ACTIVE_LEARNING_RECIPE.decoder, "greedy")
        self.assertEqual(OcrActiveLearningRecipe(decoder="char_lm_beam").decoder, "char_lm_beam")
        with self.assertRaisesRegex(ValueError, "decoder"):
            OcrActiveLearningRecipe(decoder="beam")


class RetainCheckpointUpdateTests(unittest.TestCase):
    def test_keeps_the_given_fraction_of_each_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            parent = {"conv.weight": torch.zeros(2, 2), "bn.num_batches_tracked": torch.tensor(5)}
            # the tuned checkpoint comes from DataParallel, so its keys carry "module."
            tuned = {"module.conv.weight": torch.full((2, 2), 4.0), "module.bn.num_batches_tracked": torch.tensor(9)}
            torch.save(parent, tmp / "parent.pth")
            torch.save(tuned, tmp / "tuned.pth")
            out = retain_checkpoint_update(tmp / "parent.pth", tmp / "tuned.pth", 0.75, tmp / "out.pth")
            mixed = torch.load(out)
            self.assertEqual(set(mixed), set(tuned))
            self.assertTrue(torch.equal(mixed["module.conv.weight"], torch.full((2, 2), 3.0)))
            self.assertEqual(int(mixed["module.bn.num_batches_tracked"]), 9)

    def test_refuses_checkpoints_of_different_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            torch.save({"a": torch.zeros(1)}, tmp / "parent.pth")
            torch.save({"b": torch.zeros(1)}, tmp / "tuned.pth")
            with self.assertRaisesRegex(ValueError, "different parameters"):
                retain_checkpoint_update(tmp / "parent.pth", tmp / "tuned.pth", 0.5, tmp / "out.pth")

    def test_fine_tune_refuses_bad_retention_before_doing_any_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bad in ({"update_retention": 0.0}, {"serve_retention": 0.0}, {"serve_retention": 1.2},
                        {"sibling_checkpoint_strategy": "best_guess"}, {"validate_at_checks": False},
                        {"num_iter_per_history_line": 10}, {"num_iter": 360, "num_iter_per_history_line": 10, "max_num_iter": 60}):
                with self.assertRaises(ValueError):
                    fine_tune_checkpoint_on_pages([], "unused.pth", Path(tmp) / "out", step_index=1, **bad)
            self.assertFalse((Path(tmp) / "out").exists())


class HistoryScaledStepTests(unittest.TestCase):
    def test_the_step_trains_for_the_history_scaled_count(self):
        seen = []

        class Stop(Exception):
            pass

        def train(options):
            seen.append(options.num_iter)
            raise Stop

        bundle = {"dataset_root": "unused", "train_gt_path": "unused", "val_gt_path": "unused",
                  "manifest": {"history_source_line_count": 47}}
        with mock.patch.object(active_learning, "prepare_incremental_finetune_dataset", return_value=bundle), \
                mock.patch.object(active_learning, "create_lmdb_dataset"), \
                mock.patch.object(active_learning, "train", train), tempfile.TemporaryDirectory() as tmp:
            for kwargs in ({}, {"num_iter_per_history_line": 10, "max_num_iter": 2880},
                           {"num_iter_per_history_line": 100, "max_num_iter": 2880}):
                with self.assertRaises(Stop):
                    fine_tune_checkpoint_on_pages([], "unused.pth", Path(tmp) / "out", step_index=1, num_iter=360, **kwargs)
        # 47 history lines: 360 without scaling, 10 x 47 = 470, 100 x 47 capped at 2880
        self.assertEqual(seen, [360, 470, 2880])


class HistoryReplayTests(unittest.TestCase):
    LINES = {"p1": 3, "p2": 4, "new": 3}

    def setUp(self):
        self.pages = {page_id: SimpleNamespace(page_id=page_id) for page_id in self.LINES}

        def collect(prepared_pages):
            return [
                {"page_id": page.page_id, "line_id": str(i), "line_custom": f"{page.page_id}-{i}",
                 "target_name": f"{page.page_id}__{i}.png"}
                for page in prepared_pages for i in range(self.LINES[page.page_id])
            ], []

        patcher = mock.patch.object(active_learning, "_collect_finetune_corpus_samples", collect)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _select(self, **kwargs):
        samples, meta = active_learning._select_incremental_training_samples(
            [self.pages["new"]], [self.pages["p1"], self.pages["p2"]], **kwargs)
        return [s for s in samples if s["sample_origin"] == "history_sample"], meta

    def test_replay_all_history_takes_every_history_line(self):
        history, meta = self._select(history_sample_line_count=2, replay_all_history=True)
        self.assertEqual(sorted(s["target_name"] for s in history),
                         sorted(f"{p}__{i}.png" for p in ("p1", "p2") for i in range(self.LINES[p])))
        self.assertEqual(meta["history_sample_line_count"], 7)
        history, meta = self._select(history_sample_line_count=2)
        self.assertEqual((len(history), meta["history_sample_line_count"]), (2, 2))

    def test_newest_page_share_replicates_the_newest_lines(self):
        lookups = {}

        def materialize(dataset_root, split_name, samples, replication_lookup=None, **kwargs):
            lookups[split_name] = dict(replication_lookup)
            return {"count": 0, "gt_path": Path(dataset_root) / f"{split_name}.txt", "variant_labels": [], "variant_counts": {}}

        with mock.patch.object(active_learning, "_materialize_split_dataset", materialize), tempfile.TemporaryDirectory() as tmp:
            bundle = active_learning.prepare_incremental_finetune_dataset(
                [self.pages["new"]], Path(tmp) / "dataset", "unused.pth",
                history_source_pages=[self.pages["p1"], self.pages["p2"]],
                replay_all_history=True, newest_page_share=0.5)
        # 7 history lines and 3 new ones: round(7 / 3) = 2 copies of each new line
        self.assertEqual({name: n for name, n in lookups["train"].items() if name.startswith("new__")},
                         {f"new__{i}.png": 2 for i in range(3)})
        self.assertTrue(all(n == 1 for name, n in lookups["train"].items() if not name.startswith("new__")))
        self.assertEqual(bundle["manifest"]["newest_page_copies"], 2)
        self.assertTrue(all(n == 1 for n in lookups["val"].values()))


class RandomLineAffineTests(unittest.TestCase):
    def _line(self):
        pixels = np.full((50, 300), 200, dtype=np.uint8)
        pixels[15:35, 20:280:10] = 0  # ink strokes
        return Image.fromarray(pixels)

    def test_keeps_the_height_widens_instead_of_cropping_and_fills_with_the_background(self):
        line = self._line()
        augment = RandomLineAffine(seed=7, probability=1.0)
        for _ in range(20):
            out = augment(line)
            self.assertEqual((out.mode, out.size[1]), ("L", 50))
            self.assertGreaterEqual(out.size[0], int(300 * 0.85))
            pixels = np.asarray(out)
            self.assertEqual(int(pixels[0, 0]), 200)
            self.assertLess(int(pixels.min()), 100)  # the strokes are still there

    def test_the_warp_keeps_the_line_and_its_strokes(self):
        line = self._line()
        for seed in range(10):
            # the same seed draws the same affine; the warp then draws its own noise
            a = RandomLineAffine(seed=seed, probability=1.0)(line)
            b = RandomLineAffine(seed=seed, probability=1.0, warp=True)(line)
            self.assertEqual(a.size, b.size)
            pixels = np.asarray(b)
            self.assertLessEqual(abs(int(pixels[0, 0]) - 200), 1)  # background (cubic remap, truncated)
            self.assertLess(int(pixels.min()), 100)
            self.assertFalse(np.array_equal(np.asarray(a), pixels))

    def test_draws_follow_the_seed_and_probability_zero_changes_nothing(self):
        line = self._line()
        first, second = RandomLineAffine(seed=3, probability=1.0), RandomLineAffine(seed=3, probability=1.0)
        for _ in range(5):
            self.assertTrue(np.array_equal(np.asarray(first(line)), np.asarray(second(line))))
        self.assertIs(RandomLineAffine(seed=3, probability=0.0)(line), line)

    def test_collate_augments_only_when_given_an_augmentation(self):
        line = self._line()
        calls = []

        def augment(image):
            calls.append(image.size)
            return image.resize((150, 50))

        plain = AlignCollate(imgH=50, imgW=2000, keep_ratio_with_pad=True, width_policy="batch_max_pad")
        augmented = AlignCollate(imgH=50, imgW=2000, keep_ratio_with_pad=True, width_policy="batch_max_pad", augment=augment)
        self.assertEqual(tuple(plain([(line, "a")])[0].shape), (1, 1, 50, 300))
        self.assertEqual(tuple(augmented([(line, "a")])[0].shape), (1, 1, 50, 150))
        self.assertEqual(calls, [(300, 50)])


class CtcCharLmDecoderTests(unittest.TestCase):
    # index 0 is the blank; "a" appears twice (duplicate classes)
    CLASSES = ["[CTCblank]", "a", "b", "c", " ", "a"]

    def _log_probs(self, frames):
        """frames: per frame {class index: probability}; the rest share what is left."""
        out = np.full((len(frames), len(self.CLASSES)), 1e-9)
        for t, probs in enumerate(frames):
            for c, p in probs.items():
                out[t, c] = p
        return np.log(out / out.sum(1, keepdims=True))

    def test_clear_outputs_decode_as_greedy_would(self):
        decoder = CtcCharLmDecoder(self.CLASSES, ["cab"])
        # a, blank, a (the duplicate class), space, b, b, c: "aa bc"
        frames = [{1: 1.0}, {0: 1.0}, {5: 1.0}, {4: 1.0}, {2: 1.0}, {2: 1.0}, {3: 1.0}]
        self.assertEqual(decoder(self._log_probs(frames)), "aa bc")

    def test_the_corrected_text_decides_whether_a_gap_is_a_space(self):
        # a, then a frame as likely a space as nothing, then b
        frames = [{1: 1.0}, {0: 0.5, 4: 0.5}, {2: 1.0}]
        self.assertEqual(CtcCharLmDecoder(self.CLASSES, ["ab"] * 20)(self._log_probs(frames)), "ab")
        self.assertEqual(CtcCharLmDecoder(self.CLASSES, ["a b"] * 20)(self._log_probs(frames)), "a b")

    def test_spaces_are_collapsed_and_trimmed(self):
        # space, a, space, blank, space, b, space: "a b"
        frames = [{4: 1.0}, {1: 1.0}, {4: 1.0}, {0: 1.0}, {4: 1.0}, {2: 1.0}, {4: 1.0}]
        self.assertEqual(CtcCharLmDecoder(self.CLASSES, ["a b"])(self._log_probs(frames)), "a b")

    def test_the_corrected_text_decides_an_ambiguous_frame(self):
        frames = [{1: 0.9}, {0: 0.9}, {2: 0.5, 3: 0.5}]
        self.assertEqual(CtcCharLmDecoder(self.CLASSES, ["ab"] * 20)(self._log_probs(frames)), "ab")
        self.assertEqual(CtcCharLmDecoder(self.CLASSES, ["ac"] * 20)(self._log_probs(frames)), "ac")


class CtcGreedyDecodeTests(unittest.TestCase):
    def test_spaces_are_kept_collapsed_and_trimmed(self):
        converter = CTCLabelConverter("ab ")  # classes: blank, a, b, space
        # space, a, a, space, blank, space, b, space
        indices = torch.tensor([[3, 1, 1, 3, 0, 3, 2, 3]])
        self.assertEqual(converter.decode(indices, torch.IntTensor([8])), ["a b"])


class IterateAverageTests(unittest.TestCase):
    def test_floats_are_averaged_and_integer_buffers_are_the_latest(self):
        average = IterateAverage()
        for value, tracked in ((1.0, 3), (2.0, 4), (6.0, 5)):
            average.add({"w": torch.full((2,), value), "bn.num_batches_tracked": torch.tensor(tracked)})
        mean = average.mean()
        self.assertEqual(average.count, 3)
        self.assertTrue(torch.equal(mean["w"], torch.full((2,), 3.0)))
        self.assertEqual(int(mean["bn.num_batches_tracked"]), 5)

    def test_added_states_are_copies(self):
        weights = torch.zeros(2)
        average = IterateAverage()
        average.add({"w": weights})
        weights += 10.0  # the model keeps training after an iterate is added
        average.add({"w": weights})
        self.assertTrue(torch.equal(average.mean()["w"], torch.full((2,), 5.0)))

    def test_an_empty_average_is_refused(self):
        with self.assertRaises(ValueError):
            IterateAverage().mean()

    def test_iterate_average_strategy_selects_the_average(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for name in ("best_norm_ED.pth", "best_accuracy.pth", "iterate_average.pth"):
                torch.save({"w": torch.zeros(1)}, run / name)
            chosen, name, payload = choose_sibling_checkpoint(run, [], strategy="iterate_average")
            self.assertEqual((chosen, name), (run / "iterate_average.pth", "iterate_average.pth"))
            self.assertEqual(payload["selection_strategy"], "iterate_average")
            (run / "iterate_average.pth").unlink()
            with self.assertRaises(FileNotFoundError):
                choose_sibling_checkpoint(run, [], strategy="iterate_average")


class ServedCheckpointRegistryTests(unittest.TestCase):
    def test_recognition_uses_the_served_checkpoint_and_training_the_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            base, chain, served = tmp / "base.pth", tmp / "model.pth", tmp / "served.pth"
            for path in (base, chain, served):
                torch.save({"w": torch.zeros(1)}, path)
            registry = load_registry(tmp / "manuscript", base_checkpoint_path=base)
            self.assertEqual(registry.active_inference_checkpoint(), registry.active_checkpoint())
            registry.mark_candidate({"candidate_id": "step_1", "checkpoint_path": chain, "inference_checkpoint_path": served})
            registry.promote_candidate("step_1", {"passed": True})
            self.assertEqual(registry.active_checkpoint(), chain.resolve())
            self.assertEqual(registry.active_inference_checkpoint(), served.resolve())
            served.unlink()  # a missing served file falls back to the checkpoint itself
            self.assertEqual(registry.active_inference_checkpoint(), chain.resolve())

    def test_a_candidate_without_a_served_checkpoint_serves_itself(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            base, chain = tmp / "base.pth", tmp / "model.pth"
            for path in (base, chain):
                torch.save({"w": torch.zeros(1)}, path)
            registry = load_registry(tmp / "manuscript", base_checkpoint_path=base)
            registry.mark_candidate({"candidate_id": "step_1", "checkpoint_path": chain})
            registry.promote_candidate("step_1", {"passed": True})
            self.assertEqual(registry.active_inference_checkpoint(), chain.resolve())


class CorrectedTextDecoderTests(unittest.TestCase):
    PAGE = ('<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"><Page><TextRegion>'
            '<TextLine id="l1"><Word><TextEquiv><Unicode>word</Unicode></TextEquiv></Word>'
            '<TextEquiv><Unicode>{text}</Unicode></TextEquiv></TextLine>'
            '<TextLine id="l2"><TextEquiv><Unicode> </Unicode></TextEquiv></TextLine>'
            '</TextRegion></Page></PcGts>')

    def test_text_is_each_pages_latest_supervised_commit_line_by_line(self):
        from ocr_active_learning_runtime import corrected_text_lines

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = SimpleNamespace(
                latest_supervised_commit_revisions=lambda: [{"page_id": "p1", "revision_number": 2},
                                                            {"page_id": "p2", "revision_number": 1}],
                revision_snapshot_root=lambda page_id, number: root / page_id / f"rev_{number:04d}",
            )
            for page_id, number, text in (("p1", 2, "नमः"), ("p1", 1, "old"), ("p2", 1, "श्री")):
                xml_dir = root / page_id / f"rev_{number:04d}" / "page-xml-format"
                xml_dir.mkdir(parents=True)
                (xml_dir / f"{page_id}.xml").write_text(self.PAGE.format(text=text), encoding="utf-8")
            # the line's own text, not its words'; empty lines and older revisions left out
            self.assertEqual(corrected_text_lines(registry), ["नमः", "श्री"])

    def test_a_greedy_recipe_recognises_without_a_decoder(self):
        import ocr_active_learning_runtime as runtime

        with mock.patch.object(runtime, "_runtime_recipe", runtime._base_runtime_recipe):
            self.assertIsNone(runtime.recognition_decoder("unused", SimpleNamespace(character=["[CTCblank]", "a"])))

    def test_a_manuscript_without_ocr_state_recognises_greedily(self):
        from ocr_active_learning_runtime import recognition_decoder

        with tempfile.TemporaryDirectory() as tmp:  # the default recipe decodes with the LM, but no text yet
            self.assertIsNone(recognition_decoder(tmp, SimpleNamespace(character=["[CTCblank]", "a"])))
            self.assertFalse((Path(tmp) / "active_learning").exists())


class RuntimeRecipeTests(unittest.TestCase):
    def test_the_gui_runs_improved_recipe_6_of_the_base_recipe(self):
        import ocr_active_learning_runtime as runtime

        with mock.patch.dict("os.environ", {}, clear=False):
            for name in ("OCR_RUNTIME_RECIPE_REVISION", "OCR_RUNTIME_SIBLING_CHECKPOINT_STRATEGY"):
                os.environ.pop(name, None)
            base = runtime._base_runtime_recipe()
            self.assertEqual(base, replace(DEFAULT_OCR_ACTIVE_LEARNING_RECIPE, sibling_checkpoint_strategy="best_norm_ed"))
            self.assertEqual(runtime._runtime_recipe(), apply_ocr_recipe_revision(base, "improved_recipe_6"))

    def test_the_revision_can_be_chosen_and_current_recipe_is_the_base(self):
        import ocr_active_learning_runtime as runtime

        with mock.patch.dict("os.environ", {"OCR_RUNTIME_RECIPE_REVISION": "current_recipe"}):
            self.assertEqual(runtime._runtime_recipe(), runtime._base_runtime_recipe())
        with mock.patch.dict("os.environ", {"OCR_RUNTIME_RECIPE_REVISION": "improved_recipe_0"}), \
                self.assertRaisesRegex(ValueError, "Unknown OCR recipe revision"):
            runtime._runtime_recipe()

    def test_the_harness_revisions_apply_to_the_base_not_to_the_gui_recipe(self):
        from experiments.downstream_ocr import runners

        with mock.patch.object(runners, "_OCR_RECIPE_REVISION", "current_recipe"):
            import ocr_active_learning_runtime as runtime
            self.assertEqual(runners._load_gui_runtime_ocr_recipe(), runtime._base_runtime_recipe())


class FreezeBatchNormTests(unittest.TestCase):
    def _model(self):
        return torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3), torch.nn.BatchNorm2d(2), torch.nn.Dropout(0.1))

    def test_freeze_keeps_batchnorm_in_eval_mode_and_the_rest_in_train_mode(self):
        model = self._model()
        _train_mode(model, SimpleNamespace(freeze_batchnorm=True))
        self.assertTrue(model.training)
        self.assertFalse(model[1].training)
        self.assertTrue(model[2].training)
        before = model[1].running_mean.clone()
        model(torch.randn(1, 1, 8, 8))
        self.assertTrue(torch.equal(model[1].running_mean, before))

    def test_without_freeze_everything_trains(self):
        model = self._model()
        _train_mode(model, SimpleNamespace())
        self.assertTrue(all(module.training for module in model.modules()))


if __name__ == "__main__":
    unittest.main()

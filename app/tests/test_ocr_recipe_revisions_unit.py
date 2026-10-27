import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch


TESTS_ROOT = Path(__file__).resolve().parent
APP_ROOT = TESTS_ROOT.parent
REPO_ROOT = APP_ROOT.parent

if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from recognition.active_learning import choose_sibling_checkpoint, fine_tune_checkpoint_on_pages, retain_checkpoint_update
from recognition.active_learning_recipe import (
    DEFAULT_OCR_ACTIVE_LEARNING_RECIPE,
    OCR_RECIPE_REVISIONS,
    OcrActiveLearningRecipe,
    apply_ocr_recipe_revision,
)
from recognition.train import IterateAverage, _train_mode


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

    def test_unknown_revision_and_bad_retention_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Unknown OCR recipe revision"):
            apply_ocr_recipe_revision(DEFAULT_OCR_ACTIVE_LEARNING_RECIPE, "improved_recipe_0")
        for retention in (0.0, 1.5, -0.1):
            with self.assertRaises(ValueError):
                OcrActiveLearningRecipe(update_retention=retention)

    def test_recipe_payload_without_new_fields_still_loads(self):
        payload = DEFAULT_OCR_ACTIVE_LEARNING_RECIPE.to_dict()
        for field in ("freeze_batchnorm", "update_retention", "average_iterates_from", "serve_retention"):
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
                        {"sibling_checkpoint_strategy": "best_guess"}):
                with self.assertRaises(ValueError):
                    fine_tune_checkpoint_on_pages([], "unused.pth", Path(tmp) / "out", step_index=1, **bad)
            self.assertFalse((Path(tmp) / "out").exists())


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

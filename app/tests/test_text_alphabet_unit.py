"""The double-danda convention (ground truth ॥) against the OCR alphabet (only ।).

Guards the bug the mapping exists for: the training loader deletes characters outside
the OCR character set, so without the mapping every ॥ in a label would silently vanish.
"""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TESTS_ROOT = Path(__file__).resolve().parent
APP_ROOT = TESTS_ROOT.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from recognition.text_alphabet import (  # noqa: E402
    DANDA,
    DOUBLE_DANDA,
    from_model_alphabet,
    pair_dandas,
    to_model_alphabet,
)


class PairDandasTest(unittest.TestCase):
    def test_runs_pair_from_the_left(self):
        self.assertEqual(pair_dandas("क।।"), "क॥")
        self.assertEqual(pair_dandas("क।।।"), "क॥।")
        self.assertEqual(pair_dandas("।।।।"), "॥॥")
        self.assertEqual(pair_dandas("।।।।।"), "॥॥।")

    def test_single_and_spaced_dandas_stay(self):
        self.assertEqual(pair_dandas("क।ख"), "क।ख")
        self.assertEqual(pair_dandas("। ।"), "। ।")
        self.assertEqual(pair_dandas("।। ।।"), "॥ ॥")

    def test_spaces_are_never_touched(self):
        text = "  साध्य  साध्य ।।  "
        self.assertEqual(pair_dandas(text), "  साध्य  साध्य ॥  ")

    def test_empty_values_pass_through(self):
        self.assertEqual(pair_dandas(""), "")
        self.assertIsNone(pair_dandas(None))
        self.assertIsNone(to_model_alphabet(None))
        self.assertIsNone(from_model_alphabet(None))

    def test_idempotent(self):
        for text in ("क।।ख।।।", "॥॥।", "।"):
            once = pair_dandas(text)
            self.assertEqual(pair_dandas(once), once)


class ModelAlphabetTest(unittest.TestCase):
    def test_to_model_has_no_double_danda(self):
        self.assertEqual(to_model_alphabet("क॥ख॥।"), "क।।ख।।।")
        self.assertNotIn(DOUBLE_DANDA, to_model_alphabet("॥ ॥"))

    def test_round_trip_on_ground_truth_convention(self):
        # Ground truth in the convention never holds two adjacent single dandas, and
        # odd runs are written ॥ first, so the mapping is lossless on it.
        for text in ("क॥", "॥।", "॥॥।", "क।ख॥ग", "॥ ॥", "", "साध्य  साध्य"):
            self.assertEqual(from_model_alphabet(to_model_alphabet(text)), text)

    def test_known_limit_single_before_double(self):
        # The model cannot tell ।॥ from ॥।; the output pairs from the left.
        self.assertEqual(from_model_alphabet(to_model_alphabet("।॥")), "॥।")

    def test_ocr_character_set_lacks_double_danda(self):
        # If this ever fails, the alphabet gained ॥ and the mapping should be revisited.
        from recognition.ocr_defaults import SANSKRIT_OCR_CHARACTER_SET

        self.assertIn(DANDA, SANSKRIT_OCR_CHARACTER_SET)
        self.assertNotIn(DOUBLE_DANDA, SANSKRIT_OCR_CHARACTER_SET)


class TrainingLabelTest(unittest.TestCase):
    """LmdbDataset must hand the model ।। for a ground-truth ॥, not delete it."""

    def _dataset(self, labels):
        import io

        import lmdb
        from PIL import Image

        from recognition.dataset import LmdbDataset
        from recognition.ocr_defaults import SANSKRIT_OCR_CHARACTER_SET

        root = Path(self.tmp.name) / "lmdb"
        root.mkdir()
        env = lmdb.open(str(root), map_size=1 << 24)
        with env.begin(write=True) as txn:
            for index, label in enumerate(labels, start=1):
                buf = io.BytesIO()
                Image.new("L", (32, 16), 255).save(buf, format="PNG")
                txn.put(b"image-%09d" % index, buf.getvalue())
                txn.put(b"label-%09d" % index, label.encode("utf-8"))
            txn.put(b"num-samples", str(len(labels)).encode())
        env.close()
        opt = SimpleNamespace(
            character=SANSKRIT_OCR_CHARACTER_SET,
            data_filtering_off=False,
            batch_max_length=200,
            sensitive=False,
            rgb=False,
            imgW=32,
            imgH=16,
        )
        return LmdbDataset(str(root), opt)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_double_danda_label_survives_filtering_and_loading(self):
        dataset = self._dataset(["क॥ख", "ग।।घ"])
        self.assertEqual(len(dataset), 2)  # neither line filtered out as out-of-alphabet
        self.assertEqual(dataset[0][1], "क।।ख")
        self.assertEqual(dataset[1][1], "ग।।घ")


class LanguageModelTextTest(unittest.TestCase):
    def test_decoder_language_model_counts_dandas_not_double_dandas(self):
        from recognition.ctc_lm_decoder import CtcCharLmDecoder

        classes = ["[blank]", "क", DANDA]
        decoder = CtcCharLmDecoder(classes, ["क॥क"])
        seen = set()
        for following in decoder.lm.counts.values():
            seen.update(following)
        self.assertIn(DANDA, seen)
        self.assertNotIn(DOUBLE_DANDA, seen)

    def test_decoder_output_is_in_model_alphabet(self):
        # Greedy-equivalent path: a clear "क।।" sequence decodes to two dandas; the
        # inference functions (not the decoder) map it to ॥.
        from recognition.ctc_lm_decoder import CtcCharLmDecoder

        classes = ["[blank]", "क", DANDA]
        decoder = CtcCharLmDecoder(classes, ["क॥"])
        frames = [1, 0, 2, 0, 2]  # क, blank, ।, blank, ।
        logp = np.full((len(frames), len(classes)), -20.0)
        for row, cls in enumerate(frames):
            logp[row, cls] = 0.0
        self.assertEqual(decoder(logp), "क।।")
        self.assertEqual(from_model_alphabet(decoder(logp)), "क॥")


class InferenceMappingTest(unittest.TestCase):
    def test_shared_inference_maps_predictions(self):
        import inspect

        from recognition import ocr_defaults, recognize_manuscript_text_v2_pretrained

        for module, function in (
            (ocr_defaults, ocr_defaults.run_line_image_inference_from_loaded_model),
            (recognize_manuscript_text_v2_pretrained, recognize_manuscript_text_v2_pretrained.process_page_xml),
        ):
            source = inspect.getsource(function)
            self.assertIn("from_model_alphabet(text) for text in preds_str", source, module.__name__)


class SavePayloadTest(unittest.TestCase):
    def test_save_payload_pairs_dandas_and_keeps_everything_else(self):
        import importlib.util

        source = (APP_ROOT / "app.py").read_text(encoding="utf-8")
        start = source.index("def _pair_dandas_in_text_content(")
        end = source.index("\ndef ", start + 1)
        namespace = {}
        exec(compile(source[start:end], "app.py", "exec"), namespace)  # the helper alone; app.py imports the GUI stack
        helper = namespace["_pair_dandas_in_text_content"]
        payload = {"0": "क।।ख  ग", "1": None, "2": 7, "3": "।"}
        self.assertEqual(helper(payload), {"0": "क॥ख  ग", "1": None, "2": 7, "3": "।"})
        self.assertIsNone(helper(None))
        self.assertIn("text_content = _pair_dandas_in_text_content(data.get('textContent'))", source)
        self.assertIsNotNone(importlib.util.find_spec("recognition.text_alphabet"))


if __name__ == "__main__":
    unittest.main()

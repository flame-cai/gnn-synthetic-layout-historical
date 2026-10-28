"""Figure 3's axis: broken only when the best-VLM level is far above every recipe curve.

With Claude as the best VLM (Page CER 0.218 against recipe curves of 0.05-0.11) the
broken axis kept the recipes' gap legible. With Gemini (Page CER 0.116, TextEdit 0.054)
the level lies inside the curves' range, and a strip above the panel would have shown it
above recipes that are better than it.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import oct2026_outputs as outputs  # noqa: E402

MS = "dvadasha_mahavakyartha_vicara"


def lookups(curves: dict[str, list[float]], vlm: dict[str, float]):
    """One recipe bundle's lookup: the joint curve per metric over EXTENDED_DEPTHS, plus the VLM."""
    lookup = {}
    for metric, values in curves.items():
        for depth, value in zip(outputs.EXTENDED_DEPTHS, values):
            lookup[(MS, "joint", depth, metric)] = {"value": value}
        lookup[(MS, "gemini_e2e", None, metric)] = {"value": vlm[metric]}
    return [("improved_recipe_6", "Improved recipe 6", lookup)]


CURVES = {
    "micro_page_cer": [0.108, 0.080, 0.077, 0.074, 0.069, 0.060, 0.053, 0.049],
    "textedit_all_page_avg": [0.092, 0.070, 0.067, 0.064, 0.059, 0.052, 0.045, 0.043],
}


class Figure3AxisTests(unittest.TestCase):
    def test_a_vlm_far_above_every_panel_breaks_the_axis(self):
        far = {"micro_page_cer": 0.218, "textedit_all_page_avg": 0.157}
        self.assertTrue(outputs._vlm_far_above_curves(lookups(CURVES, far), MS, "gemini_e2e"))

    def test_a_vlm_inside_the_curves_range_is_drawn_in_the_panel(self):
        near = {"micro_page_cer": 0.116, "textedit_all_page_avg": 0.054}
        self.assertFalse(outputs._vlm_far_above_curves(lookups(CURVES, near), MS, "gemini_e2e"))

    def test_one_panel_near_is_enough_to_keep_the_axis_whole(self):
        mixed = {"micro_page_cer": 0.218, "textedit_all_page_avg": 0.054}
        self.assertFalse(outputs._vlm_far_above_curves(lookups(CURVES, mixed), MS, "gemini_e2e"))

    def test_no_vlm_no_break(self):
        self.assertFalse(outputs._vlm_far_above_curves(lookups(CURVES, {m: 0.5 for m in CURVES}), MS, None))

    def test_the_zoom_snaps_to_hundredths_and_covers_every_value(self):
        low, high, ticks = outputs._zoom_range(CURVES["micro_page_cer"] + [0.116])
        self.assertEqual((round(low, 2), round(high, 2)), (0.04, 0.13))
        self.assertEqual(ticks, [0.04, 0.06, 0.08, 0.1, 0.12])


if __name__ == "__main__":
    unittest.main()

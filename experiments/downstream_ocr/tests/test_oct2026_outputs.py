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


def series(lookup, ms, name, depths, values):
    for depth, value in zip(depths, values):
        lookup[(ms, name, depth, "micro_page_cer")] = {"value": value}


class Figure4FindingsTests(unittest.TestCase):
    """Figure 4's caption reads the figure from the bundle, so a claim the numbers do not
    support (a hard layout that never reaches the VLM on predicted layout) is said as such."""

    def test_the_untuned_system_does_not_count_as_reaching_a_level(self):
        points = [{"value": v} for v in (0.10, 0.30, 0.20, 0.15)]
        self.assertEqual(outputs._first_depth_at_or_below(points, (0, 1, 2, 3), 0.2), 2)
        self.assertIsNone(outputs._first_depth_at_or_below(points, (0, 1, 2, 3), 0.12))

    def test_the_caption_names_where_predicted_layout_reaches_the_vlm_and_where_it_does_not(self):
        depths = (0, 1, 2, 3)
        lookup_a, best = {}, {}
        for ms, joint, perfect, level in (("dense_layout", (0.34, 0.29, 0.24, 0.21), (0.25, 0.20, 0.17, 0.15), 0.247),
                                          ("circular_layout", (0.52, 0.48, 0.46, 0.442), (0.40, 0.337, 0.32, 0.29), 0.341)):
            series(lookup_a, ms, "joint", depths, joint)
            series(lookup_a, ms, "gt_layout", depths, perfect)
            lookup_a[(ms, "gemini_e2e", None, "micro_page_cer")] = {"value": level}
            best[ms] = {"chosen": "gemini_e2e"}
        lookup_b = {}
        series(lookup_b, MS, "joint", outputs.EXTENDED_DEPTHS, CURVES["micro_page_cer"])
        series(lookup_b, MS, "gt_layout", outputs.EXTENDED_DEPTHS, [v - 0.001 for v in CURVES["micro_page_cer"]])
        lookup_b[(MS, "gemini_e2e", None, "micro_page_cer")] = {"value": 0.064}
        text = outputs._figure4_findings(lookup_a, best, ("dense_layout", "circular_layout"),
                                         lookup_b, {MS: {"chosen": "gemini_e2e"}}, "micro_page_cer")
        self.assertIn("Page CER on \\texttt{Dense Layout} (from 2 pages);", text)
        self.assertIn("on \\texttt{Circular Layout} it stays above Gemini (0.442 against 0.341 at 3 pages), "
                      "and only the human-corrected layout reaches it (from 1 page).", text)
        self.assertIn("reaches Gemini's Page CER by 8 pages (0.069 at 4 pages and 0.060 at 8, against 0.064)", text)
        self.assertIn("at most 0.001 apart from 1 page on", text)


class Figure4InsetTests(unittest.TestCase):
    def test_raising_the_top_by_one_step_raises_it_by_one_step(self):
        # (0.59 + 0.01) / 0.05 is 12.000000000000002 in floating point: 0.65 before the fix
        self.assertAlmostEqual(outputs.axis_range([0.1146, 0.55 + 0.04])[1], 0.60)

    def test_an_inset_takes_the_first_corner_nothing_reaches(self):
        depths = (0, 1, 2, 3)
        lookup = {}
        series(lookup, "circular_layout", "joint", depths, (0.52, 0.48, 0.46, 0.44))
        series(lookup, "circular_layout", "gt_layout", depths, (0.40, 0.34, 0.32, 0.29))
        lookup[("circular_layout", "gemini_e2e", None, "micro_page_cer")] = {"value": 0.341}
        best = {"circular_layout": {"chosen": "gemini_e2e"}}
        label = outputs.panel_plots(lookup, best, "circular_layout", "micro_page_cer", depths,
                                    intervals=False, xmin=-0.2, xmax=3.2, gutter=3.2)[2]
        corner = lambda size, ymax: outputs._inset_corner(
            lookup, best, "circular_layout", "micro_page_cer", depths, label, 2, size,
            xmin=-0.2, xmax=3.2, ymin=0.1, ymax=ymax, panel_cm=(2.8, 3.3), label_side="right")
        self.assertEqual(corner((1.0, 1.33), 0.55), "south west")  # the top right is on the curve
        self.assertEqual(corner((1.0, 1.33), 0.80), "north east")  # room above it: the preferred corner
        self.assertIsNone(corner((2.8, 3.3), 0.55))  # as big as the panel: no corner is free

    def test_an_inset_overhangs_sideways_and_up_but_not_over_tick_labels(self):
        self.assertEqual(outputs._inset_overhang("north east", 0), (0.2, 0.1))
        self.assertEqual(outputs._inset_overhang("south west", 2), (-0.2, 0.0))
        self.assertEqual(outputs._inset_overhang("south west", 0), (0.0, 0.0))  # the y tick labels


if __name__ == "__main__":
    unittest.main()

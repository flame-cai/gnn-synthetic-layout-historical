"""Unit tests for the Experiment D options of `src/craft_finetuning/` (2026-11-19).

* `targets.TargetConfig.box_mode = "replace"`: a drawn box is authoritative.
* `fusion.FusionConfig` `add_min_frac`, `add_base_max`, `zone_tau`.

Every option is off by default, so production (`craft_recipe_3`) is unchanged. The
synthetic page reproduces the toy manuscript's failure: three characters at a 17 px
pitch, each drawn by CRAFT as two lobes 6-7 px apart, so the app's 20 px peak window
keeps two peaks for three characters. CPU only. Run from app/:

    python -m unittest tests.test_craft_experiment_d_unit -v
"""
from __future__ import annotations

import dataclasses
import unittest

import numpy as np

from tests.craft_test_support import make_temp_dir  # noqa: F401  (also puts src/ on sys.path)
from tests.test_craft_fusion_unit import blob_map, make_page, xy_set

from craft_finetuning import recipes
from craft_finetuning.detection import peaks_from_score
from craft_finetuning.fusion import FusionConfig, fuse_scores, fuse_with_config
from craft_finetuning.targets import TargetConfig, build_page_target

MIN_DISTANCE = 20
SHAPE = (100, 120)
# Two lobes per character (CRAFT's pattern on these glyphs), characters centred at 43.5, 58, 72.
LOBES = [(40, 50, 0.84), (47, 50, 0.87), (55, 50, 0.88), (61, 50, 0.81), (69, 50, 0.84), (75, 50, 0.85)]
BOXES = {"g1": (33.0, 42.0, 50.0, 58.0), "g2": (50.0, 41.0, 66.0, 59.0)}  # x0, y0, x1, y1


def centre(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def near(points, xy, tol=1.5) -> bool:
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    return bool(len(points)) and float(np.min(np.hypot(points[:, 0] - xy[0], points[:, 1] - xy[1]))) <= tol


class ToyPatternMixin:
    def setUp(self):
        self.teacher = blob_map(SHAPE, LOBES, sigma=2.2)
        self.raw = peaks_from_score(self.teacher, MIN_DISTANCE)[:, :2]
        # precondition: the base keeps 2 peaks (55 and 75) for 3 characters
        self.assertEqual(xy_set(self.raw), {(55, 50), (75, 50)})

    def toy_page(self, boxes=True):
        """The user deletes the peak at 55 and draws boxes around characters 1 and 2."""
        deleted = [int(np.flatnonzero(np.round(self.raw[:, 0]) == 55)[0])]
        added = [centre(BOXES["g1"]), centre(BOXES["g2"])]
        page = make_page(self.raw, deleted, added, shape=SHAPE)
        node_box = np.full((len(page.nodes_xy), 4), np.nan)
        if boxes:
            node_box[-2], node_box[-1] = BOXES["g1"], BOXES["g2"]
        return dataclasses.replace(page, node_box=node_box)


class BoxReplaceTargetTests(ToyPatternMixin, unittest.TestCase):
    def test_production_targets_keep_the_base_peaks(self):
        # The diagnosis: under craft_recipe_3 the box next to the deleted peak re-centres the same
        # blob (deleted peak ignored, box capped below it) and the pasted box of character 1 loses
        # its peak window to the teacher's lobe at 47, so the target's peaks are the base's.
        out = build_page_target(self.toy_page(), self.teacher, recipes.recipe_config("craft_recipe_3").target)
        self.assertEqual(out.counts["box_recentred"], 1)
        self.assertEqual(xy_set(peaks_from_score(out.target, MIN_DISTANCE)), {(55, 50), (75, 50)})

    def test_boxes_become_the_targets_peaks(self):
        cfg = dataclasses.replace(recipes.recipe_config("craft_recipe_3").target, box_mode="replace")
        out = build_page_target(self.toy_page(), self.teacher, cfg)
        peaks = peaks_from_score(out.target, MIN_DISTANCE)[:, :2]
        self.assertEqual(len(peaks), 3)
        for xy in (centre(BOXES["g1"]), centre(BOXES["g2"]), (75.0, 50.0)):
            self.assertTrue(near(peaks, xy), (xy, peaks.tolist()))
        self.assertEqual((out.counts["box_replaced"], out.counts["box_redetected"], out.counts["moved"]), (2, 1, 0))
        # inside a box the target is the box Gaussian: the teacher's lobe at 47 is gone
        self.assertLess(float(out.target[50, 47]), float(self.teacher[50, 47]) - 0.2)
        self.assertTrue(out.edit_mask[50, 47])
        # the kept character's peak is untouched and still supervised as kept
        self.assertEqual(float(out.target[50, 75]), float(self.teacher[50, 75]))
        self.assertTrue(out.keep_mask[50, 75])

    def test_a_box_is_gold_even_over_a_kept_peak(self):
        # user, 2026-11-19: a drawn box is a gold label and no rule overrides it. A loose box that
        # also covers the kept peak at 75 replaces that blob too: its centre is the only peak there.
        page = self.toy_page()
        node_box, nodes_xy = page.node_box.copy(), page.nodes_xy.copy()
        node_box[-1] = (50.0, 41.0, 80.0, 59.0)
        nodes_xy[-1] = centre(node_box[-1])  # the GUI puts the node at the box centroid
        page = dataclasses.replace(page, node_box=node_box, nodes_xy=nodes_xy)
        cfg = TargetConfig(box_mode="replace", move_radius_frac=0.5, nms_aware=True)
        out = build_page_target(page, self.teacher, cfg)
        peaks = peaks_from_score(out.target, MIN_DISTANCE)[:, :2]
        self.assertTrue(near(peaks, (65.0, 50.0)), peaks.tolist())
        self.assertFalse(near(peaks, (75.0, 50.0)), peaks.tolist())
        self.assertFalse(out.keep_mask[50, 75])

    def test_a_box_outranks_a_kept_peak_in_its_window_and_is_never_capped(self):
        # a box centred 8 px from the kept peak at 75 (outside the box): the box centre still wins
        page = make_page(self.raw, [int(np.flatnonzero(np.round(self.raw[:, 0]) == 55)[0])], [(83.0, 50.0)], shape=SHAPE)
        node_box = np.full((len(page.nodes_xy), 4), np.nan)
        node_box[-1] = (78.0, 42.0, 88.0, 58.0)
        page = dataclasses.replace(page, node_box=node_box)
        cfg = TargetConfig(box_mode="replace", move_radius_frac=0.5, nms_aware=True)
        out = build_page_target(page, self.teacher, cfg)
        self.assertEqual(out.counts["box_window_conflicts"], 1)
        self.assertTrue(near(peaks_from_score(out.target, MIN_DISTANCE)[:, :2], (83.0, 50.0)))
        self.assertGreater(float(out.target[50, 83]), float(self.teacher[50, 75]))

    def test_boxes_train_even_with_additions_off(self):
        cfg = TargetConfig(box_mode="replace", move_radius_frac=0.5, use_additions=False)
        out = build_page_target(self.toy_page(), self.teacher, cfg)
        self.assertEqual(out.counts["box_replaced"], 2)

    def test_kept_mode_box_makes_every_character_one_blob(self):
        cfg = TargetConfig(box_mode="replace", move_radius_frac=0.5, nms_aware=True, kept_mode="box")
        out = build_page_target(self.toy_page(), self.teacher, cfg)
        self.assertEqual(out.counts["kept_boxed"], 1)
        from scipy.ndimage import maximum_filter

        row = out.target[50]
        local_max = (row == maximum_filter(row, size=3)) & (row > 0.3)
        self.assertEqual(int(local_max[65:84].sum()), 1)  # the kept character: one blob, not two lobes
        self.assertEqual(int(np.argmax(row[65:84])) + 65, 75)  # centred on the kept node
        self.assertEqual(int(((self.teacher[50] == maximum_filter(self.teacher[50], size=3)) & (self.teacher[50] > 0.3))[65:84].sum()), 2)
        with self.assertRaises(ValueError):
            build_page_target(self.toy_page(), self.teacher, TargetConfig(kept_mode="box"))  # needs box_mode

    def test_box_deleted_ignore_lets_only_the_box_train(self):
        # user, 2026-11-19: on a move onto a drawn box the deleted node contributes nothing
        residual = build_page_target(self.toy_page(), self.teacher, TargetConfig(box_mode="replace", move_radius_frac=0.5))
        ignore = build_page_target(self.toy_page(), self.teacher,
                                   TargetConfig(box_mode="replace", move_radius_frac=0.5, box_deleted="ignore"))
        self.assertEqual(ignore.counts["box_deleted_ignored"], 1)
        self.assertEqual(ignore.counts["box_replaced"], 2)
        # no negative anywhere: outside the boxes nothing is lowered (the box Gaussians' tails only raise)
        boxes = np.zeros(SHAPE, dtype=bool)
        for x0, y0, x1, y1 in BOXES.values():
            boxes[int(np.ceil(y0)):int(np.floor(y1)) + 1, int(np.ceil(x0)):int(np.floor(x1)) + 1] = True
        self.assertTrue(np.all(ignore.target[~boxes] >= np.clip(self.teacher, 0, 1)[~boxes] - 1e-6))
        self.assertEqual((residual.counts["suppressed"], ignore.counts["suppressed"]), (1, 0))
        self.assertTrue((residual.target == 0).sum() >= (ignore.target == 0).sum())
        self.assertFalse(ignore.keep_mask[50, 55])  # and the deleted peak is not reinforced as kept
        for xy in (centre(BOXES["g1"]), centre(BOXES["g2"]), (75.0, 50.0)):  # the boxes still become peaks
            self.assertTrue(near(peaks_from_score(ignore.target, MIN_DISTANCE)[:, :2], xy))
        # a deleted peak just outside the box but within the move radius is ignored too
        page = self.toy_page()
        node_box = page.node_box.copy()
        node_box[-1] = (56.5, 41.0, 66.0, 59.0)  # excludes the deleted peak at 55 (3 px from the node at 61.25)
        nodes_xy = page.nodes_xy.copy()
        nodes_xy[-1] = centre(node_box[-1])
        page = dataclasses.replace(page, node_box=node_box, nodes_xy=nodes_xy)
        out = build_page_target(page, self.teacher, TargetConfig(box_mode="replace", move_radius_frac=0.5, box_deleted="ignore"))
        self.assertEqual(out.counts["box_deleted_ignored"], 1)
        with self.assertRaises(ValueError):
            build_page_target(page, self.teacher, TargetConfig(box_deleted="ignore"))  # needs box_mode

    def test_clicked_additions_still_pair_as_moves(self):
        cfg = TargetConfig(box_mode="replace", move_radius_frac=0.5)
        out = build_page_target(self.toy_page(boxes=False), self.teacher, cfg)
        self.assertEqual(out.counts["moved"], 1)
        self.assertNotIn("box_replaced", out.counts)

    def test_off_by_default_and_in_the_production_recipes(self):
        self.assertEqual((TargetConfig().box_mode, TargetConfig().kept_mode), ("", ""))
        for name in recipes.CRAFT_RECIPE_REVISIONS:
            if name.startswith("expd_") or name == "craft_recipe_4":  # research candidates; the gold-box recipe
                continue
            self.assertEqual(recipes.recipe_config(name).target.box_mode, "", name)
            self.assertEqual(recipes.recipe_config(name).target.kept_mode, "", name)
        with self.assertRaises(ValueError):
            build_page_target(self.toy_page(), self.teacher, TargetConfig(box_mode="paste"))


class FusionOptionTests(ToyPatternMixin, unittest.TestCase):
    def editor_map(self):
        """An editor that learned the boxes: one Gaussian per character, character 3 unchanged."""
        return blob_map(SHAPE, [(*centre(BOXES["g1"]), 0.85), (*centre(BOXES["g2"]), 0.85)], sigma=3.5) + blob_map(
            SHAPE, LOBES[4:], sigma=2.2
        )

    def test_defaults_are_the_anchored_rules(self):
        rng = np.random.default_rng(1)
        s0 = self.teacher + (0.03 * rng.random(SHAPE)).astype(np.float32)
        sk = self.editor_map()
        explicit = fuse_scores(s0, sk, MIN_DISTANCE, add_min_frac=1.0, add_base_max=0.4, zone_tau=0.0)
        default = fuse_scores(s0, sk, MIN_DISTANCE)
        np.testing.assert_array_equal(explicit[0], default[0])
        np.testing.assert_array_equal(explicit[1], default[1])
        self.assertEqual(explicit[2], default[2])
        self.assertNotIn("zone_px", default[2])
        self.assertEqual(FusionConfig.from_dict({"enabled": True}), FusionConfig(enabled=True))  # old sidecars

    def test_anchored_rules_cannot_add_the_missed_character(self):
        _, points, stats = fuse_scores(self.teacher, self.editor_map(), MIN_DISTANCE)
        self.assertEqual(xy_set(points), {(55, 50), (75, 50)})
        self.assertEqual((stats["deleted"], stats["added"]), (0, 0))

    def test_half_window_additions_without_the_base_veto(self):
        _, points, stats = fuse_scores(self.teacher, self.editor_map(), MIN_DISTANCE, add_min_frac=0.5, add_base_max=1.0)
        self.assertEqual(stats["added"], 1)  # character 1, 14 px from the base peak at 55
        self.assertEqual(len(points), 3)
        self.assertTrue(near(points[:, :2], centre(BOXES["g1"])))
        # either change alone is not enough here
        for kwargs in ({"add_min_frac": 0.5}, {"add_base_max": 1.0}):
            self.assertEqual(fuse_scores(self.teacher, self.editor_map(), MIN_DISTANCE, **kwargs)[2]["added"], 0)

    def test_zones_take_the_editors_peaks_and_map_where_it_changed(self):
        s0, sk = self.teacher, self.editor_map()
        fused, points, stats = fuse_scores(s0, sk, MIN_DISTANCE, zone_tau=0.2)
        self.assertEqual(len(points), 3)
        for xy in (centre(BOXES["g1"]), centre(BOXES["g2"]), (75.0, 50.0)):
            self.assertTrue(near(points[:, :2], xy), (xy, points.tolist()))
        self.assertEqual((stats["zone_base_replaced"], stats["zone_added"]), (1, 2))
        self.assertEqual(float(fused[50, 41]), float(sk[50, 41]))  # in the zone: the editor's map
        self.assertEqual(float(fused[10, 110]), float(s0[10, 110]))  # outside: the base map
        same, same_points, same_stats = fuse_scores(s0, s0.copy(), MIN_DISTANCE, zone_tau=0.2)
        np.testing.assert_array_equal(same, s0)  # self-fusion is still the identity
        np.testing.assert_array_equal(same_points, peaks_from_score(s0, MIN_DISTANCE))
        self.assertEqual((same_stats["zone_px"], same_stats["deleted"], same_stats["added"]), (0, 0, 0))

    def test_valley_rule_adds_a_separate_blob_and_vetoes_a_shoulder(self):
        # the editor that learned the boxes: a deep valley between glyph 1 and the base peak at 55
        kwargs = dict(add_min_frac=0.5, add_base_max=1.0)
        _, points, stats = fuse_scores(self.teacher, self.editor_map(), MIN_DISTANCE, add_valley_max=0.3, **kwargs)
        self.assertEqual((stats["added"], stats["add_valley_vetoed"]), (1, 0))
        self.assertTrue(near(points[:, :2], centre(BOXES["g1"])))
        # a drifted editor: the base blob at 55 grows a second maximum 12 px away on its own shoulder
        drift = self.teacher + blob_map(SHAPE, [(43, 50, 0.35)], sigma=5.0)
        _, points_d, stats_d = fuse_scores(self.teacher, drift, MIN_DISTANCE, add_valley_max=0.3, **kwargs)
        _, points_n, stats_n = fuse_scores(self.teacher, drift, MIN_DISTANCE, **kwargs)
        self.assertGreaterEqual(stats_n["added"], 1)  # without the valley test the shoulder is added
        self.assertEqual(stats_d["added"], 0)
        self.assertEqual(stats_d["add_valley_vetoed"], stats_n["added"])
        # 1.0 (the default) never vetoes
        same = fuse_scores(self.teacher, drift, MIN_DISTANCE, add_valley_max=1.0, **kwargs)
        np.testing.assert_array_equal(same[1], points_n)

    def test_box_gate_keeps_point_annotated_lineages_on_the_anchored_rules(self):
        from craft_finetuning.fusion import gated
        from craft_finetuning.targets import pages_have_boxes

        config = recipes.fusion_config("expd_gold_min")
        self.assertTrue(config.zone_needs_boxes)
        self.assertEqual(gated(config, False), recipes.fusion_config("craft_recipe_3").__class__(
            **{**recipes.fusion_config("craft_recipe_3").to_dict(), "zone_needs_boxes": True}))
        self.assertEqual(gated(config, True).zone_tau, 0.5)
        anchored = fuse_with_config(self.teacher, self.editor_map(), MIN_DISTANCE, recipes.fusion_config("craft_recipe_3"))
        closed = fuse_with_config(self.teacher, self.editor_map(), MIN_DISTANCE, gated(config, False))
        np.testing.assert_array_equal(anchored[0], closed[0])  # gate closed: exactly production's detection
        np.testing.assert_array_equal(anchored[1], closed[1])
        opened = fuse_with_config(self.teacher, self.editor_map(), MIN_DISTANCE, gated(config, True))
        self.assertEqual(len(opened[1]), 3)
        self.assertTrue(pages_have_boxes([self.toy_page()]))
        self.assertFalse(pages_have_boxes([self.toy_page(boxes=False)]))

    def test_gold_min_targets_equal_production_on_point_annotated_pages(self):
        page = self.toy_page(boxes=False)  # clicks only: what dense_layout has
        prod = build_page_target(page, self.teacher, recipes.recipe_config("craft_recipe_3").target)
        gold = build_page_target(page, self.teacher, recipes.recipe_config("expd_gold_min").target)
        np.testing.assert_array_equal(prod.target, gold.target)
        np.testing.assert_array_equal(prod.edit_mask, gold.edit_mask)
        np.testing.assert_array_equal(prod.keep_mask, gold.keep_mask)

    def test_config_passes_the_options_and_validates_them(self):
        config = FusionConfig(enabled=True, geometry=False, add_min_frac=0.5, add_base_max=1.0, zone_tau=0.2)
        self.assertEqual(FusionConfig.from_dict(config.to_dict()), config)
        direct = fuse_scores(self.teacher, self.editor_map(), MIN_DISTANCE, add_min_frac=0.5, add_base_max=1.0, zone_tau=0.2)
        via = fuse_with_config(self.teacher, self.editor_map(), MIN_DISTANCE, config)
        np.testing.assert_array_equal(direct[1], via[1])
        for bad in ({"add_min_frac": 0.0}, {"add_base_max": 1.5}, {"zone_tau": -0.1}):
            with self.assertRaises(ValueError):
                FusionConfig(**bad)
        for name in recipes.CRAFT_RECIPE_FUSION:  # no production recipe uses the options
            if name.startswith("expd_"):
                continue
            fusion = recipes.fusion_config(name)
            self.assertEqual((fusion.add_min_frac, fusion.add_base_max, fusion.zone_tau, fusion.add_valley_max),
                             (1.0, 0.4, 0.0, 1.0), name)
        self.assertEqual(recipes.RUNTIME_CRAFT_RECIPE, "craft_recipe_4")  # the GUI's recipe since 2026-11-19

    def test_runtime_recipe_on_the_toy_and_on_point_annotated_pages(self):
        # craft_recipe_4 (the GUI's recipe since 2026-11-19): gold-box targets, no fusion
        cfg = recipes.recipe_config(recipes.RUNTIME_CRAFT_RECIPE).target
        self.assertFalse(recipes.fusion_config(recipes.RUNTIME_CRAFT_RECIPE).enabled)
        out = build_page_target(self.toy_page(), self.teacher, cfg)  # drawn boxes become the target's peaks
        peaks = peaks_from_score(out.target, MIN_DISTANCE)[:, :2]
        self.assertEqual(len(peaks), 3)
        for xy in (centre(BOXES["g1"]), centre(BOXES["g2"]), (75.0, 50.0)):
            self.assertTrue(near(peaks, xy), (xy, peaks.tolist()))
        self.assertEqual(out.counts["box_deleted_ignored"], 1)
        page = self.toy_page(boxes=False)  # clicks only: the targets equal craft_recipe_3's
        prod = build_page_target(page, self.teacher, recipes.recipe_config("craft_recipe_3").target)
        new = build_page_target(page, self.teacher, cfg)
        np.testing.assert_array_equal(prod.target, new.target)
        np.testing.assert_array_equal(prod.edit_mask, new.edit_mask)


if __name__ == "__main__":
    unittest.main()

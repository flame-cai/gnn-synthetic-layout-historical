"""Unit tests for the iteration-6 CRAFT code ported to `src/craft_finetuning/`.

Anchored detection (`fusion.py`), layout geometry (`geometry.py`), moves and
geometry-aware edit selection (`targets.py`), editor phase averaging
(`detection.region_score(tta_shift)`), the provisional `craft_recipe_2`, and the
equivariance augmentation's default (off) leaving training unchanged. CPU only,
synthetic maps and a tiny stand-in for CRAFT. Run from app/:

    python -m unittest tests.test_craft_fusion_unit -v
"""
from __future__ import annotations

import copy
import dataclasses
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from PIL import Image

from tests.craft_test_support import make_temp_dir  # noqa: F401  (also puts src/ on sys.path)

from craft_finetuning import recipes
from craft_finetuning import train as craft_train
from craft_finetuning.detection import _region_score_single, peaks_from_score, region_score
from craft_finetuning.fusion import FusionConfig, fuse_scores, fuse_with_config
from craft_finetuning.geometry import layout_geometry
from craft_finetuning.pages import PageAnnotation
from craft_finetuning.targets import TargetConfig, _geometry_select, build_page_target, resolve_moves

MIN_DISTANCE = 20


def blob_map(shape, peaks, sigma=3.0):
    """Sum of Gaussian blobs; ``peaks`` is a list of (x, y, height)."""
    rows, cols = np.mgrid[0 : shape[0], 0 : shape[1]]
    score = np.zeros(shape, dtype=np.float32)
    for x, y, height in peaks:
        score += (height * np.exp(-((cols - x) ** 2 + (rows - y) ** 2) / (2 * sigma**2))).astype(np.float32)
    return score


def xy_set(points) -> set:
    return {(int(round(x)), int(round(y))) for x, y in np.asarray(points)[:, :2]}


class _TinyCraft(torch.nn.Module):
    """Stand-in with CRAFT's interface: (B, 3, H, W) -> (B, H // 2, W // 2, 2),
    and the submodules `train._set_trainable` reaches for. Exactly equivariant
    to even shifts (2x2 average pooling, then 1x1 convolutions)."""

    def __init__(self):
        super().__init__()
        self.basenet = torch.nn.Module()
        self.basenet.slice4 = torch.nn.Conv2d(3, 4, 1)
        self.basenet.slice5 = torch.nn.Conv2d(4, 4, 1)
        for name in ("upconv1", "upconv2", "upconv3", "upconv4"):
            setattr(self, name, torch.nn.Identity())
        self.conv_cls = torch.nn.Conv2d(4, 2, 1)

    def forward(self, x):
        h = torch.nn.functional.avg_pool2d(x, 2)
        h = torch.relu(self.basenet.slice5(torch.relu(self.basenet.slice4(h))))
        return torch.sigmoid(self.conv_cls(h)).permute(0, 2, 3, 1)


def tiny_model() -> _TinyCraft:
    with torch.random.fork_rng():
        torch.manual_seed(0)
        return _TinyCraft().eval()


def make_page(raw_xy, deleted_raw, added_xy, *, node_line=None, min_distance=MIN_DISTANCE, image_path="none.jpg", shape=(160, 320)):
    """A PageAnnotation: raw peaks, the indices the user deleted, and added nodes
    (kept raw peaks come first among the corrected nodes)."""
    raw_xy = np.asarray(raw_xy, dtype=float).reshape(-1, 2)
    deleted = np.zeros(len(raw_xy), dtype=bool)
    deleted[list(deleted_raw)] = True
    kept = np.flatnonzero(~deleted)
    added_xy = np.asarray(added_xy, dtype=float).reshape(-1, 2)
    nodes_xy = np.concatenate([raw_xy[kept], added_xy], axis=0)
    n_nodes = len(nodes_xy)
    raw_to_node = np.full(len(raw_xy), -1)
    raw_to_node[kept] = np.arange(len(kept))
    node_to_raw = np.concatenate([kept, np.full(len(added_xy), -1)]).astype(int)
    node_added = np.concatenate([np.zeros(len(kept), bool), np.ones(len(added_xy), bool)])
    return PageAnnotation(
        manuscript="ms",
        page_id="p",
        image_path=Path(image_path),
        heatmap_shape=shape,
        min_distance=min_distance,
        raw_xy=raw_xy,
        raw_radius=np.full(len(raw_xy), 2.0),
        raw_deleted=deleted,
        raw_to_node=raw_to_node,
        nodes_xy=nodes_xy,
        node_added=node_added,
        node_to_raw=node_to_raw,
        node_line=np.asarray(node_line if node_line is not None else np.zeros(n_nodes), dtype=int),
        edges=np.zeros((0, 2), dtype=int),
    )


# ---------------------------------------------------------------------------
# anchored detection
# ---------------------------------------------------------------------------

LINE = [(x, 50) for x in (30, 50, 70, 90, 110, 130)]  # pitch 20
SHAPE = (160, 200)


class FusionTests(unittest.TestCase):
    def test_self_fusion_returns_the_base_map_and_its_peaks(self):
        rng = np.random.default_rng(0)
        s0 = blob_map(SHAPE, [(x, y, 1.0) for x, y in LINE] + [(70, 120, 0.8)])
        s0 += (0.02 * rng.random(SHAPE)).astype(np.float32)
        for geometry in (None, {"pitch": 20.0}):
            fused, points, stats = fuse_scores(s0, s0.copy(), MIN_DISTANCE, geometry=geometry)
            self.assertEqual(fused.dtype, np.float32)
            np.testing.assert_array_equal(fused, s0)
            np.testing.assert_array_equal(points, peaks_from_score(s0, MIN_DISTANCE))
            self.assertEqual((stats["deleted"], stats["added"], stats["delete_vetoed_on_text"]), (0, 0, 0))

    def _suppressed(self):
        """Base: a line plus an isolated blob; the editor suppresses the isolated
        blob and one blob inside the line."""
        s0 = blob_map(SHAPE, [(x, y, 1.0) for x, y in LINE] + [(70, 120, 1.0)])
        sk = blob_map(SHAPE, [(x, y, 0.1 if x == 70 else 1.0) for x, y in LINE] + [(70, 120, 0.1)])
        return s0, sk

    def test_isolated_suppressed_peak_is_deleted_and_in_line_one_vetoed_with_geometry(self):
        s0, sk = self._suppressed()
        _, points, stats = fuse_scores(s0, sk, MIN_DISTANCE)
        self.assertEqual(xy_set(points), set(LINE) - {(70, 50)})
        self.assertEqual((stats["deleted"], stats["delete_vetoed_on_text"]), (2, 0))

        _, points, stats = fuse_scores(s0, sk, MIN_DISTANCE, geometry={"pitch": 20.0})
        self.assertEqual(xy_set(points), set(LINE))  # (70, 120) deleted, (70, 50) kept
        self.assertEqual((stats["deleted"], stats["delete_vetoed_on_text"], stats["added"]), (1, 1, 0))

        # del_pitch <= 0 keeps the deletion rule geometry-free.
        _, _, stats = fuse_scores(s0, sk, MIN_DISTANCE, geometry={"pitch": 20.0}, del_pitch=0)
        self.assertEqual(stats["deleted"], 2)

    def _missed_character(self):
        line = [(x, 50, 1.0) for x in (30, 50, 70, 90)]
        s0 = blob_map(SHAPE, line)
        sk = blob_map(SHAPE, line + [(106, 50, 1.0)])  # 16 px past the line end
        return s0, sk

    def test_missed_character_past_the_line_end_is_added_only_with_geometry(self):
        s0, sk = self._missed_character()
        _, points, stats = fuse_scores(s0, sk, MIN_DISTANCE)  # needs min_distance = 20 px
        self.assertEqual(stats["added"], 0)
        self.assertNotIn((106, 50), xy_set(points))
        _, points, stats = fuse_scores(s0, sk, MIN_DISTANCE, geometry={"pitch": 20.0}, add_pitch=0.6)  # 12 px
        self.assertEqual(stats["added"], 1)
        self.assertIn((106, 50), xy_set(points))
        self.assertEqual(len(points), 5)

    def test_map_modes(self):
        s0, sk = self._suppressed()
        fused, points, _ = fuse_scores(s0, sk, MIN_DISTANCE, map_mode="orig")
        self.assertAlmostEqual(float(fused[120, 70]), float(min(s0[120, 70], sk[120, 70])))  # deleted basin
        self.assertEqual(float(fused[50, 30]), float(s0[50, 30]))  # untouched blob
        self.assertEqual(float(fused[10, 190]), float(s0[10, 190]))
        k_fused, k_points, _ = fuse_scores(s0, sk, MIN_DISTANCE, map_mode="k")
        np.testing.assert_array_equal(k_fused, sk)
        np.testing.assert_array_equal(k_points, points)  # nodes are fused either way
        # "union" (research, Experiment C search): max(base, editor) everywhere, so a deleted
        # peak's basin keeps the base ink; nodes are fused the same way.
        u_fused, u_points, _ = fuse_scores(s0, sk, MIN_DISTANCE, map_mode="union")
        np.testing.assert_array_equal(u_fused, np.maximum(s0, sk).astype(np.float32))
        self.assertEqual(float(u_fused[120, 70]), float(s0[120, 70]))  # deleted basin keeps the base ink
        np.testing.assert_array_equal(u_points, points)
        same, same_points, same_stats = fuse_scores(s0, s0, MIN_DISTANCE, map_mode="union")
        np.testing.assert_array_equal(same, s0)  # fusing a map with itself is the identity
        self.assertEqual((same_stats["deleted"], same_stats["added"]), (0, 0))

        s0, sk = self._missed_character()
        fused, _, stats = fuse_scores(s0, sk, MIN_DISTANCE, geometry={"pitch": 20.0})
        self.assertEqual(stats["added"], 1)
        self.assertEqual(float(fused[50, 106]), float(max(s0[50, 106], sk[50, 106])))  # added basin
        self.assertEqual(float(fused[50, 30]), float(s0[50, 30]))

        with self.assertRaises(ValueError):
            fuse_scores(s0, sk, MIN_DISTANCE, map_mode="mean")
        with self.assertRaises(ValueError):
            fuse_scores(s0, sk[:-1], MIN_DISTANCE)

    def test_fusion_config(self):
        self.assertFalse(FusionConfig().enabled)
        config = FusionConfig(enabled=True, map_mode="k", editor_tta_shift=8)
        self.assertEqual(FusionConfig.from_dict({**config.to_dict(), "unknown": 1}), config)
        for bad in ({"map_mode": "mean"}, {"editor_tta_shift": 3}, {"editor_tta_shift": -2}):
            with self.assertRaises(ValueError):
                FusionConfig(**bad)
        s0, sk = self._missed_character()
        geometry = {"pitch": 20.0}
        off = fuse_with_config(s0, sk, MIN_DISTANCE, FusionConfig(enabled=True, geometry=False), geometry)
        on = fuse_with_config(s0, sk, MIN_DISTANCE, FusionConfig(enabled=True), geometry)
        self.assertEqual((off[2]["added"], on[2]["added"]), (0, 1))
        # An unusable pitch means the geometry-free rules.
        self.assertEqual(fuse_scores(s0, sk, MIN_DISTANCE, geometry={"pitch": None})[2]["added"], 0)


class RegionScoreTtaTests(unittest.TestCase):
    def test_tta_shift_zero_is_the_plain_single_pass(self):
        model = tiny_model()
        image = (np.random.default_rng(1).random((48, 64, 3)) * 255).astype(np.uint8)
        single = _region_score_single(model, image, "cpu")
        np.testing.assert_array_equal(region_score(model, image, "cpu"), single)
        np.testing.assert_array_equal(region_score(model, image, "cpu", tta_shift=0), single)

    def test_phase_averaging_crops_back_to_the_unshifted_frame(self):
        model = tiny_model()  # exactly equivariant to even shifts: the average equals one pass
        image = (np.random.default_rng(2).random((48, 64, 3)) * 255).astype(np.uint8)
        averaged = region_score(model, image, "cpu", tta_shift=8)
        self.assertEqual(averaged.shape, (24, 32))
        np.testing.assert_allclose(averaged, _region_score_single(model, image, "cpu"), atol=1e-6)
        with self.assertRaises(ValueError):
            region_score(model, image, "cpu", tta_shift=3)


# ---------------------------------------------------------------------------
# layout geometry
# ---------------------------------------------------------------------------


class LayoutGeometryTests(unittest.TestCase):
    def test_pitch_and_line_gap(self):
        xs = np.arange(6) * 20.0
        nodes = np.array([[x, 0.0] for x in xs] + [[x, 40.0] for x in xs])
        page = SimpleNamespace(nodes_xy=nodes, node_line=np.array([0] * 6 + [1] * 6))
        self.assertEqual(layout_geometry([page]), {"pitch": 20.0, "line_gap": 40.0, "n_nodes": 12})

    def test_too_little_text_or_a_single_line(self):
        short = SimpleNamespace(nodes_xy=np.array([[0.0, 0.0], [20.0, 0.0], [40.0, 0.0]]), node_line=np.zeros(3))
        self.assertIsNone(layout_geometry([short]))
        self.assertIsNone(layout_geometry([]))
        one_line = SimpleNamespace(nodes_xy=np.array([[x * 20.0, 0.0] for x in range(12)]), node_line=np.zeros(12))
        geometry = layout_geometry([one_line])
        self.assertEqual((geometry["pitch"], geometry["line_gap"], geometry["n_nodes"]), (20.0, None, 12))
        # Pages pool: two short pages together have enough nodes.
        self.assertEqual(layout_geometry([one_line, one_line])["n_nodes"], 24)


# ---------------------------------------------------------------------------
# training targets: moves and geometry-aware edit selection
# ---------------------------------------------------------------------------


class MovesTests(unittest.TestCase):
    RAW = [(10, 10), (30, 10), (50, 10), (70, 10)]

    def test_a_delete_and_nearby_add_become_one_kept_detection(self):
        page = make_page(self.RAW, [1], [(33, 10), (100, 40)])
        moved, count = resolve_moves(page, 10.0)
        self.assertEqual(count, 1)
        self.assertFalse(moved.raw_deleted.any())
        self.assertEqual(moved.node_added.tolist(), [False, False, False, False, True])
        self.assertEqual(moved.raw_to_node[1], 3)  # (33, 10)
        self.assertEqual(moved.node_to_raw[3], 1)
        self.assertTrue(page.raw_deleted[1])  # the input is not modified
        self.assertEqual(resolve_moves(page, 2.0)[1], 0)
        self.assertIs(resolve_moves(page, 0.0)[0], page)

    def test_pairs_are_one_to_one_nearest_first(self):
        page = make_page(self.RAW, [1], [(33, 10), (28, 10)])
        moved, count = resolve_moves(page, 10.0)
        self.assertEqual(count, 1)
        self.assertEqual(moved.node_to_raw[4], 1)  # (28, 10), 2 px away, wins
        self.assertEqual(moved.node_added.tolist(), [False, False, False, True, False])

    def test_build_page_target_counts(self):
        page = make_page(self.RAW, [1], [(33, 10), (100, 40)], shape=(80, 160))
        teacher = blob_map((80, 160), [(x, y, 0.9) for x, y in self.RAW], sigma=2.5)
        default = build_page_target(page, teacher, TargetConfig())
        self.assertEqual(set(default.counts), {"suppressed", "merged", "split", "pasted"})
        self.assertEqual((default.counts["suppressed"], default.counts["pasted"]), (1, 2))
        moved = build_page_target(page, teacher, TargetConfig(move_radius_frac=0.5))
        self.assertEqual(
            (moved.counts["moved"], moved.counts["suppressed"], moved.counts["pasted"]), (1, 0, 1)
        )
        self.assertEqual(build_page_target(page, teacher, TargetConfig(use_paste=False)).counts["pasted"], 0)

    def test_ink_cover_raises_verified_and_added_nodes_only(self):
        """Ink coverage (Experiment C search, 2026-11-16): ink-fitted Gaussians at kept nodes of
        lines without edits and at added nodes; never inside a deleted peak's basin; the target
        is only raised; everything outside cover and edits is the cover-off target."""
        shape = (80, 200)
        verified = [(20.0 * i, 20.0) for i in range(1, 9)]  # line 0: no edit
        edited = [(20.0 * i, 60.0) for i in range(1, 7)]  # line 1: one raw peak deleted, one node added
        raw = verified + edited
        deleted = [len(verified) + 2]  # (60, 60)
        added = [(150.0, 60.0)]
        lines = [0] * len(verified) + [1] * (len(edited) - 1) + [1]
        page = make_page(raw, deleted, added, node_line=lines, shape=shape)
        page.edges = np.array([[i, i + 1] for i in range(len(page.nodes_xy) - 1) if lines[i] == lines[i + 1]])
        teacher = blob_map(shape, [(x, y, 0.8) for x, y in raw], sigma=2.0)
        image = np.full((shape[0] * 2, shape[1] * 2, 3), 230, np.uint8)
        for x, y in verified + edited + added:  # a character: body plus a "matra" above it
            cx, cy = int(2 * x), int(2 * y)
            image[cy - 6 : cy + 6, cx - 7 : cx + 7] = 20
            image[cy - 16 : cy - 8, cx - 2 : cx + 3] = 20
        off = build_page_target(page, teacher, TargetConfig())
        self.assertIsNone(off.cover_mask)
        with self.assertRaises(ValueError):
            build_page_target(page, teacher, TargetConfig(cover_mode="ink"))  # needs the image
        on = build_page_target(page, teacher, TargetConfig(cover_mode="ink"), image=image)
        np.testing.assert_array_equal(on.edit_mask, off.edit_mask)
        self.assertGreater(on.counts["covered"], len(verified) - 1)
        cover = on.cover_mask
        self.assertTrue(cover.any())
        self.assertFalse((cover & on.edit_mask).any())
        self.assertTrue((on.target >= off.target - 1e-7).all())  # only raised
        untouched = ~cover & ~on.edit_mask
        np.testing.assert_array_equal(on.target[untouched], off.target[untouched])
        # the verified line is covered above its nodes (the matra), the edited line's kept nodes are not
        self.assertTrue(cover[10:20, 15:165].any())
        self.assertFalse(cover[50:70, 10:110].any())
        # the deleted peak's suppressed basin stays 0
        self.assertEqual(float(on.target[60, 60]), 0.0)
        # "all" also covers the kept nodes of the edited line
        every = build_page_target(page, teacher, TargetConfig(cover_mode="ink", cover_scope="all"), image=image)
        self.assertTrue(every.cover_mask[50:70, 10:110].any())

    def test_ink_mask_on_textured_paper_finds_only_the_ink(self):
        """Regression (review 2026-11-16): Sauvola on 0-255 data needs r=128; with the float
        dtype's default range every pixel of real (textured) paper came out as ink."""
        from craft_finetuning.targets import _ink_mask

        rng = np.random.default_rng(0)
        image = np.clip(rng.normal(200, 18, (200, 300, 3)), 0, 255).astype(np.uint8)
        image[60:100, 40:260] = 30  # a dark band = 1/7.5 of the page at full resolution
        image[150:156, 10:290, 0] = 220  # a red rule: dark in G and B only, not ink
        image[150:156, 10:290, 1:] = 40
        ink = _ink_mask(image, (100, 150), TargetConfig(cover_mode="ink"))
        self.assertLess(ink.mean(), 0.25)
        self.assertGreater(ink[32:48, 25:125].mean(), 0.6)  # the band, heatmap scale
        self.assertLess(ink[76:77, 10:140].mean(), 0.1)  # the red rule

    def test_ink_cover_never_glues_two_lines(self):
        """A cover component joining two lines that the teacher's blobs kept apart is reverted."""
        shape = (60, 140)
        top = [(20.0 * i, 20.0) for i in range(1, 7)]
        bottom = [(20.0 * i, 34.0) for i in range(1, 7)]  # lines only 14 px apart
        page = make_page(top + bottom, [], [], node_line=[0] * 6 + [1] * 6, shape=shape)
        page.edges = np.array([[i, i + 1] for i in range(5)] + [[i, i + 1] for i in range(6, 11)])
        teacher = blob_map(shape, [(x, y, 0.8) for x, y in top + bottom], sigma=1.5)
        image = np.full((shape[0] * 2, shape[1] * 2, 3), 230, np.uint8)
        image[30:76, 30:250] = 20  # one tall ink slab spanning both lines
        on = build_page_target(page, teacher, TargetConfig(cover_mode="ink", cover_line_margin_pitch=0.0), image=image)
        labels, _ = __import__("scipy").ndimage.label(on.target > 0.45)
        tops = {int(labels[20, int(x)]) for x, _ in top} - {0}
        bottoms = {int(labels[34, int(x)]) for x, _ in bottom} - {0}
        self.assertFalse(tops & bottoms)  # no component holds both lines' nodes

    def test_geometry_select_keeps_only_edits_off_text_and_away_from_kept_peaks(self):
        line = [(20.0 * i, 50.0) for i in range(1, 13)]  # pitch 20
        raw = line + [(130.0, 52.0), (130.0, 150.0)]  # deleted: on the text / far off it
        added = [(250.0, 50.0), (300.0, 50.0)]  # 10 px / 60 px from the nearest kept peak
        page = make_page(raw, [12, 13], added)
        selected, counts = _geometry_select(page, TargetConfig(del_offtext_pitch=1.5, add_min_pitch=0.6))
        self.assertEqual((counts["geo_del_ontext"], counts["geo_add_close"], counts["geo_moved"]), (1, 1, 0))
        self.assertEqual(np.flatnonzero(selected.raw_deleted).tolist(), [13])
        self.assertEqual(np.flatnonzero(selected.node_added).tolist(), [13])  # (300, 50)

        with_move = make_page(raw, [12, 13], added + [(133.0, 150.0)])
        selected, counts = _geometry_select(with_move, TargetConfig(move_radius_pitch=0.4))  # 8 px
        self.assertEqual(counts["geo_moved"], 1)
        self.assertEqual(np.flatnonzero(selected.raw_deleted).tolist(), [12])

        # Too little text for a pitch: unchanged.
        small = make_page(self.RAW, [1], [(100, 40)])
        self.assertIs(_geometry_select(small, TargetConfig(del_offtext_pitch=1.5))[0], small)


# ---------------------------------------------------------------------------
# recipes
# ---------------------------------------------------------------------------


class RecipeTests(unittest.TestCase):
    def test_runtime_recipe_is_craft_recipe_4_which_detects_alone(self):
        # user decisions: craft_recipe_2 from 2026-11-14, craft_recipe_3 from 2026-11-18, craft_recipe_4
        # since 2026-11-19 (gold boxes; once fine-tuned, the checkpoint detects each new page alone)
        self.assertEqual(recipes.RUNTIME_CRAFT_RECIPE, "craft_recipe_4")
        self.assertFalse(recipes.fusion_config(recipes.RUNTIME_CRAFT_RECIPE).enabled)
        self.assertEqual(recipes.fusion_config("craft_recipe_4"), FusionConfig())
        # earlier recipes keep their own detection: craft_recipe_3 anchored, craft_recipe_1 alone
        self.assertTrue(recipes.fusion_config("craft_recipe_3").enabled)
        self.assertFalse(recipes.fusion_config("craft_recipe_1").enabled)
        self.assertEqual(recipes.fusion_config("craft_recipe_1"), FusionConfig())

    def test_craft_recipe_4_is_craft_recipe_3_with_gold_boxes(self):
        r3, r4 = dataclasses.asdict(recipes.recipe_config("craft_recipe_3")), dataclasses.asdict(recipes.recipe_config("craft_recipe_4"))
        self.assertEqual((r4["target"].pop("box_mode"), r4["target"].pop("box_deleted")), ("replace", "ignore"))
        r3["target"].pop("box_mode"), r3["target"].pop("box_deleted")
        self.assertEqual(r3, r4)  # otherwise exactly craft_recipe_3's training

    def test_craft_recipe_2_is_craft_recipe_1_plus_moves_with_anchored_detection(self):
        self.assertIn("craft_recipe_2", recipes.CRAFT_RECIPE_REVISIONS)
        r1, r2 = recipes.recipe_config("craft_recipe_1"), recipes.recipe_config("craft_recipe_2")
        self.assertEqual((r1.target.move_radius_frac, r2.target.move_radius_frac), (0.0, 0.5))
        self.assertEqual(dataclasses.replace(r2, target=r1.target), r1)
        self.assertEqual(
            recipes.fusion_config("craft_recipe_2"),
            FusionConfig(enabled=True, geometry=False, del_pitch=1.5, add_pitch=0.6, editor_tta_shift=0, map_mode="orig"),
        )
        self.assertTrue(set(recipes.CRAFT_RECIPE_FUSION) <= set(recipes.CRAFT_RECIPE_REVISIONS))
        for function in (recipes.recipe_config, recipes.fusion_config):
            with self.assertRaises(KeyError):
                function("no_such_recipe")


# ---------------------------------------------------------------------------
# training: the equivariance augmentation is off by default
# ---------------------------------------------------------------------------


class BoxMovesTests(unittest.TestCase):
    """craft_recipe_3 (2026-11-18): the user deletes a raw node and draws a box within the move
    radius (0.5 x min_distance = 10 heatmap px)."""

    RAW = [(20.0, 40.0), (40.0, 40.0), (60.0, 40.0), (80.0, 40.0), (100.0, 40.0)]

    def setUp(self):
        self.teacher = blob_map((80, 160), [(x, y, 0.9) for x, y in self.RAW])
        self.cfg = recipes.recipe_config("craft_recipe_3").target  # what production trains with

    def _page(self, center, with_box=True):
        page = make_page(self.RAW, [2], [center], shape=(80, 160))
        node_box = np.full((len(page.nodes_xy), 4), np.nan)
        if with_box:
            node_box[-1] = [center[0] - 4.0, center[1] - 4.0, center[0] + 4.0, center[1] + 4.0]
        return dataclasses.replace(page, node_box=node_box)

    def test_box_on_ink_the_base_missed_is_a_negative_and_a_positive(self):
        center = (60.0, 47.0)  # 7 px from the deleted peak, where the base score is low
        out = build_page_target(self._page(center), self.teacher, self.cfg)
        self.assertEqual((out.counts["box_new_ink"], out.counts["moved"]), (1, 0))
        self.assertEqual((out.counts["suppressed"], out.counts["pasted"], out.counts["split"]), (1, 1, 0))
        self.assertEqual(out.target[40, 60], 0.0)  # the deleted peak is a negative
        self.assertGreater(out.target[47, 60], self.teacher[47, 60] + 0.3)  # the box is a positive

    def test_box_recentring_the_same_blob_ignores_the_deleted_peak_and_caps_the_box(self):
        center = (62.0, 41.0)  # inside the deleted peak's own blob
        out = build_page_target(self._page(center), self.teacher, self.cfg)
        self.assertEqual((out.counts["box_recentred"], out.counts["moved"]), (1, 0))
        self.assertEqual((out.counts["suppressed"], out.counts["split"], out.counts["pasted"]), (0, 0, 1))
        self.assertEqual(out.target[40, 60], self.teacher[40, 60])  # not a negative
        self.assertFalse(out.keep_mask[40, 60])  # and not reinforced as kept
        # the box is capped at 0.85 x the kept peak, so the peak stays where detection finds it
        self.assertAlmostEqual(float(out.target[41, 62]), 0.85 * float(self.teacher[40, 60]), places=5)
        self.assertGreater(float(out.target[41, 62]), float(self.teacher[41, 62]))
        window = out.target[30:51, 50:71]
        self.assertEqual(np.unravel_index(int(np.argmax(window)), window.shape), (10, 10))
        self.assertEqual(int((window >= window.max() - 1e-6).sum()), 1)

    def test_click_without_a_box_and_the_default_recipe_stay_moves(self):
        for page, cfg in ((self._page((62.0, 41.0), with_box=False), self.cfg),
                          (self._page((60.0, 47.0)), recipes.recipe_config("craft_recipe_2").target)):
            out = build_page_target(page, self.teacher, cfg)
            self.assertEqual(out.counts["moved"], 1)
            self.assertFalse(out.edit_mask.any())

    def test_box_moves_is_only_in_craft_recipe_3(self):
        # (craft_recipe_4 inherits the flag, where box_mode "replace" supersedes it)
        self.assertFalse(TargetConfig().box_moves)
        for name in ("craft_recipe_2", "expc_craft_rot"):
            self.assertFalse(recipes.recipe_config(name).target.box_moves, name)
        r3, rot = dataclasses.asdict(recipes.recipe_config("craft_recipe_3")), dataclasses.asdict(recipes.recipe_config("expc_craft_rot"))
        self.assertTrue(r3["target"].pop("box_moves"))
        rot["target"].pop("box_moves")
        self.assertEqual(r3, rot)  # otherwise exactly the Experiment C rotation recipe
        self.assertEqual(recipes.fusion_config("craft_recipe_3"), recipes.fusion_config("craft_recipe_2"))


class TrainingDefaultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.template = tiny_model()

    def setUp(self):
        root = make_temp_dir(self, "train")
        image_path = root / "page.jpg"
        rng = np.random.default_rng(3)
        Image.fromarray((rng.random((128, 128, 3)) * 255).astype(np.uint8)).save(image_path)
        raw = [(16, 20), (32, 20), (48, 20), (40, 44)]
        self.page = make_page(raw, [3], [(24, 30)], image_path=image_path, shape=(64, 64))
        self.maps = {"ms/p": blob_map((64, 64), [(x, y, 0.9) for x, y in raw], sigma=2.0)}
        loader = mock.patch.object(
            craft_train, "load_craft", side_effect=lambda checkpoint=None, device="cpu": copy.deepcopy(self.template)
        )
        loader.start()
        self.addCleanup(loader.stop)

    def _run(self, **overrides):
        cfg = craft_train.RecipeConfig(
            steps=4, batch_size=2, crop_px=64, warmup_steps=1, amp=False, trainable="full", keep_weight=1.0, **overrides
        )
        batches = []
        real_crop_batch = craft_train._crop_batch

        def recording(pages, cfg_, rng):
            out = real_crop_batch(pages, cfg_, rng)
            batches.append([np.copy(array) for array in out])
            return out

        with mock.patch.object(craft_train, "_crop_batch", side_effect=recording):
            state, report, _ = craft_train.finetune([self.page], cfg, "cpu", log=None, log_every=1, detection_maps=self.maps)
        return state, [h["loss"] for h in report["history"]], batches

    def test_cover_weight_zero_and_no_cover_mode_leave_training_unchanged(self):
        """Ink coverage (Experiment C search, 2026-11-16) is off unless both switches are set."""
        state_a, losses_a, batches_a = self._run()
        state_b, losses_b, batches_b = self._run(cover_weight=0.0)
        self.assertEqual(losses_a, losses_b)
        for batch_a, batch_b in zip(batches_a, batches_b):
            self.assertEqual(len(batch_a), len(batch_b))
            for array_a, array_b in zip(batch_a, batch_b):
                np.testing.assert_array_equal(array_a, array_b)
        for key in state_a:
            self.assertTrue(torch.equal(state_a[key], state_b[key]), key)
        # cover_weight > 0 without cover_mode: a cover mask of zeros, same weights
        state_c, losses_c, batches_c = self._run(cover_weight=1.0)
        self.assertEqual(losses_a, losses_c)
        self.assertFalse(any(b[5].any() for b in batches_c))
        for key in state_a:
            self.assertTrue(torch.equal(state_a[key], state_c[key]), key)

    def test_edit_norm_decision_keeps_the_crops_and_changes_only_the_loss(self):
        """edit_norm (Experiment C round 4, 2026-11-17): "pixel" is today's training; "decision"
        draws the same crops (no extra random numbers) and adds unit labels: each edit region and
        each kept basin outside edits is one unit, numbered across the batch."""
        state_a, losses_a, batches_a = self._run()
        state_b, losses_b, batches_b = self._run(edit_norm="pixel")
        self.assertEqual(losses_a, losses_b)
        for key in state_a:
            self.assertTrue(torch.equal(state_a[key], state_b[key]), key)
        state_d, losses_d, batches_d = self._run(edit_norm="decision")
        self.assertEqual(len(batches_d), len(batches_a))
        for batch_a, batch_d in zip(batches_a, batches_d):
            self.assertEqual(len(batch_a), 5)
            self.assertEqual(len(batch_d), 7)
            for array_a, array_d in zip(batch_a, batch_d[:5]):
                np.testing.assert_array_equal(array_a, array_d)  # same crops, targets and masks
            _, _, edits, keeps, valid, _, units = batch_d
            ids_per_sample = [set(np.unique(u[u > 0]).tolist()) for u in units]
            for i, ids in enumerate(ids_per_sample):
                for j in range(i):
                    self.assertFalse(ids & ids_per_sample[j])  # unique across the batch
            self.assertTrue(((units > 0) <= ((edits | keeps) & valid)).all())
            self.assertTrue(((edits & valid & (units == 0)) == False).all())  # every valid edit pixel is a unit
        self.assertTrue(any(u[6].any() for u in batches_d))
        self.assertNotEqual(losses_a, losses_d)
        # with the rotation warp the unit map is warped like the masks
        _, losses_r, _ = self._run(edit_norm="decision", aug_prob=1.0, aug_rot_deg=180.0, aug_shift_px=8.0)
        self.assertTrue(all(np.isfinite(losses_r)))

    def test_aug_prob_zero_leaves_the_sample_stream_and_weights_unchanged(self):
        state_a, losses_a, batches_a = self._run()
        state_b, losses_b, batches_b = self._run(aug_prob=0.0, aug_rot_deg=15.0, aug_shift_px=8.0)
        self.assertEqual(losses_a, losses_b)
        self.assertEqual(len(batches_a), 4)
        for batch_a, batch_b in zip(batches_a, batches_b):
            for array_a, array_b in zip(batch_a, batch_b):
                np.testing.assert_array_equal(array_a, array_b)
        self.assertEqual(set(state_a), set(state_b))
        for key in state_a:
            self.assertTrue(torch.equal(state_a[key], state_b[key]), key)

        # Sanity: with the augmentation on, training does change.
        _, losses_c, batches_c = self._run(aug_prob=1.0, aug_rot_deg=15.0, aug_shift_px=8.0)
        np.testing.assert_array_equal(batches_c[0][0], batches_a[0][0])  # drawn before the first warp
        self.assertNotEqual(losses_c, losses_a)

    def test_identity_warp_and_no_draws_without_rotation_or_shift(self):
        cfg = craft_train.RecipeConfig(aug_prob=1.0)
        rng = np.random.default_rng(0)
        thetas, sel = craft_train._affine_thetas(3, cfg, rng, 64)
        self.assertTrue(sel.all())
        np.testing.assert_array_equal(thetas, np.tile(np.eye(2, 3, dtype=np.float32), (3, 1, 1)))
        x = torch.rand(3, 1, 8, 8)
        grid = torch.nn.functional.affine_grid(torch.from_numpy(thetas), list(x.shape), align_corners=False)
        np.testing.assert_allclose(craft_train._warp(x, grid, "bilinear", "zeros").numpy(), x.numpy(), atol=1e-6)


if __name__ == "__main__":
    unittest.main()

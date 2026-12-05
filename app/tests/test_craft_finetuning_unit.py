"""Unit tests for CRAFT fine-tuning (`src/craft_finetuning/`): the recipe, the training targets,
the layout geometry and the training loop.

The synthetic page reproduces a dense-text failure: three characters at a 17 px pitch, each drawn
by CRAFT as two lobes 6-7 px apart, so the app's 20 px peak window keeps two peaks for three
characters. CPU only, synthetic maps and a tiny stand-in for CRAFT. Run from app/:

    python -m unittest tests.test_craft_finetuning_unit -v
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
from craft_finetuning.detection import peaks_from_score
from craft_finetuning.geometry import layout_geometry
from craft_finetuning.pages import PageAnnotation
from craft_finetuning.targets import build_page_target

MIN_DISTANCE = 20
SHAPE = (100, 120)
# Two lobes per character (CRAFT's pattern on these glyphs), characters centred at 43.5, 58, 72.
LOBES = [(40, 50, 0.84), (47, 50, 0.87), (55, 50, 0.88), (61, 50, 0.81), (69, 50, 0.84), (75, 50, 0.85)]
BOXES = {"g1": (33.0, 42.0, 50.0, 58.0), "g2": (50.0, 41.0, 66.0, 59.0)}  # x0, y0, x1, y1


def blob_map(shape, peaks, sigma=3.0):
    """Sum of Gaussian blobs; ``peaks`` is a list of (x, y, height)."""
    rows, cols = np.mgrid[0 : shape[0], 0 : shape[1]]
    score = np.zeros(shape, dtype=np.float32)
    for x, y, height in peaks:
        score += (height * np.exp(-((cols - x) ** 2 + (rows - y) ** 2) / (2 * sigma**2))).astype(np.float32)
    return score


def xy_set(points) -> set:
    return {(int(round(x)), int(round(y))) for x, y in np.asarray(points)[:, :2]}


def centre(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def near(points, xy, tol=1.5) -> bool:
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    return bool(len(points)) and float(np.min(np.hypot(points[:, 0] - xy[0], points[:, 1] - xy[1]))) <= tol


def make_page(raw_xy, deleted_raw, added_xy, *, node_line=None, added_boxes=None, image_path="none.jpg", shape=(160, 320)):
    """A PageAnnotation: raw peaks, the indices the user deleted, and added nodes (kept raw peaks
    come first among the corrected nodes). ``added_boxes``: one box (or None) per added node."""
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
    node_box = np.full((n_nodes, 4), np.nan)
    for i, box in enumerate(added_boxes or []):
        if box is not None:
            node_box[len(kept) + i] = box
    return PageAnnotation(
        manuscript="ms",
        page_id="p",
        image_path=Path(image_path),
        heatmap_shape=shape,
        min_distance=MIN_DISTANCE,
        raw_xy=raw_xy,
        raw_deleted=deleted,
        raw_to_node=raw_to_node,
        nodes_xy=nodes_xy,
        node_added=node_added,
        node_to_raw=node_to_raw,
        node_line=np.asarray(node_line if node_line is not None else np.zeros(n_nodes), dtype=int),
        node_box=node_box,
    )


# ---------------------------------------------------------------------------
# the recipe
# ---------------------------------------------------------------------------


class RecipeTests(unittest.TestCase):
    def test_the_production_recipe(self):
        self.assertEqual(recipes.RUNTIME_CRAFT_RECIPE, "craft_recipe_4")
        cfg = recipes.recipe_config()
        self.assertEqual((cfg.steps, cfg.trainable, cfg.lr, cfg.backbone_lr, cfg.keep_weight), (150, "full", 1e-4, 1e-5, 1.0))
        self.assertEqual((cfg.aug_prob, cfg.aug_rot_deg, cfg.aug_shift_px), (0.5, 180.0, 8.0))
        self.assertEqual((cfg.target.box_mode, cfg.target.box_deleted, cfg.target.move_radius_frac), ("replace", "ignore", 0.5))
        self.assertFalse(recipes.SIDECAR_FUSION["enabled"])  # a fine-tuned checkpoint detects alone
        # every call is a fresh copy
        cfg.target.basin_floor = 0.5
        self.assertEqual(recipes.recipe_config().target.basin_floor, 0.05)

    def test_recorded_fields_cannot_be_changed(self):
        cfg = recipes.recipe_config()
        with self.assertRaises(ValueError):
            dataclasses.replace(cfg, trainable="decoder")
        with self.assertRaises(ValueError):
            dataclasses.replace(cfg.target, cover_mode="ink")
        # but they are part of the configuration written to training reports
        report_config = dataclasses.asdict(cfg)
        self.assertEqual(report_config["anchor"], "crop")
        self.assertEqual(report_config["target"]["box_moves"], True)


# ---------------------------------------------------------------------------
# training targets
# ---------------------------------------------------------------------------


class TargetTests(unittest.TestCase):
    def setUp(self):
        self.cfg = recipes.recipe_config().target
        self.teacher = blob_map(SHAPE, LOBES, sigma=2.2)
        self.raw = peaks_from_score(self.teacher, MIN_DISTANCE)[:, :2]
        # precondition: the base keeps 2 peaks (55 and 75) for 3 characters
        self.assertEqual(xy_set(self.raw), {(55, 50), (75, 50)})
        self.deleted_55 = int(np.flatnonzero(np.round(self.raw[:, 0]) == 55)[0])

    def toy_page(self, boxes=True):
        """The user deletes the peak at 55 and draws boxes around characters 1 and 2."""
        added = [centre(BOXES["g1"]), centre(BOXES["g2"])]
        return make_page(self.raw, [self.deleted_55], added, shape=SHAPE,
                         added_boxes=[BOXES["g1"], BOXES["g2"]] if boxes else None)

    def test_boxes_become_the_targets_peaks(self):
        out = build_page_target(self.toy_page(), self.teacher, self.cfg)
        peaks = peaks_from_score(out.target, MIN_DISTANCE)[:, :2]
        self.assertEqual(len(peaks), 3)
        for xy in (centre(BOXES["g1"]), centre(BOXES["g2"]), (75.0, 50.0)):
            self.assertTrue(near(peaks, xy), (xy, peaks.tolist()))
        self.assertEqual(
            out.counts,
            {"suppressed": 0, "merged": 0, "split": 0, "pasted": 2, "moved": 0,
             "box_redetected": 1, "box_deleted_ignored": 1, "box_replaced": 2},
        )
        # inside a box the target is the box Gaussian: the teacher's lobe at 47 is gone
        self.assertLess(float(out.target[50, 47]), float(self.teacher[50, 47]) - 0.2)
        self.assertTrue(out.edit_mask[50, 47])
        # the kept character's peak is untouched and still supervised as kept
        self.assertEqual(float(out.target[50, 75]), float(self.teacher[50, 75]))
        self.assertTrue(out.keep_mask[50, 75])

    def test_a_box_is_gold_even_over_a_kept_peak(self):
        # A loose box that also covers the kept peak at 75 replaces that blob too: its centre is the
        # only peak there.
        page = self.toy_page()
        node_box, nodes_xy = page.node_box.copy(), page.nodes_xy.copy()
        node_box[-1] = (50.0, 41.0, 80.0, 59.0)
        nodes_xy[-1] = centre(node_box[-1])  # the GUI puts the node at the box centroid
        page = dataclasses.replace(page, node_box=node_box, nodes_xy=nodes_xy)
        out = build_page_target(page, self.teacher, self.cfg)
        peaks = peaks_from_score(out.target, MIN_DISTANCE)[:, :2]
        self.assertTrue(near(peaks, (65.0, 50.0)), peaks.tolist())
        self.assertFalse(near(peaks, (75.0, 50.0)), peaks.tolist())
        self.assertFalse(out.keep_mask[50, 75])

    def test_a_box_outranks_a_kept_peak_in_its_window_and_is_never_capped(self):
        # a box centred 8 px from the kept peak at 75 (outside the box): the box centre still wins
        page = make_page(self.raw, [self.deleted_55], [(83.0, 50.0)], shape=SHAPE, added_boxes=[(78.0, 42.0, 88.0, 58.0)])
        out = build_page_target(page, self.teacher, self.cfg)
        self.assertEqual(out.counts["box_window_conflicts"], 1)
        self.assertTrue(near(peaks_from_score(out.target, MIN_DISTANCE)[:, :2], (83.0, 50.0)))
        self.assertGreater(float(out.target[50, 83]), float(self.teacher[50, 75]))

    def test_a_re_boxed_deletion_contributes_nothing(self):
        out = build_page_target(self.toy_page(), self.teacher, self.cfg)
        # no negative anywhere: outside the boxes nothing is lowered (the box Gaussians' tails only raise)
        boxes = np.zeros(SHAPE, dtype=bool)
        for x0, y0, x1, y1 in BOXES.values():
            boxes[int(np.ceil(y0)):int(np.floor(y1)) + 1, int(np.ceil(x0)):int(np.floor(x1)) + 1] = True
        self.assertTrue(np.all(out.target[~boxes] >= np.clip(self.teacher, 0, 1)[~boxes] - 1e-6))
        self.assertFalse(out.keep_mask[50, 55])  # and the deleted peak is not reinforced as kept
        # a deleted peak just outside the box but within the move radius (0.5 x min_distance) is
        # re-boxed too
        page = self.toy_page()
        node_box, nodes_xy = page.node_box.copy(), page.nodes_xy.copy()
        node_box[-1] = (56.5, 41.0, 66.0, 59.0)  # excludes the deleted peak at 55 (6 px from the node at 61.25)
        nodes_xy[-1] = centre(node_box[-1])
        page = dataclasses.replace(page, node_box=node_box, nodes_xy=nodes_xy)
        out = build_page_target(page, self.teacher, self.cfg)
        self.assertEqual((out.counts["box_deleted_ignored"], out.counts["suppressed"]), (1, 0))

    def test_deletions_suppress_or_merge(self):
        # an isolated deleted peak: its basin becomes a negative
        line = [(30, 50, 0.9), (50, 50, 0.9), (70, 50, 0.9), (90, 50, 0.9)]
        teacher = blob_map((100, 120), line, sigma=2.5)
        raw = peaks_from_score(teacher, MIN_DISTANCE)[:, :2]
        out = build_page_target(make_page(raw, [1], [], shape=(100, 120)), teacher, self.cfg)
        self.assertEqual((out.counts["suppressed"], out.counts["merged"]), (1, 0))
        self.assertEqual(float(out.target[50, 50]), 0.0)
        self.assertTrue(out.edit_mask[50, 50])
        self.assertTrue(out.keep_mask[50, 30])
        # a deleted peak that shares a blob with a kept peak (one character split in two): merged
        split = blob_map((100, 120), [(40, 50, 0.9), (48, 50, 0.85)], sigma=3.5)
        raw = np.array([[40.0, 50.0], [48.0, 50.0]])
        out = build_page_target(make_page(raw, [1], [], shape=(100, 120)), split, self.cfg)
        self.assertEqual((out.counts["suppressed"], out.counts["merged"]), (0, 1))
        self.assertGreater(float(out.target[50, 44]), self.cfg.blob_threshold)  # the ink stays covered
        self.assertEqual(xy_set(peaks_from_score(out.target, MIN_DISTANCE)), {(40, 50)})

    def test_an_added_node_without_a_box_is_no_training_signal(self):
        unboxed = build_page_target(self.toy_page(boxes=False), self.teacher, self.cfg)
        deletion_only = build_page_target(make_page(self.raw, [self.deleted_55], [], shape=SHAPE), self.teacher, self.cfg)
        np.testing.assert_array_equal(unboxed.target, deletion_only.target)
        np.testing.assert_array_equal(unboxed.edit_mask, deletion_only.edit_mask)
        np.testing.assert_array_equal(unboxed.keep_mask, deletion_only.keep_mask)
        self.assertEqual(unboxed.counts, deletion_only.counts)
        self.assertEqual((unboxed.counts["pasted"], unboxed.counts["suppressed"]), (0, 1))

    def test_an_empty_page_is_the_teacher(self):
        out = build_page_target(make_page(np.zeros((0, 2)), [], [], shape=SHAPE), self.teacher, self.cfg)
        np.testing.assert_array_equal(out.target, np.clip(self.teacher, 0, 1))
        self.assertFalse(out.edit_mask.any())
        self.assertIsNone(out.keep_mask)


# ---------------------------------------------------------------------------
# layout geometry (recorded in each checkpoint's sidecar)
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
# the training loop
# ---------------------------------------------------------------------------


class _TinyCraft(torch.nn.Module):
    """Stand-in with CRAFT's interface: (B, 3, H, W) -> (B, H // 2, W // 2, 2), and the
    submodules `train._set_trainable` reaches for."""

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


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with torch.random.fork_rng():
            torch.manual_seed(0)
            cls.template = _TinyCraft().eval()

    def setUp(self):
        root = make_temp_dir(self, "train")
        image_path = root / "page.jpg"
        rng = np.random.default_rng(3)
        Image.fromarray((rng.random((128, 128, 3)) * 255).astype(np.uint8)).save(image_path)
        raw = [(16, 20), (32, 20), (48, 20), (40, 44)]
        self.page = make_page(raw, [3], [(24, 30)], image_path=image_path, shape=(64, 64),
                              added_boxes=[(20.0, 26.0, 28.0, 34.0)])
        self.maps = {"ms/p": blob_map((64, 64), [(x, y, 0.9) for x, y in raw], sigma=2.0)}
        loader = mock.patch.object(
            craft_train, "load_craft", side_effect=lambda checkpoint=None, device="cpu": copy.deepcopy(self.template)
        )
        loader.start()
        self.addCleanup(loader.stop)

    def _run(self, **overrides):
        cfg = dataclasses.replace(
            recipes.recipe_config(), steps=4, batch_size=2, crop_px=64, warmup_steps=1, amp=False, **overrides
        )
        batches = []
        real_crop_batch = craft_train._crop_batch

        def recording(pages, cfg_, rng):
            out = real_crop_batch(pages, cfg_, rng)
            batches.append([np.copy(array) for array in out])
            return out

        with mock.patch.object(craft_train, "_crop_batch", side_effect=recording):
            state, report, _ = craft_train.finetune([self.page], cfg, "cpu", log=None, log_every=1, detection_maps=self.maps)
        return state, report, batches

    def test_training_is_deterministic_and_reports_its_configuration(self):
        state_a, report_a, batches_a = self._run()
        state_b, report_b, _ = self._run()
        self.assertEqual([h["loss"] for h in report_a["history"]], [h["loss"] for h in report_b["history"]])
        for key in state_a:
            self.assertTrue(torch.equal(state_a[key], state_b[key]), key)
        self.assertFalse(all(torch.equal(state_a[k], self.template.state_dict()[k]) for k in state_a))
        self.assertEqual(len(batches_a), 4)
        self.assertTrue(any(batch[1].any() for batch in batches_a))  # crops carry the edit
        self.assertEqual(report_a["steps"], 4)
        self.assertEqual(report_a["pages"], ["ms/p"])
        self.assertEqual(report_a["config"]["trainable"], "full")
        self.assertEqual(report_a["edit_counts"][0]["box_replaced"], 1)

    def test_aug_prob_zero_draws_nothing_and_the_augmentation_changes_training(self):
        state_a, report_a, batches_a = self._run(aug_prob=0.0, aug_rot_deg=0.0, aug_shift_px=0.0)
        state_b, report_b, batches_b = self._run(aug_prob=0.0)
        self.assertEqual(report_a["history"], report_b["history"])
        for batch_a, batch_b in zip(batches_a, batches_b):
            for array_a, array_b in zip(batch_a, batch_b):
                np.testing.assert_array_equal(array_a, array_b)
        for key in state_a:
            self.assertTrue(torch.equal(state_a[key], state_b[key]), key)
        _, report_c, batches_c = self._run(aug_prob=1.0)
        np.testing.assert_array_equal(batches_c[0][0], batches_a[0][0])  # drawn before the first warp
        self.assertNotEqual(report_c["history"], report_a["history"])

    def test_identity_warp_and_no_draws_without_rotation_or_shift(self):
        cfg = dataclasses.replace(recipes.recipe_config(), aug_prob=1.0, aug_rot_deg=0.0, aug_shift_px=0.0)
        thetas, sel = craft_train._affine_thetas(3, cfg, np.random.default_rng(0), 64)
        self.assertTrue(sel.all())
        np.testing.assert_array_equal(thetas, np.tile(np.eye(2, 3, dtype=np.float32), (3, 1, 1)))
        x = torch.rand(3, 1, 8, 8)
        grid = torch.nn.functional.affine_grid(torch.from_numpy(thetas), list(x.shape), align_corners=False)
        np.testing.assert_allclose(craft_train._warp(x, grid, "bilinear", "zeros").numpy(), x.numpy(), atol=1e-6)


if __name__ == "__main__":
    unittest.main()

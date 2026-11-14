"""Unit tests for anchored JIT detection and the CRAFT checkpoint sidecar.

A fine-tuned checkpoint whose sidecar (`checkpoints/<id>/detection.json`)
enables fusion edits the base detection instead of replacing it; without such a
sidecar, and for the base checkpoint, detection is exactly as before. The
training job writes the sidecar next to the checkpoint it promotes. No GPU: the
fake detector from `craft_test_support` stands in for CRAFT. Run from app/:

    python -m unittest tests.test_craft_anchored_detection_unit -v
"""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from tests.craft_test_support import (
    FakeDetector,
    PatchedDetector,
    make_jit_manuscript,
    make_temp_dir,
    promote_fake_checkpoint,
    write_corrected_graph,
)

import craft_active_learning_runtime as runtime
import craft_detection
from craft_detection import ensure_page_detected, freeze_page_detection, read_provenance
from craft_finetuning.artifacts import save_artifact_files
from craft_finetuning.fusion import FusionConfig, fuse_scores
from craft_finetuning.geometry import layout_geometry
from manuscript_craft_registry import (
    BASE_CHECKPOINT_PATH,
    checkpoint_sidecar_path,
    read_checkpoint_sidecar,
    read_registry,
    write_checkpoint_sidecar,
)

ENABLED = FusionConfig(enabled=True).to_dict()
GEOMETRY = {"pitch": 40.0, "line_gap": None, "n_nodes": 12}


def live_bytes(root: Path, page: str) -> dict:
    return {kind: (root / pattern.format(p=page)).read_bytes() for kind, (pattern, _) in craft_detection.LIVE_FILES.items()}


def expected_bytes(tmp: Path, score, points, dims_text) -> dict:
    """The four files a detection with this map and these points publishes."""
    longest = max(score.shape)
    paths = {kind: tmp / name for kind, (_, name) in craft_detection.LIVE_FILES.items()}
    save_artifact_files(
        score,
        points,
        points / longest,
        dims_text,
        heatmap_path=paths["heatmap"],
        normalized_path=paths["normalized"],
        unnormalized_path=paths["unnormalized"],
        dims_path=paths["dims"],
    )
    return {kind: path.read_bytes() for kind, path in paths.items()}


def stored_region_score(root: Path, page: str) -> np.ndarray:
    provenance = read_provenance(root, page)
    with np.load(root / provenance["region_score"]["path"]) as npz:
        return npz["region_score"]


class AnchoredJitDetectionTests(unittest.TestCase):
    def setUp(self):
        self.parent = make_temp_dir(self, "anchored")
        self.root = make_jit_manuscript(self.parent)
        self.image = self.root / "images_resized" / "p1.jpg"

    def promote(self, checkpoint_id: str, fusion: dict | None = None, geometry: dict | None = None) -> Path:
        promote_fake_checkpoint(self.root, checkpoint_id)
        checkpoint_path = craft_detection.resolve_active_checkpoint(self.root)[1]
        if fusion is not None:
            write_checkpoint_sidecar(
                checkpoint_path, {"checkpoint_id": checkpoint_id, "recipe": "test", "fusion": fusion, "geometry": geometry}
            )
        return checkpoint_path

    def expected_fusion(self, checkpoint_path: Path, geometry: dict | None):
        fake = FakeDetector()
        s0, _, _, dims_text = fake(BASE_CHECKPOINT_PATH, self.image, 20, "cpu")
        sk = fake(checkpoint_path, self.image, 20, "cpu")[0]
        fused, points, stats = fuse_scores(s0, sk, 20, geometry=geometry)
        return fused, points, stats, dims_text

    def test_fusion_enabled_checkpoint_publishes_the_fused_detection(self):
        checkpoint_path = self.promote("c1", ENABLED, GEOMETRY)
        with PatchedDetector() as detector:
            result = ensure_page_detected(self.root, "p1", reason="open")
        self.assertEqual(result.status, "detected")
        self.assertEqual(result.checkpoint_id, "c1")
        self.assertEqual(
            detector.calls, [(str(BASE_CHECKPOINT_PATH), str(self.image), "cpu"), (str(checkpoint_path), str(self.image), "cpu")]
        )
        fused, points, stats, dims_text = self.expected_fusion(checkpoint_path, GEOMETRY)
        # Base peaks x = 40, 80, 120, 160; the editor lost 160 and found 200. With
        # pitch 40, 160 lies on the text (40 px from 120): kept; 200 is added.
        self.assertEqual(
            (stats["deleted"], stats["delete_vetoed_on_text"], stats["added"]), (0, 1, 1)
        )
        self.assertEqual(sorted(points[:, 0].tolist()), [40.0, 80.0, 120.0, 160.0, 200.0])
        self.assertEqual(live_bytes(self.root, "p1"), expected_bytes(make_temp_dir(self, "expected"), fused, points, dims_text))
        np.testing.assert_array_equal(stored_region_score(self.root, "p1"), fused.astype(np.float16))

        provenance = read_provenance(self.root, "p1")
        self.assertEqual(provenance["node_count"], 5)
        self.assertEqual(provenance["checkpoint_id"], "c1")
        self.assertEqual(
            provenance["fusion"],
            {
                "enabled": True,
                "config": ENABLED,
                "geometry": GEOMETRY,
                "geometry_used": True,
                "stats": stats,
                "base_checkpoint_id": "base",
                "base_checkpoint_path": str(BASE_CHECKPOINT_PATH),
                "sidecar_path": str(checkpoint_sidecar_path(checkpoint_path)),
            },
        )
        store = self.root / "craft_detection" / "store" / "p1" / result.detection_id / "provenance.json"
        self.assertIn('"fusion"', store.read_text())
        # The detection is current for the same checkpoint: no re-detection.
        with PatchedDetector() as detector:
            self.assertEqual(ensure_page_detected(self.root, "p1", reason="open").status, "current")
        self.assertEqual(detector.calls, [])

    def test_without_geometry_the_fixed_rules_apply(self):
        checkpoint_path = self.promote("c1", ENABLED, None)
        with PatchedDetector():
            ensure_page_detected(self.root, "p1", reason="open")
        fused, points, stats, dims_text = self.expected_fusion(checkpoint_path, None)
        self.assertEqual((stats["deleted"], stats["delete_vetoed_on_text"], stats["added"]), (1, 0, 1))
        self.assertEqual(live_bytes(self.root, "p1"), expected_bytes(make_temp_dir(self, "expected"), fused, points, dims_text))
        fusion = read_provenance(self.root, "p1")["fusion"]
        self.assertEqual((fusion["geometry"], fusion["geometry_used"], fusion["stats"]), (None, False, stats))

    def test_checkpoint_without_fusion_in_its_sidecar_replaces_the_base_as_before(self):
        for checkpoint_id, fusion in (("c1", None), ("c2", FusionConfig().to_dict())):  # no sidecar; fusion disabled
            checkpoint_path = self.promote(checkpoint_id, fusion, GEOMETRY)
            self.assertIsNone(craft_detection.fusion_plan_for(checkpoint_id, checkpoint_path))
            with PatchedDetector() as detector:
                ensure_page_detected(self.root, "p1", reason="open")
            self.assertEqual(detector.calls, [(str(checkpoint_path), str(self.image), "cpu")])
            score, points, _, dims_text = FakeDetector()(checkpoint_path, self.image, 20, "cpu")
            self.assertEqual(live_bytes(self.root, "p1"), expected_bytes(make_temp_dir(self, checkpoint_id), score, points, dims_text))
            self.assertNotIn("fusion", read_provenance(self.root, "p1"))

    def test_base_checkpoint_never_fuses(self):
        self.assertIsNone(craft_detection.fusion_plan_for("base", BASE_CHECKPOINT_PATH))
        with PatchedDetector() as detector:
            ensure_page_detected(self.root, "p1", reason="open")
        self.assertEqual(detector.calls, [(str(BASE_CHECKPOINT_PATH), str(self.image), "cpu")])
        provenance = read_provenance(self.root, "p1")
        self.assertNotIn("fusion", provenance)
        self.assertEqual(provenance["node_count"], 4)

    def test_fused_detection_survives_the_oom_retry_and_cpu_fallback(self):
        checkpoint_path = self.promote("c1", ENABLED, GEOMETRY)

        class Orchestrator:
            def preempt_for_interactive(self):
                return "job-1"

            def get_job_status(self, job_id):
                return {"state": "queued"}

        calls = []

        def oom_on_gpu(checkpoint_path, image_path, min_distance, device, cache_model=True):
            calls.append((Path(checkpoint_path).name, str(device), cache_model))
            if str(device) != "cpu":
                raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
            return FakeDetector()(checkpoint_path, image_path, min_distance, device)

        with PatchedDetector():
            craft_detection._detect_fn = oom_on_gpu
            craft_detection._preferred_device = lambda checkpoint_path: "cuda:0"
            result = ensure_page_detected(self.root, "p1", reason="open", orchestrator=Orchestrator())
        self.assertIn("cpu_fallback", result.note)
        self.assertEqual(
            calls,
            [
                ("craft_mlt_25k.pth", "cuda:0", True),
                ("craft_mlt_25k.pth", "cuda:0", True),
                ("craft_mlt_25k.pth", "cpu", False),
                ("model.pth", "cpu", False),
            ],
        )
        provenance = read_provenance(self.root, "p1")
        self.assertEqual(provenance["device"], "cpu")
        self.assertEqual(provenance["fusion"]["stats"], self.expected_fusion(checkpoint_path, GEOMETRY)[2])

    def test_editor_phase_averaging_reaches_the_editor_only(self):
        self.promote("c1", FusionConfig(enabled=True, editor_tta_shift=8).to_dict(), GEOMETRY)
        fake, calls = FakeDetector(), []

        def detect(checkpoint_path, image_path, min_distance, device, cache_model=True, **kwargs):
            calls.append((Path(checkpoint_path).name, kwargs))
            return fake(checkpoint_path, image_path, min_distance, device, cache_model)

        with PatchedDetector():
            craft_detection._detect_fn = detect
            ensure_page_detected(self.root, "p1", reason="open")
        self.assertEqual(calls, [("craft_mlt_25k.pth", {}), ("model.pth", {"tta_shift": 8})])
        self.assertEqual(read_provenance(self.root, "p1")["fusion"]["config"]["editor_tta_shift"], 8)

    def test_freeze_of_an_undetected_page_detects_it_fused(self):
        self.promote("c1", ENABLED, GEOMETRY)
        with PatchedDetector():
            freeze = freeze_page_detection(self.root, "p2", None)
        self.assertEqual(freeze.status, "frozen")
        provenance = read_provenance(self.root, "p2")
        self.assertEqual((provenance["reason"], provenance["node_count"]), ("save", 5))
        self.assertTrue(provenance["fusion"]["enabled"])


class ModelCacheTests(unittest.TestCase):
    def test_base_and_fine_tuned_models_have_separate_slots(self):
        checkpoint = make_temp_dir(self, "cache") / "model.pth"
        checkpoint.write_bytes(b"fake")
        loads = []

        def load_craft(path, device):
            loads.append(Path(path).name)
            return object()

        with mock.patch.dict(craft_detection._MODEL_CACHE, {"key": None, "model": None}), mock.patch.dict(
            craft_detection._BASE_MODEL_CACHE, {"key": None, "model": None}
        ), mock.patch("craft_finetuning.detection.load_craft", side_effect=load_craft):
            for _ in range(3):  # a fused page needs both models every time
                base = craft_detection._model_for(BASE_CHECKPOINT_PATH, "cpu")
                tuned = craft_detection._model_for(checkpoint, "cpu")
            self.assertEqual(loads, ["craft_mlt_25k.pth", "model.pth"])
            self.assertIsNot(base, tuned)
            self.assertIs(craft_detection._BASE_MODEL_CACHE["model"], base)
            self.assertIs(craft_detection._MODEL_CACHE["model"], tuned)
            self.assertEqual(craft_detection._preferred_device(BASE_CHECKPOINT_PATH), "cpu")
            self.assertEqual(craft_detection._preferred_device(checkpoint), "cpu")
            craft_detection._model_for(checkpoint, "cpu", cache=False)  # CPU fallback: never cached
            self.assertEqual(len(loads), 3)
            self.assertIs(craft_detection._MODEL_CACHE["model"], tuned)
            craft_detection._clear_model_cache()
            self.assertIsNone(craft_detection._MODEL_CACHE["model"])
            self.assertIsNone(craft_detection._BASE_MODEL_CACHE["model"])


class TrainingJobSidecarTests(unittest.TestCase):
    def setUp(self):
        self.parent = make_temp_dir(self, "sidecar")
        self.root = make_jit_manuscript(self.parent, pages=("p1", "p2", "p3", "p4"))
        detector_patch = PatchedDetector()
        self.detector = detector_patch.__enter__()
        self.addCleanup(detector_patch.__exit__, None, None, None)
        self.calls = []
        self.recipe = "craft_recipe_1"
        patches = [
            mock.patch.dict(runtime._RUNTIME_STATE, {"orchestrator": None}),
            mock.patch.object(runtime, "_finetune", side_effect=self._fake_finetune),
            mock.patch.object(runtime, "_recipe_config", side_effect=lambda name: {"recipe": name}),
            mock.patch.object(runtime, "_training_device", return_value="cpu"),
            mock.patch.object(runtime, "runtime_recipe_name", side_effect=lambda: self.recipe),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        runtime.set_craft_active_learning_enabled(self.root.name, self.root, True)
        for page in ("p1", "p2", "p3"):
            detection_id = ensure_page_detected(self.root, page, reason="open").detection_id
            freeze_page_detection(self.root, page, detection_id)
            nodes = write_corrected_graph(self.root, page, delete_raw=(0,), add_nodes=((60.0, 60.0),))
            runtime.handle_post_craft_save(
                manuscript=self.root.name,
                page=page,
                save_intent="commit",
                save_scope="layout",
                graph_payload={"nodes": nodes, "edges": []},
                manuscript_root=self.root,
            )

    def _fake_finetune(self, pages, cfg, device, **kwargs):
        self.calls.append(pages)
        return {"weight": torch.zeros(2)}, {"steps": 1}, object()

    def _run(self, candidate_id):
        job = runtime._build_job(self.root.name, self.root, {"page_id": "p1", "revision_number": 1})
        return runtime.run_craft_finetune_job({**job.payload, "candidate_id": candidate_id})

    def test_sidecar_records_recipe_fusion_and_geometry_and_follows_the_checkpoint(self):
        self.assertTrue(self._run("cand1")["promoted"])
        checkpoint = self.root / "active_learning" / "craft" / "checkpoints" / "cand1" / "model.pth"
        sidecar = read_checkpoint_sidecar(checkpoint)
        self.assertEqual(checkpoint_sidecar_path(checkpoint), checkpoint.parent / "detection.json")
        self.assertEqual(sidecar["schema_version"], 1)
        self.assertEqual((sidecar["checkpoint_id"], sidecar["parent_checkpoint_id"]), ("cand1", "base"))
        self.assertEqual(sidecar["recipe"], "craft_recipe_1")
        self.assertEqual(sidecar["fusion"], FusionConfig().to_dict())
        self.assertEqual(sidecar["geometry"], layout_geometry(self.calls[0]))
        self.assertGreater(sidecar["geometry"]["pitch"], 0)
        self.assertEqual(sorted(sidecar["geometry_pages"]), ["p1", "p2", "p3"])
        record = read_registry(self.root).checkpoint_record("cand1")
        self.assertEqual(record["detection_sidecar_path"], str(checkpoint_sidecar_path(checkpoint)))

        # craft_recipe_1 does not fuse: the next page is detected by cand1 alone.
        self.detector.calls.clear()
        ensure_page_detected(self.root, "p4", reason="open")
        self.assertEqual(len(self.detector.calls), 1)
        self.assertNotIn("fusion", read_provenance(self.root, "p4"))

        # Promotion keeps each sidecar with its checkpoint; pruning removes both.
        self._run("cand2")
        self._run("cand3")
        checkpoints = checkpoint.parent.parent
        self.assertFalse((checkpoints / "cand1").exists())
        for kept in ("cand2", "cand3"):
            self.assertEqual(read_checkpoint_sidecar(checkpoints / kept / "model.pth")["checkpoint_id"], kept)
        self.assertEqual(read_checkpoint_sidecar(checkpoints / "cand3" / "model.pth")["parent_checkpoint_id"], "cand2")

    def test_craft_recipe_2_checkpoint_edits_the_base_detection(self):
        self.recipe = "craft_recipe_2"
        self.assertTrue(self._run("cand1")["promoted"])
        checkpoint = self.root / "active_learning" / "craft" / "checkpoints" / "cand1" / "model.pth"
        sidecar = read_checkpoint_sidecar(checkpoint)
        self.assertEqual(sidecar["recipe"], "craft_recipe_2")
        self.assertTrue(sidecar["fusion"]["enabled"])
        self.assertGreater(sidecar["geometry"]["pitch"], 0)  # recorded for diagnostics

        self.detector.calls.clear()
        result = ensure_page_detected(self.root, "p4", reason="open")
        self.assertEqual(result.checkpoint_id, "cand1")
        self.assertEqual([Path(call[0]).name for call in self.detector.calls], ["craft_mlt_25k.pth", "model.pth"])
        fusion = read_provenance(self.root, "p4")["fusion"]
        self.assertEqual(fusion["geometry"], sidecar["geometry"])
        # craft_recipe_2 uses the fixed rules (geometry off): the editor lost x = 160,
        # so that base peak is deleted, and found x = 200, a full peak window from
        # every surviving base peak where the base score is low, so it is added.
        self.assertFalse(fusion["geometry_used"])
        stats = fusion["stats"]
        self.assertEqual((stats["deleted"], stats["delete_vetoed_on_text"], stats["added"]), (1, 0, 1))
        self.assertEqual(result.node_count, stats["orig_peaks"] - 1 + 1)


if __name__ == "__main__":
    unittest.main()

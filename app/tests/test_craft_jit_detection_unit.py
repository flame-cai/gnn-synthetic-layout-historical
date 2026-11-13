"""Unit tests for just-in-time CRAFT detection (`app/craft_detection.py`).

No GPU: a fake detector replaces `craft_detection._detect_fn`. Run from app/:

    python -m unittest tests.test_craft_jit_detection_unit -v
"""
from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from tests.craft_test_support import (
    FakeDetector,
    PatchedDetector,
    make_jit_manuscript,
    make_legacy_manuscript,
    make_temp_dir,
    promote_fake_checkpoint,
    tree_state,
    write_corrected_graph,
    write_image,
)

import craft_detection
from craft_detection import (
    ensure_page_detected,
    freeze_page_detection,
    list_manuscript_page_ids,
    read_provenance,
    revert_page_detection_freeze,
)
from manuscript_craft_registry import BASE_CHECKPOINT_PATH


def _savetxt_bytes(array) -> bytes:
    handle = io.BytesIO()
    np.savetxt(handle, array, fmt="%f")
    return handle.getvalue()


class LegacyManuscriptIsUntouchedTests(unittest.TestCase):
    def test_every_entry_point_is_a_strict_no_op_for_a_legacy_manuscript(self):
        import craft_active_learning_runtime as craft_runtime

        parent = make_temp_dir(self, "legacy")
        root = make_legacy_manuscript(parent)
        before = tree_state(parent)
        with PatchedDetector() as detector:
            self.assertEqual(ensure_page_detected(root, "p1", reason="open").status, "legacy")
            self.assertEqual(ensure_page_detected(root, "p1", reason="prefetch").status, "legacy")
            freeze = freeze_page_detection(root, "p1", "anything")
            self.assertEqual(freeze.status, "legacy")
            self.assertFalse(revert_page_detection_freeze(root, "p1", freeze))
            self.assertFalse(craft_detection.queue_prefetch(root, "p2"))
            self.assertIsNone(craft_detection.queue_prefetch_after(root, "p1"))
            self.assertEqual(list_manuscript_page_ids(root), ["p1", "p2"])
            status = craft_runtime.summarize_manuscript_craft_active_learning(root)
            self.assertFalse(status["available"])
            saved = craft_runtime.handle_post_craft_save(
                manuscript=root.name,
                page="p1",
                save_intent="commit",
                save_scope="layout",
                graph_payload={"nodes": [{"x": 1, "y": 2}], "edges": []},
                manuscript_root=root,
            )
            self.assertFalse(saved["available"])
            self.assertEqual(saved["queued_job_ids"], [])
            with self.assertRaises(PermissionError):
                craft_runtime.set_craft_active_learning_enabled(root.name, root, True)
            craft_runtime.handle_orchestrator_event(
                "queued",
                {"job_id": "j", "job_type": "craft_fine_tune", "payload": {"manuscript_root": str(root)}},
            )
        self.assertEqual(detector.calls, [])
        self.assertEqual(tree_state(parent), before)

    def test_missing_or_foreign_marker_means_legacy(self):
        parent = make_temp_dir(self, "marker")
        root = make_legacy_manuscript(parent)
        self.assertEqual(craft_detection.detection_mode(root), "legacy")
        (root / "processing_settings.json").write_text(json.dumps({"craft_detection": {"mode": "bulk"}}))
        self.assertEqual(craft_detection.detection_mode(root), "legacy")
        (root / "processing_settings.json").write_text("not json")
        self.assertEqual(craft_detection.detection_mode(root), "legacy")


class JitDetectionTests(unittest.TestCase):
    def setUp(self):
        self.parent = make_temp_dir(self, "jit")
        self.root = make_jit_manuscript(self.parent)

    def test_first_open_writes_live_files_store_and_provenance(self):
        with PatchedDetector() as detector:
            result = ensure_page_detected(self.root, "p1", reason="open")
        self.assertEqual(result.status, "detected")
        self.assertEqual(result.checkpoint_id, "base")
        self.assertEqual(len(detector.calls), 1)
        self.assertEqual(Path(detector.calls[0][0]), BASE_CHECKPOINT_PATH)

        score = detector.last_score
        with tempfile.TemporaryDirectory() as tmp:
            expected = Path(tmp) / "expected.jpg"
            cv2.imwrite(str(expected), 255 * score)
            self.assertEqual((self.root / "heatmaps" / "p1.jpg").read_bytes(), expected.read_bytes())
        raw = np.array([[x, y, 2.0] for x, y in ((40, 40), (80, 40), (120, 40), (160, 40))])
        data = self.root / "gnn-dataset"
        self.assertEqual((data / "p1_inputs_unnormalized.txt").read_bytes(), _savetxt_bytes(raw))
        self.assertEqual((data / "p1_inputs_normalized.txt").read_bytes(), _savetxt_bytes(raw / 320))
        self.assertEqual((data / "p1_dims.txt").read_text(), "320.0 240.0")

        provenance = read_provenance(self.root, "p1")
        self.assertEqual(provenance["detection_id"], result.detection_id)
        self.assertTrue(provenance["detection_id"].startswith("base."))
        self.assertEqual(provenance["reason"], "open")
        self.assertEqual(provenance["node_count"], 4)
        self.assertEqual(provenance["heatmap_shape"], [240, 320])
        self.assertEqual(provenance["image"]["w"], 640)
        self.assertFalse(provenance["frozen"])
        self.assertIsNotNone(provenance["served_at"])
        store = self.root / "craft_detection" / "store" / "p1" / result.detection_id
        with np.load(store / "region_score.npz") as npz:
            self.assertEqual(npz["region_score"].dtype, np.float16)
            np.testing.assert_allclose(npz["region_score"], score, atol=1e-3)
        for kind, (pattern, name) in craft_detection.LIVE_FILES.items():
            self.assertEqual((store / name).read_bytes(), (self.root / pattern.format(p="p1")).read_bytes(), kind)
        # Only the opened page was detected.
        self.assertFalse((data / "p2_dims.txt").exists())
        events = (self.root / "active_learning" / "telemetry" / "craft_detection_events.jsonl").read_text()
        self.assertIn('"detected"', events)

    def test_second_open_does_not_detect_again(self):
        with PatchedDetector() as detector:
            first = ensure_page_detected(self.root, "p1", reason="open")
            served_before = read_provenance(self.root, "p1")["served_at"]
            second = ensure_page_detected(self.root, "p1", reason="open")
        self.assertEqual(second.status, "current")
        self.assertEqual(second.detection_id, first.detection_id)
        self.assertEqual(len(detector.calls), 1)
        self.assertGreaterEqual(read_provenance(self.root, "p1")["served_at"], served_before)

    def test_checkpoint_change_redetects_only_unsaved_unfrozen_pages(self):
        with PatchedDetector() as detector:
            for page in ("p1", "p2", "p3"):
                ensure_page_detected(self.root, page, reason="open")
            # p1 is saved (gnn-format written); p2 is frozen but its save failed late.
            write_corrected_graph(self.root, "p1")
            p2_id = read_provenance(self.root, "p2")["detection_id"]
            freeze_page_detection(self.root, "p2", p2_id)
            p1_before = (self.root / "gnn-dataset" / "p1_inputs_normalized.txt").read_bytes()
            calls_before = len(detector.calls)

            c1_path = promote_fake_checkpoint(self.root, "c1")
            p1 = ensure_page_detected(self.root, "p1", reason="open")
            p2 = ensure_page_detected(self.root, "p2", reason="open")
            p3 = ensure_page_detected(self.root, "p3", reason="open")
        self.assertEqual((p1.status, p2.status, p3.status), ("frozen", "frozen", "redetected"))
        self.assertEqual(len(detector.calls), calls_before + 1)
        self.assertEqual(Path(detector.calls[-1][0]), c1_path)
        self.assertEqual(p3.checkpoint_id, "c1")
        self.assertEqual((self.root / "gnn-dataset" / "p1_inputs_normalized.txt").read_bytes(), p1_before)
        self.assertEqual(read_provenance(self.root, "p3")["previous_detection_id"] is not None, True)

    def test_concurrent_opens_detect_once(self):
        detector = FakeDetector(delay=0.3)
        results = []
        with PatchedDetector(detector):
            threads = [
                threading.Thread(target=lambda: results.append(ensure_page_detected(self.root, "p1", reason="open")))
                for _ in range(3)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(len(detector.calls), 1)
        self.assertEqual(sorted(result.status for result in results), ["current", "current", "detected"])
        self.assertEqual(len({result.detection_id for result in results}), 1)

    def test_freeze_restores_the_detection_the_client_loaded(self):
        with PatchedDetector():
            loaded = ensure_page_detected(self.root, "p1", reason="open").detection_id
            loaded_files = {
                kind: (self.root / pattern.format(p="p1")).read_bytes()
                for kind, (pattern, _) in craft_detection.LIVE_FILES.items()
            }
            promote_fake_checkpoint(self.root, "c1")
            newer = ensure_page_detected(self.root, "p1", reason="open")
            self.assertEqual(newer.status, "redetected")
            self.assertNotEqual(
                (self.root / "gnn-dataset" / "p1_inputs_normalized.txt").read_bytes(), loaded_files["normalized"]
            )
            freeze = freeze_page_detection(self.root, "p1", loaded)
        self.assertEqual(freeze.status, "frozen")
        self.assertEqual(freeze.detection_id, loaded)
        self.assertEqual(freeze.restored_from_detection_id, newer.detection_id)
        self.assertTrue(freeze.supervision_usable)
        for kind, (pattern, _) in craft_detection.LIVE_FILES.items():
            self.assertEqual((self.root / pattern.format(p="p1")).read_bytes(), loaded_files[kind], kind)
        provenance = read_provenance(self.root, "p1")
        self.assertEqual(provenance["detection_id"], loaded)
        self.assertEqual(provenance["checkpoint_id"], "base")
        self.assertTrue(provenance["frozen"])
        self.assertTrue(provenance["supervision_usable"])

    def test_unknown_client_id_freezes_live_detection_as_unusable(self):
        with PatchedDetector():
            live = ensure_page_detected(self.root, "p1", reason="open").detection_id
            freeze = freeze_page_detection(self.root, "p1", "base.19990101T000000000000Z.deadbeef")
        self.assertEqual(freeze.detection_id, live)
        self.assertFalse(freeze.supervision_usable)
        self.assertEqual(read_provenance(self.root, "p1")["note"], "client_detection_id_unknown")
        with PatchedDetector():
            missing = freeze_page_detection(self.root, "p2", None)  # never opened: detected at save
        self.assertFalse(missing.supervision_usable)
        self.assertTrue(read_provenance(self.root, "p2")["frozen"])

    def test_refreeze_compares_ids_and_revert_undoes_a_failed_save(self):
        with PatchedDetector() as detector:
            live = ensure_page_detected(self.root, "p1", reason="open").detection_id
            first = freeze_page_detection(self.root, "p1", live)
            again = freeze_page_detection(self.root, "p1", live)
            self.assertEqual(again.status, "already_frozen")
            self.assertTrue(again.supervision_usable)
            # The save failed before writing gnn-format: the freeze is undone.
            self.assertTrue(revert_page_detection_freeze(self.root, "p1", first))
            self.assertFalse(read_provenance(self.root, "p1")["frozen"])
            self.assertEqual(ensure_page_detected(self.root, "p1", reason="open").status, "current")
            # ...but once gnn-format exists the page stays frozen.
            second = freeze_page_detection(self.root, "p1", live)
            write_corrected_graph(self.root, "p1")
            self.assertFalse(revert_page_detection_freeze(self.root, "p1", second))
            self.assertTrue(read_provenance(self.root, "p1")["frozen"])
        self.assertEqual(len(detector.calls), 1)

    def test_prefetch_skips_recently_served_and_frozen_pages(self):
        with PatchedDetector() as detector:
            ensure_page_detected(self.root, "p1", reason="open")
            ensure_page_detected(self.root, "p2", reason="open")
            write_corrected_graph(self.root, "p2")
            promote_fake_checkpoint(self.root, "c1")
            calls = len(detector.calls)
            served = ensure_page_detected(self.root, "p1", reason="prefetch")
            frozen = ensure_page_detected(self.root, "p2", reason="prefetch")
            fresh = ensure_page_detected(self.root, "p3", reason="prefetch")
            self.assertEqual((served.status, served.note), ("skipped", "recently_served"))
            self.assertEqual(frozen.status, "frozen")
            self.assertEqual(fresh.status, "detected")
            self.assertEqual(len(detector.calls), calls + 1)
            self.assertIsNone(read_provenance(self.root, "p3")["served_at"])
            # Served long ago: a prefetch may now bring it up to date.
            provenance = read_provenance(self.root, "p1")
            provenance["served_at"] = (datetime.now(timezone.utc) - timedelta(minutes=11)).isoformat()
            (self.root / "craft_detection" / "pages" / "p1.json").write_text(json.dumps(provenance))
            self.assertEqual(ensure_page_detected(self.root, "p1", reason="prefetch").status, "redetected")

    def test_prefetch_never_waits_for_a_busy_page_or_detector(self):
        with PatchedDetector() as detector:
            lock = craft_detection.shared_file_lock(self.root / "craft_detection" / "locks" / "p1.lock")
            holder_ready, release = threading.Event(), threading.Event()

            def hold():
                with lock:
                    holder_ready.set()
                    release.wait(5)

            thread = threading.Thread(target=hold)
            thread.start()
            holder_ready.wait(5)
            self.assertEqual(ensure_page_detected(self.root, "p1", reason="prefetch").note, "page_busy")
            release.set()
            thread.join()
            with craft_detection._INFERENCE_LOCK:
                busy = ensure_page_detected(self.root, "p2", reason="prefetch")
            self.assertEqual(busy.note, "detector_busy")
        self.assertEqual(detector.calls, [])

    def test_queued_prefetch_detects_the_next_page_in_the_background(self):
        with PatchedDetector() as detector:
            self.assertEqual(craft_detection.queue_prefetch_after(self.root, "p1"), "p2")
            self.assertTrue(craft_detection.wait_for_prefetch_idle(10))
        self.assertEqual(len(detector.calls), 1)
        self.assertEqual(read_provenance(self.root, "p2")["reason"], "prefetch")
        self.assertIsNone(craft_detection.queue_prefetch_after(self.root, "p3"))

    def test_store_keeps_only_the_live_detection_and_its_predecessor(self):
        ids = []
        with PatchedDetector():
            ids.append(ensure_page_detected(self.root, "p1", reason="open").detection_id)
            for checkpoint_id in ("c1", "c2"):
                promote_fake_checkpoint(self.root, checkpoint_id)
                ids.append(ensure_page_detected(self.root, "p1", reason="open").detection_id)
        store = self.root / "craft_detection" / "store" / "p1"
        self.assertEqual(sorted(path.name for path in store.iterdir()), sorted(ids[1:]))

    def test_detection_failure_serves_stale_artifacts_or_raises(self):
        with PatchedDetector():
            first = ensure_page_detected(self.root, "p1", reason="open")
        promote_fake_checkpoint(self.root, "c1")

        def broken(*args, **kwargs):
            raise RuntimeError("detector exploded")

        with PatchedDetector() as detector:
            craft_detection._detect_fn = broken
            stale = ensure_page_detected(self.root, "p1", reason="open")
            self.assertEqual(stale.status, "skipped")
            self.assertEqual(stale.detection_id, first.detection_id)
            with self.assertRaises(RuntimeError):
                ensure_page_detected(self.root, "p2", reason="open")
            self.assertEqual(ensure_page_detected(self.root, "p3", reason="prefetch").status, "skipped")

    def test_cuda_oom_on_open_preempts_training_then_falls_back_to_cpu(self):
        class Orchestrator:
            preempted = 0

            def preempt_for_interactive(self):
                Orchestrator.preempted += 1
                return "job-1"

            def get_job_status(self, job_id):
                return {"state": "queued"}

        devices = []

        def oom_on_gpu(checkpoint_path, image_path, min_distance, device, cache_model=True):
            devices.append(str(device))
            if str(device) != "cpu":
                raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
            return FakeDetector()(checkpoint_path, image_path, min_distance, device)

        with PatchedDetector():
            craft_detection._detect_fn = oom_on_gpu
            craft_detection._preferred_device = lambda checkpoint_path: "cuda:0"
            result = ensure_page_detected(self.root, "p1", reason="open", orchestrator=Orchestrator())
            prefetch = ensure_page_detected(self.root, "p2", reason="prefetch", orchestrator=Orchestrator())
        self.assertEqual(result.status, "detected")
        self.assertIn("cpu_fallback", result.note)
        self.assertEqual(devices[:3], ["cuda:0", "cuda:0", "cpu"])
        self.assertEqual(Orchestrator.preempted, 1)
        self.assertEqual(read_provenance(self.root, "p1")["device"], "cpu")
        self.assertEqual(prefetch.status, "skipped")

    def test_jit_page_listing_uses_resized_images(self):
        write_image(self.root / "images_resized" / ".hidden.jpg")
        self.assertEqual(list_manuscript_page_ids(self.root), ["p1", "p2", "p3"])
        self.assertEqual(craft_detection.next_page_id(self.root, "p2"), "p3")
        self.assertEqual(craft_detection.next_page_id(self.root, None), "p1")


class DetectionInputsTests(unittest.TestCase):
    """Review fix 3: a detection never outlives the inputs it was made from."""

    def setUp(self):
        self.parent = make_temp_dir(self, "inputs")
        self.root = make_jit_manuscript(self.parent)

    def _detector_that_then(self, mutate):
        fake = FakeDetector()

        def detect(*args, **kwargs):
            out = fake(*args, **kwargs)
            mutate()
            return out

        return detect

    def _settings(self, **changes):
        path = self.root / "processing_settings.json"
        settings = json.loads(path.read_text())
        settings.update(changes)
        path.write_text(json.dumps(settings))

    def _assert_nothing_published(self, page="p1"):
        self.assertFalse((self.root / "heatmaps" / f"{page}.jpg").exists())
        self.assertFalse((self.root / "gnn-dataset" / f"{page}_dims.txt").exists())
        self.assertIsNone(read_provenance(self.root, page))
        store = self.root / "craft_detection" / "store" / page
        self.assertEqual(list(store.iterdir()) if store.exists() else [], [])

    def test_a_replaced_image_during_detection_is_never_published(self):
        replace = lambda: write_image(self.root / "images_resized" / "p1.jpg", size=(800, 600))
        with PatchedDetector():
            craft_detection._detect_fn = self._detector_that_then(replace)
            with self.assertRaises(craft_detection.DetectionInputsChanged):
                ensure_page_detected(self.root, "p1", reason="open")
        self._assert_nothing_published()

    def test_changed_min_distance_or_removed_marker_during_detection_is_never_published(self):
        for mutate in (lambda: self._settings(min_distance=25), lambda: self._settings(craft_detection=None)):
            self._settings(min_distance=20, craft_detection=craft_detection.jit_marker())
            with PatchedDetector():
                craft_detection._detect_fn = self._detector_that_then(mutate)
                with self.assertRaises(craft_detection.DetectionInputsChanged):
                    ensure_page_detected(self.root, "p1", reason="open")
                self._settings(min_distance=20, craft_detection=craft_detection.jit_marker())
                craft_detection._detect_fn = self._detector_that_then(lambda: self._settings(min_distance=30))
                self.assertEqual(ensure_page_detected(self.root, "p2", reason="prefetch").status, "skipped")
            self._assert_nothing_published("p1")
            self._assert_nothing_published("p2")

    def test_a_detection_from_other_inputs_is_stale_but_frozen_pages_never_are(self):
        with PatchedDetector() as detector:
            first = ensure_page_detected(self.root, "p1", reason="open")
            ensure_page_detected(self.root, "p2", reason="open")
            write_corrected_graph(self.root, "p2")
            write_image(self.root / "images_resized" / "p1.jpg", size=(800, 600))
            write_image(self.root / "images_resized" / "p2.jpg", size=(800, 600))
            changed_image = ensure_page_detected(self.root, "p1", reason="open")
            self._settings(min_distance=25)
            changed_distance = ensure_page_detected(self.root, "p1", reason="open")
            unchanged = ensure_page_detected(self.root, "p1", reason="open")
            frozen = ensure_page_detected(self.root, "p2", reason="open")
        self.assertEqual(changed_image.status, "redetected")
        self.assertNotEqual(changed_image.detection_id, first.detection_id)
        self.assertEqual(changed_distance.status, "redetected")
        self.assertEqual(unchanged.status, "current")
        self.assertEqual(frozen.status, "frozen")
        provenance = read_provenance(self.root, "p1")
        self.assertEqual(provenance["min_distance"], 25)
        self.assertEqual(provenance["image"]["w"], 800)
        self.assertEqual(len(detector.calls), 4)  # p1 x3, p2 x1


class JitRouteTests(unittest.TestCase):
    """Flask routes: upload, page listing, page open and save on JIT manuscripts."""

    @classmethod
    def setUpClass(cls):
        from tests.backend_app_import import backend_app_module

        cls.app_module = backend_app_module

    def setUp(self):
        self.parent = make_temp_dir(self, "routes")
        self.client = self.app_module.app.test_client()
        self.patches = [
            mock.patch.object(self.app_module, "UPLOAD_FOLDER", str(self.parent)),
            mock.patch.object(self.app_module, "_configure_active_learning_runtime", lambda: None),
        ]
        for patch in self.patches:
            patch.start()
            self.addCleanup(patch.stop)

    def test_upload_resizes_only_and_lists_pages_from_images_resized(self):
        def jpeg(name):
            handle = io.BytesIO()
            from PIL import Image

            Image.new("RGB", (640, 480), "white").save(handle, "JPEG")
            handle.seek(0)
            return handle, name

        with PatchedDetector() as detector, mock.patch("inference.images2points") as bulk:
            response = self.client.post(
                "/upload",
                data={"manuscriptName": "fresh", "longestSide": "3500", "minDistance": "20",
                      "images": [jpeg("b.jpg"), jpeg("a.png")]},
                content_type="multipart/form-data",
            )
            self.assertEqual(response.status_code, 200, response.get_json())
            craft_detection.wait_for_prefetch_idle(10)
        root = self.parent / "fresh"
        self.assertEqual(response.get_json()["pages"], ["a", "b"])
        settings = json.loads((root / "processing_settings.json").read_text())
        self.assertEqual(settings["craft_detection"], {"mode": "jit", "schema_version": 1})
        bulk.assert_not_called()
        # Only the first page is prefetched; nothing was bulk-detected.
        self.assertEqual(len(detector.calls), 1)
        self.assertTrue((root / "gnn-dataset" / "a_dims.txt").is_file())
        self.assertFalse((root / "gnn-dataset" / "b_dims.txt").exists())

        listing = self.client.get("/manuscript/fresh/pages").get_json()
        self.assertEqual(listing["pages"], ["a", "b"])

    def test_legacy_page_listing_is_unchanged(self):
        root = make_legacy_manuscript(self.parent, pages=("p2", "p1"))
        write_image(root / "images_resized" / "undetected.jpg")
        listing = self.client.get(f"/manuscript/{root.name}/pages").get_json()
        self.assertEqual(listing["pages"], ["p1", "p2"])

    def test_craft_status_route_reads_only_and_post_is_409_for_legacy(self):
        root = make_legacy_manuscript(self.parent)
        before = tree_state(self.parent)
        status = self.client.get(f"/manuscript/{root.name}/craft-active-learning").get_json()
        self.assertFalse(status["available"])
        response = self.client.post(f"/manuscript/{root.name}/craft-active-learning", json={"enabled": True})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(tree_state(self.parent), before)

        jit = make_jit_manuscript(self.parent)
        before = tree_state(self.parent)
        status = self.client.get(f"/manuscript/{jit.name}/craft-active-learning").get_json()
        self.assertTrue(status["available"])
        self.assertFalse(status["enabled"])
        self.assertEqual(tree_state(self.parent), before)
        response = self.client.post(f"/manuscript/{jit.name}/craft-active-learning", json={"enabled": True})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["enabled"])
        self.assertTrue(self.client.get(f"/manuscript/{jit.name}/craft-active-learning").get_json()["enabled"])

    def _open(self, root, page):
        graph = {"nodes": [], "edges": [], "dimensions": [640, 480], "from_saved_graph": False}
        with mock.patch.object(self.app_module, "run_gnn_prediction_for_page", return_value=graph), mock.patch.object(
            self.app_module, "_get_manuscript_layout_checkpoint", return_value=("x", "base")
        ), mock.patch.object(
            self.app_module, "_get_manuscript_active_learning_state", return_value={}
        ), mock.patch.object(
            self.app_module, "_get_manuscript_layout_active_learning_state_or_none", return_value=None
        ), mock.patch.object(self.app_module, "_build_page_workflow", return_value={}), mock.patch.object(
            self.app_module, "queue_craft_prefetch_after"
        ) as prefetch:
            response = self.client.get(f"/semi-segment/{root.name}/{page}")
        return response, prefetch

    def test_page_open_detects_and_prefetches_the_next_page(self):
        root = make_jit_manuscript(self.parent)
        with PatchedDetector() as detector:
            response, prefetch = self._open(root, "p1")
        body = response.get_json()
        self.assertEqual(response.status_code, 200, body)
        self.assertEqual(body["craftDetection"]["status"], "detected")
        self.assertEqual(body["craftDetection"]["detection_id"], read_provenance(root, "p1")["detection_id"])
        self.assertTrue(body["craftActiveLearning"]["available"])
        self.assertEqual(len(detector.calls), 1)
        prefetch.assert_called_once()
        self.assertEqual(prefetch.call_args.args[1], "p1")

    def test_legacy_page_open_reports_legacy_and_never_detects(self):
        root = make_legacy_manuscript(self.parent)
        with PatchedDetector() as detector:
            response, _ = self._open(root, "p1")
        body = response.get_json()
        self.assertEqual(body["craftDetection"]["status"], "legacy")
        self.assertFalse(body["craftActiveLearning"]["available"])
        self.assertEqual(detector.calls, [])
        self.assertFalse((root / "craft_detection").exists())

    def _save(self, root, page, detection_id, generate):
        body = {
            "graph": {"nodes": [{"x": 80.0, "y": 80.0, "s": 0.0}], "edges": []},
            "modifications": [],
            "textlineLabels": [-1],
            "textboxLabels": [0],
            "textContent": {},
            "saveIntent": "commit",
            "saveScope": "layout",
            "craftDetectionId": detection_id,
        }
        with mock.patch.object(self.app_module, "generate_xml_and_images_for_page", side_effect=generate), mock.patch.object(
            self.app_module,
            "handle_post_save",
            return_value={"active_learning": {}, "revision": None, "queued_job_ids": []},
        ), mock.patch.object(
            self.app_module,
            "handle_post_layout_save",
            return_value={"layout_active_learning": None, "queued_job_ids": []},
        ), mock.patch.object(self.app_module, "_build_page_workflow", return_value={}), mock.patch.object(
            self.app_module, "record_layout_effort_save"
        ), mock.patch.object(self.app_module, "enqueue_pipeline_visualization"):
            return self.client.post(f"/semi-segment/{root.name}/{page}", json=body)

    def test_save_freezes_detection_and_reverts_when_generation_fails(self):
        root = make_jit_manuscript(self.parent)
        with PatchedDetector():
            detection_id = ensure_page_detected(root, "p1", reason="open").detection_id

            def fail(*args, **kwargs):
                raise RuntimeError("xml generation failed")

            failed = self._save(root, "p1", detection_id, fail)
            self.assertEqual(failed.status_code, 500)
            self.assertFalse(read_provenance(root, "p1")["frozen"])

            def succeed(manuscript_path, page, *args, **kwargs):
                write_corrected_graph(Path(manuscript_path), page, delete_raw=(0,))
                return {"status": "success", "lines": 1}

            saved = self._save(root, "p1", detection_id, succeed)
        body = saved.get_json()
        self.assertEqual(saved.status_code, 200, body)
        self.assertEqual(body["craftDetection"]["status"], "frozen")
        self.assertTrue(body["craftDetection"]["supervision_usable"])
        self.assertTrue(body["craftActiveLearning"]["available"])
        self.assertEqual(body["craftActiveLearningQueuedJobIds"], [])  # toggle is off
        self.assertTrue(read_provenance(root, "p1")["frozen"])


if __name__ == "__main__":
    unittest.main()

"""Unit tests for CRAFT active learning (`app/craft_active_learning_runtime.py`).

Covers the decision of whether and what to train (supervision boundary,
revision identity, node-edit gating, superseded jobs), the training job with
`finetune` monkeypatched (promotion, pruning, parent resolution, detection-map
keys, failure path), routing and deferral. No GPU. Run from app/:

    python -m unittest tests.test_craft_active_learning_unit -v
"""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from tests.craft_test_support import (
    PatchedDetector,
    make_jit_manuscript,
    make_temp_dir,
    promote_fake_checkpoint,
    write_corrected_graph,
)

import active_learning_jobs
import craft_active_learning_runtime as runtime
import craft_detection
from craft_detection import ensure_page_detected, freeze_page_detection, read_provenance
from job_orchestrator import JobOrchestrator, JobPriority, JobType, QueuedJob
from layout_active_learning_runtime import defer_layout_training_for_interactive_work
from manuscript_craft_registry import BASE_CHECKPOINT_PATH, read_registry, update_registry
from craft_finetuning import recipes
from craft_finetuning.geometry import layout_geometry


class _StubOrchestrator:
    def __init__(self):
        self.jobs = []
        self.canceled = []

    def enqueue(self, job):
        self.jobs.append(job)
        return job.job_id

    def get_job_status(self, job_id):
        for job in self.jobs:
            if job.job_id == job_id:
                return {"job_id": job_id, "job_type": str(job.job_type), "state": "queued"}
        return {}

    def cancel(self, job_id, reason, requeue=False):
        self.canceled.append(job_id)


def _graph(nodes):
    return {"nodes": nodes, "edges": []}


class _Base(unittest.TestCase):
    def setUp(self):
        self.parent = make_temp_dir(self, "craft_al")
        self.root = make_jit_manuscript(self.parent, pages=("p1", "p2", "p3", "p4"))
        self.detector_patch = PatchedDetector()
        self.detector = self.detector_patch.__enter__()
        self.addCleanup(self.detector_patch.__exit__, None, None, None)
        # Never fall back to an app-wide orchestrator another test configured:
        # a job queued there would really train.
        state = mock.patch.dict(runtime._RUNTIME_STATE, {"orchestrator": None})
        state.start()
        self.addCleanup(state.stop)

    def corrected_page(self, page, *, delete_raw=(0,), add_nodes=((60.0, 60.0),), client_id="live", boxes=None):
        """Open, correct and freeze a page as a Layout Mode save would (added nodes get drawn boxes)."""
        detection_id = ensure_page_detected(self.root, page, reason="open").detection_id
        freeze_page_detection(self.root, page, detection_id if client_id == "live" else client_id)
        return write_corrected_graph(self.root, page, delete_raw=delete_raw, add_nodes=add_nodes, boxes=boxes)

    def save(self, page, nodes, orchestrator=None, *, intent="commit", scope="layout"):
        return runtime.handle_post_craft_save(
            manuscript=self.root.name,
            page=page,
            save_intent=intent,
            save_scope=scope,
            graph_payload=_graph(nodes),
            manuscript_root=self.root,
            orchestrator=orchestrator,
        )

    def enable(self, orchestrator=None):
        return runtime.set_craft_active_learning_enabled(self.root.name, self.root, True, orchestrator=orchestrator)


class CraftSaveHookTests(_Base):
    def test_supervision_boundary(self):
        nodes = self.corrected_page("p1")
        orchestrator = _StubOrchestrator()
        self.enable(orchestrator)
        for intent, scope, payload_nodes in (("draft", "layout", nodes), ("commit", "text_only", nodes), ("commit", "layout", [])):
            result = self.save("p1", payload_nodes, orchestrator, intent=intent, scope=scope)
            self.assertFalse(result["supervision_present"])
            self.assertEqual(result["queued_job_ids"], [])
        self.assertEqual(read_registry(self.root).page_revisions("p1"), [])

    def test_unfrozen_detection_records_nothing(self):
        ensure_page_detected(self.root, "p1", reason="open")
        nodes = write_corrected_graph(self.root, "p1", delete_raw=(0,))
        result = self.save("p1", nodes, _StubOrchestrator())
        self.assertEqual(result["reason"], "detection_not_frozen")
        self.assertEqual(read_registry(self.root).page_revisions("p1"), [])

    def test_save_records_revision_and_snapshot_load_page_can_read(self):
        nodes = self.corrected_page("p1", boxes={"3": [55.0, 55.0, 65.0, 65.0]})
        result = self.save("p1", nodes)  # toggle off
        self.assertTrue(result["supervision_present"])
        self.assertEqual(result["queued_job_ids"], [])
        self.assertEqual(result["reason"], "craft_learning_disabled")
        revision = read_registry(self.root).latest_revision("p1")
        self.assertEqual(revision["revision_number"], 1)
        self.assertTrue(revision["supervision_usable"])
        self.assertTrue(revision["snapshot_complete"])
        self.assertEqual((revision["node_added_count"], revision["node_deleted_count"]), (1, 1))
        self.assertEqual(revision["detection_id"], read_provenance(self.root, "p1")["detection_id"])

        snapshot = self.root / revision["snapshot"]
        for relative in (
            "images_resized/p1.jpg",
            "processing_settings.json",
            "region_score.npz",
            "gnn-dataset/p1_inputs_normalized.txt",
            "gnn-dataset/p1_inputs_unnormalized.txt",
            "gnn-dataset/p1_dims.txt",
            "layout_analysis_output/gnn-format/p1_inputs_normalized.txt",
            "layout_analysis_output/gnn-format/p1_labels_textline.txt",
            "layout_analysis_output/gnn-format/p1_edges.txt",
            "layout_analysis_output/gnn-format/p1_dims.txt",
            "layout_analysis_output/gnn-format/p1_node_boxes.json",
        ):
            self.assertTrue((snapshot / relative).is_file(), relative)
        from craft_finetuning.pages import load_page

        page = load_page(snapshot, "p1")
        self.assertEqual(page.n_added, 1)
        self.assertEqual(page.n_deleted, 1)
        self.assertFalse(np.isnan(page.node_box[3]).any())

    def test_zero_node_edits_record_a_revision_but_queue_nothing(self):
        orchestrator = _StubOrchestrator()
        self.enable(orchestrator)
        nodes = self.corrected_page("p1", delete_raw=(), add_nodes=())
        result = self.save("p1", nodes, orchestrator)
        self.assertEqual(result["reason"], "no_node_edits")
        self.assertEqual(result["revision"]["node_edit_count"], 0)
        self.assertEqual(orchestrator.jobs, [])
        self.assertEqual(len(read_registry(self.root).page_revisions("p1")), 1)

    def test_an_added_node_without_a_box_is_recorded_but_queues_no_training(self):
        orchestrator = _StubOrchestrator()
        self.enable(orchestrator)
        # an added node without a drawn box is no training signal
        nodes = self.corrected_page("p1", delete_raw=(), add_nodes=((60.0, 60.0),), boxes={})
        result = self.save("p1", nodes, orchestrator)
        self.assertEqual(result["revision"]["node_edit_count"], 1)
        self.assertEqual(result["revision"]["effective_edit_count"], 0)
        self.assertEqual(result["reason"], "no_node_edits")
        self.assertEqual(orchestrator.jobs, [])
        self.assertEqual(read_registry(self.root).training_revisions(), [])

    def test_a_box_drawn_on_missed_ink_next_to_a_deleted_node_trains(self):
        orchestrator = _StubOrchestrator()
        self.enable(orchestrator)
        # delete the raw node at (40, 40) and box ink 7 px below: the box is a gold label and the
        # re-boxed deleted node contributes nothing: one edit, and training is queued.
        nodes = self.corrected_page("p1", delete_raw=(0,), add_nodes=((40.0, 47.0),),
                                    boxes={"3": [36.0, 43.0, 44.0, 51.0]})
        result = self.save("p1", nodes, orchestrator)
        self.assertEqual(result["revision"]["effective_edit_count"], 1)  # the box
        self.assertTrue(result["entered_active_learning"])
        self.assertEqual(len(orchestrator.jobs), 1)

    def test_unusable_detection_is_recorded_but_never_trained(self):
        orchestrator = _StubOrchestrator()
        self.enable(orchestrator)
        nodes = self.corrected_page("p1", client_id="unknown-detection")
        result = self.save("p1", nodes, orchestrator)
        self.assertEqual(result["reason"], "detection_not_usable_for_supervision")
        self.assertFalse(result["revision"]["supervision_usable"])
        self.assertEqual(orchestrator.jobs, [])

    def test_enabled_save_with_edits_queues_one_deferred_job_and_duplicates_queue_none(self):
        orchestrator = _StubOrchestrator()
        self.enable(orchestrator)
        nodes = self.corrected_page("p1")
        first = self.save("p1", nodes, orchestrator)
        self.assertTrue(first["entered_active_learning"])
        self.assertEqual(len(orchestrator.jobs), 1)
        job = orchestrator.jobs[0]
        self.assertEqual(job.job_type, JobType.CRAFT_FINE_TUNE.value)
        self.assertEqual(job.priority, int(JobPriority.BACKGROUND_TRAINING))
        self.assertTrue(job.isolated)
        self.assertEqual(job.resource_name, "gpu")
        self.assertIsNotNone(job.not_before)
        self.assertEqual(job.payload["max_pages"], 24)
        duplicate = self.save("p1", nodes, orchestrator)
        self.assertTrue(duplicate["revision"]["is_duplicate"])
        self.assertEqual(duplicate["reason"], "duplicate_revision")
        self.assertEqual(len(orchestrator.jobs), 1)
        # A real change (one more node edit) is a new revision.
        nodes = write_corrected_graph(self.root, "p1", delete_raw=(0, 1), add_nodes=((60.0, 60.0),))
        third = self.save("p1", nodes, orchestrator)
        self.assertEqual(third["revision"]["revision_number"], 2)

    def test_newer_save_cancels_queued_not_started_craft_jobs(self):
        orchestrator = JobOrchestrator()  # workers never started: jobs stay queued
        orchestrator.set_state_listener(active_learning_jobs.handle_orchestrator_event)
        unrelated = orchestrator.enqueue(
            QueuedJob(job_type=JobType.GNN_FINE_TUNE.value, manuscript="m", manuscript_root="", payload={})
        )
        self.enable(orchestrator)
        first = self.save("p1", self.corrected_page("p1"), orchestrator)
        self.assertEqual(len(read_registry(self.root).pending_jobs()), 1)
        second = self.save("p2", self.corrected_page("p2"), orchestrator)
        self.assertEqual(second["canceled_job_ids"], first["queued_job_ids"])
        self.assertEqual(orchestrator.get_job_status(first["queued_job_ids"][0])["state"], "canceled")
        self.assertEqual(orchestrator.get_job_status(second["queued_job_ids"][0])["state"], "queued")
        self.assertEqual(orchestrator.get_job_status(unrelated)["state"], "queued")
        pending = read_registry(self.root).pending_jobs()
        self.assertEqual([job["job_id"] for job in pending], second["queued_job_ids"])
        status = runtime.summarize_manuscript_craft_active_learning(self.root, orchestrator)
        self.assertEqual(status["code"], "queued")
        self.assertEqual(len(status["pending_jobs"]), 1)

    def test_enabling_with_unlearned_pages_queues_one_job(self):
        self.save("p1", self.corrected_page("p1"))
        self.save("p2", self.corrected_page("p2"))
        orchestrator = _StubOrchestrator()
        status = self.enable(orchestrator)
        self.assertEqual(len(status["queued_job_ids"]), 1)
        self.assertIsNone(orchestrator.jobs[0].not_before)  # the user asked for it
        self.assertEqual(status["untrained_page_count"], 2)
        again = self.enable(orchestrator)  # already enabled: nothing more
        self.assertEqual(again["queued_job_ids"], [])


class CraftTrainingJobTests(_Base):
    def setUp(self):
        super().setUp()
        self.calls = []
        patches = [
            mock.patch.object(runtime, "_finetune", side_effect=self._fake_finetune),
            mock.patch.object(runtime, "_training_device", return_value="cpu"),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.during_training = None
        self.base_fingerprint = self._fingerprint(BASE_CHECKPOINT_PATH)
        self.enable()  # no orchestrator: saves record revisions, jobs are run by hand

    @staticmethod
    def _fingerprint(path):
        stat = Path(path).stat()
        return stat.st_size, stat.st_mtime_ns

    def _fake_finetune(self, pages, cfg, device, **kwargs):
        self.calls.append({"pages": pages, "cfg": cfg, "device": device, **kwargs})
        if self.during_training:
            self.during_training()
        return {"weight": torch.zeros(2)}, {"steps": 1}, object()

    def _payload(self, candidate_id):
        job = runtime._build_job(self.root.name, self.root, {"page_id": "p1", "revision_number": 1})
        payload = dict(job.payload)
        payload["candidate_id"] = candidate_id
        return payload

    def test_job_trains_on_edited_pages_and_promotes(self):
        self.save("p1", self.corrected_page("p1"))
        self.save("p2", self.corrected_page("p2", delete_raw=(), add_nodes=()))  # no edits: excluded
        result = runtime.run_craft_finetune_job(self._payload("cand1"))
        self.assertTrue(result["promoted"])
        self.assertEqual(result["page_ids"], ["p1"])
        call = self.calls[0]
        self.assertIsNone(call["init_checkpoint"])  # base: load_craft(None)
        self.assertIsNone(call["teacher_checkpoint"])
        self.assertEqual(call["cfg"], recipes.recipe_config())
        self.assertIsNone(call["log"])
        self.assertEqual([page.manuscript for page in call["pages"]], [self.root.name])
        self.assertEqual(set(call["detection_maps"]), {f"{self.root.name}/p1"})
        detection_map = call["detection_maps"][f"{self.root.name}/p1"]
        self.assertEqual(detection_map.dtype, np.float32)
        self.assertEqual(detection_map.shape, call["pages"][0].heatmap_shape)

        registry = read_registry(self.root)
        self.assertEqual(registry.active_checkpoint_id(), "cand1")
        self.assertEqual(registry.data["previous_active_checkpoint_id"], "base")
        self.assertIsNone(registry.data["in_flight_candidate_id"])
        checkpoint = self.root / "active_learning" / "craft" / "checkpoints" / "cand1" / "model.pth"
        self.assertTrue(checkpoint.is_file())
        self.assertEqual(set(torch.load(checkpoint, weights_only=True)), {"weight"})
        # The detection sidecar and the training report sit next to the checkpoint.
        sidecar_path = checkpoint.parent / "detection.json"
        sidecar = json.loads(sidecar_path.read_text())
        self.assertEqual(sidecar["schema_version"], 1)
        self.assertEqual((sidecar["checkpoint_id"], sidecar["parent_checkpoint_id"]), ("cand1", "base"))
        self.assertEqual(sidecar["recipe"], "craft_recipe_4")
        self.assertEqual(sidecar["fusion"], recipes.SIDECAR_FUSION)
        self.assertEqual(sidecar["geometry"], layout_geometry(call["pages"]))
        self.assertEqual(sidecar["geometry_pages"], ["p1"])
        record = registry.checkpoint_record("cand1")
        self.assertEqual((record["recipe"], record["detection_sidecar_path"]), ("craft_recipe_4", str(sidecar_path)))
        report = json.loads(Path(record["report_path"]).read_text())
        self.assertEqual((report["recipe"], report["report"]), ("craft_recipe_4", {"steps": 1}))
        self.assertEqual(registry.latest_revision("p1")["consumed_into_checkpoint_id"], "cand1")
        self.assertIsNone(registry.latest_revision("p2")["consumed_into_checkpoint_id"])
        self.assertEqual(craft_detection.resolve_active_checkpoint(self.root), ("cand1", checkpoint.resolve()))
        # The next JIT detection of an unsaved page uses the promoted checkpoint.
        self.assertEqual(ensure_page_detected(self.root, "p3", reason="open").checkpoint_id, "cand1")
        self.assertEqual(self._fingerprint(BASE_CHECKPOINT_PATH), self.base_fingerprint)

    def test_parent_is_the_checkpoint_active_when_the_job_starts(self):
        self.save("p1", self.corrected_page("p1"))
        payload = self._payload("cand1")  # queued while base is active
        promoted_meanwhile = promote_fake_checkpoint(self.root, "c0")
        runtime.run_craft_finetune_job(payload)
        self.assertEqual(self.calls[0]["init_checkpoint"], str(promoted_meanwhile.resolve()))
        self.assertEqual(self.calls[0]["teacher_checkpoint"], str(promoted_meanwhile.resolve()))
        registry = read_registry(self.root)
        self.assertEqual(registry.data["previous_active_checkpoint_id"], "c0")
        self.assertEqual(registry.checkpoint_record("cand1")["parent_checkpoint_id"], "c0")

    def test_promotion_prunes_unreachable_checkpoints_only_under_the_craft_root(self):
        self.save("p1", self.corrected_page("p1"))
        checkpoints = self.root / "active_learning" / "craft" / "checkpoints"
        for candidate_id in ("cand1", "cand2", "cand3"):
            runtime.run_craft_finetune_job(self._payload(candidate_id))
        self.assertFalse((checkpoints / "cand1").exists())  # weights and sidecar
        for kept in ("cand2", "cand3"):
            self.assertTrue((checkpoints / kept / "model.pth").is_file())
            self.assertEqual(json.loads((checkpoints / kept / "detection.json").read_text())["checkpoint_id"], kept)
        self.assertEqual(json.loads((checkpoints / "cand3" / "detection.json").read_text())["parent_checkpoint_id"], "cand2")
        registry = read_registry(self.root)
        self.assertEqual(registry.checkpoint_record("cand1")["status"], "pruned")
        self.assertEqual(registry.active_checkpoint_id(), "cand3")
        self.assertTrue(BASE_CHECKPOINT_PATH.is_file())
        self.assertEqual(self._fingerprint(BASE_CHECKPOINT_PATH), self.base_fingerprint)

    def test_revision_recorded_during_training_survives_promotion(self):
        self.save("p1", self.corrected_page("p1"))
        nodes = self.corrected_page("p2")
        self.during_training = lambda: self.save("p2", nodes)
        runtime.run_craft_finetune_job(self._payload("cand1"))
        registry = read_registry(self.root)
        self.assertEqual(registry.active_checkpoint_id(), "cand1")
        p2 = registry.latest_revision("p2")
        self.assertIsNotNone(p2)
        self.assertIsNone(p2["consumed_into_checkpoint_id"])  # not part of this step
        self.assertEqual([revision["page_id"] for revision in registry.unconsumed_training_revisions()], ["p2"])

    def test_failure_keeps_active_checkpoint_and_removes_partial_output(self):
        self.save("p1", self.corrected_page("p1"))
        runtime.run_craft_finetune_job(self._payload("cand1"))

        def boom():
            raise RuntimeError("training diverged")

        self.during_training = boom
        with self.assertRaises(RuntimeError):
            runtime.run_craft_finetune_job(self._payload("cand2"))
        registry = read_registry(self.root)
        self.assertEqual(registry.active_checkpoint_id(), "cand1")
        self.assertIsNone(registry.data["in_flight_candidate_id"])
        self.assertIsNone(registry.checkpoint_record("cand2"))
        craft_root = self.root / "active_learning" / "craft"
        self.assertFalse((craft_root / "checkpoints" / "cand2").exists())
        self.assertFalse((craft_root / "training" / "cand2").exists())
        self.assertTrue((craft_root / "checkpoints" / "cand1" / "model.pth").is_file())

    def test_job_without_edited_pages_promotes_nothing(self):
        self.save("p1", self.corrected_page("p1", delete_raw=(), add_nodes=()))
        result = runtime.run_craft_finetune_job(self._payload("cand1"))
        self.assertFalse(result["promoted"])
        self.assertEqual(self.calls, [])
        self.assertEqual(read_registry(self.root).active_checkpoint_id(), "base")

    def test_training_page_cap_keeps_the_most_recent_pages(self):
        for page in ("p1", "p2", "p3"):
            self.save(page, self.corrected_page(page))
        self.assertEqual(self._payload("cand1")["max_pages"], runtime.MAX_TRAINING_PAGES)
        with mock.patch.object(runtime, "MAX_TRAINING_PAGES", 2):
            payload = self._payload("cand1")
        runtime.run_craft_finetune_job(payload)
        self.assertEqual(sorted(page.page_id for page in self.calls[0]["pages"]), ["p2", "p3"])


class CraftReviewFixTests(_Base):
    """Toggle-off, snapshot pruning and status labels."""

    def _real_orchestrator(self):
        orchestrator = JobOrchestrator()  # workers never started: jobs stay queued
        orchestrator.set_state_listener(active_learning_jobs.handle_orchestrator_event)
        self.addCleanup(orchestrator.shutdown_workers)
        return orchestrator

    # ---- 1. turning learning off stops work that has not been promoted ----

    def test_turning_learning_off_cancels_queued_jobs_and_on_requeues(self):
        orchestrator = self._real_orchestrator()
        self.enable(orchestrator)
        queued = self.save("p1", self.corrected_page("p1"), orchestrator)["queued_job_ids"]
        self.assertEqual(len(queued), 1)
        off = runtime.set_craft_active_learning_enabled(self.root.name, self.root, False, orchestrator=orchestrator)
        self.assertEqual(off["canceled_job_ids"], queued)
        self.assertFalse(off["enabled"])
        self.assertEqual(orchestrator.get_job_status(queued[0])["state"], "canceled")
        self.assertEqual(read_registry(self.root).pending_jobs(), [])
        on = self.enable(orchestrator)  # the unlearned page is queued again
        self.assertEqual(len(on["queued_job_ids"]), 1)
        self.assertEqual(orchestrator.get_job_status(on["queued_job_ids"][0])["state"], "queued")

    def _run_job_with_fake_training(self, during_training=None):
        calls = []

        def fake_finetune(pages, cfg, device, **kwargs):
            calls.append(kwargs)
            if during_training:
                during_training()
            return {"weight": torch.zeros(1)}, {"steps": 1}, object()

        payload = dict(runtime._build_job(self.root.name, self.root, {"page_id": "p1", "revision_number": 1}).payload)
        payload["candidate_id"] = "cand_off"
        with mock.patch.object(runtime, "_finetune", side_effect=fake_finetune), mock.patch.object(
            runtime, "_training_device", return_value="cpu"
        ):
            return runtime.run_craft_finetune_job(payload), calls

    def test_job_does_nothing_when_learning_is_off_when_it_starts(self):
        self.save("p1", self.corrected_page("p1"))  # toggle off: revision only
        result, calls = self._run_job_with_fake_training()
        self.assertEqual((result["promoted"], result["reason"]), (False, "disabled"))
        self.assertEqual(calls, [])
        self.assertIsNone(read_registry(self.root).data.get("in_flight_candidate_id"))

    def test_job_discards_its_candidate_when_learning_is_turned_off_while_it_trains(self):
        self.enable()
        self.save("p1", self.corrected_page("p1"))
        turn_off = lambda: runtime.set_craft_active_learning_enabled(self.root.name, self.root, False)
        result, calls = self._run_job_with_fake_training(during_training=turn_off)
        self.assertEqual(len(calls), 1)
        self.assertEqual((result["promoted"], result["reason"]), (False, "disabled_during_training"))
        registry = read_registry(self.root)
        self.assertEqual(registry.active_checkpoint_id(), "base")
        self.assertIsNone(registry.checkpoint_record("cand_off"))
        self.assertIsNone(registry.data["in_flight_candidate_id"])
        self.assertEqual(registry.data["in_flight_revision_refs"], [])
        self.assertIsNone(registry.latest_revision("p1")["consumed_into_checkpoint_id"])
        craft_root = self.root / "active_learning" / "craft"
        self.assertFalse((craft_root / "checkpoints" / "cand_off").exists())
        self.assertFalse((craft_root / "training" / "cand_off").exists())

    # ---- 2. revision snapshots are pruned -----------------------------------

    def _snapshot(self, page, number):
        return self.root / "active_learning" / "craft" / "revisions" / page / f"rev_{number:04d}"

    def test_older_snapshots_are_pruned_unless_a_job_may_read_them(self):
        self.save("p1", self.corrected_page("p1"))
        self.assertTrue(self._snapshot("p1", 1).is_dir())
        second = self.save("p1", write_corrected_graph(self.root, "p1", delete_raw=(0, 1), add_nodes=((60.0, 60.0),)))
        self.assertEqual(second["pruned_snapshot_revisions"], [1])
        self.assertFalse(self._snapshot("p1", 1).exists())
        self.assertFalse(read_registry(self.root).find_revision("p1", 1)["snapshot_complete"])

        # A running job reads revision 2: it survives the next save.
        with update_registry(self.root) as registry:
            registry.set_in_flight("cand_running", [{"page_id": "p1", "revision_number": 2}])
        third = self.save("p1", write_corrected_graph(self.root, "p1", delete_raw=(0, 1, 2), add_nodes=((60.0, 60.0),)))
        self.assertEqual(third["pruned_snapshot_revisions"], [])
        self.assertTrue(self._snapshot("p1", 2).is_dir())
        with update_registry(self.root) as registry:
            registry.clear_in_flight("cand_running")
            # ...and a queued job that names revision 3 protects that one.
            registry.enqueue_pending_job(
                {"job_id": "queued-1", "job_type": "craft_fine_tune", "page_id": "p1", "revision_number": 3}
            )
        fourth = self.save("p1", write_corrected_graph(self.root, "p1", delete_raw=(1,), add_nodes=((70.0, 70.0),)))
        self.assertEqual(fourth["pruned_snapshot_revisions"], [2])
        self.assertTrue(self._snapshot("p1", 3).is_dir())
        self.assertTrue(self._snapshot("p1", 4).is_dir())
        self.assertEqual(
            [(r["page_id"], r["revision_number"]) for r in read_registry(self.root).training_revisions()],
            [("p1", 4)],
        )

    def test_the_latest_usable_snapshot_survives_newer_unusable_revisions(self):
        self.save("p2", self.corrected_page("p2"))
        live = read_provenance(self.root, "p2")["detection_id"]
        freeze_page_detection(self.root, "p2", "a-client-that-loaded-something-else")  # now unusable
        self.assertNotEqual(read_provenance(self.root, "p2")["supervision_usable"], True)
        self.save("p2", write_corrected_graph(self.root, "p2", delete_raw=(0, 1), add_nodes=((60.0, 60.0),)))
        self.save("p2", write_corrected_graph(self.root, "p2", delete_raw=(0, 2), add_nodes=((60.0, 60.0),)))
        self.assertTrue(self._snapshot("p2", 1).is_dir())  # still what training would use
        self.assertFalse(self._snapshot("p2", 2).exists())
        self.assertTrue(self._snapshot("p2", 3).is_dir())
        self.assertEqual(read_registry(self.root).latest_usable_revision("p2")["detection_id"], live)

    # ---- 5. status labels ----------------------------------------------------

    def _status_event(self, event_name, job_id, state, **extra):
        job = runtime._build_job(self.root.name, self.root, {"page_id": "p1", "revision_number": 1})
        status = {
            "job_id": job_id,
            "job_type": job.job_type,
            "state": state,
            "priority": job.priority,
            "created_at": job.created_at,
            "payload": job.payload,
            **extra,
        }
        with mock.patch.object(craft_detection, "queue_prefetch"):
            active_learning_jobs.handle_orchestrator_event(event_name, status)
        return read_registry(self.root).get_status()

    def test_a_newly_queued_job_never_downgrades_a_running_status(self):
        self._status_event("queued", "job-a", "queued")
        self.assertEqual(self._status_event("started", "job-a", "running")["code"], "running")
        self.assertEqual(self._status_event("queued", "job-b", "queued")["code"], "running")
        # job-a finishes while job-b waits: the status says more is coming.
        after_a = self._status_event("completed", "job-a", "completed", result={"promoted": True, "page_ids": ["p1"]})
        self.assertEqual(after_a["code"], "queued")
        self.assertEqual(after_a["label"], "Waiting to learn character detection from corrected pages")
        self._status_event("started", "job-b", "running")
        after_b = self._status_event("completed", "job-b", "completed", result={"promoted": True, "page_ids": ["p1", "p2"]})
        self.assertEqual((after_b["code"], after_b["label"]), ("idle", "Character detector improved from 2 pages"))


class CraftRoutingAndEventTests(_Base):
    def test_isolated_jobs_route_to_the_craft_runtime(self):
        with mock.patch.object(runtime, "run_craft_finetune_job", return_value={"promoted": False}) as run:
            self.assertEqual(active_learning_jobs.dispatch_isolated_job("craft_fine_tune", {"x": 1}), {"promoted": False})
        run.assert_called_once_with({"x": 1})
        with self.assertRaises(KeyError):
            active_learning_jobs.dispatch_isolated_job("craft_batch_infer", {})

    def test_events_mirror_into_the_craft_registry_and_promotion_prefetches(self):
        self.enable()
        ensure_page_detected(self.root, "p2", reason="open")  # last opened page
        job = runtime._build_job(self.root.name, self.root, {"page_id": "p1", "revision_number": 1})
        status = {
            "job_id": job.job_id,
            "job_type": job.job_type,
            "state": "queued",
            "priority": job.priority,
            "created_at": job.created_at,
            "payload": job.payload,
        }
        active_learning_jobs.handle_orchestrator_event("queued", status)
        self.assertEqual(read_registry(self.root).get_status()["code"], "queued")
        active_learning_jobs.handle_orchestrator_event("started", dict(status, state="running"))
        self.assertEqual(read_registry(self.root).pending_jobs()[0]["state"], "running")
        # Preempted for a page open: still pending, back in the queue.
        active_learning_jobs.handle_orchestrator_event("canceled", dict(status, state="requeued"))
        self.assertEqual(read_registry(self.root).pending_jobs()[0]["state"], "queued")
        with mock.patch.object(craft_detection, "queue_prefetch") as prefetch:
            active_learning_jobs.handle_orchestrator_event(
                "completed", dict(status, state="completed", result={"promoted": True, "page_ids": ["p1"]})
            )
        self.assertEqual(read_registry(self.root).pending_jobs(), [])
        self.assertEqual(read_registry(self.root).get_status()["label"], "Character detector improved from 1 page")
        prefetch.assert_called_once()
        self.assertEqual(prefetch.call_args.args[1], "p3")  # the page after the last-opened one
        # Layout and OCR events never touch the CRAFT registry.
        before = read_registry(self.root).snapshot()
        runtime.handle_orchestrator_event("queued", dict(status, job_type=JobType.GNN_FINE_TUNE.value))
        self.assertEqual(read_registry(self.root).snapshot(), before)

    def test_interactive_deferral_includes_craft_jobs_but_not_ocr(self):
        orchestrator = JobOrchestrator()
        try:
            craft_job = orchestrator.enqueue(
                QueuedJob(job_type=JobType.CRAFT_FINE_TUNE.value, manuscript="m", manuscript_root=str(self.root), payload={})
            )
            ocr_job = orchestrator.enqueue(
                QueuedJob(job_type=JobType.OCR_FINE_TUNE.value, manuscript="m", manuscript_root=str(self.root), payload={})
            )
            moved = defer_layout_training_for_interactive_work(orchestrator=orchestrator, delay_seconds=30)
            self.assertEqual(moved, [craft_job])
            self.assertIsNotNone(orchestrator.get_job_status(craft_job)["not_before"])
            self.assertIsNone(orchestrator.get_job_status(ocr_job)["not_before"])
            self.assertEqual(
                runtime.defer_craft_training_for_interactive_work(orchestrator=orchestrator, delay_seconds=60), [craft_job]
            )
        finally:
            orchestrator.shutdown_workers()

    def test_status_never_writes(self):
        before = sorted(str(path) for path in self.root.rglob("*"))
        status = runtime.summarize_manuscript_craft_active_learning(self.root)
        self.assertTrue(status["available"])
        self.assertEqual(status["active_checkpoint_id"], "base")
        self.assertEqual(sorted(str(path) for path in self.root.rglob("*")), before)


if __name__ == "__main__":
    unittest.main()

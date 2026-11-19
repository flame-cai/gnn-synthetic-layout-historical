"""Manuscript-local CRAFT (character detector) active learning.

The third lineage, next to OCR (`ocr_active_learning_runtime`) and the layout
GNN (`layout_active_learning_runtime`), and like them a separate opt-in. It is
available only for manuscripts uploaded in just-in-time detection mode
(`craft_detection.py`); for every other manuscript each function here reports
"unavailable" and writes nothing.

Loop:

1. A Layout Mode commit save (same supervision boundary as layout learning)
   freezes the page's raw detection (`craft_detection.freeze_page_detection`).
2. `handle_post_craft_save` records a revision (always, deduplicated by a hash
   over the corrected nodes, line labels, drawn node boxes and the frozen
   detection id) and snapshots a mini manuscript root that
   `craft_finetuning.pages.load_page` reads unchanged, plus an fp16 copy of the
   region score the page was detected with (rounding at most ~5e-4; fine-tuning
   uses it as the teacher map for the page's targets). Older snapshots of the
   page are pruned unless a running or queued job may still read them.
3. If the toggle is on and the page has at least one node edit (raw CRAFT
   peaks versus corrected nodes, as `load_page` diffs them), one
   `craft_fine_tune` job is queued; queued-not-started CRAFT jobs of the same
   manuscript are cancelled first, because every step replays all pages.
4. The job (an isolated child process; skipped while the toggle is off) resolves the active checkpoint at
   start, fine-tunes it on the latest usable revision of each edited page (the
   24 most recent), writes the checkpoint's detection sidecar (recipe, its
   fusion settings, and the layout geometry of the training pages), and
   promotes the result. Later JIT detections use it: as a replacement for the
   base detector, or, when the recipe enables fusion, as an editor of the base
   detection (`craft_detection`, anchored detection).

Inference outranks training: jobs wait out the same `not_before` head start as
layout jobs, page opens never wait for training, and a page open that runs out
of GPU memory preempts the running job (`craft_detection._run_detection`).
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import sys
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import craft_detection
from craft_detection import is_jit_manuscript, read_provenance
from job_orchestrator import JobOrchestrator, JobPriority, JobType, QueuedJob
from manuscript_craft_registry import (
    BASE_CHECKPOINT_ID,
    ManuscriptCraftRegistry,
    read_registry,
    replace_atomic_with_retry,
    training_edit_count,
    update_registry,
    utc_now_iso,
    write_checkpoint_sidecar,
    write_json_atomic,
)
from telemetry import append_jsonl


REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

CRAFT_JOB_TYPES = frozenset({JobType.CRAFT_FINE_TUNE.value})

_RECIPE_ENV = "CRAFT_RUNTIME_RECIPE_REVISION"
_MAX_TRAINING_PAGES_ENV = "CRAFT_RUNTIME_MAX_TRAINING_PAGES"
DEFAULT_MAX_TRAINING_PAGES = 24
_TRAINING_START_DELAY_ENV = "CRAFT_RUNTIME_TRAINING_START_DELAY_SECONDS"
DEFAULT_TRAINING_START_DELAY_SECONDS = 25.0
_PRUNE_CHECKPOINTS_ENV = "CRAFT_RUNTIME_PRUNE_OBSOLETE_CHECKPOINTS"

UNAVAILABLE_LABEL = "Only for manuscripts uploaded with just-in-time character detection"
IDLE_LABEL = "Not improving character detection right now"

_RUNTIME_STATE: dict = {"orchestrator": None}

# gnn-format files a revision snapshot copies (the first four are required).
_SNAPSHOT_GNN_FORMAT_SUFFIXES = (
    "_inputs_normalized.txt",
    "_inputs_unnormalized.txt",
    "_labels_textline.txt",
    "_dims.txt",
    "_edges.txt",
    "_labels_textbox.txt",
    "_node_boxes.json",
)
_REQUIRED_GNN_FORMAT_SUFFIXES = _SNAPSHOT_GNN_FORMAT_SUFFIXES[:4]


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------


def configure_runtime(orchestrator: JobOrchestrator | None = None) -> None:
    if orchestrator is not None:
        _RUNTIME_STATE["orchestrator"] = orchestrator
        from active_learning_jobs import handle_orchestrator_event

        orchestrator.set_state_listener(handle_orchestrator_event)
        orchestrator.start_workers()


def _get_orchestrator(orchestrator=None):
    return orchestrator or _RUNTIME_STATE.get("orchestrator")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return default


def _env_flag_enabled(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() not in {"0", "false", "no", "off"}


def max_training_pages() -> int:
    try:
        return max(1, int(os.environ.get(_MAX_TRAINING_PAGES_ENV) or DEFAULT_MAX_TRAINING_PAGES))
    except ValueError:
        return DEFAULT_MAX_TRAINING_PAGES


def _deferred_start_timestamp() -> str | None:
    delay = _env_float(_TRAINING_START_DELAY_ENV, DEFAULT_TRAINING_START_DELAY_SECONDS)
    if delay <= 0:
        return None
    return (datetime.now(timezone.utc) + timedelta(seconds=delay)).isoformat()


def runtime_recipe_name() -> str:
    """`CRAFT_RUNTIME_RECIPE_REVISION`, else `recipes.RUNTIME_CRAFT_RECIPE`
    (``craft_recipe_4`` since 2026-11-19: drawn boxes as gold labels, and the
    fine-tuned checkpoint detects alone; ``craft_recipe_3`` from 2026-11-18;
    ``craft_recipe_2`` from 2026-11-14; ``craft_recipe_1`` before)."""
    explicit = (os.environ.get(_RECIPE_ENV) or "").strip()
    if explicit:
        return explicit
    from craft_finetuning import recipes

    return str(recipes.RUNTIME_CRAFT_RECIPE)


def _safe_slug(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in str(value))


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


def _job_still_pending(job: dict, orchestrator) -> bool:
    if orchestrator is None:
        return True
    status = orchestrator.get_job_status(str(job.get("job_id"))) or {}
    return str(status.get("state") or "") in {"queued", "running", "requeued"}


def _unavailable_payload() -> dict:
    return {
        "available": False,
        "reason": "legacy_manuscript",
        "enabled": False,
        "code": "unavailable",
        "label": UNAVAILABLE_LABEL,
        "active_checkpoint_id": BASE_CHECKPOINT_ID,
        "trained_page_count": 0,
        "untrained_page_count": 0,
        "pending_jobs": [],
    }


def _status_payload(registry: ManuscriptCraftRegistry, orchestrator=None) -> dict:
    pending = [job for job in registry.pending_jobs() if _job_still_pending(job, orchestrator)]
    status = registry.get_status()
    code = str(status.get("code") or "idle")
    label = str(status.get("label") or IDLE_LABEL)
    if code in {"queued", "running"} and not pending:
        code, label = "idle", IDLE_LABEL
    checkpoint_id, _ = registry.resolve_active_checkpoint()
    return {
        "available": True,
        "reason": None,
        "enabled": registry.is_enabled(),
        "code": code,
        "label": label,
        "active_checkpoint_id": checkpoint_id,
        "trained_page_count": len(registry.trained_page_ids()),
        "untrained_page_count": len(registry.unconsumed_training_revisions()),
        "pending_jobs": pending,
    }


def summarize_manuscript_craft_active_learning(manuscript_root: str | Path, orchestrator=None) -> dict:
    """Status for the GUI; never writes (no registry is created by asking)."""
    root = Path(manuscript_root)
    if not is_jit_manuscript(root):
        return _unavailable_payload()
    return _status_payload(read_registry(root), _get_orchestrator(orchestrator))


def defer_craft_training_for_interactive_work(orchestrator=None, delay_seconds: float | None = None) -> list[str]:
    orchestrator = _get_orchestrator(orchestrator)
    if orchestrator is None or not hasattr(orchestrator, "defer_queued_jobs"):
        return []
    delay = _env_float(_TRAINING_START_DELAY_ENV, DEFAULT_TRAINING_START_DELAY_SECONDS) if delay_seconds is None else float(delay_seconds)
    return orchestrator.defer_queued_jobs(delay, job_types=set(CRAFT_JOB_TYPES))


# ---------------------------------------------------------------------------
# supervision, revisions and snapshots
# ---------------------------------------------------------------------------


def is_craft_supervision(save_intent: str, save_scope: str, graph_payload: dict | None) -> bool:
    """Same boundary as layout learning: a Layout Mode commit save with nodes."""
    return (
        str(save_intent or "") == "commit"
        and str(save_scope or "") == "layout"
        and len((graph_payload or {}).get("nodes") or []) > 0
    )


def _gnn_format_dir(manuscript_root: Path) -> Path:
    return manuscript_root / "layout_analysis_output" / "gnn-format"


def build_craft_revision_hash(manuscript_root: Path, page_id: str, detection_id: str | None) -> str:
    """Corrected nodes, line labels, drawn node boxes (if any), and the frozen detection."""
    digest = hashlib.sha256()
    gnn_format = _gnn_format_dir(manuscript_root)
    for suffix in ("_inputs_normalized.txt", "_labels_textline.txt", "_node_boxes.json"):
        path = gnn_format / f"{page_id}{suffix}"
        digest.update(suffix.encode("utf-8"))
        digest.update(path.read_bytes() if path.is_file() else b"<absent>")
    digest.update(b"detection_id:" + str(detection_id or "").encode("utf-8"))
    return digest.hexdigest()


def _snapshot_revision(
    manuscript_root: Path, page_id: str, snapshot_root: Path, detection_id: str
) -> None:
    """A mini manuscript root `craft_finetuning.pages.load_page` reads unchanged.

    Written to a temporary directory and renamed into place, so a snapshot is
    either complete or absent.
    """
    tmp_root = snapshot_root.with_name(f".{snapshot_root.name}.{secrets.token_hex(4)}.tmp")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    try:
        copies = [
            (manuscript_root / "images_resized" / f"{page_id}.jpg", tmp_root / "images_resized" / f"{page_id}.jpg", True),
            (manuscript_root / "processing_settings.json", tmp_root / "processing_settings.json", True),
            (
                craft_detection.region_score_path(manuscript_root, page_id, detection_id),
                tmp_root / craft_detection.REGION_SCORE_FILENAME,
                True,
            ),
            (
                manuscript_root / "layout_analysis_output" / "page-xml-format" / f"{page_id}.xml",
                tmp_root / "layout_analysis_output" / "page-xml-format" / f"{page_id}.xml",
                False,
            ),
        ]
        for suffix in ("_inputs_normalized.txt", "_inputs_unnormalized.txt", "_dims.txt"):
            copies.append(
                (manuscript_root / "gnn-dataset" / f"{page_id}{suffix}", tmp_root / "gnn-dataset" / f"{page_id}{suffix}", True)
            )
        for suffix in _SNAPSHOT_GNN_FORMAT_SUFFIXES:
            copies.append(
                (
                    _gnn_format_dir(manuscript_root) / f"{page_id}{suffix}",
                    tmp_root / "layout_analysis_output" / "gnn-format" / f"{page_id}{suffix}",
                    suffix in _REQUIRED_GNN_FORMAT_SUFFIXES,
                )
            )
        for source, target, required in copies:
            if not source.is_file():
                if required:
                    raise FileNotFoundError(f"Cannot snapshot CRAFT revision of {page_id}: missing {source}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        if snapshot_root.exists():
            shutil.rmtree(snapshot_root)
        snapshot_root.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp_root, snapshot_root)
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def _prune_page_snapshots(registry: ManuscriptCraftRegistry, page_id: str, newest_revision_number: int) -> list[int]:
    """Delete the page's revision snapshots older than ``newest_revision_number``
    that training can no longer use.

    Kept: the page's latest usable revision (the only one a job selects) and
    any revision a running or queued job references. Only ever deletes
    ``active_learning/craft/revisions/<page>/rev_NNNN`` directories. Caller holds
    the registry lock.
    """
    revisions_root = registry.revisions_root.resolve()
    page_dir = registry.revisions_root / str(page_id)
    if not page_dir.is_dir():
        return []
    keep = {int(newest_revision_number)}
    latest_usable = registry.latest_usable_revision(page_id)
    if latest_usable is not None:
        keep.add(int(latest_usable["revision_number"]))
    keep |= {
        int(ref["revision_number"])
        for ref in registry.protected_revision_refs()
        if str(ref.get("page_id")) == str(page_id)
    }
    pruned = []
    for entry in sorted(page_dir.iterdir()):
        if not entry.is_dir() or not entry.name.startswith("rev_"):
            continue
        try:
            number = int(entry.name[len("rev_"):])
        except ValueError:
            continue
        if number in keep or number >= int(newest_revision_number):
            continue
        resolved = entry.resolve()
        try:
            resolved.relative_to(revisions_root)
        except ValueError:
            continue
        if resolved == revisions_root or resolved.parent.parent != revisions_root:
            continue
        shutil.rmtree(entry, ignore_errors=True)
        revision = registry.find_revision(page_id, number)
        if revision is not None:
            revision["snapshot_complete"] = False
            revision["snapshot_pruned_at"] = utc_now_iso()
        pruned.append(number)
    return pruned


def count_node_edits(snapshot_root: Path, page_id: str) -> dict:
    """Raw CRAFT peaks versus corrected nodes, exactly as fine-tuning sees them, and the edits the
    runtime recipe's targets keep (``effective_edit_count``: moves resolved), which gate training."""
    from craft_finetuning.pages import load_page

    page = load_page(snapshot_root, page_id)
    raw_edits = int(page.n_added + page.n_deleted)
    return {
        "node_count": int(len(page.nodes_xy)),
        "raw_node_count": int(len(page.raw_xy)),
        "node_added_count": int(page.n_added),
        "node_deleted_count": int(page.n_deleted),
        "node_edit_count": raw_edits,
        "effective_edit_count": _effective_edit_count(snapshot_root, page, raw_edits),
    }


def _effective_edit_count(snapshot_root: Path, page, raw_edits: int) -> int:
    """Suppressed, merged, split and pasted edits of the page's target under the runtime recipe
    (0 when every edit is a move). Falls back to the raw count if the target cannot be built."""
    if raw_edits < 1:
        return 0
    region_score = snapshot_root / craft_detection.REGION_SCORE_FILENAME
    if not region_score.exists():
        return raw_edits
    try:
        from craft_finetuning.recipes import recipe_config
        from craft_finetuning.targets import build_page_target

        with np.load(region_score) as npz:
            teacher = np.asarray(npz["region_score"], dtype=np.float32)
        counts = build_page_target(page, teacher, recipe_config(runtime_recipe_name()).target).counts
        return int(sum(int(counts.get(key, 0)) for key in ("suppressed", "merged", "split", "pasted")))
    except Exception:
        traceback.print_exc()
        return raw_edits


def _revision_ref(revision: dict) -> dict:
    return {"page_id": str(revision["page_id"]), "revision_number": int(revision["revision_number"])}


# ---------------------------------------------------------------------------
# job construction and queueing
# ---------------------------------------------------------------------------


def _build_job(manuscript: str, manuscript_root: Path, trigger: dict | None, defer_start: bool = True) -> QueuedJob:
    trigger = trigger or {}
    # Absolute, so the child and the listener agree on the root (and its lock)
    # whatever the working directory.
    manuscript_root = Path(manuscript_root).resolve()
    page_slug = _safe_slug(trigger.get("page_id") or "pages")
    revision_number = int(trigger.get("revision_number") or 0)
    candidate_id = f"craft_{page_slug}_r{revision_number:04d}_{secrets.token_hex(3)}"
    return QueuedJob(
        job_type=JobType.CRAFT_FINE_TUNE.value,
        manuscript=manuscript,
        manuscript_root=str(manuscript_root),
        priority=int(JobPriority.BACKGROUND_TRAINING),
        resource_name="gpu",
        isolated=True,
        payload={
            "job_type": JobType.CRAFT_FINE_TUNE.value,
            "manuscript": manuscript,
            "manuscript_root": str(manuscript_root),
            "candidate_id": candidate_id,
            "page_id": trigger.get("page_id"),
            "revision_number": trigger.get("revision_number"),
            "max_pages": max_training_pages(),
        },
        not_before=_deferred_start_timestamp() if defer_start else None,
    )


def _cancel_superseded_jobs(
    manuscript_root: Path, orchestrator, reason: str = "superseded_by_newer_craft_save"
) -> list[str]:
    """Cancel this manuscript's queued, not-yet-started CRAFT jobs.

    Used when a newer save supersedes them (each step replays every page) and
    when the toggle is turned off.
    """
    if orchestrator is None or not hasattr(orchestrator, "cancel"):
        return []
    canceled = []
    for job in read_registry(manuscript_root).pending_jobs():
        job_id = str(job.get("job_id"))
        status = orchestrator.get_job_status(job_id) or {}
        if str(status.get("job_type") or job.get("job_type")) not in CRAFT_JOB_TYPES:
            continue
        if str(status.get("state") or "") != "queued":
            continue
        orchestrator.cancel(job_id, reason=reason, requeue=False)
        canceled.append(job_id)
    return canceled


def _queue_training(manuscript: str, manuscript_root: Path, trigger: dict | None, orchestrator, defer_start=True) -> tuple[list[str], list[str]]:
    if orchestrator is None:
        return [], []
    canceled = _cancel_superseded_jobs(manuscript_root, orchestrator)
    job_id = orchestrator.enqueue(_build_job(manuscript, manuscript_root, trigger, defer_start=defer_start))
    return [job_id], canceled


def handle_post_craft_save(
    *,
    manuscript: str,
    page: str,
    save_intent: str,
    save_scope: str,
    graph_payload: dict | None,
    manuscript_root: str | Path,
    orchestrator=None,
) -> dict:
    """Record a CRAFT revision for a supervised save and queue training if wanted.

    Called after the layout artifacts are written. Never raises for a legacy
    manuscript and never writes anything for one.
    """
    root = Path(manuscript_root)
    orchestrator = _get_orchestrator(orchestrator)
    result = {
        "available": is_jit_manuscript(root),
        "supervision_present": False,
        "revision": None,
        "entered_active_learning": False,
        "queued_job_ids": [],
        "canceled_job_ids": [],
        "reason": None,
    }
    if not result["available"]:
        result["reason"] = "legacy_manuscript"
        result["craft_active_learning"] = _unavailable_payload()
        return result
    if not is_craft_supervision(save_intent, save_scope, graph_payload):
        result["reason"] = "not_a_layout_commit"
        result["craft_active_learning"] = summarize_manuscript_craft_active_learning(root, orchestrator)
        return result

    provenance = read_provenance(root, page) or {}
    gnn_format = _gnn_format_dir(root)
    missing = [s for s in _REQUIRED_GNN_FORMAT_SUFFIXES if not (gnn_format / f"{page}{s}").is_file()]
    if not provenance.get("frozen") or missing:
        result["reason"] = "detection_not_frozen" if not provenance.get("frozen") else f"missing_graph_files:{missing}"
        result["craft_active_learning"] = summarize_manuscript_craft_active_learning(root, orchestrator)
        return result

    detection_id = str(provenance.get("detection_id") or "")
    usable = bool(provenance.get("supervision_usable"))
    content_hash = build_craft_revision_hash(root, page, detection_id)
    with update_registry(root) as registry:
        revision, is_duplicate = registry.record_page_revision(
            page,
            {
                "content_hash": content_hash,
                "save_intent": str(save_intent),
                "detection_id": detection_id,
                "detector_checkpoint_id": provenance.get("checkpoint_id"),
                "supervision_usable": usable,
                "snapshot_complete": False,
                "node_count": len((graph_payload or {}).get("nodes") or []),
            },
        )
        enabled = registry.is_enabled()
        snapshot_root = registry.revision_snapshot_root(page, revision["revision_number"])
    result["supervision_present"] = True

    # A duplicate whose snapshot failed earlier gets another attempt, and then
    # counts as fresh: otherwise that page could never become training data.
    retry_snapshot = is_duplicate and not revision.get("snapshot_complete")
    if not is_duplicate or retry_snapshot:
        snapshot_changes: dict = {}
        try:
            _snapshot_revision(root, page, snapshot_root, detection_id)
            snapshot_changes["snapshot"] = str(snapshot_root.relative_to(root))
            snapshot_changes.update(count_node_edits(snapshot_root, page))
            snapshot_changes["snapshot_complete"] = True
        except Exception as exc:  # the revision stays, unusable for training
            traceback.print_exc()
            snapshot_changes.update({"snapshot_complete": False, "snapshot_error": str(exc)})
        with update_registry(root) as registry:
            registry.update_revision(page, revision["revision_number"], **snapshot_changes)
            if snapshot_changes.get("snapshot_complete"):
                result["pruned_snapshot_revisions"] = _prune_page_snapshots(
                    registry, page, revision["revision_number"]
                )
            revision = registry.find_revision(page, revision["revision_number"]) or revision
            revision = dict(revision)
        if retry_snapshot and revision.get("snapshot_complete"):
            is_duplicate = False

    trains = (
        not is_duplicate
        and enabled
        and usable
        and bool(revision.get("snapshot_complete"))
        and training_edit_count(revision) >= 1
    )
    if trains:
        queued, canceled = _queue_training(manuscript, root, _revision_ref(revision), orchestrator)
        result.update(entered_active_learning=bool(queued), queued_job_ids=queued, canceled_job_ids=canceled)
    if is_duplicate:
        result["reason"] = "duplicate_revision"
    elif not usable:
        result["reason"] = "detection_not_usable_for_supervision"
    elif not trains and training_edit_count(revision) < 1:
        result["reason"] = "no_node_edits"
    elif not enabled:
        result["reason"] = "craft_learning_disabled"

    result["revision"] = {
        key: revision.get(key)
        for key in (
            "page_id",
            "revision_number",
            "detection_id",
            "supervision_usable",
            "node_edit_count",
            "effective_edit_count",
            "node_added_count",
            "node_deleted_count",
            "snapshot_complete",
        )
    }
    result["revision"]["is_duplicate"] = bool(is_duplicate)
    append_jsonl(
        root / "active_learning" / "telemetry" / "craft_learning_events.jsonl",
        {
            "event": "craft_save",
            "recorded_at": utc_now_iso(),
            "manuscript": manuscript,
            "page_id": str(page),
            "revision": result["revision"],
            "enabled": enabled,
            "queued_job_ids": result["queued_job_ids"],
            "canceled_job_ids": result["canceled_job_ids"],
            "reason": result["reason"],
        },
    )
    result["craft_active_learning"] = summarize_manuscript_craft_active_learning(root, orchestrator)
    return result


def set_craft_active_learning_enabled(
    manuscript: str, manuscript_root: str | Path, enabled: bool, orchestrator=None
) -> dict:
    """Store the toggle server-side; enabling with unlearned pages queues one job.

    Raises `PermissionError` for a legacy manuscript (the route answers 409).
    """
    root = Path(manuscript_root)
    if not is_jit_manuscript(root):
        raise PermissionError("CRAFT learning is only available for manuscripts uploaded with JIT detection")
    orchestrator = _get_orchestrator(orchestrator)
    with update_registry(root) as registry:
        was_enabled = registry.is_enabled()
        registry.set_enabled(bool(enabled))
        pending = [job for job in registry.pending_jobs() if _job_still_pending(job, orchestrator)]
        unconsumed = registry.unconsumed_training_revisions()
    queued: list[str] = []
    canceled: list[str] = []
    if not enabled:
        # Off means off for work that has not started; a job already running
        # checks the toggle again before it promotes and discards its result.
        canceled = _cancel_superseded_jobs(root, orchestrator, reason="craft_learning_disabled")
    elif not was_enabled and unconsumed and not pending:
        queued, _ = _queue_training(manuscript, root, _revision_ref(unconsumed[0]), orchestrator, defer_start=False)
    payload = summarize_manuscript_craft_active_learning(root, orchestrator)
    payload["queued_job_ids"] = queued
    payload["canceled_job_ids"] = canceled
    return payload


# ---------------------------------------------------------------------------
# orchestrator event mirroring (runs in the Flask process)
# ---------------------------------------------------------------------------


def _job_label(state: str, payload: dict) -> str:
    if state == "running":
        return "Learning character detection from corrected pages"
    if state == "queued":
        return "Waiting to learn character detection from corrected pages"
    return f"Character detection learning: {state.replace('_', ' ')}"


def handle_orchestrator_event(event_name: str, job_status: dict) -> None:
    job_type = str((job_status or {}).get("job_type") or "")
    if job_type not in CRAFT_JOB_TYPES:
        return
    payload = dict(job_status.get("payload") or {})
    manuscript_root = payload.get("manuscript_root") or job_status.get("manuscript_root")
    if not manuscript_root or not is_jit_manuscript(manuscript_root):
        return
    job_id = str(job_status["job_id"])
    result = dict(job_status.get("result") or {})

    def others(registry):
        return [job for job in registry.pending_jobs() if str(job.get("job_id")) != job_id]

    def another_running(registry) -> bool:
        return any(str(job.get("state")) == "running" for job in others(registry))

    with update_registry(manuscript_root) as registry:
        if event_name == "queued":
            registry.enqueue_pending_job(
                {
                    "job_id": job_id,
                    "job_type": job_type,
                    "page_id": payload.get("page_id"),
                    "revision_number": payload.get("revision_number"),
                    "candidate_id": payload.get("candidate_id"),
                    "priority": job_status.get("priority"),
                    "state": job_status.get("state"),
                    "created_at": job_status.get("created_at"),
                }
            )
            # Never downgrade the status of a job that is running to "queued".
            if not another_running(registry):
                registry.set_status("queued", _job_label("queued", payload), job_id=job_id)
        elif event_name == "started":
            registry.update_pending_job(job_id, state="running", started_at=job_status.get("started_at"))
            registry.set_status("running", _job_label("running", payload), job_id=job_id)
        elif event_name == "requeued" or (event_name == "canceled" and job_status.get("state") == "requeued"):
            # Preempted by interactive work; it runs again from the start.
            registry.update_pending_job(job_id, state="queued", requeued_at=utc_now_iso())
            if not another_running(registry):
                registry.set_status("queued", "Paused for page reading; will resume", job_id=job_id)
        elif event_name in {"completed", "failed", "canceled"}:
            registry.remove_pending_job(job_id)
            remaining = registry.pending_jobs()
            if event_name == "completed" and remaining:
                # Newer corrections are still waiting: keep saying so.
                state = "running" if any(str(job.get("state")) == "running" for job in remaining) else "queued"
                registry.set_status(
                    state,
                    _job_label(state, payload),
                    job_id=str(remaining[0].get("job_id")),
                    previous_job_id=job_id,
                    previous_promoted=bool(result.get("promoted")),
                )
            elif event_name == "completed" and result.get("promoted"):
                count = len(result.get("page_ids") or [])
                registry.set_status(
                    "idle", f"Character detector improved from {count} page{'s' if count != 1 else ''}", job_id=job_id
                )
            elif event_name == "completed":
                registry.set_status("idle", IDLE_LABEL, job_id=job_id, reason=result.get("reason"))
            elif event_name == "failed":
                registry.set_status(
                    "failed",
                    "Could not improve character detection from saved corrections",
                    job_id=job_id,
                    error=job_status.get("error"),
                )
            elif not registry.pending_jobs():
                registry.set_status("idle", IDLE_LABEL, job_id=job_id, canceled=job_status.get("cancel_reason"))
    append_jsonl(
        Path(manuscript_root) / "active_learning" / "telemetry" / "job_events.jsonl",
        {
            "event": event_name,
            "recorded_at": utc_now_iso(),
            "job_id": job_id,
            "job_type": job_type,
            "state": job_status.get("state"),
            "manuscript": job_status.get("manuscript"),
            "page_id": payload.get("page_id"),
            "revision_number": payload.get("revision_number"),
            "error": job_status.get("error"),
            "cancel_reason": job_status.get("cancel_reason"),
        },
    )
    if event_name == "completed" and result.get("promoted"):
        # The next page the user is likely to open gets the new detector now.
        root = Path(manuscript_root)
        craft_detection.queue_prefetch_after(
            root, craft_detection.last_opened_page(root), orchestrator=_get_orchestrator()
        )


# ---------------------------------------------------------------------------
# training job (isolated child process)
# ---------------------------------------------------------------------------


def _training_device():
    from segmentation.segment_graph import get_least_used_gpu

    return get_least_used_gpu()


def _recipe_config(name: str):
    from craft_finetuning.recipes import recipe_config

    return recipe_config(name)


def _finetune(pages, cfg, device, **kwargs):
    from craft_finetuning.train import finetune

    return finetune(pages, cfg, device, **kwargs)


def _recipe_fusion(name: str) -> dict:
    """The recipe's detection-time settings (``FusionConfig`` fields)."""
    from craft_finetuning.recipes import fusion_config

    return fusion_config(name).to_dict()


def _layout_geometry(pages) -> dict | None:
    from craft_finetuning.geometry import layout_geometry

    return layout_geometry(pages)


def _load_training_pages(manuscript_root: Path, manuscript: str, revisions: list[dict]):
    from craft_finetuning.pages import load_page

    pages, maps, refs = [], {}, []
    for revision in revisions:
        page_id = str(revision["page_id"])
        snapshot_root = manuscript_root / str(revision["snapshot"])
        page = load_page(snapshot_root, page_id)
        # load_page names the page after its root directory, which for a
        # snapshot is rev_NNNN; the detection-map key needs the manuscript.
        page.manuscript = manuscript
        with np.load(snapshot_root / craft_detection.REGION_SCORE_FILENAME) as npz:
            maps[f"{manuscript}/{page_id}"] = np.asarray(npz["region_score"], dtype=np.float32)
        pages.append(page)
        refs.append(_revision_ref(revision))
    return pages, maps, refs


def _prune_obsolete_checkpoints(registry: ManuscriptCraftRegistry) -> dict:
    """Delete checkpoint directories the fallback ladder can no longer reach.

    Only ever under `active_learning/craft/checkpoints/`; base, active, previous
    active, the in-flight candidate and anything a pending job names survive.
    """
    summary = {"enabled": _env_flag_enabled(_PRUNE_CHECKPOINTS_ENV, True), "pruned_checkpoint_ids": [], "errors": []}
    if not summary["enabled"]:
        return summary
    protected = registry.protected_checkpoint_ids()
    summary["protected_checkpoint_ids"] = sorted(protected)
    checkpoints_root = registry.checkpoints_root.resolve()
    for checkpoint_id, record in list((registry.data.get("checkpoints") or {}).items()):
        if checkpoint_id in protected or record.get("kind") == "base" or record.get("status") == "pruned":
            continue
        checkpoint_dir = registry.checkpoints_root / str(checkpoint_id)
        try:
            checkpoint_dir.resolve().relative_to(checkpoints_root)
            if checkpoint_dir.resolve() == checkpoints_root:
                continue
        except ValueError:
            continue
        try:
            if checkpoint_dir.is_dir():
                shutil.rmtree(checkpoint_dir)
        except OSError as exc:
            summary["errors"].append({"checkpoint_id": checkpoint_id, "error": str(exc)})
            continue
        record["status_before_prune"] = record.get("status")
        record["status"] = "pruned"
        record["pruned_at"] = utc_now_iso()
        summary["pruned_checkpoint_ids"].append(checkpoint_id)
    registry.data["last_checkpoint_prune_summary"] = summary
    return summary


def _remove_tree_under(path: Path, root: Path) -> None:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return
    if path.resolve() != root.resolve() and path.exists():
        shutil.rmtree(path, ignore_errors=True)


def run_craft_finetune_job(job_payload: dict) -> dict:
    """Continue the active CRAFT checkpoint on every edited page, then promote it."""
    import torch

    from profiling import summarize_gpu_job, write_profile_summary

    root = Path(job_payload["manuscript_root"])
    manuscript = str(job_payload.get("manuscript") or root.name)
    candidate_id = str(job_payload["candidate_id"])
    max_pages = int(job_payload.get("max_pages") or max_training_pages())

    # Selected under the registry lock, which also records what this job reads,
    # so snapshot pruning by a concurrent save cannot remove it. The parent is
    # whatever is promoted when the job starts, not when it was queued.
    with update_registry(root) as start_registry:
        enabled = start_registry.is_enabled()
        parent_id, parent_path = start_registry.resolve_active_checkpoint()
        revisions = start_registry.training_revisions(max_pages) if enabled else []
        if revisions:
            start_registry.set_in_flight(candidate_id, [_revision_ref(revision) for revision in revisions])
    if not enabled:
        return {"promoted": False, "reason": "disabled", "page_ids": [], "candidate_id": candidate_id}
    if not revisions:
        return {"promoted": False, "reason": "no_training_pages", "page_ids": [], "candidate_id": candidate_id}
    parent_arg = None if parent_id == BASE_CHECKPOINT_ID else str(parent_path)
    candidate_dir = start_registry.checkpoints_root / candidate_id
    training_dir = start_registry.training_root / candidate_id
    tmp_checkpoint = candidate_dir / f".model.pth.{secrets.token_hex(4)}.tmp"
    try:
        pages, maps, refs = _load_training_pages(root, manuscript, revisions)
        recipe_name = runtime_recipe_name()
        cfg = _recipe_config(recipe_name)
        fusion = _recipe_fusion(recipe_name)  # resolved before training, so a bad entry fails fast
        device = _training_device()
        if getattr(device, "type", str(device)) == "cuda" and torch.cuda.is_available():
            torch.cuda.set_device(device)

        def run():
            return _finetune(
                pages,
                cfg,
                device,
                init_checkpoint=parent_arg,
                teacher_checkpoint=parent_arg,
                detection_maps=maps,
                log=None,
            )

        (state, report, model), profile = summarize_gpu_job(
            "craft_fine_tune",
            {
                "job_type": JobType.CRAFT_FINE_TUNE.value,
                "candidate_id": candidate_id,
                "parent_checkpoint_id": parent_id,
                "page_count": len(pages),
                "recipe": recipe_name,
            },
            run,
        )
        del model
        write_profile_summary(start_registry.profiling_root, "craft_fine_tune", profile)

        candidate_dir.mkdir(parents=True, exist_ok=True)
        torch.save(state, tmp_checkpoint)
        checkpoint_path = candidate_dir / "model.pth"
        replace_atomic_with_retry(tmp_checkpoint, checkpoint_path)
        # Written before promotion, so no detection can use the checkpoint
        # without it; it shares the checkpoint directory, so promotion keeps it
        # and pruning or a failure removes it with the weights.
        sidecar_path = write_checkpoint_sidecar(
            checkpoint_path,
            {
                "checkpoint_id": candidate_id,
                "parent_checkpoint_id": parent_id,
                "recipe": recipe_name,
                "fusion": fusion,
                "geometry": _layout_geometry(pages),
                "geometry_pages": [ref["page_id"] for ref in refs],
                "created_at": utc_now_iso(),
            },
        )
        report_path = training_dir / "report.json"
        write_json_atomic(
            report_path,
            {
                "candidate_id": candidate_id,
                "parent_checkpoint_id": parent_id,
                "recipe": recipe_name,
                "revision_refs": refs,
                "report": report,
            },
        )
        summary = {
            "passed": True,
            "reason": "direct_promote_after_training",
            "parent_checkpoint_id": parent_id,
            "page_count": len(refs),
            "recipe": recipe_name,
        }
        with update_registry(root) as registry:
            # Turned off while this job trained: the user no longer wants the
            # detector to change, so the candidate is discarded, not promoted.
            disabled_meanwhile = not registry.is_enabled()
            if disabled_meanwhile:
                registry.clear_in_flight(candidate_id)
            else:
                registry.mark_candidate(
                    {
                        "candidate_id": candidate_id,
                        "checkpoint_path": checkpoint_path,
                        "parent_checkpoint_id": parent_id,
                        "page_ids": [ref["page_id"] for ref in refs],
                        "revision_refs": refs,
                        "recipe": recipe_name,
                        "report_path": str(report_path),
                        "detection_sidecar_path": str(sidecar_path),
                    }
                )
                registry.promote_candidate(candidate_id, summary)
                registry.mark_revisions_consumed(refs, candidate_id)
                prune_summary = _prune_obsolete_checkpoints(registry)
        if disabled_meanwhile:
            _remove_tree_under(candidate_dir, start_registry.checkpoints_root)
            _remove_tree_under(training_dir, start_registry.training_root)
            return {
                "promoted": False,
                "reason": "disabled_during_training",
                "candidate_id": candidate_id,
                "page_ids": [ref["page_id"] for ref in refs],
            }
        return {
            "promoted": True,
            "candidate_id": candidate_id,
            "checkpoint_path": str(checkpoint_path),
            "parent_checkpoint_id": parent_id,
            "page_ids": [ref["page_id"] for ref in refs],
            "promotion_summary": summary,
            "pruned_checkpoint_ids": prune_summary.get("pruned_checkpoint_ids", []),
        }
    except BaseException:
        if tmp_checkpoint.exists():
            tmp_checkpoint.unlink()
        _remove_tree_under(candidate_dir, start_registry.checkpoints_root)
        _remove_tree_under(training_dir, start_registry.training_root)
        try:
            with update_registry(root) as registry:
                registry.clear_in_flight(candidate_id)
                record = registry.checkpoint_record(candidate_id)
                if record is not None and record.get("status") == "candidate":
                    record["status"] = "failed"
        except Exception:
            traceback.print_exc()
        raise


def dispatch_isolated_job(job_type: str, payload: dict) -> dict:
    if str(job_type) == JobType.CRAFT_FINE_TUNE.value:
        return run_craft_finetune_job(payload)
    raise KeyError(f"Unsupported isolated CRAFT active-learning job type: {job_type}")

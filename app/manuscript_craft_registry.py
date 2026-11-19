"""Manuscript-local registry for CRAFT (character detector) active learning.

The third lineage, next to OCR (`manuscript_ocr_registry`) and the layout GNN
(`manuscript_layout_registry`). It exists only for manuscripts uploaded in
just-in-time detection mode (see `craft_detection.py`); a legacy manuscript
never gets one.

    active_learning/craft/registry.json
    active_learning/craft/registry.lock
    active_learning/craft/checkpoints/<checkpoint_id>/model.pth
    active_learning/craft/checkpoints/<checkpoint_id>/detection.json   detection sidecar
    active_learning/craft/revisions/<page>/rev_NNNN/     mini manuscript root
    active_learning/craft/training/<candidate_id>/
    active_learning/craft/profiling/

The detection sidecar records the recipe a checkpoint was trained with, how
JIT detection uses it (anchored detection or not) and the layout geometry of
its training pages. It lives in the checkpoint's own directory, so promotion
(which only moves registry pointers) keeps it, and pruning removes it together
with the weights. Checkpoints trained before it existed have none and replace
the base detector, as before.

Two rules differ from the other two registries, deliberately:

* **Reading never writes.** `read_registry` returns defaults when the file is
  absent and resolves the checkpoint fallback ladder without saving it, so a
  status poll or a page open cannot create or rewrite state.
* **Every load-modify-save holds the registry lock.** `update_registry` takes a
  `filelock.FileLock` on `registry.lock`, reloads the file inside the lock,
  yields the registry for mutation, and writes it back atomically. The Flask
  process and a training child therefore cannot lose each other's updates (the
  stale-copy problem the layout child has when it saves a registry it loaded at
  job start).
"""
from __future__ import annotations

import copy
import json
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import filelock


SCHEMA_VERSION = 1
APP_ROOT = Path(__file__).resolve().parent
BASE_CHECKPOINT_PATH = APP_ROOT / "segmentation" / "pretrained_unet_craft" / "craft_mlt_25k.pth"
BASE_CHECKPOINT_ID = "base"
DETECTION_SIDECAR_FILENAME = "detection.json"
DETECTION_SIDECAR_SCHEMA_VERSION = 1
REGISTRY_LOCK_TIMEOUT_SECONDS = 120.0

_ATOMIC_WRITE_RETRIES = 10
_ATOMIC_WRITE_RETRY_DELAY_SECONDS = 0.05

_LOCKS: dict[str, filelock.FileLock] = {}
_LOCKS_GUARD = threading.Lock()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def shared_file_lock(path: str | Path, timeout: float = -1) -> filelock.FileLock:
    """One `FileLock` instance per path in this process.

    The same instance is reentrant within a thread and exclusive across
    threads (filelock keeps per-thread state) and across processes (flock).
    Two *different* instances on one path in one thread would deadlock, which
    is why callers must share this one.
    """
    key = str(Path(path).resolve())
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            Path(key).parent.mkdir(parents=True, exist_ok=True)
            lock = filelock.FileLock(key, timeout=timeout)
            _LOCKS[key] = lock
        return lock


def replace_atomic_with_retry(tmp_path: Path, target_path: Path) -> None:
    last_error = None
    for attempt in range(_ATOMIC_WRITE_RETRIES):
        try:
            os.replace(tmp_path, target_path)
            return
        except PermissionError as exc:
            last_error = exc
            if attempt == _ATOMIC_WRITE_RETRIES - 1:
                break
            time.sleep(_ATOMIC_WRITE_RETRY_DELAY_SECONDS)
    if last_error is not None:
        raise last_error


def write_json_atomic(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        replace_atomic_with_retry(tmp_path, path)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except FileNotFoundError:
            pass


def craft_runtime_root(manuscript_root: str | Path) -> Path:
    return Path(manuscript_root) / "active_learning" / "craft"


def checkpoint_sidecar_path(checkpoint_path: str | Path) -> Path:
    """``checkpoints/<id>/detection.json`` next to ``checkpoints/<id>/model.pth``."""
    return Path(checkpoint_path).parent / DETECTION_SIDECAR_FILENAME


def write_checkpoint_sidecar(checkpoint_path: str | Path, payload: dict) -> Path:
    path = checkpoint_sidecar_path(checkpoint_path)
    write_json_atomic(path, {"schema_version": DETECTION_SIDECAR_SCHEMA_VERSION, **payload})
    return path


def read_checkpoint_sidecar(checkpoint_path: str | Path) -> dict | None:
    """A fine-tuned checkpoint's detection sidecar; None if absent or unreadable.
    Never call it for the pretrained base, which has none."""
    try:
        payload = json.loads(checkpoint_sidecar_path(checkpoint_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _initial_payload(manuscript_root: Path) -> dict:
    base_record = {
        "checkpoint_id": BASE_CHECKPOINT_ID,
        "path": str(BASE_CHECKPOINT_PATH),
        "kind": "base",
        "status": "active",
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "manuscript_root": str(Path(manuscript_root).resolve()),
        "active_learning_enabled": False,
        "status": {"code": "idle", "label": "Not improving character detection right now", "details": {}},
        "base_checkpoint": dict(base_record),
        "active_checkpoint_id": BASE_CHECKPOINT_ID,
        "previous_active_checkpoint_id": None,
        "in_flight_candidate_id": None,
        "checkpoints": {BASE_CHECKPOINT_ID: dict(base_record)},
        "page_revisions": {},
        "pending_jobs": [],
        "last_successful_promotion_summary": None,
    }


def training_edit_count(revision: dict) -> int:
    """Node edits a revision brings to CRAFT training: the edits its targets keep under the runtime
    recipe (moves resolved; ``effective_edit_count``, recorded since 2026-11-18), else the raw count
    of added plus deleted nodes for revisions recorded before."""
    value = revision.get("effective_edit_count")
    return int(value if value is not None else (revision.get("node_edit_count") or 0))


class ManuscriptCraftRegistry:
    def __init__(self, manuscript_root: str | Path, data: dict):
        self.manuscript_root = Path(manuscript_root)
        self.runtime_root = craft_runtime_root(self.manuscript_root)
        self.registry_path = self.runtime_root / "registry.json"
        self.lock_path = self.runtime_root / "registry.lock"
        self.checkpoints_root = self.runtime_root / "checkpoints"
        self.revisions_root = self.runtime_root / "revisions"
        self.training_root = self.runtime_root / "training"
        self.profiling_root = self.runtime_root / "profiling"
        self.telemetry_root = self.manuscript_root / "active_learning" / "telemetry"
        self.data = data
        # The base path always follows this checkout, never a recorded path, so
        # moving the repository cannot strand the fallback ladder.
        base = self.data.setdefault("base_checkpoint", {})
        base.update({"checkpoint_id": BASE_CHECKPOINT_ID, "path": str(BASE_CHECKPOINT_PATH), "kind": "base"})
        self.data.setdefault("checkpoints", {}).setdefault(BASE_CHECKPOINT_ID, {}).update(base)

    @property
    def exists_on_disk(self) -> bool:
        return self.registry_path.is_file()

    def snapshot(self) -> dict:
        return copy.deepcopy(self.data)

    # ---- enablement and status (reads) -----------------------------------

    def is_enabled(self) -> bool:
        return bool(self.data.get("active_learning_enabled", False))

    def get_status(self) -> dict:
        return dict(
            self.data.get("status")
            or {"code": "idle", "label": "Not improving character detection right now", "details": {}}
        )

    # ---- checkpoints (reads) ----------------------------------------------

    def checkpoint_record(self, checkpoint_id: str | None) -> dict | None:
        if not checkpoint_id:
            return None
        return (self.data.get("checkpoints") or {}).get(str(checkpoint_id))

    def active_checkpoint_id(self) -> str:
        return str(self.data.get("active_checkpoint_id") or BASE_CHECKPOINT_ID)

    def resolve_active_checkpoint(self) -> tuple[str, Path]:
        """Active, then previous active, then the pretrained base; never writes."""
        for checkpoint_id in (
            self.data.get("active_checkpoint_id"),
            self.data.get("previous_active_checkpoint_id"),
            BASE_CHECKPOINT_ID,
        ):
            record = self.checkpoint_record(checkpoint_id)
            if not record:
                continue
            path = Path(record.get("path") or "")
            if str(checkpoint_id) == BASE_CHECKPOINT_ID:
                return BASE_CHECKPOINT_ID, BASE_CHECKPOINT_PATH
            if str(record.get("status") or "") in {"pruned", "failed", "rejected"}:
                continue
            if path.is_file():
                return str(checkpoint_id), path
        return BASE_CHECKPOINT_ID, BASE_CHECKPOINT_PATH

    # ---- checkpoints (mutations; call inside update_registry) -------------

    def mark_candidate(self, payload: dict) -> None:
        payload = dict(payload)
        checkpoint_id = str(payload["candidate_id"])
        record = {
            "checkpoint_id": checkpoint_id,
            "path": str(Path(payload["checkpoint_path"]).resolve()),
            "status": "candidate",
            "kind": "fine_tuned",
            "parent_checkpoint_id": payload.get("parent_checkpoint_id"),
            "page_ids": list(payload.get("page_ids") or []),
            "revision_refs": copy.deepcopy(list(payload.get("revision_refs") or [])),
            "recipe": payload.get("recipe"),
            "report_path": payload.get("report_path"),
            "detection_sidecar_path": payload.get("detection_sidecar_path"),
            "created_at": payload.get("created_at") or utc_now_iso(),
        }
        self.data.setdefault("checkpoints", {})[checkpoint_id] = record
        self.data["in_flight_candidate_id"] = checkpoint_id

    def promote_candidate(self, candidate_id: str, summary: dict) -> None:
        candidate = self.checkpoint_record(candidate_id)
        if candidate is None:
            raise KeyError(f"Unknown CRAFT candidate checkpoint: {candidate_id}")
        previous_active = self.data.get("active_checkpoint_id")
        candidate["status"] = "active"
        candidate["promoted_at"] = utc_now_iso()
        candidate["promotion_summary"] = copy.deepcopy(summary)
        if previous_active and previous_active != candidate_id:
            previous_record = self.checkpoint_record(previous_active)
            if previous_record is not None and previous_record.get("kind") != "base":
                previous_record["status"] = "previous_active"
        self.data["previous_active_checkpoint_id"] = previous_active
        self.data["active_checkpoint_id"] = str(candidate_id)
        self.data["in_flight_candidate_id"] = None
        self.data["in_flight_revision_refs"] = []
        self.data["last_successful_promotion_summary"] = copy.deepcopy(summary)

    def set_in_flight(self, candidate_id: str, revision_refs: list[dict]) -> None:
        """The running job's candidate and the revision snapshots it reads."""
        self.data["in_flight_candidate_id"] = str(candidate_id)
        self.data["in_flight_revision_refs"] = copy.deepcopy(list(revision_refs))

    def clear_in_flight(self, candidate_id: str) -> None:
        if self.data.get("in_flight_candidate_id") == candidate_id:
            self.data["in_flight_candidate_id"] = None
            self.data["in_flight_revision_refs"] = []

    def protected_checkpoint_ids(self) -> set[str]:
        protected = {
            BASE_CHECKPOINT_ID,
            str(self.data.get("active_checkpoint_id") or ""),
            str(self.data.get("previous_active_checkpoint_id") or ""),
            str(self.data.get("in_flight_candidate_id") or ""),
        }
        for job in self.data.get("pending_jobs") or []:
            for key in ("candidate_id", "parent_checkpoint_id"):
                if job.get(key):
                    protected.add(str(job[key]))
        return {value for value in protected if value and value != "None"}

    # ---- page revisions ---------------------------------------------------

    def page_revisions(self, page_id: str) -> list[dict]:
        return copy.deepcopy((self.data.get("page_revisions") or {}).get(str(page_id), []))

    def latest_revision(self, page_id: str) -> dict | None:
        revisions = (self.data.get("page_revisions") or {}).get(str(page_id), [])
        return copy.deepcopy(revisions[-1]) if revisions else None

    def find_revision(self, page_id: str, revision_number: int) -> dict | None:
        for revision in (self.data.get("page_revisions") or {}).get(str(page_id), []):
            if int(revision["revision_number"]) == int(revision_number):
                return revision
        return None

    def record_page_revision(self, page_id: str, payload: dict) -> tuple[dict, bool]:
        """Append a revision unless it repeats the page's latest one.

        Returns ``(revision, is_duplicate)``; a duplicate returns the existing
        record and changes nothing.
        """
        page_id = str(page_id)
        revisions = self.data.setdefault("page_revisions", {}).setdefault(page_id, [])
        latest = revisions[-1] if revisions else None
        if latest is not None and str(latest.get("content_hash")) == str(payload["content_hash"]):
            return copy.deepcopy(latest), True
        revision = dict(payload)
        revision.update(
            {
                "page_id": page_id,
                "revision_number": (int(latest["revision_number"]) + 1) if latest else 1,
                "created_at": payload.get("created_at") or utc_now_iso(),
                "consumed_into_checkpoint_id": None,
            }
        )
        revisions.append(revision)
        return copy.deepcopy(revision), False

    def latest_usable_revision(self, page_id: str) -> dict | None:
        """The page's newest revision that training may use."""
        for revision in reversed((self.data.get("page_revisions") or {}).get(str(page_id), [])):
            if revision.get("supervision_usable") and revision.get("snapshot_complete"):
                return revision
        return None

    def protected_revision_refs(self) -> list[dict]:
        """Revisions a running or queued job may still read."""
        refs = [dict(ref) for ref in self.data.get("in_flight_revision_refs") or []]
        for job in self.data.get("pending_jobs") or []:
            if job.get("page_id") is not None and job.get("revision_number") is not None:
                refs.append({"page_id": str(job["page_id"]), "revision_number": int(job["revision_number"])})
        return refs

    def update_revision(self, page_id: str, revision_number: int, **changes) -> None:
        revision = self.find_revision(page_id, revision_number)
        if revision is None:
            raise KeyError(f"Unknown CRAFT page revision: {page_id}#{revision_number}")
        revision.update(changes)

    def training_revisions(self, max_pages: int | None = None) -> list[dict]:
        """The latest usable revision of each page that has at least one node edit.

        Newest first, capped at ``max_pages`` pages.
        """
        selected = []
        for page_id in (self.data.get("page_revisions") or {}):
            latest = self.latest_usable_revision(page_id)
            if latest is None:
                continue
            if training_edit_count(latest) < 1:
                continue
            selected.append(copy.deepcopy(latest))
        selected.sort(key=lambda revision: str(revision.get("created_at") or ""), reverse=True)
        if max_pages is not None and max_pages > 0:
            selected = selected[: int(max_pages)]
        return selected

    def unconsumed_training_revisions(self) -> list[dict]:
        return [revision for revision in self.training_revisions() if not revision.get("consumed_into_checkpoint_id")]

    def trained_page_ids(self) -> list[str]:
        pages = {
            str(page_id)
            for page_id, revisions in (self.data.get("page_revisions") or {}).items()
            if any(revision.get("consumed_into_checkpoint_id") for revision in revisions)
        }
        return sorted(pages)

    def mark_revisions_consumed(self, revision_refs: list[dict], checkpoint_id: str) -> None:
        now = utc_now_iso()
        for ref in revision_refs:
            revision = self.find_revision(ref["page_id"], ref["revision_number"])
            if revision is None:
                continue
            revision["consumed_into_checkpoint_id"] = str(checkpoint_id)
            revision["consumed_at"] = now

    def revision_snapshot_root(self, page_id: str, revision_number: int) -> Path:
        return self.revisions_root / str(page_id) / f"rev_{int(revision_number):04d}"

    # ---- pending jobs -----------------------------------------------------

    def pending_jobs(self) -> list[dict]:
        return copy.deepcopy(self.data.get("pending_jobs") or [])

    def enqueue_pending_job(self, job: dict) -> None:
        pending = self.data.setdefault("pending_jobs", [])
        if any(str(existing.get("job_id")) == str(job["job_id"]) for existing in pending):
            return
        pending.append(copy.deepcopy(job))

    def update_pending_job(self, job_id: str, **changes) -> None:
        for job in self.data.setdefault("pending_jobs", []):
            if str(job.get("job_id")) == str(job_id):
                job.update(changes)
                return

    def remove_pending_job(self, job_id: str) -> None:
        self.data["pending_jobs"] = [
            job for job in self.data.get("pending_jobs") or [] if str(job.get("job_id")) != str(job_id)
        ]

    # ---- mutations of simple fields --------------------------------------

    def set_enabled(self, enabled: bool) -> None:
        self.data["active_learning_enabled"] = bool(enabled)

    def set_status(self, code: str, label: str, **details) -> None:
        self.data["status"] = {
            "code": str(code),
            "label": str(label),
            "updated_at": utc_now_iso(),
            "details": details,
        }


def _load_data(manuscript_root: Path) -> dict:
    registry_path = craft_runtime_root(manuscript_root) / "registry.json"
    if registry_path.is_file():
        data = json.loads(registry_path.read_text(encoding="utf-8"))
        data.setdefault("schema_version", SCHEMA_VERSION)
        return data
    return _initial_payload(manuscript_root)


def read_registry(manuscript_root: str | Path) -> ManuscriptCraftRegistry:
    """The registry as it is on disk (or its defaults); never writes."""
    manuscript_root = Path(manuscript_root)
    return ManuscriptCraftRegistry(manuscript_root, _load_data(manuscript_root))


@contextmanager
def update_registry(manuscript_root: str | Path, timeout: float = REGISTRY_LOCK_TIMEOUT_SECONDS):
    """Load, mutate and save the registry under its file lock.

    The file is reloaded inside the lock, so whatever another writer saved in
    the meantime is the starting point; the registry is written back only if
    the block finishes without raising.
    """
    manuscript_root = Path(manuscript_root)
    runtime_root = craft_runtime_root(manuscript_root)
    runtime_root.mkdir(parents=True, exist_ok=True)
    lock = shared_file_lock(runtime_root / "registry.lock")
    with lock.acquire(timeout=timeout):
        registry = ManuscriptCraftRegistry(manuscript_root, _load_data(manuscript_root))
        before = json.dumps(registry.data, sort_keys=True, ensure_ascii=False)
        yield registry
        after = json.dumps(registry.data, sort_keys=True, ensure_ascii=False)
        if after != before or not registry.registry_path.is_file():
            registry.data["schema_version"] = SCHEMA_VERSION
            registry.data["updated_at"] = utc_now_iso()
            write_json_atomic(registry.registry_path, registry.data)

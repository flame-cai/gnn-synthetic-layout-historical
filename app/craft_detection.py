"""Just-in-time CRAFT detection for manuscripts uploaded in JIT mode.

Legacy manuscripts were detected in bulk at upload (`segment_graph.images2points`)
and keep exactly that behaviour: every function here is a strict no-op for them
and never reads or writes anything beyond `processing_settings.json`.

A manuscript is in JIT mode when its `processing_settings.json` carries

    "craft_detection": {"mode": "jit", "schema_version": 1}

which the upload route writes. For such a manuscript a page is detected when it
is first needed -- a page open, or a background prefetch of the likely next
page -- with the manuscript's active CRAFT checkpoint at that moment
(`manuscript_craft_registry`; no registry means the pretrained base).

Rules:

* A page's raw detection freezes at its first Layout Mode save
  (`freeze_page_detection`). A page with saved `gnn-format` nodes is frozen by
  definition and is never detected again.
* An unsaved page whose detection is older than the active checkpoint, or was
  made from a different page image or `min_distance` than the current ones, is
  re-detected on open. Prefetch never re-detects a page served in the last
  `PREFETCH_RECENTLY_SERVED_SECONDS`, so a page someone is correcting is not
  swapped underneath them.
* A detection whose inputs (page image, `min_distance`, JIT marker) change while
  it runs -- a re-upload replacing the manuscript -- is never published.
* The live files are exactly the four that upload used to write, byte for byte
  (`craft_finetuning.artifacts`), so everything downstream is unchanged.
* Anchored detection: when the active checkpoint is fine-tuned and its
  detection sidecar (`checkpoints/<id>/detection.json`) enables fusion, the
  pretrained base still detects the page and the fine-tuned model only deletes
  and adds nodes (`craft_finetuning.fusion`, with the sidecar's layout
  geometry). The fused map and nodes are published like any detection, and
  the provenance records the fusion. The base checkpoint, and a fine-tuned one
  without such a sidecar, detect exactly as before.

On disk, per page (JIT manuscripts only):

    craft_detection/pages/<page>.json                 provenance (the live detection)
    craft_detection/store/<page>/<detection_id>/      region_score.npz (fp16) + the 4 files
    craft_detection/locks/<page>.lock
    active_learning/telemetry/craft_detection_events.jsonl

The store keeps the live detection and the one before it, so a save from a
client that loaded the previous detection can restore its four files exactly
(`freeze_page_detection`). The node files and heatmap JPEG are produced from the
fp32 region score; `region_score.npz` keeps an fp16 copy of it (rounding at most
~5e-4 on the [0, 1] score), which CRAFT fine-tuning uses as the teacher map for
the page's training targets.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import queue
import secrets
import shutil
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import filelock
import numpy as np

from manuscript_craft_registry import (
    BASE_CHECKPOINT_ID,
    BASE_CHECKPOINT_PATH,
    checkpoint_sidecar_path,
    read_checkpoint_sidecar,
    read_registry,
    replace_atomic_with_retry,
    shared_file_lock,
    utc_now_iso,
    write_json_atomic,
)
from telemetry import append_jsonl

if TYPE_CHECKING:  # imported lazily at run time: it pulls in torch and CRAFT
    from craft_finetuning.fusion import FusionConfig


REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

PROCESSING_SETTINGS_FILENAME = "processing_settings.json"
DETECTION_SETTINGS_KEY = "craft_detection"
JIT_MODE = "jit"
LEGACY_MODE = "legacy"
MARKER_SCHEMA_VERSION = 1
PROVENANCE_SCHEMA_VERSION = 1
PREFETCH_RECENTLY_SERVED_SECONDS = 600.0
PAGE_LOCK_TIMEOUT_SECONDS = 600.0
PREEMPT_WAIT_SECONDS = 30.0
REGION_SCORE_FILENAME = "region_score.npz"
STORE_PROVENANCE_FILENAME = "provenance.json"
DETECTION_EVENTS_FILENAME = "craft_detection_events.jsonl"

# kind -> (live path pattern under the manuscript root, file name in the store)
LIVE_FILES = {
    "heatmap": ("heatmaps/{p}.jpg", "heatmap.jpg"),
    "normalized": ("gnn-dataset/{p}_inputs_normalized.txt", "inputs_normalized.txt"),
    "unnormalized": ("gnn-dataset/{p}_inputs_unnormalized.txt", "inputs_unnormalized.txt"),
    "dims": ("gnn-dataset/{p}_dims.txt", "dims.txt"),
}

DETECTION_STATUSES = ("legacy", "frozen", "current", "detected", "redetected", "skipped")


# ---------------------------------------------------------------------------
# manuscript mode and page listing
# ---------------------------------------------------------------------------


def jit_marker() -> dict:
    return {"mode": JIT_MODE, "schema_version": MARKER_SCHEMA_VERSION}


def detection_mode(manuscript_root: str | Path) -> str:
    """``"jit"`` only when the upload wrote the marker; anything else is legacy."""
    path = Path(manuscript_root) / PROCESSING_SETTINGS_FILENAME
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return LEGACY_MODE
    marker = payload.get(DETECTION_SETTINGS_KEY) if isinstance(payload, dict) else None
    if isinstance(marker, dict) and marker.get("mode") == JIT_MODE:
        return JIT_MODE
    return LEGACY_MODE


def is_jit_manuscript(manuscript_root: str | Path) -> bool:
    return detection_mode(manuscript_root) == JIT_MODE


def list_manuscript_page_ids(manuscript_root: str | Path) -> list[str] | None:
    """The manuscript's pages in display order, or None if it has none yet.

    Legacy manuscripts list the pages detected at upload (`gnn-dataset/*_dims.txt`),
    exactly as before. JIT manuscripts list every resized image, detected or not.
    """
    root = Path(manuscript_root)
    if is_jit_manuscript(root):
        image_dir = root / "images_resized"
        if not image_dir.is_dir():
            return None
        return sorted(
            path.stem for path in image_dir.glob("*.jpg") if path.is_file() and not path.name.startswith(".")
        )
    dataset_path = root / "gnn-dataset"
    if not dataset_path.exists():
        return None
    return sorted([f.name.replace("_dims.txt", "") for f in dataset_path.glob("*_dims.txt")])


def next_page_id(manuscript_root: str | Path, page_id: str | None) -> str | None:
    pages = list_manuscript_page_ids(manuscript_root) or []
    if not pages:
        return None
    if page_id is None:
        return pages[0]
    try:
        index = pages.index(str(page_id))
    except ValueError:
        return None
    return pages[index + 1] if index + 1 < len(pages) else None


# ---------------------------------------------------------------------------
# paths, provenance and store
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PageDetection:
    status: str
    detection_id: str | None = None
    checkpoint_id: str | None = None
    node_count: int | None = None
    note: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DetectionFreeze:
    status: str  # legacy | frozen | already_frozen
    detection_id: str | None = None
    checkpoint_id: str | None = None
    supervision_usable: bool | None = None
    restored_from_detection_id: str | None = None
    note: str | None = None
    previous_provenance: dict | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload.pop("previous_provenance", None)
        return payload


class _PagePaths:
    def __init__(self, manuscript_root: str | Path, page_id: str):
        self.root = Path(manuscript_root)
        self.page = str(page_id)
        base = self.root / "craft_detection"
        self.image = self.root / "images_resized" / f"{self.page}.jpg"
        self.provenance = base / "pages" / f"{self.page}.json"
        self.store_root = base / "store" / self.page
        self.lock = base / "locks" / f"{self.page}.lock"
        gnn_format = self.root / "layout_analysis_output" / "gnn-format"
        self.saved_nodes = gnn_format / f"{self.page}_inputs_normalized.txt"
        self.saved_dims = gnn_format / f"{self.page}_dims.txt"
        self.events = self.root / "active_learning" / "telemetry" / DETECTION_EVENTS_FILENAME

    def live(self, kind: str) -> Path:
        return self.root / LIVE_FILES[kind][0].format(p=self.page)

    def store_dir(self, detection_id: str) -> Path:
        return self.store_root / str(detection_id)

    def store_file(self, detection_id: str, kind: str) -> Path:
        return self.store_dir(detection_id) / LIVE_FILES[kind][1]


def _saved_graph_exists(paths: _PagePaths) -> bool:
    return paths.saved_nodes.is_file() and paths.saved_dims.is_file()


def _live_files_complete(paths: _PagePaths) -> bool:
    return all(paths.live(kind).is_file() for kind in LIVE_FILES)


def _store_complete(paths: _PagePaths, detection_id: str | None) -> bool:
    if not detection_id or "/" in str(detection_id) or str(detection_id).startswith("."):
        return False
    store_dir = paths.store_dir(detection_id)
    return (
        all((store_dir / LIVE_FILES[kind][1]).is_file() for kind in LIVE_FILES)
        and (store_dir / STORE_PROVENANCE_FILENAME).is_file()
    )


def _read_json(path: Path) -> dict | None:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def read_provenance(manuscript_root: str | Path, page_id: str) -> dict | None:
    """The page's live detection provenance; read-only, None if absent."""
    return _read_json(_PagePaths(manuscript_root, page_id).provenance)


def region_score_path(manuscript_root: str | Path, page_id: str, detection_id: str) -> Path:
    return _PagePaths(manuscript_root, page_id).store_dir(detection_id) / REGION_SCORE_FILENAME


def _log_event(paths: _PagePaths, event: str, **fields) -> None:
    try:
        append_jsonl(
            paths.events,
            {"event": event, "recorded_at": utc_now_iso(), "manuscript": paths.root.name, "page_id": paths.page, **fields},
        )
    except Exception:  # telemetry must never break detection
        traceback.print_exc()


def _copy_atomic(source: Path, target: Path) -> None:
    """Replace ``target`` with an exact copy of ``source`` (temp file + rename)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.stem}.{secrets.token_hex(4)}.tmp{target.suffix}")
    try:
        shutil.copyfile(source, tmp)
        replace_atomic_with_retry(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()


def _publish_store_to_live(paths: _PagePaths, detection_id: str) -> None:
    for kind in LIVE_FILES:
        _copy_atomic(paths.store_file(detection_id, kind), paths.live(kind))


def _prune_store(paths: _PagePaths, keep: set[str]) -> list[str]:
    """Keep the live detection and its predecessor; never delete outside the page store."""
    removed = []
    if not paths.store_root.is_dir():
        return removed
    store_root = paths.store_root.resolve()
    for entry in paths.store_root.iterdir():
        if not entry.is_dir() or entry.name in keep:
            continue
        try:
            entry.resolve().relative_to(store_root)
        except ValueError:
            continue
        shutil.rmtree(entry, ignore_errors=True)
        removed.append(entry.name)
    return removed


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manuscript_min_distance(manuscript_root: Path) -> int:
    from craft_finetuning.pages import manuscript_min_distance

    return manuscript_min_distance(manuscript_root)


def resolve_active_checkpoint(manuscript_root: str | Path) -> tuple[str, Path]:
    """The checkpoint new detections use: active -> previous -> base. Read-only."""
    return read_registry(manuscript_root).resolve_active_checkpoint()


# ---------------------------------------------------------------------------
# detection (model cache, inference lock, OOM handling)
# ---------------------------------------------------------------------------

_INFERENCE_LOCK = threading.Lock()
# Two slots, so anchored detection (the base and the fine-tuned model on every
# page) never evicts one model to load the other. The pretrained base always
# uses its own slot; a CUDA out-of-memory clears both (`_clear_model_cache`).
_MODEL_CACHE: dict = {"key": None, "model": None}  # the manuscript's fine-tuned checkpoint
_BASE_MODEL_CACHE: dict = {"key": None, "model": None}  # the pretrained base


class InferenceBusy(RuntimeError):
    """The process-wide detection slot is taken; prefetch gives up instead of waiting."""


class DetectionInputsChanged(RuntimeError):
    """The page image, `min_distance` or JIT marker changed while detecting
    (typically a re-upload replacing the manuscript); nothing was published."""


def _detection_inputs(paths: "_PagePaths") -> dict:
    """What a detection depends on besides the checkpoint."""
    try:
        image_sha256 = _file_sha256(paths.image)
    except OSError:
        image_sha256 = None
    return {
        "image_sha256": image_sha256,
        "min_distance": _manuscript_min_distance(paths.root),
        "mode": detection_mode(paths.root),
    }


def _provenance_matches_inputs(provenance: dict, inputs: dict) -> bool:
    return (
        inputs.get("image_sha256") is not None
        and (provenance.get("image") or {}).get("sha256") == inputs["image_sha256"]
        and provenance.get("min_distance") == inputs["min_distance"]
    )


def _is_cuda_oom(exc: BaseException) -> bool:
    import torch

    if isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ())):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _release_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _checkpoint_key(checkpoint_path: Path) -> tuple[str, int]:
    resolved = Path(checkpoint_path).resolve()
    return str(resolved), resolved.stat().st_mtime_ns


def _is_base_checkpoint_path(checkpoint_path: Path) -> bool:
    return Path(checkpoint_path).resolve() == BASE_CHECKPOINT_PATH.resolve()


def _cache_slot(checkpoint_path: Path) -> dict:
    return _BASE_MODEL_CACHE if _is_base_checkpoint_path(checkpoint_path) else _MODEL_CACHE


def _clear_model_cache() -> None:
    for slot in (_MODEL_CACHE, _BASE_MODEL_CACHE):
        slot.update(key=None, model=None)


def _preferred_device(checkpoint_path: Path):
    """Keep the cached model's device while the checkpoint is unchanged;
    otherwise pick the least-used visible GPU, as upload detection did."""
    cached = _cache_slot(checkpoint_path).get("key")
    if cached is not None and cached[:2] == _checkpoint_key(checkpoint_path):
        return cached[2]
    from segmentation.segment_graph import get_least_used_gpu

    return get_least_used_gpu()


def _model_for(checkpoint_path: Path, device, cache: bool = True):
    from craft_finetuning.detection import load_craft

    if not cache:
        return load_craft(checkpoint_path, device)
    slot = _cache_slot(checkpoint_path)
    key = (*_checkpoint_key(checkpoint_path), device)
    if slot.get("key") != key:
        slot.update(key=None, model=None)
        _release_cuda()
        slot.update(model=load_craft(checkpoint_path, device), key=key)
    return slot["model"]


def _detect_fn(
    checkpoint_path: Path, image_path: Path, min_distance: int, device, cache_model: bool = True, tta_shift: int = 0
):
    """Detect one page in memory: ``(score, raw_points, normalized, dims_text)``.

    fp32, no autocast: byte-identical to `segment_graph.images2points` for the
    same checkpoint. ``tta_shift`` > 0 phase-averages the score (anchored
    detection's editor only; callers pass it only when it is > 0). Tests replace
    this function with a fake detector.
    """
    from craft_finetuning.artifacts import compute_page_artifacts

    model = _model_for(checkpoint_path, device, cache=cache_model)
    return compute_page_artifacts(model, image_path, min_distance, device, tta_shift=tta_shift)


@dataclass(frozen=True)
class FusionPlan:
    """Anchored detection with a fine-tuned checkpoint, from its sidecar."""

    config: FusionConfig
    geometry: dict | None
    sidecar_path: str


def fusion_plan_for(checkpoint_id: str, checkpoint_path: Path) -> FusionPlan | None:
    """None (plain detection with the checkpoint) for the base checkpoint and for
    a fine-tuned one whose sidecar is missing or does not enable fusion."""
    if str(checkpoint_id) == BASE_CHECKPOINT_ID or _is_base_checkpoint_path(checkpoint_path):
        return None
    sidecar = read_checkpoint_sidecar(checkpoint_path)
    fusion = (sidecar or {}).get("fusion")
    if not isinstance(fusion, dict) or not fusion.get("enabled"):
        return None
    from craft_finetuning.fusion import FusionConfig, geometry_pitch

    geometry = sidecar.get("geometry")
    return FusionPlan(
        config=FusionConfig.from_dict(fusion),
        geometry=dict(geometry) if geometry_pitch(geometry) else None,
        sidecar_path=str(checkpoint_sidecar_path(checkpoint_path)),
    )


def _detect_page(
    checkpoint_path: Path, image_path: Path, min_distance: int, device, fusion: FusionPlan | None, cache_model: bool = True
):
    """One page: ``((score, raw_points, normalized, dims_text), fusion_stats)``.

    Without a fusion plan this is exactly ``_detect_fn`` with the checkpoint
    (stats None). With one, the pretrained base detects the page and the
    checkpoint only edits that detection (``fusion.fuse_with_config``); both
    run on ``device``, and the fused map and points are returned in the same
    form as a plain detection.
    """
    if fusion is None:
        return _detect_fn(checkpoint_path, image_path, min_distance, device, cache_model=cache_model), None
    from craft_finetuning.fusion import fuse_with_config

    base_score, _, _, dims_text = _detect_fn(BASE_CHECKPOINT_PATH, image_path, min_distance, device, cache_model=cache_model)
    tta = {"tta_shift": int(fusion.config.editor_tta_shift)} if fusion.config.editor_tta_shift else {}
    editor_score = _detect_fn(checkpoint_path, image_path, min_distance, device, cache_model=cache_model, **tta)[0]
    score, raw_points, stats = fuse_with_config(
        np.asarray(base_score, dtype=np.float32),
        np.asarray(editor_score, dtype=np.float32),
        min_distance,
        fusion.config,
        fusion.geometry,
    )
    longest = max(score.shape)
    normalized = raw_points / longest if longest > 0 else raw_points
    return (score, raw_points, normalized, dims_text), stats


def _preempt_running_training(orchestrator) -> str | None:
    """Make room on the GPU for an interactive page open: the running job is requeued."""
    if orchestrator is None or not hasattr(orchestrator, "preempt_for_interactive"):
        return None
    job_id = orchestrator.preempt_for_interactive()
    if not job_id:
        return None
    deadline = time.time() + PREEMPT_WAIT_SECONDS
    while time.time() < deadline:
        if (orchestrator.get_job_status(job_id) or {}).get("state") != "running":
            break
        time.sleep(0.1)
    return job_id


def _run_detection(
    checkpoint_path: Path,
    image_path: Path,
    min_distance: int,
    *,
    reason: str,
    orchestrator=None,
    fusion: FusionPlan | None = None,
):
    """Returns ``((score, raw_points, normalized, dims_text), device_name, note, fusion_stats)``.

    One detection at a time per process. A page open waits for the slot; a
    prefetch does not. On CUDA OOM a page open preempts the running training
    job (it is requeued), retries, then falls back to CPU; a prefetch gives up.
    Every attempt goes through ``_detect_page``, so a fused detection stays
    fused on the retry and on the CPU.
    """
    if not _INFERENCE_LOCK.acquire(blocking=reason != "prefetch"):
        raise InferenceBusy("another detection is running")
    try:
        device = _preferred_device(checkpoint_path)
        try:
            result, stats = _detect_page(checkpoint_path, image_path, min_distance, device, fusion)
            return result, str(device), None, stats
        except Exception as exc:
            if str(device) == "cpu" or not _is_cuda_oom(exc):
                raise
            _clear_model_cache()
            _release_cuda()
            if reason == "prefetch":
                raise
        preempted = _preempt_running_training(orchestrator)
        _release_cuda()
        try:
            result, stats = _detect_page(checkpoint_path, image_path, min_distance, device, fusion)
            return result, str(device), f"cuda_oom_retried_after_preempting:{preempted}", stats
        except Exception as exc:
            if not _is_cuda_oom(exc):
                raise
            _clear_model_cache()
            _release_cuda()
        import torch

        result, stats = _detect_page(
            checkpoint_path, image_path, min_distance, torch.device("cpu"), fusion, cache_model=False
        )
        return result, "cpu", f"cuda_oom_cpu_fallback_after_preempting:{preempted}", stats
    finally:
        _release_cuda()
        _INFERENCE_LOCK.release()


def _new_detection_id(checkpoint_id: str) -> str:
    slug = "".join(char if char.isalnum() or char in "-_" else "_" for char in str(checkpoint_id))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{slug}.{stamp}.{secrets.token_hex(4)}"


_DETECTION_LISTENERS: list[Callable[[Path, str, dict], None]] = []


def add_detection_listener(listener: Callable[[Path, str, dict], None]) -> None:
    """Called after every fresh detection (page open or prefetch), best effort."""
    if listener not in _DETECTION_LISTENERS:
        _DETECTION_LISTENERS.append(listener)


def _notify_detected(paths: _PagePaths, provenance: dict) -> None:
    for listener in list(_DETECTION_LISTENERS):
        try:
            listener(paths.root, paths.page, copy.deepcopy(provenance))
        except Exception:
            traceback.print_exc()


def _detect_and_publish(
    paths: _PagePaths,
    *,
    reason: str,
    checkpoint_id: str,
    checkpoint_path: Path,
    previous: dict | None,
    orchestrator=None,
) -> dict:
    """Detect, write the store, then the live files, then the provenance (last).

    Caller holds the page lock. A crash before the provenance write leaves the
    old provenance pointing at files that may already be new; the next open sees
    a checkpoint/provenance mismatch or a missing store entry and re-detects.
    """
    from craft_finetuning.artifacts import save_artifact_files

    if not paths.image.is_file():
        raise FileNotFoundError(f"Resized page image not found: {paths.image}")
    # Captured before detecting and checked again before anything is written:
    # a re-upload can replace the manuscript directory (and with it this
    # page's lock file) while CRAFT runs, and a detection of the old image must
    # never land in the new manuscript.
    inputs = _detection_inputs(paths)
    min_distance = inputs["min_distance"]
    fusion = fusion_plan_for(checkpoint_id, checkpoint_path)
    started = time.perf_counter()
    (score, raw_points, normalized, dims_text), device_name, note, fusion_stats = _run_detection(
        checkpoint_path, paths.image, min_distance, reason=reason, orchestrator=orchestrator, fusion=fusion
    )
    seconds = time.perf_counter() - started
    score = np.asarray(score, dtype=np.float32)

    def _assert_inputs_unchanged(stage: str) -> None:
        current = _detection_inputs(paths)
        if current != inputs:
            _log_event(paths, "detection_discarded_inputs_changed", stage=stage, before=inputs, after=current)
            raise DetectionInputsChanged(f"{paths.page}: page image, min_distance or JIT marker changed during detection")

    _assert_inputs_unchanged("before_store")
    detection_id = _new_detection_id(checkpoint_id)
    store_dir = paths.store_dir(detection_id)
    store_dir.mkdir(parents=True, exist_ok=False)
    save_artifact_files(
        score,
        raw_points,
        normalized,
        dims_text,
        heatmap_path=paths.store_file(detection_id, "heatmap"),
        normalized_path=paths.store_file(detection_id, "normalized"),
        unnormalized_path=paths.store_file(detection_id, "unnormalized"),
        dims_path=paths.store_file(detection_id, "dims"),
    )
    np.savez_compressed(store_dir / REGION_SCORE_FILENAME, region_score=score.astype(np.float16))

    width, height = (float(value) * 2 for value in dims_text.split())
    now = utc_now_iso()
    provenance = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "page_id": paths.page,
        "detection_id": detection_id,
        "checkpoint_id": str(checkpoint_id),
        "checkpoint_path": str(checkpoint_path),
        "detected_at": now,
        "reason": reason,
        "device": device_name,
        "seconds": round(seconds, 4),
        "min_distance": int(min_distance),
        "image": {
            "path": f"images_resized/{paths.page}.jpg",
            "sha256": inputs["image_sha256"],
            "w": int(round(width)),
            "h": int(round(height)),
        },
        "heatmap_shape": [int(value) for value in score.shape],
        "node_count": int(len(raw_points)),
        "score_stats": {
            "max": float(score.max()) if score.size else 0.0,
            "p99": float(np.percentile(score, 99)) if score.size else 0.0,
            "frac_above_0.45": float((score > 0.45).mean()) if score.size else 0.0,
        },
        "region_score": {
            "path": str(Path("craft_detection") / "store" / paths.page / detection_id / REGION_SCORE_FILENAME),
            "dtype": "float16",
        },
        "served_at": now if reason == "open" else None,
        "frozen": False,
        "frozen_at": None,
        "supervision_usable": None,
        "note": note,
        "previous_detection_id": (previous or {}).get("detection_id"),
    }
    if fusion is not None:  # absent for plain detections, so their provenance is unchanged
        provenance["fusion"] = {
            "enabled": True,
            "config": fusion.config.to_dict(),
            "geometry": fusion.geometry,
            "geometry_used": bool(fusion.config.geometry and fusion.geometry),
            "stats": fusion_stats,
            "base_checkpoint_id": BASE_CHECKPOINT_ID,
            "base_checkpoint_path": str(BASE_CHECKPOINT_PATH),
            "sidecar_path": fusion.sidecar_path,
        }
    write_json_atomic(store_dir / STORE_PROVENANCE_FILENAME, provenance)
    try:
        _assert_inputs_unchanged("before_publish")
    except DetectionInputsChanged:
        shutil.rmtree(store_dir, ignore_errors=True)  # created above by this call
        raise
    _publish_store_to_live(paths, detection_id)
    write_json_atomic(paths.provenance, provenance)

    keep = {detection_id}
    if previous and previous.get("detection_id"):
        keep.add(str(previous["detection_id"]))
    pruned = _prune_store(paths, keep)
    _log_event(
        paths,
        "detected" if previous is None else "redetected",
        reason=reason,
        detection_id=detection_id,
        previous_detection_id=provenance["previous_detection_id"],
        checkpoint_id=str(checkpoint_id),
        device=device_name,
        seconds=provenance["seconds"],
        node_count=provenance["node_count"],
        note=note,
        pruned_detection_ids=pruned,
        **({"fusion": fusion_stats} if fusion is not None else {}),
    )
    _notify_detected(paths, provenance)
    return provenance


# ---------------------------------------------------------------------------
# public entry points
# ---------------------------------------------------------------------------

_LAST_OPENED: dict[str, str] = {}
_LAST_OPENED_GUARD = threading.Lock()


def last_opened_page(manuscript_root: str | Path) -> str | None:
    with _LAST_OPENED_GUARD:
        return _LAST_OPENED.get(str(Path(manuscript_root).resolve()))


def _remember_opened(manuscript_root: Path, page_id: str) -> None:
    with _LAST_OPENED_GUARD:
        _LAST_OPENED[str(Path(manuscript_root).resolve())] = str(page_id)


def _frozen_detection(paths: _PagePaths) -> PageDetection | None:
    provenance = _read_json(paths.provenance)
    if _saved_graph_exists(paths) or (provenance or {}).get("frozen"):
        provenance = provenance or {}
        return PageDetection(
            "frozen",
            provenance.get("detection_id"),
            provenance.get("checkpoint_id"),
            provenance.get("node_count"),
        )
    return None


def _recently_served(provenance: dict | None) -> bool:
    served_at = (provenance or {}).get("served_at")
    if not served_at:
        return False
    try:
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(str(served_at))).total_seconds()
    except ValueError:
        return False
    return age < PREFETCH_RECENTLY_SERVED_SECONDS


def ensure_page_detected(
    manuscript_root: str | Path,
    page_id: str,
    *,
    reason: str = "open",
    orchestrator=None,
) -> PageDetection:
    """Make sure a JIT page has raw CRAFT artifacts from the active checkpoint.

    ``reason`` is ``"open"`` (a page open: waits for locks, records ``served_at``)
    or ``"prefetch"`` (background: never waits, never touches a page served in
    the last ten minutes). Legacy manuscripts return ``status="legacy"`` and are
    never touched.
    """
    root = Path(manuscript_root)
    if not is_jit_manuscript(root):
        return PageDetection("legacy")
    paths = _PagePaths(root, page_id)
    if reason == "open":
        _remember_opened(root, paths.page)
    frozen = _frozen_detection(paths)
    if frozen is not None:
        return frozen

    lock = shared_file_lock(paths.lock)
    try:
        lock.acquire(timeout=0 if reason == "prefetch" else PAGE_LOCK_TIMEOUT_SECONDS)
    except filelock.Timeout:
        if reason == "prefetch":
            return PageDetection("skipped", note="page_busy")
        raise
    try:
        return _ensure_locked(paths, reason=reason, orchestrator=orchestrator)
    finally:
        lock.release()


def _ensure_locked(paths: _PagePaths, *, reason: str, orchestrator=None) -> PageDetection:
    frozen = _frozen_detection(paths)
    if frozen is not None:
        return frozen
    provenance = _read_json(paths.provenance)
    checkpoint_id, checkpoint_path = resolve_active_checkpoint(paths.root)
    complete = _live_files_complete(paths)
    # Same checkpoint is not enough: the detection must also come from the
    # page image and min_distance the manuscript has now (frozen pages never
    # reach this point).
    inputs_match = bool(provenance) and _provenance_matches_inputs(provenance, _detection_inputs(paths))
    if provenance and complete and inputs_match and str(provenance.get("checkpoint_id")) == checkpoint_id:
        if reason == "open":
            provenance["served_at"] = utc_now_iso()
            write_json_atomic(paths.provenance, provenance)
        return PageDetection("current", provenance.get("detection_id"), checkpoint_id, provenance.get("node_count"))
    if reason == "prefetch" and provenance and complete and _recently_served(provenance):
        return PageDetection(
            "skipped",
            provenance.get("detection_id"),
            provenance.get("checkpoint_id"),
            provenance.get("node_count"),
            note="recently_served",
        )

    status = "redetected" if provenance else "detected"
    try:
        record = _detect_and_publish(
            paths,
            reason=reason,
            checkpoint_id=checkpoint_id,
            checkpoint_path=checkpoint_path,
            previous=provenance,
            orchestrator=orchestrator,
        )
    except InferenceBusy:
        if reason == "prefetch":
            return PageDetection("skipped", note="detector_busy")
        raise
    except Exception as exc:
        _log_event(paths, "detection_failed", reason=reason, checkpoint_id=checkpoint_id, error=str(exc))
        if reason == "prefetch":
            return PageDetection("skipped", note=f"detection_failed: {exc}")
        if provenance and complete:
            # Better an older detection than no page: serve what is on disk.
            traceback.print_exc()
            _log_event(paths, "served_stale_after_failure", detection_id=provenance.get("detection_id"))
            return PageDetection(
                "skipped",
                provenance.get("detection_id"),
                provenance.get("checkpoint_id"),
                provenance.get("node_count"),
                note=f"served_stale_after_detection_failure: {exc}",
            )
        raise
    return PageDetection(status, record["detection_id"], checkpoint_id, record["node_count"], record.get("note"))


def _restore_from_store(paths: _PagePaths, detection_id: str) -> dict:
    """Make a stored detection live again, byte-identically; returns its provenance."""
    provenance = _read_json(paths.store_dir(detection_id) / STORE_PROVENANCE_FILENAME)
    if provenance is None:
        raise FileNotFoundError(f"No stored provenance for detection {detection_id}")
    _publish_store_to_live(paths, detection_id)
    return provenance


def freeze_page_detection(
    manuscript_root: str | Path,
    page_id: str,
    client_detection_id: str | None,
    *,
    orchestrator=None,
) -> DetectionFreeze:
    """Freeze a JIT page's raw detection at a layout-writing save.

    ``client_detection_id`` is the detection the GUI loaded the page with. If it
    is still live, it is frozen as-is; if it was replaced since (a re-detection
    after a promotion) but is still in the store, it is restored byte-identically
    first, because the user's corrections were made against it. An unknown or
    missing id freezes the live detection with ``supervision_usable=False``: the
    raw-versus-corrected difference would not be the user's edit.
    """
    root = Path(manuscript_root)
    if not is_jit_manuscript(root):
        return DetectionFreeze("legacy")
    paths = _PagePaths(root, page_id)
    client = str(client_detection_id).strip() if client_detection_id else None
    lock = shared_file_lock(paths.lock)
    with lock.acquire(timeout=PAGE_LOCK_TIMEOUT_SECONDS):
        provenance = _read_json(paths.provenance)
        previous = copy.deepcopy(provenance)
        if provenance and provenance.get("frozen"):
            usable = bool(provenance.get("supervision_usable")) and client == provenance.get("detection_id")
            if usable != bool(provenance.get("supervision_usable")):
                provenance["supervision_usable"] = usable
                provenance["note"] = "client_detection_id_mismatch_after_freeze"
                write_json_atomic(paths.provenance, provenance)
            return DetectionFreeze(
                "already_frozen",
                provenance.get("detection_id"),
                provenance.get("checkpoint_id"),
                usable,
                note=provenance.get("note"),
                previous_provenance=previous,
            )
        if provenance is None or not _live_files_complete(paths):
            checkpoint_id, checkpoint_path = resolve_active_checkpoint(root)
            provenance = _detect_and_publish(
                paths,
                reason="save",
                checkpoint_id=checkpoint_id,
                checkpoint_path=checkpoint_path,
                previous=provenance,
                orchestrator=orchestrator,
            )
        live_id = provenance.get("detection_id")
        restored_from = None
        if client and client == live_id:
            usable, note = True, None
        elif client and _store_complete(paths, client):
            restored_from = live_id
            provenance = _restore_from_store(paths, client)
            usable, note = True, f"restored_client_detection_over:{live_id}"
        else:
            usable = False
            note = "client_detection_id_unknown" if client else "client_detection_id_missing"
        provenance.update(
            {
                "frozen": True,
                "frozen_at": utc_now_iso(),
                "supervision_usable": usable,
                "note": note,
                "client_detection_id": client,
            }
        )
        write_json_atomic(paths.provenance, provenance)
        _log_event(
            paths,
            "frozen",
            detection_id=provenance.get("detection_id"),
            client_detection_id=client,
            restored_from_detection_id=restored_from,
            supervision_usable=usable,
            note=note,
        )
        return DetectionFreeze(
            "frozen",
            provenance.get("detection_id"),
            provenance.get("checkpoint_id"),
            usable,
            restored_from,
            note,
            previous_provenance=previous,
        )


def revert_page_detection_freeze(manuscript_root: str | Path, page_id: str, freeze: DetectionFreeze | None) -> bool:
    """Undo a freeze whose save failed before it wrote the corrected graph.

    If the save got as far as writing `gnn-format` nodes, the page is frozen by
    its graph anyway and nothing is undone.
    """
    if freeze is None or freeze.status not in {"frozen", "already_frozen"}:
        return False
    paths = _PagePaths(manuscript_root, page_id)
    lock = shared_file_lock(paths.lock)
    with lock.acquire(timeout=PAGE_LOCK_TIMEOUT_SECONDS):
        previous = freeze.previous_provenance
        if freeze.status == "frozen" and _saved_graph_exists(paths):
            return False
        if freeze.status == "frozen" and freeze.restored_from_detection_id and _store_complete(
            paths, freeze.restored_from_detection_id
        ):
            _publish_store_to_live(paths, freeze.restored_from_detection_id)
        if previous is not None:
            write_json_atomic(paths.provenance, previous)
        else:
            current = _read_json(paths.provenance)
            if current is not None:
                current.update({"frozen": False, "frozen_at": None, "supervision_usable": None})
                write_json_atomic(paths.provenance, current)
        _log_event(paths, "freeze_reverted", detection_id=freeze.detection_id)
        return True


# ---------------------------------------------------------------------------
# background prefetch
# ---------------------------------------------------------------------------

_PREFETCH_QUEUE: "queue.Queue[tuple[str, str, object]]" = queue.Queue()
_PREFETCH_PENDING: set[tuple[str, str]] = set()
_PREFETCH_GUARD = threading.Lock()
_PREFETCH_THREAD: threading.Thread | None = None


def _prefetch_worker() -> None:
    while True:
        root, page, orchestrator = _PREFETCH_QUEUE.get()
        try:
            ensure_page_detected(root, page, reason="prefetch", orchestrator=orchestrator)
        except Exception:
            traceback.print_exc()
        finally:
            with _PREFETCH_GUARD:
                _PREFETCH_PENDING.discard((root, page))
            _PREFETCH_QUEUE.task_done()


def queue_prefetch(manuscript_root: str | Path, page_id: str | None, orchestrator=None) -> bool:
    """Detect ``page_id`` in the background if it is not already current.

    No-op (and no thread) for legacy manuscripts or a missing page.
    """
    global _PREFETCH_THREAD
    if not page_id or not is_jit_manuscript(manuscript_root):
        return False
    key = (str(Path(manuscript_root).resolve()), str(page_id))
    with _PREFETCH_GUARD:
        if key in _PREFETCH_PENDING:
            return False
        _PREFETCH_PENDING.add(key)
        if _PREFETCH_THREAD is None or not _PREFETCH_THREAD.is_alive():
            _PREFETCH_THREAD = threading.Thread(target=_prefetch_worker, name="craft-prefetch", daemon=True)
            _PREFETCH_THREAD.start()
    _PREFETCH_QUEUE.put((key[0], key[1], orchestrator))
    return True


def queue_prefetch_after(manuscript_root: str | Path, page_id: str | None, orchestrator=None) -> str | None:
    """Prefetch the page after ``page_id`` in display order; returns that page."""
    if not is_jit_manuscript(manuscript_root):
        return None
    target = next_page_id(manuscript_root, page_id)
    if target and queue_prefetch(manuscript_root, target, orchestrator=orchestrator):
        return target
    return None


def wait_for_prefetch_idle(timeout: float = 30.0) -> bool:
    """Test helper: wait until queued prefetches have finished."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        with _PREFETCH_GUARD:
            if not _PREFETCH_PENDING:
                return True
        time.sleep(0.02)
    return False

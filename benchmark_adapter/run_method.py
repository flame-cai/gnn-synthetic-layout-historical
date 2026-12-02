#!/usr/bin/env python
"""Run the production gnn_layout_ECCV app as one method of the msbench benchmark.

Contract (``/mnt/ssd/kartik/manuscript_benchmark``, BENCHMARK.md): read ``task.json`` (test
images, and the training pages of learning-curve point k with every label kind), write one
PAGE-XML per test page into ``--output``, and keep private state in ``--state`` across the k of a
session.

What this adapter does, and why each step is the production app's own behaviour:

* It drives the real Flask app in-process (``app.test_client()``) on a scratch manuscript folder
  inside ``--state`` (``UPLOAD_FOLDER`` is patched; nothing is written to ``app/input_manuscripts``).
  No production code is modified.
* Upload: the raw page image goes through the app's upload resize (``resize_manuscript_images``),
  which reproduces byte for byte the image the annotation tool detected.
* Training pages, in round order, as a patient annotator who waits for training between pages:
  the page's annotation-time base-CRAFT detection and its corrected graph are placed in the
  manuscript (the annotations were made on that detection, so it is part of the label); then
  GET /semi-segment (page open), a Layout Mode commit with the corrected graph (the frontend's
  payload, with its reading-direction remap), wait for the queued CRAFT and GNN fine-tunes,
  POST /recognize-text (the GUI recognizes before Read Mode; it stores auto-orientation), a Read
  Mode commit with the ground-truth transcriptions, and wait for the OCR fine-tune.
* Test pages: page open (just-in-time CRAFT detection with the active CRAFT checkpoint, GNN
  prediction with the active GNN checkpoint), a *draft* layout save (the same PAGE-XML and crops
  as the GUI's commit, without the commit's GNN fine-tune on the test page's own prediction),
  POST /recognize-text (active OCR checkpoint and the GUI's decoder). The resulting PAGE-XML is
  the prediction. Afterwards the manuscript is restored to its training state, so a test page
  leaves no trace in the next learning-curve point.
* Variants: ``craft_ft`` turns the manuscript's CRAFT active learning on; ``no_craft_ft`` leaves
  it off (the default). GNN and OCR active learning are on in both.

Limitation of the craft_ft variant (a property of the dataset, not of the adapter): in a live GUI
session, a training page opened after the first CRAFT fine-tune would be detected by the fine-tuned
CRAFT, and the annotator would correct that detection. This dataset's corrections were all made on
base-CRAFT detections, so every training page keeps its base detection: its CRAFT teacher map and
edit gating, the heatmap its line polygons (and so its OCR training crops) are cut from, and its
kept node positions (GNN training data). The fine-tuned CRAFT detects every test page.

Seeds: production fixes its training seeds (CRAFT 1111, OCR 1111/42, GNN 43 + step); only the
benchmark seed 1 is accepted, meaning "production defaults".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
APP_DIR = REPO / "app"
CRAFT_RECIPE = "craft_recipe_4"
OCR_RECIPE = "improved_recipe_6"
SUPPORTED_SEEDS = {1}
VARIANTS = ("craft_ft", "no_craft_ft")
LARGE_FILE_BYTES = 5 * 1024 * 1024
STATE_SCHEMA = 2
# Production runtime knobs a benchmark run must leave at their defaults.
FORBIDDEN_ENV = ("CRAFT_RUNTIME_MAX_TRAINING_PAGES", "LAYOUT_RUNTIME_MAX_AUGMENTATION_REVISIONS",
                 "OCR_RUNTIME_SIBLING_CHECKPOINT_STRATEGY", "ACTIVE_LEARNING_PROFILE_CUDA",
                 "CRAFT_RUNTIME_PRUNE_OBSOLETE_CHECKPOINTS", "LAYOUT_RUNTIME_PRUNE_OBSOLETE_CHECKPOINTS",
                 "OCR_RUNTIME_PRUNE_OBSOLETE_CHECKPOINTS")


def code_hash() -> str:
    """This adapter's own source (it is not covered by the app's git commit)."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    print(f"[adapter {utc()}] {message}", flush=True)


def git_head() -> str:
    """The app's commit, plus a hash of any uncommitted change to app/ and src/ (so two different
    uncommitted states are never taken for the same code)."""
    try:
        head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        diff = subprocess.run(["git", "-C", str(REPO), "diff", "HEAD", "--", "app", "src"],
                              capture_output=True).stdout
        untracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "--others", "--exclude-standard", "--",
                                    "app/*.py", "app/recognition", "src"], capture_output=True).stdout
        if diff or untracked:
            return head + "+dirty:" + hashlib.sha256(diff + untracked).hexdigest()[:12]
        return head
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------- app


def load_app(upload_root: Path):
    """Import the Flask backend exactly as the app's own tests do, with cwd = app/."""
    os.environ.setdefault("CRAFT_RUNTIME_RECIPE_REVISION", CRAFT_RECIPE)
    os.environ.setdefault("OCR_RUNTIME_RECIPE_REVISION", OCR_RECIPE)
    os.environ["APP_PIPELINE_VISUALIZATION"] = "0"
    os.environ["LAYOUT_EFFORT_LOGGING_ENABLED"] = "false"
    # The production training-start delays (25 s) stay: besides giving interactive work a head
    # start, they keep a training child from promoting while the save request still updates the
    # (unlocked) layout and OCR registries.
    for name in ("CRAFT_RUNTIME_TRAINING_START_DELAY_SECONDS", "LAYOUT_RUNTIME_TRAINING_START_DELAY_SECONDS",
                 *FORBIDDEN_ENV):
        if name in os.environ:
            raise RuntimeError(f"{name} must not be overridden for the benchmarked production app")
    if os.environ["CRAFT_RUNTIME_RECIPE_REVISION"] != CRAFT_RECIPE or os.environ["OCR_RUNTIME_RECIPE_REVISION"] != OCR_RECIPE:
        raise RuntimeError("recipe environment overrides are not allowed for the benchmarked production app")
    # A root handler first, so the recognizer's import-time basicConfig adds no log file in app/.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])
    os.chdir(APP_DIR)
    sys.path[:0] = [str(REPO), str(APP_DIR)]
    from tests.backend_app_import import load_backend_app_module

    app_mod = load_backend_app_module()
    app_mod.UPLOAD_FOLDER = str(upload_root)
    app_mod.OCR_MODEL_PATH = str(APP_DIR / "recognition" / "pretrained_model" / "vadakautuhala.pth")
    return app_mod


def check(response, what: str) -> dict:
    if response.status_code != 200:
        raise RuntimeError(f"{what}: HTTP {response.status_code}: {response.get_data(as_text=True)[:2000]}")
    return response.get_json()


def wait_idle(app_mod, *, timeout: float = 4 * 3600) -> list[dict]:
    """Wait until no job of the orchestrator is queued or running; return the finished jobs."""
    import craft_detection

    deadline = time.time() + timeout
    while True:
        jobs = list(app_mod.JOB_ORCHESTRATOR._jobs.values())
        pending = [j for j in jobs if j.get("state") in ("queued", "running", "requeued")]
        if not pending and craft_detection.wait_for_prefetch_idle(timeout=1.0) and not registry_pending(app_mod):
            time.sleep(1.0)  # let the orchestrator's completion listener finish its registry writes
            if not registry_pending(app_mod):
                break
        if time.time() > deadline:
            raise TimeoutError(f"jobs still pending: {[(j.get('job_type'), j.get('state')) for j in pending]}")
        time.sleep(2.0)
    failed = [j for j in jobs if j.get("state") == "failed"]
    if failed:
        raise RuntimeError("a fine-tuning job failed: " + json.dumps(
            [{k: j.get(k) for k in ("job_type", "error", "result")} for j in failed], default=str)[:4000])
    return jobs


def registry_pending(app_mod) -> bool:
    """A registry still lists a pending job (its completion listener has not run yet)."""
    root = Path(app_mod.UPLOAD_FOLDER)
    for registry in root.glob("*/active_learning/*/registry.json"):
        try:
            if json.loads(registry.read_text(encoding="utf-8")).get("pending_jobs"):
                return True
        except (json.JSONDecodeError, OSError):
            return True  # being written
    return False


def recognized(result: dict, xml_path: Path, what: str) -> dict:
    """POST /recognize-text answers 200 even when recognition failed ({} or {"error": ...})."""
    if not isinstance(result, dict) or not result or result.get("error"):
        raise RuntimeError(f"{what}: recognition failed: {str(result)[:500]}")
    if structure_texts(xml_path) and not (result.get("text") or {}):
        raise RuntimeError(f"{what}: recognition returned no text for a page with lines")
    return result


def job_summaries(jobs: list[dict], seen: set[str]) -> list[dict]:
    out = []
    for job in jobs:
        if job.get("job_id") in seen:
            continue
        seen.add(job.get("job_id"))
        result = job.get("result") if isinstance(job.get("result"), dict) else {}
        out.append({
            "job_type": job.get("job_type"), "state": job.get("state"), "started_at": job.get("started_at"),
            "finished_at": job.get("finished_at"), "attempts": job.get("attempt_count"),
            "promoted": result.get("promoted"), "candidate_id": result.get("candidate_id"),
            "page_ids": result.get("page_ids"), "reason": result.get("reason"),
        })
    return out


# --------------------------------------------------------------------------- frontend logic


def frontend_textlines(graph: dict) -> dict[str, list[int]]:
    """ManuscriptViewer.vue computeTextlines: connected components, numbered by smallest node."""
    n = len(graph.get("nodes") or [])
    adj = [[] for _ in range(n)]
    for edge in graph.get("edges") or []:
        s, t = int(edge["source"]), int(edge["target"])
        if 0 <= s < n and 0 <= t < n:
            adj[s].append(t)
            adj[t].append(s)
    seen = [False] * n
    lines, line_id = {}, 0
    for i in range(n):
        if seen[i]:
            continue
        stack, comp = [i], []
        seen[i] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        lines[str(line_id)] = comp
        line_id += 1
    return lines


def _finite_list(values) -> list[float] | None:
    try:
        out = [float(v) for v in values]
    except (TypeError, ValueError):
        return None
    return out if len(out) >= 2 and all(v == v and abs(v) != float("inf") for v in out) else None


def normalize_annotation(a: dict) -> dict | None:
    """ManuscriptViewer.vue normalizeReadingDirectionAnnotation."""
    if not a.get("reading_direction") or not a.get("cut_start") or not a.get("cut_end"):
        return None
    cut_start, cut_end = _finite_list(a["cut_start"]), _finite_list(a["cut_end"])
    direction = _finite_list(a["reading_direction"])
    if cut_start is None or cut_end is None or direction is None:
        return None
    midpoint = _finite_list(a["cut_midpoint"]) if a.get("cut_midpoint") else [
        (cut_start[0] + cut_end[0]) / 2, (cut_start[1] + cut_end[1]) / 2]
    if midpoint is None:
        return None
    indices = sorted({int(i) for i in (a.get("component_node_indices") or []) if isinstance(i, (int, float)) and float(i).is_integer()})
    return {
        "annotation_id": str(a.get("annotation_id") or a.get("frontend_line_id") or ""),
        "frontend_line_id": str(a.get("frontend_line_id") or a.get("annotation_id") or ""),
        "component_node_indices": indices,
        "cut_start": cut_start, "cut_end": cut_end, "cut_midpoint": midpoint, "reading_direction": direction,
        "source": a.get("source") or "user_cross_cut", "updated_at": a.get("updated_at") or "",
    }


def remap_reading_direction(metadata: dict, graph: dict) -> list[dict]:
    """ManuscriptViewer.vue loadReadingDirectionAnnotationsFromPageData + buildReadingDirectionAnnotationsPayload."""
    lines = frontend_textlines(graph)
    loaded: dict[str, dict] = {}
    for a in (metadata or {}).get("lineAnnotations") or []:
        fallback = a.get("frontend_line_id", a.get("line_id", a.get("resolved_line_numeric_id")))
        comp = {int(i) for i in (a.get("component_node_indices") or []) if isinstance(i, (int, float)) and float(i).is_integer()}
        match = None
        if not comp and fallback is not None and str(fallback) in lines:
            match = (str(fallback), lines[str(fallback)])
        else:
            best = (None, None, 0, 0.0)
            for line_id, nodes in lines.items():
                overlap = sum(1 for n in nodes if n in comp)
                ratio = overlap / max(len(comp), 1)
                if overlap > best[2] or (overlap == best[2] and ratio > best[3]):
                    best = (line_id, nodes, overlap, ratio)
            if best[0] is not None and best[2] > 0 and best[3] >= 0.5:
                match = (best[0], best[1])
        if match is None:
            continue
        normalized = normalize_annotation({**a, "annotation_id": match[0], "frontend_line_id": match[0],
                                           "component_node_indices": sorted(match[1])})
        if normalized:
            loaded[match[0]] = normalized
    payload = [x for x in (normalize_annotation(v) for v in loaded.values()) if x]
    return sorted(payload, key=lambda x: x["annotation_id"])


def textbox_payload(labels, n: int) -> list[int]:
    out = [-1] * n
    for i, label in enumerate(labels or []):
        if i < n and isinstance(label, (int, float)) and label >= 0:
            out[i] = int(label)
    return out


# --------------------------------------------------------------------------- manuscript


def structure_texts(xml_path: Path) -> dict[str, str]:
    out = {}
    for el in ET.parse(xml_path).getroot().iter():
        if el.tag.endswith("TextLine"):
            custom = el.get("custom", "") or ""
            if "structure_line_id_" not in custom:
                continue
            line_id = custom.split("structure_line_id_")[1]
            text = ""
            for te in el:
                if te.tag.endswith("TextEquiv"):
                    for uni in te:
                        if uni.tag.endswith("Unicode") and uni.text:
                            text = uni.text
                    break
            out[line_id] = text
    return out


def line_coords(xml_path: Path) -> dict[str, str]:
    out = {}
    for el in ET.parse(xml_path).getroot().iter():
        if el.tag.endswith("TextLine") and "structure_line_id_" in (el.get("custom") or ""):
            coords = next((c for c in el if c.tag.endswith("Coords")), None)
            out[el.get("custom").split("structure_line_id_")[1]] = coords.get("points") if coords is not None else ""
    return out


def add_images(ms_root: Path, pages: list[tuple[str, Path]], scratch: Path) -> None:
    """The app's upload step for new pages only (pages already uploaded are not re-saved)."""
    from inference import resize_manuscript_images

    if scratch.exists():
        shutil.rmtree(scratch)
    (scratch / "images").mkdir(parents=True)
    for page_id, image in pages:
        shutil.copy2(image, scratch / "images" / f"{page_id}.jpg")
    written = resize_manuscript_images(str(scratch))
    if sorted(written or []) != sorted(page_id for page_id, _ in pages):
        raise RuntimeError(f"upload resize wrote {written}")
    for sub in ("images", "images_resized"):
        (ms_root / sub).mkdir(parents=True, exist_ok=True)
        for page_id, _ in pages:
            target = ms_root / sub / f"{page_id}.jpg"
            shutil.copy2(scratch / sub / f"{page_id}.jpg", target)
            os.chmod(target, 0o644)  # the task's files are read-only; the app's copies are not
    shutil.rmtree(scratch)


def place_training_labels(ms_root: Path, page_id: str, page_dir: Path) -> str:
    """The tool's files for this page (detection the annotator corrected, corrected graph, drawn
    boxes, reading-direction annotations) plus the ground-truth PAGE-XML. Returns the detection id."""
    tool = page_dir / "labels" / "annotation_tool"
    record = json.loads((tool / "craft_detection" / "pages" / f"{page_id}.json").read_text(encoding="utf-8"))
    rels = [
        f"gnn-dataset/{page_id}_inputs_normalized.txt", f"gnn-dataset/{page_id}_inputs_unnormalized.txt",
        f"gnn-dataset/{page_id}_dims.txt", f"heatmaps/{page_id}.jpg", f"craft_detection/pages/{page_id}.json",
        *[str(p.relative_to(tool)) for p in (tool / "craft_detection" / "store" / page_id).rglob("*") if p.is_file()],
        *[str(p.relative_to(tool)) for p in (tool / "layout_analysis_output" / "gnn-format").glob(f"{page_id}_*")],
    ]
    rd = tool / "layout_analysis_output" / "page-xml-format" / f"{page_id}_reading_direction_metadata.json"
    if rd.exists():
        rels.append(str(rd.relative_to(tool)))
    for rel in rels:
        target = ms_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tool / rel, target)
        os.chmod(target, 0o644)
    xml_target = ms_root / "layout_analysis_output" / "page-xml-format" / f"{page_id}.xml"
    shutil.copy2(page_dir / "ground_truth.xml", xml_target)
    os.chmod(xml_target, 0o644)
    return str(record["detection_id"])


def latest_craft_revision(ms_root: Path, page_id: str) -> dict:
    registry = ms_root / "active_learning" / "craft" / "registry.json"
    if not registry.exists():
        return {}
    revisions = (json.loads(registry.read_text(encoding="utf-8")).get("page_revisions") or {}).get(page_id) or []
    return dict(revisions[-1]) if revisions else {}


def snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


def backup_small_files(root: Path, before: dict, backup: Path) -> None:
    if backup.exists():
        shutil.rmtree(backup)
    for rel, (size, _) in before.items():
        if size <= LARGE_FILE_BYTES:
            target = backup / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / rel, target)


def restore(root: Path, before: dict, backup: Path, dirs_before: set[str]) -> dict:
    """Return the manuscript to ``before``: delete new files and folders, put back every small file
    from the backup (whether or not it looks changed), and refuse if a large file changed."""
    after = snapshot(root)
    created = sorted(set(after) - set(before))
    changed = sorted(rel for rel in set(after) & set(before) if after[rel] != before[rel])
    vanished = sorted(set(before) - set(after))
    for rel in created:
        (root / rel).unlink()
    large = [rel for rel in changed + vanished if before[rel][0] > LARGE_FILE_BYTES]
    if large:
        raise RuntimeError(f"evaluation changed large training-state files: {large}")
    for rel, (size, _) in before.items():
        if size <= LARGE_FILE_BYTES:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).unlink(missing_ok=True)  # replace, whatever the file's mode
            shutil.copy2(backup / rel, root / rel)
    for d in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        if str(d.relative_to(root)) not in dirs_before and not any(d.iterdir()):
            d.rmdir()
    if snapshot(root) != before:
        raise RuntimeError("could not restore the manuscript's training state")
    shutil.rmtree(backup)
    return {"created": len(created), "restored": len(changed) + len(vanished)}


def read_test_page(client, ms_name: str, ms_root: Path, entry: dict, out_dir: Path, report: dict) -> None:
    """Open (JIT detection + GNN), draft-save (PAGE-XML + crops), recognise; copy the PAGE-XML out."""
    page_id = entry["page_id"]
    d = check(client.get(f"/semi-segment/{ms_name}/{page_id}"), f"open test {page_id}")
    det = d.get("craftDetection") or {}
    graph = {"nodes": d["graph"]["nodes"], "edges": d["graph"]["edges"]}
    n = len(graph["nodes"])
    if d.get("layoutFromSavedGraph"):
        raise RuntimeError(f"test page {page_id} opened with a saved graph: state from an earlier read leaked")
    payload = {
        "graph": graph, "baselineGraph": graph, "modifications": [], "textlineLabels": [-1] * n,
        "textboxLabels": [-1] * n, "readingDirectionAnnotations": [], "textContent": {},
        "runRecognition": False, "recognitionEngine": "local", "activeLearningEnabled": True,
        "layoutActiveLearningEnabled": True, "craftDetectionId": det.get("detection_id"),
        "saveIntent": "draft", "saveScope": "layout", "layoutEffortLoggingEnabled": False,
    }
    check(client.post(f"/semi-segment/{ms_name}/{page_id}", json=payload), f"draft save {page_id}")
    source = ms_root / "layout_analysis_output" / "page-xml-format" / f"{page_id}.xml"
    rec = recognized(check(client.post("/recognize-text", json={"manuscript": ms_name, "page": page_id,
                                                                "recognitionEngine": "local"}),
                           f"recognize test {page_id}"), source, f"recognize test page {page_id}")
    target = out_dir / entry["prediction"]
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    report["test"][page_id] = {
        "detector_checkpoint": det.get("checkpoint_id"), "detection_status": det.get("status"),
        "ocr_checkpoint": rec.get("checkpointId"), "nodes": n, "predicted_lines": len(structure_texts(source)),
        "recognized_lines": len(rec.get("text") or {}),
    }
    log(f"read test page {page_id}: {report['test'][page_id]}")


# --------------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    args = parser.parse_args()
    t_start = time.monotonic()
    task = json.loads(args.task.read_text(encoding="utf-8"))
    input_dir = args.task.resolve().parent
    out_dir, state_dir = args.output.resolve(), args.state.resolve()
    if task["session"]["scope"] != "per_manuscript":
        raise SystemExit("the production app fine-tunes manuscript-locally: only scope per_manuscript is supported")
    if int(task["session"]["seed"]) not in SUPPORTED_SEEDS:
        raise SystemExit(f"seed {task['session']['seed']} unsupported: production fixes its training seeds")
    manuscripts = {e["manuscript"] for e in task["train"] + task["test"]}
    if len(manuscripts) != 1:
        raise SystemExit(f"expected one manuscript, got {sorted(manuscripts)}")
    manuscript = manuscripts.pop()
    train = sorted(task["train"], key=lambda e: e["round"])
    train_ids = [e["page_id"] for e in train]

    # ---- state: continue the session's manuscript when it holds a prefix of this task's pages
    upload_root = state_dir / "upload_root"
    ms_name = f"bench__{manuscript}"
    ms_root = upload_root / ms_name
    session_file = state_dir / "session.json"
    session = json.loads(session_file.read_text(encoding="utf-8")) if session_file.exists() else None
    reusable = (
        session is not None and session.get("schema") == STATE_SCHEMA and session.get("variant") == args.variant
        and session.get("manuscript") == manuscript and not session.get("in_progress")
        and train_ids[: len(session.get("trained", []))] == session.get("trained") and ms_root.exists()
        and session.get("adapter_code") == code_hash() and session.get("app_code") == git_head()
    )
    if not reusable:
        if upload_root.exists():
            shutil.rmtree(upload_root)
        session = {"schema": STATE_SCHEMA, "variant": args.variant, "manuscript": manuscript, "trained": [],
                   "app_code": git_head(), "adapter_code": code_hash(), "created_at": utc(), "jobs": []}
    log(f"task k={task['k']} manuscript={manuscript} variant={args.variant}; trained so far {session['trained']}; "
        f"to train {train_ids[len(session['trained']):]}; {'continuing' if reusable else 'fresh'} state")
    upload_root.mkdir(parents=True, exist_ok=True)

    app_mod = load_app(upload_root)
    client = app_mod.app.test_client()
    from recognition.line_segmentation.strategy_config import get_production_strategy_name

    report = {"variant": args.variant, "manuscript": manuscript, "k": task["k"], "app_code": git_head(),
              "text_line_strategy": get_production_strategy_name(),
              "adapter_code": code_hash(), "continued_state": bool(reusable),
              "craft_recipe": CRAFT_RECIPE, "ocr_recipe": OCR_RECIPE, "pages": {}, "jobs": []}
    seen_jobs: set[str] = set()

    if not ms_root.exists():
        from craft_detection import jit_marker

        ms_root.mkdir(parents=True)
        # The upload defaults (and the annotation tool's settings for these pages).
        app_mod._write_manuscript_processing_settings(
            ms_root, target_longest_side=3500, min_distance=20, pipeline_visualization_enabled=False,
            craft_detection=jit_marker())
        (ms_root / "images").mkdir()
        if args.variant == "craft_ft":
            check(client.post(f"/manuscript/{ms_name}/craft-active-learning", json={"enabled": True}), "enable CRAFT AL")
        session_file.write_text(json.dumps(session, indent=1), encoding="utf-8")

    # ---- training pages, in order
    t_train = time.monotonic()
    for entry in train[len(session["trained"]):]:
        page_id = entry["page_id"]
        page_dir = input_dir / Path(entry["image"]).parent
        session["in_progress"] = page_id
        session_file.write_text(json.dumps(session, indent=1), encoding="utf-8")
        page_report = {"round": entry["round"]}
        t0 = time.monotonic()
        settings = json.loads((page_dir / "labels/annotation_tool/processing_settings.json").read_text(encoding="utf-8"))
        if (settings.get("target_longest_side"), settings.get("min_distance")) != (3500, 20):
            raise RuntimeError(f"{page_id}: annotated with settings {settings} other than the upload defaults")
        add_images(ms_root, [(page_id, input_dir / entry["image"])], state_dir / "upload_scratch")
        detection_id = place_training_labels(ms_root, page_id, page_dir)

        d = check(client.get(f"/semi-segment/{ms_name}/{page_id}"), f"open {page_id}")
        det = d.get("craftDetection") or {}
        if det.get("detection_id") != detection_id or not d.get("layoutFromSavedGraph"):
            raise RuntimeError(f"{page_id}: page did not open with its annotation-time detection and graph: {det}")
        graph = {"nodes": d["graph"]["nodes"], "edges": d["graph"]["edges"]}
        n = len(graph["nodes"])
        common = {
            "graph": graph, "modifications": [], "textlineLabels": [-1] * n,
            "runRecognition": False, "recognitionEngine": "local",
            "activeLearningEnabled": True, "layoutActiveLearningEnabled": True,
            "craftDetectionId": detection_id, "layoutEffortLoggingEnabled": False,
        }
        layout_payload = {
            **common, "baselineGraph": graph, "textboxLabels": textbox_payload(d.get("textbox_labels"), n),
            "readingDirectionAnnotations": remap_reading_direction(d.get("readingDirectionAnnotations"), graph),
            "textContent": {}, "saveIntent": "commit", "saveScope": "layout",
        }
        r = check(client.post(f"/semi-segment/{ms_name}/{page_id}", json=layout_payload), f"layout commit {page_id}")
        if not (r.get("craftDetection") or {}).get("supervision_usable", False):
            raise RuntimeError(f"{page_id}: CRAFT detection not usable as supervision after the commit: {r.get('craftDetection')}")
        page_report["craft_queued"] = len(r.get("craftActiveLearningQueuedJobIds") or [])
        page_report["gnn_queued"] = len(r.get("layoutActiveLearningQueuedJobIds") or [])
        page_report["reading_direction_annotations"] = len(layout_payload["readingDirectionAnnotations"])
        craft_revision = latest_craft_revision(ms_root, page_id)
        page_report["craft_effective_edits"] = craft_revision.get("effective_edit_count")
        expected_craft = int(args.variant == "craft_ft" and bool(craft_revision.get("snapshot_complete"))
                             and int(craft_revision.get("effective_edit_count") or 0) >= 1)
        if page_report["gnn_queued"] != 1 or page_report["craft_queued"] != expected_craft:
            raise RuntimeError(f"{page_id}: queued GNN {page_report['gnn_queued']} (expected 1), CRAFT "
                               f"{page_report['craft_queued']} (expected {expected_craft}; revision {craft_revision})")
        report["jobs"] += job_summaries(wait_idle(app_mod), seen_jobs)

        # Sanity: the regenerated page has the ground truth's lines.
        xml_path = ms_root / "layout_analysis_output" / "page-xml-format" / f"{page_id}.xml"
        gt_texts = structure_texts(page_dir / "ground_truth.xml")
        regen = structure_texts(xml_path)
        if set(regen) != set(gt_texts):
            raise RuntimeError(f"{page_id}: regenerated line ids {sorted(regen)} != ground truth {sorted(gt_texts)}")
        gt_coords, regen_coords = line_coords(page_dir / "ground_truth.xml"), line_coords(xml_path)
        page_report["lines"] = len(gt_texts)
        page_report["lines_with_identical_coords"] = sum(1 for k in gt_coords if gt_coords[k] == regen_coords.get(k))

        recognized(check(client.post("/recognize-text", json={"manuscript": ms_name, "page": page_id,
                                                              "recognitionEngine": "local"}), f"recognize {page_id}"),
                   xml_path, f"recognize training page {page_id}")
        d2 = check(client.get(f"/semi-segment/{ms_name}/{page_id}"), f"reopen {page_id}")
        graph2 = {"nodes": d2["graph"]["nodes"], "edges": d2["graph"]["edges"]}
        n2 = len(graph2["nodes"])
        text_payload = {
            **common, "graph": graph2, "textlineLabels": [-1] * n2, "baselineGraph": None,
            "textboxLabels": textbox_payload(d2.get("textbox_labels"), n2),
            "readingDirectionAnnotations": remap_reading_direction(d2.get("readingDirectionAnnotations"), graph2),
            "textContent": {line_id: text for line_id, text in gt_texts.items()},
            "saveIntent": "commit", "saveScope": "text_only",
        }
        r2 = check(client.post(f"/semi-segment/{ms_name}/{page_id}", json=text_payload), f"text commit {page_id}")
        page_report["ocr_queued"] = len(r2.get("activeLearningQueuedJobIds") or [])
        if page_report["ocr_queued"] != 1:
            raise RuntimeError(f"{page_id}: queued OCR {page_report['ocr_queued']} (expected 1)")
        report["jobs"] += job_summaries(wait_idle(app_mod), seen_jobs)
        committed = structure_texts(xml_path)
        if {k: v for k, v in committed.items() if v} != {k: v for k, v in gt_texts.items() if v}:
            raise RuntimeError(f"{page_id}: committed transcriptions differ from the ground truth")
        page_report["seconds"] = round(time.monotonic() - t0, 1)
        report["pages"][page_id] = page_report
        session["trained"].append(page_id)
        session.pop("in_progress", None)
        session_file.write_text(json.dumps(session, indent=1), encoding="utf-8")
        log(f"trained on {page_id}: {page_report}")
    train_seconds = time.monotonic() - t_train
    if session["trained"] != train_ids:
        raise RuntimeError(f"trained pages {session['trained']} != task's {train_ids}")

    # ---- active checkpoints (for the record; read-only file reads, the status routes write)
    for lineage in ("craft", "layout", "recognition"):
        registry = ms_root / "active_learning" / lineage / "registry.json"
        data = json.loads(registry.read_text(encoding="utf-8")) if registry.exists() else {}
        report[f"{lineage}_active_checkpoint"] = data.get("active_checkpoint_id")
        report[f"{lineage}_active_learning_enabled"] = data.get("active_learning_enabled")

    # ---- test pages: read with the current models, then restore the training state
    t_eval = time.monotonic()
    wait_idle(app_mod)
    before = snapshot(ms_root)
    dirs_before = {str(p.relative_to(ms_root)) for p in ms_root.rglob("*") if p.is_dir()}
    backup = state_dir / "eval_backup"
    backup_small_files(ms_root, before, backup)
    # Until the restore succeeds the manuscript holds test pages: a later call must not reuse it.
    session["in_progress"] = "reading test pages"
    session_file.write_text(json.dumps(session, indent=1), encoding="utf-8")
    test = task["test"]
    failures = []
    add_images(ms_root, [(e["page_id"], input_dir / e["image"]) for e in test], state_dir / "upload_scratch")
    report["test"] = {}
    try:
        for entry in test:
            page_id = entry["page_id"]
            try:
                read_test_page(client, ms_name, ms_root, entry, out_dir, report)
            except Exception:
                failures.append(page_id)
                report["test"][page_id] = {"error": traceback.format_exc()[-3000:]}
                log(f"FAILED to read test page {page_id}:\n{report['test'][page_id]['error']}")
        report["jobs"] += job_summaries(wait_idle(app_mod), seen_jobs)
    finally:
        import craft_detection

        craft_detection.wait_for_prefetch_idle(timeout=600.0)
        report["restore"] = restore(ms_root, before, backup, dirs_before)
    session.pop("in_progress", None)
    eval_seconds = time.monotonic() - t_eval

    session["jobs"] = session.get("jobs", []) + report["jobs"]
    session_file.write_text(json.dumps(session, indent=1), encoding="utf-8")

    def job_seconds(job_type: str) -> float:
        total = 0.0
        for j in report["jobs"]:
            if j["job_type"] == job_type and j.get("started_at") and j.get("finished_at"):
                total += (datetime.fromisoformat(j["finished_at"]) - datetime.fromisoformat(j["started_at"])).total_seconds()
        return round(total, 1)

    report.update({
        "craft_job_seconds": job_seconds("craft_fine_tune"), "gnn_job_seconds": job_seconds("gnn_fine_tune"),
        "ocr_job_seconds": job_seconds("ocr_fine_tune"), "failed_test_pages": len(failures),
        "train_seconds": round(train_seconds, 1), "eval_seconds": round(eval_seconds, 1),
        "total_seconds": round(time.monotonic() - t_start, 1), "pages_trained_this_call": len(report["pages"]),
        "craft_jobs_total": sum(1 for j in session["jobs"] if j["job_type"] == "craft_fine_tune" and j["state"] == "completed"),
        "gnn_jobs_total": sum(1 for j in session["jobs"] if j["job_type"] == "gnn_fine_tune" and j["state"] == "completed"),
        "ocr_jobs_total": sum(1 for j in session["jobs"] if j["job_type"] == "ocr_fine_tune" and j["state"] == "completed"),
    })
    (out_dir / "method_report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    log(f"done k={task['k']}: train {train_seconds:.0f}s, eval {eval_seconds:.0f}s")
    if failures:
        log(f"test pages that could not be read: {failures}")
        return 2
    return 0


if __name__ == "__main__":
    import signal

    def _terminate(signum, frame):
        raise SystemExit(f"terminated by signal {signum}")

    signal.signal(signal.SIGTERM, _terminate)
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        sys.exit(1)

"""Production health check: JIT inference and background fine-tuning of all three models.

Drives the real Flask app through ``app.test_client()`` and the real job orchestrator
(spawned workers, GPU lease), against a throwaway JIT manuscript built from three
circular_layout page images (the local, untracked ``app/input_manuscripts/circular_layout``).
``UPLOAD_FOLDER`` points at ``app/tests/logs/health_check_three_models/health_root/``
(untracked), so ``app/input_manuscripts/`` is only read; it is fingerprinted before
and after. ``health_check_result.json`` is written beside ``health_root/``.

Sequence:
  1. Upload: resize only, no bulk CRAFT pass. The first page is prefetched.
  2. Open a page: JIT CRAFT detection with the base checkpoint, which must reproduce
     the upload-time nodes. The base GNN predicts edges, and the next page is
     prefetched.
  3. Turn on all three toggles. A Layout Mode commit with the real corrected graph
     freezes the detection and queues a CRAFT job and a GNN job. Recognition plus a
     Read Mode commit with the real transcriptions queues an OCR job.
  4. While training is queued or running, a page load must still return
     (inference outranks training).
  5. All three jobs complete and promote, in separate registries.
  6. An unsaved, prefetched page is re-detected with the new CRAFT checkpoint and laid
     out with the new GNN. After its layout save, recognition uses the new OCR
     checkpoint. The frozen page is never re-detected.

Run from the repository root, on one GPU with enough free VRAM:
  CUDA_VISIBLE_DEVICES=<free gpu> python app/tests/health_check_three_models.py
"""

from __future__ import annotations

import io
import json
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "app"
sys.path[:0] = [str(APP), str(REPO / "src")]
import os  # noqa: E402

os.chdir(APP)

import app as app_module  # noqa: E402
from craft_detection import read_provenance, resolve_active_checkpoint  # noqa: E402

SOURCE = APP / "input_manuscripts" / "circular_layout"
OUT = APP / "tests" / "logs" / "health_check_three_models"
PARENT = OUT / "health_root"
NAME = "jit_health"
ROOT = PARENT / NAME
PAGES = ["14", "56", "65"]  # sorted page order: 14 is prefetched at upload, 65 after opening 56
EDIT_PAGE, NEXT_PAGE, OTHER_PAGE = "56", "65", "14"
PAGE_NS = {"p": "http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15"}
JOB_TIMEOUT = 1500.0
RESULTS: list[tuple[bool, str]] = []


def check(condition: bool, message: str, fatal: bool = True) -> bool:
    RESULTS.append((bool(condition), message))
    print(("PASS " if condition else "FAIL ") + message, flush=True)
    if not condition and fatal:
        finish(1)
    return bool(condition)


def finish(code: int) -> None:
    try:
        app_module.JOB_ORCHESTRATOR.shutdown_workers()
    except Exception as exc:  # noqa: BLE001
        print("shutdown_workers:", exc)
    failed = [m for ok, m in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed" + ("" if not failed else f"; FAILED: {failed}"), flush=True)
    (OUT / "health_check_result.json").write_text(
        json.dumps({"passed": not failed and code == 0, "checks": RESULTS}, indent=1, ensure_ascii=False)
    )
    if not failed and code == 0:
        shutil.rmtree(PARENT, ignore_errors=True)  # throwaway manuscript; kept on failure for debugging
    sys.exit(code)


def fingerprint(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


def wait_for(predicate, timeout: float, what: str):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(1.0)
    check(False, f"timed out waiting for {what}")


def corrected_graph(page: str, max_dimension: float) -> dict:
    g = SOURCE / "layout_analysis_output" / "gnn-format"
    nodes = np.loadtxt(g / f"{page}_inputs_normalized.txt", ndmin=2)
    edges = np.loadtxt(g / f"{page}_edges.txt", dtype=int, ndmin=2).reshape(-1, 2)
    return {
        "graph": {
            "nodes": [{"x": float(x) * max_dimension, "y": float(y) * max_dimension, "s": 0.0} for x, y, _ in nodes],
            "edges": [{"source": int(u), "target": int(v), "label": 1} for u, v in edges],
        },
        "textlineLabels": np.loadtxt(g / f"{page}_labels_textline.txt", dtype=int, ndmin=1).tolist(),
        "textboxLabels": np.loadtxt(g / f"{page}_labels_textbox.txt", dtype=int, ndmin=1).tolist(),
    }


def gt_text(page: str) -> dict:
    root = ET.parse(SOURCE / "layout_analysis_output" / "page-xml-format" / f"{page}.xml").getroot()
    out = {}
    for line in root.findall(".//p:TextLine", PAGE_NS):  # keyed like the app's text payload
        custom = line.get("custom") or ""
        if "structure_line_id_" in custom:
            line_id = custom.split("structure_line_id_")[1].split(";")[0].split("}")[0].strip()
            out[line_id] = line.findtext(".//p:Unicode", default="", namespaces=PAGE_NS)
    return out


def job_status(job_id: str) -> dict:
    return app_module.JOB_ORCHESTRATOR.get_job_status(job_id) or {}


def main() -> None:
    if not SOURCE.is_dir():
        sys.exit(f"needs the local manuscript {SOURCE} (with its corrected layout and transcriptions)")
    source_before = fingerprint(SOURCE)
    listing_before = sorted(p.name for p in (APP / "input_manuscripts").iterdir())
    shutil.rmtree(PARENT, ignore_errors=True)
    PARENT.mkdir(parents=True)
    app_module.UPLOAD_FOLDER = str(PARENT)
    client = app_module.app.test_client()

    # 1. Upload ---------------------------------------------------------------------
    files = [(io.BytesIO((SOURCE / "images_resized" / f"{p}.jpg").read_bytes()), f"{p}.jpg") for p in PAGES]
    t0 = time.time()
    r = client.post("/upload", data={"manuscriptName": NAME, "images": files}, content_type="multipart/form-data")
    body = r.get_json() or {}
    check(r.status_code == 200 and sorted(body.get("pages", [])) == PAGES, f"upload resized {body.get('pages')} in {time.time()-t0:.1f}s")
    settings = json.loads((ROOT / "processing_settings.json").read_text())
    check(settings.get("craft_detection", {}).get("mode") == "jit", "new upload carries the JIT marker")
    check(not any((ROOT / "gnn-dataset" / f"{p}_inputs_normalized.txt").exists() for p in (EDIT_PAGE, NEXT_PAGE)),
          "no bulk CRAFT pass at upload (unopened pages have no nodes)")
    wait_for(lambda: read_provenance(ROOT, OTHER_PAGE), 300, f"prefetch of first page {OTHER_PAGE}")
    check(True, f"first page {OTHER_PAGE} prefetched in the background after upload")

    # 2. Open the page to correct -----------------------------------------------------
    t0 = time.time()
    r = client.get(f"/semi-segment/{NAME}/{EDIT_PAGE}")
    page = r.get_json() or {}
    det = page.get("craftDetection") or {}
    raw = np.loadtxt(SOURCE / "gnn-dataset" / f"{EDIT_PAGE}_inputs_unnormalized.txt", ndmin=2)
    check(r.status_code == 200 and det.get("status") in {"detected", "current"} and det.get("checkpoint_id") == "base",
          f"page {EDIT_PAGE} opened in {time.time()-t0:.1f}s: JIT detection {det.get('status')} with {det.get('checkpoint_id')}")
    check(len(page.get("points", [])) == len(raw), f"base CRAFT reproduces the upload-time node count ({len(page.get('points', []))} vs {len(raw)})")
    check(len(page.get("graph", {}).get("edges", [])) > 0 and page.get("layoutCheckpointId") == "base",
          f"base GNN predicted {len(page.get('graph', {}).get('edges', []))} edges")
    wait_for(lambda: read_provenance(ROOT, NEXT_PAGE), 300, f"prefetch of next page {NEXT_PAGE}")
    check(read_provenance(ROOT, NEXT_PAGE).get("checkpoint_id") == "base", f"next page {NEXT_PAGE} prefetched with the base CRAFT")

    # 3. Toggles on; Layout Mode commit, then Read Mode commit ------------------------
    r = client.post(f"/manuscript/{NAME}/craft-active-learning", json={"enabled": True})
    check(r.status_code == 200 and (r.get_json() or {}).get("enabled") is True, "CRAFT learning toggle on")
    max_dimension = float(max(page["dimensions"]))
    payload = corrected_graph(EDIT_PAGE, max_dimension)
    n_saved, n_raw = len(payload["graph"]["nodes"]), len(raw)
    payload.update({
        "modifications": [{"type": "node_add"}] * max(0, n_saved - n_raw) + [{"type": "node_delete"}] * max(0, n_raw - n_saved),
        "saveIntent": "commit", "saveScope": "layout", "textContent": None, "runRecognition": False,
        "activeLearningEnabled": True, "layoutActiveLearningEnabled": True,
        "craftDetectionId": det.get("detection_id"),
    })
    t0 = time.time()
    r = client.post(f"/semi-segment/{NAME}/{EDIT_PAGE}", json=payload)
    saved = r.get_json() or {}
    craft_jobs = saved.get("craftActiveLearningQueuedJobIds") or []
    gnn_jobs = saved.get("layoutActiveLearningQueuedJobIds") or []
    check(r.status_code == 200, f"Layout Mode commit of page {EDIT_PAGE} ({n_raw} raw -> {n_saved} corrected nodes) in {time.time()-t0:.1f}s")
    check((read_provenance(ROOT, EDIT_PAGE) or {}).get("frozen") is True, f"page {EDIT_PAGE} detection frozen at its first layout save")
    check(len(craft_jobs) == 1, f"CRAFT fine-tune queued: {craft_jobs}")
    check(len(gnn_jobs) == 1, f"GNN fine-tune queued: {gnn_jobs}")

    t0 = time.time()
    r = client.post("/recognize-text", json={"manuscript": NAME, "page": EDIT_PAGE, "recognitionEngine": "local"})
    rec = r.get_json() or {}
    predicted = rec.get("text") or {}
    check(r.status_code == 200 and len(predicted) > 0 and rec.get("checkpointId") == "base",
          f"base OCR recognised {len(predicted)} lines in {time.time()-t0:.1f}s")
    truth = gt_text(EDIT_PAGE)
    text = {line_id: truth.get(line_id, value) for line_id, value in predicted.items()}
    matched = sum(1 for line_id in predicted if line_id in truth)
    check(matched >= 0.8 * len(predicted), f"ground-truth transcriptions mapped onto {matched}/{len(predicted)} regenerated lines")
    payload.update({"saveScope": "text_only", "textContent": text, "modifications": []})
    r = client.post(f"/semi-segment/{NAME}/{EDIT_PAGE}", json=payload)
    ocr_jobs = (r.get_json() or {}).get("activeLearningQueuedJobIds") or []
    check(r.status_code == 200 and len(ocr_jobs) == 1, f"Read Mode commit queued an OCR fine-tune: {ocr_jobs}")

    # 4. Inference outranks training --------------------------------------------------
    states = {j: job_status(j).get("state") for j in craft_jobs + gnn_jobs + ocr_jobs}
    t0 = time.time()
    r = client.get(f"/semi-segment/{NAME}/{OTHER_PAGE}")
    load_s = time.time() - t0
    states_after = {j: job_status(j).get("state") for j in craft_jobs + gnn_jobs + ocr_jobs}
    check(r.status_code == 200 and load_s < 60, f"page {OTHER_PAGE} loaded in {load_s:.1f}s while training was {sorted(set(states.values()) | set(states_after.values()))}")

    # 5. All three jobs complete and promote --------------------------------------------
    t0 = time.time()
    finished = wait_for(lambda: (lambda s: s if all(x.get("state") in {"completed", "failed", "canceled"} for x in s.values()) else None)(
        {j: job_status(j) for j in craft_jobs + gnn_jobs + ocr_jobs}), JOB_TIMEOUT, "the three fine-tune jobs")
    for job_id, status in finished.items():
        check(status.get("state") == "completed", f"{status.get('job_type')} job {status.get('state')}"
              + ("" if status.get("state") == "completed" else f": {status.get('error')}"), fatal=False)
    print(f"jobs finished {time.time()-t0:.0f}s after the commits", flush=True)
    craft_id, craft_path = resolve_active_checkpoint(ROOT)
    check(craft_id != "base" and Path(craft_path).is_file(), f"CRAFT promoted: {craft_id}")
    gnn_path, gnn_id = app_module.active_layout_checkpoint(ROOT, base_checkpoint_path=app_module.MODEL_CHECKPOINT)
    check(gnn_id != "base" and Path(gnn_path).is_file(), f"GNN promoted: {gnn_id}")
    ocr_path, ocr_id, _ = app_module._get_manuscript_local_checkpoint(NAME)
    check(ocr_id not in (None, "base") and Path(ocr_path).is_file(), f"OCR promoted: {ocr_id}")
    check(len({Path(craft_path).resolve(), Path(gnn_path).resolve(), Path(ocr_path).resolve()}) == 3, "three separate promoted checkpoints")

    # 6. The next page uses the new models; the frozen page is untouched -----------------
    r = client.get(f"/semi-segment/{NAME}/{NEXT_PAGE}")
    nxt = r.get_json() or {}
    nd = nxt.get("craftDetection") or {}
    check(nd.get("status") == "redetected" and nd.get("checkpoint_id") == craft_id,
          f"unsaved page {NEXT_PAGE} re-detected with {nd.get('checkpoint_id')} ({len(nxt.get('points', []))} nodes)")
    # Anchored detection (2026-11-13): with a fusion-enabled runtime recipe the promoted
    # checkpoint carries a sidecar with the training pages' geometry, and the re-detection
    # of the next page is a fusion of the base and the promoted model.
    from craft_active_learning_runtime import runtime_recipe_name
    from craft_finetuning.recipes import fusion_config

    recipe_name = runtime_recipe_name()
    if fusion_config(recipe_name).enabled:
        sidecar_file = Path(craft_path).parent / "detection.json"
        sidecar = json.loads(sidecar_file.read_text()) if sidecar_file.is_file() else {}
        check(bool(sidecar.get("fusion", {}).get("enabled")) and bool((sidecar.get("geometry") or {}).get("pitch")),
              f"{recipe_name}: sidecar {sidecar_file.name} enables fusion with geometry {sidecar.get('geometry')}")
        prov = read_provenance(ROOT, NEXT_PAGE) or {}
        fusion_prov = prov.get("fusion") or {}
        check(fusion_prov.get("enabled") is True and prov.get("checkpoint_id") == craft_id,
              f"page {NEXT_PAGE} detected by anchored fusion (stats {fusion_prov.get('stats')})")
    else:
        # craft_recipe_4 (2026-11-19): no fusion; the promoted checkpoint detects the page alone
        sidecar_file = Path(craft_path).parent / "detection.json"
        sidecar = json.loads(sidecar_file.read_text()) if sidecar_file.is_file() else {}
        check(sidecar.get("recipe") == recipe_name and not (sidecar.get("fusion") or {}).get("enabled"),
              f"{recipe_name}: sidecar {sidecar_file.name} disables fusion (the checkpoint detects alone)")
        prov = read_provenance(ROOT, NEXT_PAGE) or {}
        check(prov.get("checkpoint_id") == craft_id and "fusion" not in prov,
              f"page {NEXT_PAGE} detected by the fine-tuned checkpoint alone ({prov.get('node_count')} nodes)")
    check(nxt.get("layoutCheckpointId") == gnn_id and len(nxt.get("graph", {}).get("edges", [])) > 0,
          f"page {NEXT_PAGE} laid out with the promoted GNN {nxt.get('layoutCheckpointId')}")
    client.post(f"/manuscript/{NAME}/craft-active-learning", json={"enabled": False})
    labels = nxt.get("graph", {}).get("textline_labels") or nxt.get("textline_labels") or []
    save = {"graph": nxt["graph"], "textlineLabels": labels if len(labels) == len(nxt["graph"]["nodes"]) else [-1] * len(nxt["graph"]["nodes"]),
            "textboxLabels": nxt.get("textbox_labels") or [], "modifications": [], "saveIntent": "draft", "saveScope": "layout",
            "activeLearningEnabled": False, "layoutActiveLearningEnabled": False, "craftDetectionId": nd.get("detection_id")}
    r = client.post(f"/semi-segment/{NAME}/{NEXT_PAGE}", json=save)
    body = r.get_json() or {}
    queued = [j for key in ("craftActiveLearningQueuedJobIds", "layoutActiveLearningQueuedJobIds", "activeLearningQueuedJobIds")
              for j in (body.get(key) or [])]
    check(r.status_code == 200, f"layout save of page {NEXT_PAGE} (toggles off)")
    check(not queued, f"toggles-off save queued no training job ({queued})", fatal=False)
    r = client.post("/recognize-text", json={"manuscript": NAME, "page": NEXT_PAGE, "recognitionEngine": "local"})
    rec = r.get_json() or {}
    check(r.status_code == 200 and rec.get("checkpointId") == ocr_id and len(rec.get("text") or {}) > 0,
          f"page {NEXT_PAGE} recognised with the promoted OCR {rec.get('checkpointId')} ({len(rec.get('text') or {})} lines)")
    r = client.get(f"/semi-segment/{NAME}/{EDIT_PAGE}")
    check((r.get_json() or {}).get("craftDetection", {}).get("status") == "frozen" and (r.get_json() or {}).get("layoutFromSavedGraph") is True,
          f"committed page {EDIT_PAGE} stays frozen and loads its saved graph")

    check(fingerprint(SOURCE) == source_before, "real circular_layout manuscript untouched")
    check(sorted(p.name for p in (APP / "input_manuscripts").iterdir()) == listing_before, "app/input_manuscripts/ gained nothing")
    finish(0 if all(ok for ok, _ in RESULTS) else 1)


if __name__ == "__main__":
    main()

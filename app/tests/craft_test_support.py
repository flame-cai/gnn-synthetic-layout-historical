"""Shared fixtures for the CRAFT JIT-detection and CRAFT active-learning tests.

A fake detector replaces `craft_detection._detect_fn`, so no test needs a GPU
or the real CRAFT weights. Its output depends on the checkpoint path, so a
promotion produces a visibly different detection.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image


TESTS_ROOT = Path(__file__).resolve().parent
APP_ROOT = TESTS_ROOT.parent
REPO_ROOT = APP_ROOT.parent
for _path in (str(APP_ROOT), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import craft_detection  # noqa: E402
from manuscript_craft_registry import craft_runtime_root, update_registry  # noqa: E402


IMAGE_SIZE = (640, 480)  # W, H: big enough for the upload's 600 px minimum
# heatmap px (x, y); four peaks that become raw CRAFT nodes
PEAKS = ((40, 40), (80, 40), (120, 40), (160, 40))


class FakeDetector:
    """Deterministic stand-in for CRAFT. Records every call."""

    def __init__(self, delay: float = 0.0):
        self.calls: list[tuple[str, str, str]] = []
        self.delay = float(delay)
        self.last_score: np.ndarray | None = None
        self._guard = threading.Lock()

    def __call__(self, checkpoint_path, image_path, min_distance, device, cache_model=True):
        with self._guard:
            self.calls.append((str(checkpoint_path), str(image_path), str(device)))
        if self.delay:
            time.sleep(self.delay)
        with Image.open(image_path) as image:
            width, height = image.size
        rows, cols = height // 2, width // 2
        salt = int(hashlib.sha256(str(checkpoint_path).encode()).hexdigest()[:4], 16) / 65535.0
        score = np.zeros((rows, cols), dtype=np.float32)
        base = Path(str(checkpoint_path)).name == "craft_mlt_25k.pth"
        peaks = PEAKS if base else PEAKS[:3] + ((200, 40),)  # a fine-tuned detector moves a node
        for x, y in peaks:
            score[y - 2 : y + 3, x - 2 : x + 3] = 0.3
            score[y, x] = 0.6 + 0.3 * salt
        raw = np.array([[float(x), float(y), 2.0] for x, y in peaks], dtype=np.float64)
        longest = max(score.shape)
        self.last_score = score
        return score, raw, raw / longest, f"{width/2} {height/2}"


def tree_state(root: Path) -> dict:
    """Path -> (is_dir, size, mtime_ns, sha256) for everything under ``root``."""
    state = {}
    for path in sorted(Path(root).rglob("*")):
        stat = path.stat()
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        state[str(path.relative_to(root))] = (path.is_dir(), stat.st_size, stat.st_mtime_ns, digest)
    return state


def make_temp_dir(test_case, name: str) -> Path:
    root = Path(tempfile.mkdtemp(prefix=f"craft_{name}_"))
    test_case.addCleanup(shutil.rmtree, root, True)
    return root


def write_image(path: Path, size=IMAGE_SIZE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(len(path.name))
    array = (rng.random((size[1], size[0], 3)) * 255).astype(np.uint8)
    Image.fromarray(array).save(path, "JPEG")


def make_jit_manuscript(parent: Path, name: str = "jit_ms", pages=("p1", "p2", "p3")) -> Path:
    root = parent / name
    for page in pages:
        write_image(root / "images_resized" / f"{page}.jpg")
    settings = {
        "target_longest_side": 3500,
        "min_distance": 20,
        "line_segmentation_args": {},
        "pipeline_visualization": {"enabled": False, "max_line_previews": 24},
        "craft_detection": craft_detection.jit_marker(),
    }
    (root / "processing_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return root


def make_legacy_manuscript(parent: Path, name: str = "legacy_ms", pages=("p1", "p2")) -> Path:
    root = parent / name
    for page in pages:
        write_image(root / "images_resized" / f"{page}.jpg")
        (root / "heatmaps").mkdir(parents=True, exist_ok=True)
        (root / "heatmaps" / f"{page}.jpg").write_bytes(b"legacy heatmap")
        data = root / "gnn-dataset"
        data.mkdir(parents=True, exist_ok=True)
        (data / f"{page}_inputs_normalized.txt").write_text("0.100000 0.100000 0.000000\n")
        (data / f"{page}_inputs_unnormalized.txt").write_text("16.000000 16.000000 0.000000\n")
        (data / f"{page}_dims.txt").write_text("320.0 240.0")
    (root / "processing_settings.json").write_text(
        json.dumps({"target_longest_side": 3500, "min_distance": 20}), encoding="utf-8"
    )
    return root


def promote_fake_checkpoint(root: Path, checkpoint_id: str) -> Path:
    path = craft_runtime_root(root) / "checkpoints" / checkpoint_id / "model.pth"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"fake {checkpoint_id}".encode())
    with update_registry(root) as registry:
        registry.mark_candidate({"candidate_id": checkpoint_id, "checkpoint_path": path})
        registry.promote_candidate(checkpoint_id, {"passed": True, "reason": "test"})
    return path


def write_corrected_graph(root: Path, page: str, *, delete_raw=(), add_nodes=(), boxes=None) -> list[dict]:
    """Write gnn-format files as a layout save would, from the live raw nodes.

    Returns the GUI graph nodes (image px) that were saved.
    """
    raw = np.loadtxt(root / "gnn-dataset" / f"{page}_inputs_unnormalized.txt", ndmin=2)
    dims = np.loadtxt(root / "gnn-dataset" / f"{page}_dims.txt")
    longest = float(max(dims))
    kept = [row[:2] for index, row in enumerate(raw) if index not in set(delete_raw)]
    heatmap_xy = [list(map(float, xy)) for xy in kept] + [list(map(float, xy)) for xy in add_nodes]
    gnn_format = root / "layout_analysis_output" / "gnn-format"
    gnn_format.mkdir(parents=True, exist_ok=True)
    unnormalized = np.array([[x, y, 0.0] for x, y in heatmap_xy]) if heatmap_xy else np.zeros((0, 3))
    normalized = np.array([[x / longest, y / longest, 0.0] for x, y in heatmap_xy]) if heatmap_xy else np.zeros((0, 3))
    np.savetxt(gnn_format / f"{page}_inputs_unnormalized.txt", unnormalized, fmt="%f")
    np.savetxt(gnn_format / f"{page}_inputs_normalized.txt", normalized, fmt="%f")
    shutil.copyfile(root / "gnn-dataset" / f"{page}_dims.txt", gnn_format / f"{page}_dims.txt")
    count = len(heatmap_xy)
    (gnn_format / f"{page}_labels_textline.txt").write_text("".join("0\n" for _ in range(count)))
    (gnn_format / f"{page}_labels_textbox.txt").write_text("".join("0\n" for _ in range(count)))
    (gnn_format / f"{page}_edges.txt").write_text("".join(f"{i} {i + 1}\n" for i in range(max(0, count - 1))))
    if boxes:
        (gnn_format / f"{page}_node_boxes.json").write_text(
            json.dumps({"schema_version": 1, "coordinate_space": "heatmap", "boxes": boxes})
        )
    return [{"x": 2.0 * x, "y": 2.0 * y, "s": 0.0} for x, y in heatmap_xy]


class PatchedDetector:
    """Context manager: fake detector + CPU device for craft_detection."""

    def __init__(self, detector: FakeDetector | None = None):
        self.detector = detector or FakeDetector()
        self._saved = None

    def __enter__(self) -> FakeDetector:
        self._saved = (craft_detection._detect_fn, craft_detection._preferred_device)
        craft_detection._detect_fn = self.detector
        craft_detection._preferred_device = lambda checkpoint_path: "cpu"
        return self.detector

    def __exit__(self, *exc):
        craft_detection.wait_for_prefetch_idle(30)
        craft_detection._detect_fn, craft_detection._preferred_device = self._saved
        return False


def env_without(*names):
    return {key: value for key, value in os.environ.items() if key not in names}

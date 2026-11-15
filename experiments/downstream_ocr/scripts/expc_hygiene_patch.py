"""One-off patch (2026-11-15): Experiment C hygiene, applied only after the coupling 2x2 run
finished (its jobs import experiment_c.py from the live repository).

    python experiments/downstream_ocr/scripts/expc_hygiene_patch.py <repo_root> [--check]

Adds to ``experiment_c.py``:
* ``manifest.json`` records the code the fold actually ran (sha256 of every module the
  process imported from the repository or its snapshot), the snapshot's tree hash when it
  ran from one, the fold file's hash, and one tree hash per manuscript input part
  (ground-truth PAGE-XML and reading-direction metadata, corrected graphs, images, stored
  detection, processing settings);
* ``checks.json`` records, per cell, how many lines the OCR orientation check looked at
  and which it rotated 180 degrees (the harness used to discard this);
and the matching unit tests. ``--check`` only reports whether each edit would apply.
Idempotent: an edit already present is skipped.
"""
from __future__ import annotations

import sys
from pathlib import Path

EDITS_C = [
    # 1. helpers, before the fold section
    ('''# --------------------------------------------------------------------------- fold
''', '''# --------------------------------------------------------------------------- provenance

INPUT_PARTS = ("images_resized", "heatmaps", "gnn-dataset", "layout_analysis_output/gnn-format",
               "layout_analysis_output/page-xml-format", "processing_settings.json")


def _tree_sha256(files: dict[str, str]) -> str:
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(f"{rel}\\0{files[rel]}\\n".encode())
    return h.hexdigest()


def input_hashes(root: Path) -> dict:
    """One tree hash (over relative path and file sha256) per input part of a manuscript:
    the ground truth (corrected PAGE-XML, reading-direction metadata, corrected graphs), the
    images, the stored detection and the processing settings."""
    root = Path(root)
    out = {}
    for part in INPUT_PARTS:
        path = root / part
        if path.is_file():
            out[part] = _sha256(path)
        elif path.is_dir():
            files = {p.relative_to(path).as_posix(): _sha256(p) for p in sorted(path.rglob("*")) if p.is_file()}
            out[part] = {"files": len(files), "tree_sha256": _tree_sha256(files)}
        else:
            out[part] = None
    return out


def loaded_code_sha256() -> dict:
    """sha256 of every Python module this process imported from the repository (or from the
    snapshot it runs from): the code the fold actually ran."""
    root = REPO_ROOT.resolve()
    out = {}
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if not file or not file.endswith(".py"):
            continue
        path = Path(file).resolve()
        if path.is_relative_to(root):
            out[path.relative_to(root).as_posix()] = _sha256(path)
    return dict(sorted(out.items()))


def code_provenance() -> dict:
    """Where the code came from: a frozen snapshot (``expc_snapshot.py``) or the live repo."""
    meta_path = REPO_ROOT / "SNAPSHOT.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {"snapshot": str(REPO_ROOT), "tree_sha256": meta["tree_sha256"], "git_head": meta["git_head"],
                "created_at": meta["created_at"], "uncommitted_paths": len(meta["git_status"])}
    return {"snapshot": None, "live_repo": str(REPO_ROOT)}


def orientation_summary(per_line_predictions) -> dict:
    """The OCR orientation check of one cell (``recognition/auto_orientation.py``): lines it
    looked at, and the lines whose 180-degree reading it kept."""
    checked = [line for line in per_line_predictions if line.get("auto_orientation")]
    rotated = [line for line in checked if line["auto_orientation"]["selected_transform"] != "identity"]
    return {"checked": len(checked), "rotated": len(rotated),
            "rotated_lines": [[line["page_id"], line["line_custom"], line["auto_orientation"]["reason"]] for line in rotated]}


# --------------------------------------------------------------------------- fold
'''),
    # 2. per-cell orientation record
    ('''                                         "seconds": round(time.time() - t0, 1),
                                         **prediction_summary(Path(prediction.prediction_folder), fold.test_page_ids)}''',
     '''                                         "seconds": round(time.time() - t0, 1),
                                         "orientation": orientation_summary(prediction.per_line_predictions),
                                         **prediction_summary(Path(prediction.prediction_folder), fold.test_page_ids)}'''),
    # 3. manifest provenance
    ('''        "cleanup": cleanup, "code_sha256": {p.name: _sha256(p) for p in (''',
     '''        "code_provenance": code_provenance(), "loaded_code_sha256": loaded_code_sha256(),
        "input_sha256": input_hashes(paths.root),
        "folds_file_sha256": _sha256(FOLDS_DIR / f"{paths.manuscript_id}.json"),
        "cleanup": cleanup, "code_sha256": {p.name: _sha256(p) for p in ('''),
]

EDITS_TEST = [
    ('''class SeedTest(unittest.TestCase):''', '''class ProvenanceTest(unittest.TestCase):
    def test_input_hashes_change_with_any_input_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "layout_analysis_output" / "page-xml-format").mkdir(parents=True)
            (root / "layout_analysis_output" / "page-xml-format" / "1.xml").write_text("a")
            (root / "processing_settings.json").write_text("{}")
            before = C.input_hashes(root)
            self.assertIsNone(before["images_resized"])
            self.assertEqual(before["layout_analysis_output/page-xml-format"]["files"], 1)
            (root / "layout_analysis_output" / "page-xml-format" / "1.xml").write_text("b")
            after = C.input_hashes(root)
            self.assertNotEqual(before["layout_analysis_output/page-xml-format"], after["layout_analysis_output/page-xml-format"])
            self.assertEqual(before["processing_settings.json"], after["processing_settings.json"])

    def test_loaded_code_covers_this_module(self):
        code = C.loaded_code_sha256()
        self.assertIn("experiments/downstream_ocr/experiment_c.py", code)
        self.assertTrue(all(k.endswith(".py") for k in code))

    def test_orientation_summary(self):
        lines = [{"page_id": "1", "line_custom": "a", "auto_orientation": None},
                 {"page_id": "1", "line_custom": "b", "auto_orientation": {"selected_transform": "identity", "reason": "tie"}},
                 {"page_id": "2", "line_custom": "c", "auto_orientation": {"selected_transform": "rotate_180", "reason": "more"}}]
        self.assertEqual(C.orientation_summary(lines), {"checked": 2, "rotated": 1, "rotated_lines": [["2", "c", "more"]]})


class SeedTest(unittest.TestCase):'''),
]


def apply(path: Path, edits, check: bool) -> list[str]:
    text = path.read_text(encoding="utf-8")
    report = []
    for old, new in edits:
        if new in text:
            report.append(f"{path.name}: already applied ({old.strip().splitlines()[0][:50]})")
            continue
        if text.count(old) != 1:
            raise SystemExit(f"{path}: anchor found {text.count(old)} times: {old[:80]!r}")
        text = text.replace(old, new)
        report.append(f"{path.name}: {'would apply' if check else 'applied'} ({old.strip().splitlines()[0][:50]})")
    if not check:
        path.write_text(text, encoding="utf-8")
    return report


def main() -> None:
    root = Path(sys.argv[1])
    check = "--check" in sys.argv[2:]
    base = root / "experiments" / "downstream_ocr"
    for line in apply(base / "experiment_c.py", EDITS_C, check) + apply(base / "tests" / "test_experiment_c.py", EDITS_TEST, check):
        print(line)


if __name__ == "__main__":
    main()

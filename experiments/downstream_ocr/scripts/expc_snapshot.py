"""Freeze the code an Experiment C run executes, so edits made during a run cannot leak into it.

    python experiments/downstream_ocr/scripts/expc_snapshot.py <dest>

Copies the working tree's code (tracked and untracked files, uncommitted edits included)
of ``app/``, ``src/``, ``experiments/downstream_ocr/`` and
``experiments/ocr_recipe_iterations/`` into ``<dest>``: what git tracks or would track
(``git ls-files --cached --others --exclude-standard``). What is data or weights is
symlinked to the live repository instead: every path .gitignore excludes (e.g. the
pretrained OCR weights, old manuscript copies), ``app/input_manuscripts`` (hashed separately, per
fold, by ``experiment_c.input_hashes``), ``app/tests/logs`` (outputs stay where the
cleanup rules allow them), ``src/gnn_data``, and every model file (.pth/.pt/.ckpt) or
file over 5 MB. ``<dest>/SNAPSHOT.json`` records git HEAD, the working-tree status, the
sha256 of every copied file and one tree hash over them; ``<dest>/SNAPSHOT.diff`` is the
diff of tracked files against HEAD.

Run jobs from the snapshot with ``cd <dest> && python -m experiments.downstream_ocr.experiment_c
...`` (``expc_gpu_queue.py`` does this when ``EXPC_CODE_DIR`` is set). Every module then
resolves its paths from the snapshot, and data paths resolve through the symlinks.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CODE_DIRS = ("app", "src", "experiments/downstream_ocr", "experiments/ocr_recipe_iterations")
LINK_DIRS = ("app/input_manuscripts", "app/tests/logs", "src/gnn_data")
SKIP_DIR_NAMES = {"__pycache__", ".git", ".pytest_cache", "node_modules"}
# research outputs inside the code directories: not code, never read by a fold job
SKIP_DIRS = ("experiments/downstream_ocr/results", "experiments/downstream_ocr/figures",
             "experiments/ocr_recipe_iterations/iteration_1", "experiments/ocr_recipe_iterations/iteration_2",
             "experiments/ocr_recipe_iterations/iteration_3", "experiments/ocr_recipe_iterations/iteration_4",
             "experiments/ocr_recipe_iterations/iteration_5", "experiments/ocr_recipe_iterations/iteration_6",
             "experiments/ocr_recipe_iterations/iteration_7")
MODEL_SUFFIXES = {".pth", ".pt", ".ckpt", ".onnx", ".bin", ".safetensors"}
MAX_COPY_BYTES = 5 * 2**20


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def tree_hash(files: dict[str, str]) -> str:
    """One hash over (relative path, file hash) pairs, independent of copy order."""
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(f"{rel}\0{files[rel]}\n".encode())
    return h.hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False).stdout


def _under(rel: str, prefixes) -> bool:
    return any(rel == p or rel.startswith(p.rstrip("/") + "/") for p in prefixes)


def plan(repo: Path = REPO) -> tuple[list[str], list[str]]:
    """(files to copy, paths to symlink), relative to the repository. Git's own split decides:
    files git tracks or would track are code and are copied (model files and files over 5 MB
    are linked instead); paths .gitignore excludes are data or weights and are linked."""
    def git_paths(*args):
        out = subprocess.run(["git", "-C", str(repo), "ls-files", "-z", *args, "--", *CODE_DIRS],
                             capture_output=True, text=True, check=True).stdout
        return [x for x in out.split("\0") if x]

    def junk(rel):
        name = rel.rstrip("/").rsplit("/", 1)[-1]
        return (name in SKIP_DIR_NAMES or "/__pycache__/" in f"/{rel}" or name.endswith((".pyc", ".log"))
                or name == ".env" or name.startswith(".env."))

    copies, links = [], [d for d in LINK_DIRS if (repo / d).exists()]
    for rel in git_paths("--cached", "--others", "--exclude-standard"):
        path = repo / rel
        if junk(rel) or _under(rel, LINK_DIRS) or _under(rel, SKIP_DIRS) or path.is_symlink() or not path.is_file():
            continue
        if path.suffix in MODEL_SUFFIXES or path.stat().st_size > MAX_COPY_BYTES:
            links.append(rel)
        else:
            copies.append(rel)
    for rel in git_paths("--others", "--ignored", "--exclude-standard", "--directory"):
        if junk(rel) or _under(rel, LINK_DIRS) or _under(rel, SKIP_DIRS) or not (repo / rel).exists():
            continue
        links.append(rel.rstrip("/"))
    return sorted(set(copies)), sorted(set(links))


def make_snapshot(dest: Path, repo: Path = REPO) -> dict:
    dest = Path(dest).resolve()
    if dest.exists():
        raise FileExistsError(f"{dest} exists; a snapshot is never overwritten")
    if str(dest).startswith(str((repo / "app" / "input_manuscripts").resolve())):
        raise ValueError("refusing to write a snapshot inside the manuscripts")
    copies, links = plan(repo)
    files = {}
    for rel in copies:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo / rel, target)
        files[rel] = sha256(target)
    for rel in links:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to((repo / rel).resolve())
    head = _git("rev-parse", "HEAD").strip()
    (dest / "SNAPSHOT.diff").write_text(_git("diff", "HEAD", "--", *CODE_DIRS), encoding="utf-8")
    meta = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "source_repo": str(repo), "git_head": head,
        "git_status": _git("status", "--porcelain", "--", *CODE_DIRS).splitlines(),
        "code_dirs": list(CODE_DIRS), "copied_files": len(files), "symlinks": sorted(links),
        "tree_sha256": tree_hash(files), "files_sha256": files,
    }
    (dest / "SNAPSHOT.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    meta = make_snapshot(Path(sys.argv[1]))
    print(f"snapshot {sys.argv[1]}: {meta['copied_files']} files copied, {len(meta['symlinks'])} symlinks, "
          f"tree {meta['tree_sha256'][:16]}, HEAD {meta['git_head'][:10]}, {len(meta['git_status'])} uncommitted paths")


if __name__ == "__main__":
    main()

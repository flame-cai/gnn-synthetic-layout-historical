"""GPU queue for Experiment C fold jobs on a shared machine.

    python experiments/downstream_ocr/scripts/expc_gpu_queue.py <queue_dir>

``<queue_dir>/jobs.txt`` lists one job per line: ``<manuscript> <seed> <fold_id>``. It is
re-read every poll: new lines are queued, unfinished jobs no longer listed are deferred (a
running one finishes), and relisting a deferred job re-queues it.
Rules (AGENTS.md and the GPU-sharing decisions of 2026-11-13):

* a GPU is used only after no foreign compute process has been on it for
  ``FREE_WINDOW`` seconds (foreign = command line without this repository's path:
  other users, and other projects running as the same uid);
* at most ``MAX_JOBS_PER_GPU`` of our jobs per GPU, a second one only while the
  card's memory use stays under ``SECOND_JOB_MAX_USED_MB``;
* our processes are never counted as foreign, other processes are never touched;
* several queues running side by side never start two jobs on one GPU within
  ``START_GAP_SECONDS`` (a shared per-GPU stamp file under ``EXPC_SHARED_DIR``, taken under a
  file lock), so their memory-heavy CRAFT phases do not all begin at once;
* GPU state is logged every ``STATE_LOG_SECONDS``; a foreign process that appears
  on a GPU we use is logged, and no further job starts there until it is gone.

Code: jobs run from a frozen snapshot of the working tree, ``<queue_dir>/code`` (made by
``expc_snapshot.py`` when the queue first starts, reused when it restarts), so edits made
while the queue runs never reach its jobs. ``EXPC_SNAPSHOT=0`` runs from the live
repository instead (logged as a warning).

``<queue_dir>/config.json`` (optional, re-read every poll, so a running queue can be
retuned without a restart) may set ``max_jobs_per_gpu``, ``second_job_max_used_mb`` and
``allowed_gpus`` (a list of GPU indices in order of preference, e.g. ``[2, 1]``; empty or
absent = every GPU), ``max_jobs_by_gpu`` (a per-GPU cap below the global one, e.g.
``{"1": 4}`` on a card another user returns to) and ``free_window_by_gpu`` (seconds a GPU
must have been free of foreign processes before a job starts there, per GPU, e.g.
``{"1": 1800}``; default ``FREE_WINDOW``) and ``shared_ok_gpus`` (GPUs the user has cleared for
sharing with other users' jobs, e.g. ``[1, 2]`` (user, 2026-11-19: "please use the GPUs if
needed..we have a lot of VRAM free"): no free window and no idle check there, but every job,
the first included, starts only while the card's memory use is under
``second_job_max_used_mb``); each change is logged. It overrides the
environment variables (``EXPC_ALLOWED_GPUS="2,1"`` for the GPU list). A GPU outside the
list is never used, whatever its state.

State: ``status.json`` (per job: queued / running / done / failed, GPU, pid, exit
code, times), ``queue.log``, ``gpu_state.log``, one log per job under ``logs/``.
The queue exits when every job is done or failed and writes ``FINISHED.json``;
``FAILED_ANY`` is touched as soon as a job fails, so a watcher can react early.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PY = "/home/kartik/.conda/envs/gnn_layout/bin/python"
FREE_WINDOW = int(os.environ.get("EXPC_FREE_WINDOW", 600))
MAX_JOBS_PER_GPU = int(os.environ.get("EXPC_MAX_JOBS_PER_GPU", 2))
SECOND_JOB_MAX_USED_MB = int(os.environ.get("EXPC_SECOND_JOB_MAX_USED_MB", 20000))
POLL_SECONDS = 60
START_GAP_SECONDS = int(os.environ.get("EXPC_START_GAP_SECONDS", 90))
SHARED_DIR = Path(os.environ.get("EXPC_SHARED_DIR", REPO / "app" / "tests" / "logs" / "_expc_queue_shared"))
STATE_LOG_SECONDS = 600
OURS = str(REPO)
# absolute on the command line, so our jobs are recognisable; overridable (smoke runs)
OUTPUT_ROOT = Path(os.environ.get("EXPC_OUTPUT_ROOT", REPO / "app" / "tests" / "logs" / "expC")).resolve()
EXTRA_ARGS = os.environ.get("EXPC_EXTRA_ARGS", "").split()  # e.g. "--smoke --max-test-pages 2"
# GPUs whose recent history is known to be free of foreign processes (e.g. from the previous
# queue's gpu_state.log when restarting): waive the start-up window only if none is on them now
KNOWN_FREE_GPUS = {int(x) for x in os.environ.get("EXPC_KNOWN_FREE_GPUS", "").replace(",", " ").split()}
SNAPSHOT = os.environ.get("EXPC_SNAPSHOT", "1") != "0"
# GPUs this queue may use, in order of preference ("2,1": GPU 2 first, then GPU 1); empty = all
ALLOWED_GPUS = [int(x) for x in os.environ.get("EXPC_ALLOWED_GPUS", "").replace(",", " ").split()]


def gpu_order(available, allowed) -> list[int]:
    """The GPUs to try, in order: the ``allowed`` ones that exist when a list is given (a GPU
    outside it is never used), else every available GPU by index."""
    if not allowed:
        return sorted(available)
    return [int(i) for i in allowed if int(i) in set(available)]


def code_dir_for(qdir: Path, log) -> Path:
    """The queue's frozen code snapshot (made once, reused on restart), or the live repo."""
    if not SNAPSHOT:
        log("WARNING: EXPC_SNAPSHOT=0, jobs run from the live repository (edits during the run reach them)")
        return REPO
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import expc_snapshot

    dest = qdir / "code"
    if (dest / "SNAPSHOT.json").exists():
        meta = json.loads((dest / "SNAPSHOT.json").read_text())
        log(f"code: reusing snapshot {dest} (tree {meta['tree_sha256'][:16]}, made {meta['created_at']})")
    else:
        meta = expc_snapshot.make_snapshot(dest)
        log(f"code: snapshot {dest}: {meta['copied_files']} files, tree {meta['tree_sha256'][:16]}, "
            f"HEAD {meta['git_head'][:10]}, {len(meta['git_status'])} uncommitted paths")
    return dest


def claim_start(index: int, now: float) -> bool:
    """True (and the GPU's start stamp set to ``now``) when no queue sharing ``SHARED_DIR``
    started a job on GPU ``index`` in the last ``START_GAP_SECONDS``."""
    import fcntl

    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    with (SHARED_DIR / f"gpu{index}.lock").open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            stamp = SHARED_DIR / f"gpu{index}.last_start"
            last = float(stamp.read_text()) if stamp.exists() else 0.0
            if now - last < START_GAP_SECONDS:
                return False
            stamp.write_text(f"{now}")
            return True
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def sh(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=False).stdout


def _ancestors(pid: int, limit: int = 20) -> set[int]:
    out = set()
    for _ in range(limit):
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        except OSError:
            break
        pid = int(fields[1])  # ppid
        if pid <= 1:
            break
        out.add(pid)
    return out


def gpu_state(our_pids: set[int] = frozenset()) -> dict:
    gpus = {}
    for line in sh(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"]).splitlines():
        index, uuid, used, util = [x.strip() for x in line.split(",")]
        gpus[uuid] = {"index": int(index), "used_mb": int(used), "util": int(util), "procs": []}
    for line in sh(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"]).splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 3 or parts[0] not in gpus:
            continue
        pid = int(parts[1])
        try:
            args = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            args = ""
        ours = OURS in args or pid in our_pids or bool(_ancestors(pid) & set(our_pids))
        gpus[parts[0]]["procs"].append({"pid": pid, "mb": int(parts[2]) if parts[2].isdigit() else None,
                                        "ours": ours, "args": args[:160]})
    return {g["index"]: g for g in gpus.values()}


def main() -> None:
    qdir = Path(sys.argv[1]).resolve()
    (qdir / "logs").mkdir(parents=True, exist_ok=True)
    status_path = qdir / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    running: dict[str, subprocess.Popen] = {}
    foreign_last_seen: dict[int, float] = {}
    started_at = time.time()
    last_state_log = 0.0

    def log(message: str) -> None:
        with (qdir / "queue.log").open("a") as handle:
            handle.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")

    def save() -> None:
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, indent=1))
        os.replace(tmp, status_path)

    limits = {"max_jobs_per_gpu": MAX_JOBS_PER_GPU, "second_job_max_used_mb": SECOND_JOB_MAX_USED_MB}
    allowed = {"gpus": list(ALLOWED_GPUS), "shared_ok": set()}
    per_gpu = {"max_jobs_by_gpu": {}, "free_window_by_gpu": {}}

    def reload_limits() -> None:
        path = qdir / "config.json"
        if not path.exists():
            return
        try:
            wanted = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            log(f"config.json unreadable, keeping {limits}: {exc}")
            return
        for name in limits:
            if name in wanted and int(wanted[name]) != limits[name]:
                log(f"config.json: {name} {limits[name]} -> {int(wanted[name])}")
                limits[name] = int(wanted[name])
        for name in per_gpu:
            if name in wanted:
                value = {int(k): int(v) for k, v in dict(wanted[name] or {}).items()}
                if value != per_gpu[name]:
                    log(f"config.json: {name} {per_gpu[name]} -> {value}")
                    per_gpu[name] = value
        if "allowed_gpus" in wanted:
            gpus_wanted = [int(x) for x in (wanted["allowed_gpus"] or [])]
            if gpus_wanted != allowed["gpus"]:
                log(f"config.json: allowed_gpus {allowed['gpus']} -> {gpus_wanted}")
                allowed["gpus"] = gpus_wanted
        shared_wanted = {int(x) for x in (wanted.get("shared_ok_gpus") or [])}
        if shared_wanted != allowed["shared_ok"]:
            log(f"config.json: shared_ok_gpus {sorted(allowed['shared_ok'])} -> {sorted(shared_wanted)}")
            allowed["shared_ok"] = shared_wanted

    def sync_jobs(startup: bool) -> None:
        """jobs.txt is the source of truth for what runs, re-read every poll: new lines are
        queued, unfinished jobs it no longer lists are deferred (kept in status.json; one
        already running is left to finish), and listing a deferred job again re-queues it."""
        try:
            lines = (qdir / "jobs.txt").read_text().splitlines()
        except OSError as exc:
            log(f"jobs.txt unreadable, keeping the current list: {exc}")
            return
        listed = {"|".join(line.split()) for line in lines if line.strip() and not line.startswith("#")}
        changed = []
        for line in lines:
            key = "|".join(line.split())
            if key in listed and key not in status:
                status[key] = {"state": "queued"}
                changed.append(f"{key} new")
        for key, entry in status.items():
            if key not in listed and (entry["state"] == "queued" or (startup and entry["state"] == "running")):
                entry["state"] = "deferred"
                changed.append(f"{key} deferred")
            elif key in listed and entry["state"] == "deferred":
                entry["state"] = "queued"
                changed.append(f"{key} queued")
        if changed and not startup:
            log(f"jobs.txt: {len(changed)} change(s): {changed[:6]}{' ...' if len(changed) > 6 else ''}")
            save()

    code_dir = code_dir_for(qdir, log)
    sync_jobs(startup=True)
    for key, entry in status.items():  # a restarted queue re-runs what was running
        if entry["state"] == "running":
            entry["state"] = "queued"
    save()
    reload_limits()
    log(f"start: {sum(e['state'] == 'queued' for e in status.values())} queued, "
        f"{sum(e['state'] == 'deferred' for e in status.values())} deferred (not in jobs.txt); FREE_WINDOW={FREE_WINDOW}s; "
        f"limits {limits}; allowed GPUs {allowed['gpus'] or 'all'}; output root {OUTPUT_ROOT}; extra args {EXTRA_ARGS}")
    while True:
        reload_limits()
        sync_jobs(startup=False)
        now = time.time()
        gpus = gpu_state({proc.pid for proc in running.values()})
        for index, gpu in gpus.items():
            if any(not p["ours"] for p in gpu["procs"]):
                foreign_last_seen[index] = now
            elif index not in foreign_last_seen:
                if index in KNOWN_FREE_GPUS:  # history checked by hand before this restart
                    foreign_last_seen[index] = started_at - FREE_WINDOW
                    log(f"GPU {index}: no foreign process now and listed in EXPC_KNOWN_FREE_GPUS; free window waived")
                else:
                    foreign_last_seen[index] = started_at  # unknown history: wait a full window from start
        if now - last_state_log >= STATE_LOG_SECONDS:
            with (qdir / "gpu_state.log").open("a") as handle:
                handle.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "gpus": gpus}) + "\n")
            last_state_log = now
        # reap finished jobs
        for key, proc in list(running.items()):
            code = proc.poll()
            if code is None:
                continue
            entry = status[key]
            entry.update({"state": "done" if code == 0 else "failed", "exit_code": code, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
            log(f"{key}: {entry['state']} (exit {code}) on GPU {entry['gpu']}")
            if code != 0:
                (qdir / "FAILED_ANY").touch()
            del running[key]
            save()
        # foreign process on a GPU where we run: log it (never touch it)
        for index, gpu in gpus.items():
            ours_here = [k for k, e in status.items() if e.get("state") == "running" and e.get("gpu") == index]
            foreign = [p for p in gpu["procs"] if not p["ours"]]
            if ours_here and foreign:
                log(f"warning: foreign process on GPU {index} beside our {len(ours_here)} job(s): {[p['args'][:60] for p in foreign]}")
        queued = [k for k, e in status.items() if e["state"] == "queued"]
        if not queued and not running:
            _finish(qdir, status, log)
            return
        for index in gpu_order(gpus, allowed["gpus"]):
            if not queued:
                break
            gpu = gpus[index]
            free_for = now - foreign_last_seen.get(index, started_at)
            # our jobs on this card: this queue's, or more if another of our queues runs there too
            ours_here = max(sum(1 for e in status.values() if e.get("state") == "running" and e.get("gpu") == index),
                            sum(1 for p in gpu["procs"] if p["ours"]))
            cap = min(limits["max_jobs_per_gpu"], per_gpu["max_jobs_by_gpu"].get(index, limits["max_jobs_per_gpu"]))
            shared_ok = index in allowed["shared_ok"]  # cleared by the user for sharing (config shared_ok_gpus)
            if ours_here >= cap:
                continue
            if not shared_ok and free_for < per_gpu["free_window_by_gpu"].get(index, FREE_WINDOW):
                continue
            if not shared_ok and ours_here == 0 and gpu["util"] > 10:
                continue  # busy with something nvidia-smi did not list
            if (ours_here >= 1 or shared_ok) and gpu["used_mb"] > limits["second_job_max_used_mb"]:
                continue
            if not claim_start(index, time.time()):
                continue  # another of our queues started a job on this GPU moments ago
            key = queued.pop(0)
            manuscript, seed, fold = key.split("|")
            job_log = qdir / "logs" / f"{manuscript}__seed{seed}__{fold}.log"
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(index), "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8",
                   "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
            cmd = [PY, "-u", "-m", "experiments.downstream_ocr.experiment_c", "--manuscript", manuscript,
                   "--seed", seed, "--fold-id", fold, "--output-root", str(OUTPUT_ROOT), *EXTRA_ARGS]
            handle = job_log.open("a")
            handle.write(f"STARTED {time.strftime('%Y-%m-%d %H:%M:%S')} GPU {index}: {' '.join(cmd)}\n")
            handle.flush()
            running[key] = subprocess.Popen(cmd, cwd=code_dir, env=env, stdout=handle, stderr=subprocess.STDOUT)
            status[key].update({"state": "running", "gpu": index, "pid": running[key].pid,
                                "started": time.strftime("%Y-%m-%d %H:%M:%S"), "log": str(job_log)})
            log(f"{key}: started on GPU {index} (pid {running[key].pid}; GPU had {gpu['used_mb']} MB used, {ours_here} job(s) of ours)")
            save()
            time.sleep(90)  # let it allocate before judging the card's memory again
            gpus = gpu_state({proc.pid for proc in running.values()})
            for other, state in gpus.items():  # a foreign process that arrived during the sleep counts at once
                if any(not proc_["ours"] for proc_ in state["procs"]):
                    foreign_last_seen[other] = time.time()
        time.sleep(POLL_SECONDS)


def _finish(qdir: Path, status: dict, log) -> None:
    done = sum(e["state"] == "done" for e in status.values())
    failed = [k for k, e in status.items() if e["state"] == "failed"]
    deferred = sum(e["state"] == "deferred" for e in status.values())
    (qdir / "FINISHED.json").write_text(json.dumps({"done": done, "failed": failed, "deferred": deferred,
                                                    "at": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    log(f"finished: {done} done, {len(failed)} failed, {deferred} deferred")


if __name__ == "__main__":
    main()

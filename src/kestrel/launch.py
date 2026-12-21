"""
Nest entry point shared by every group: submits a task for a commit to the H200
platform, waits, and records the result under `experiments/<experiment>/`.

    uv run python -m kestrel.launch tasks                         # what can run
    uv run python -m kestrel.launch run TASK [task flags] [--no-wait] [--fresh]
    uv run python -m kestrel.launch run train --config configs/tiny/base.yaml
    uv run python -m kestrel.launch run ops --bench norm/rmsnorm
    uv run python -m kestrel.launch run parity --config configs/tiny/base.yaml
    uv run python -m kestrel.launch wait <execution-id>
    uv run python -m kestrel.launch status <execution-id>
    uv run python -m kestrel.launch sources                       # what Nest would send
    uv run python -m kestrel.launch smoke                         # bootstrap toolchain test

Tasks live in `src/kestrel/tasks/` (one file each, found by name); models in
`crates/kestrel-models/src/<key>/`, kernels in `crates/kestrel-cuda/kernels/<family>/<op>/`,
configs in `configs/<key>/`. None of these needs a shared list edited.

Submissions are detached (`.submit_with_key`): the job survives this process, and the
same command for the same commit and arguments returns the same execution instead of a
second job (pass `--fresh` for a new one). Records: `experiments/<experiment>/nest/
<execution-id>.json` (+ `.log`), and task records such as `runs/<execution-id>/`.

GPU type and partition come from Nest's own settings, not from code:
`NEST_GPU_TYPE=h200` or `uv run nest gpu-types use h200`, and `nest partitions use`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path

import nest

from kestrel import smoke, tasks
from kestrel.remote import run_task
from kestrel.toolchain import repo_root

RECORDS = Path("experiments") / "00-framework" / "nest"
DEFAULT_EXPERIMENT = "00-framework"
POLL_SECONDS = 30
TERMINAL = {"SUCCEEDED", "FAILED", "CANCELLED", "UNKNOWN"}


@nest.remote(gpu=1, cpu=8, time="0:30:00")
def h200_smoke(n: int = smoke.DEFAULT_N, commit: str | None = None) -> dict:
    """Builds and runs the Rust + CUDA smoke test on one GPU of the platform."""
    from kestrel.smoke import run_smoke

    return run_smoke(n=n, commit=commit)


def git_commit() -> tuple[str, bool]:
    """HEAD of the checkout and whether the sources differ from it (records under
    `experiments/` do not count: writing them must not make the next run "dirty")."""
    root = repo_root()
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--", ".", ":(exclude)experiments"],
        cwd=root,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return sha, bool(status)


def sources_changed_since(sha: str, root: Path | None = None) -> bool:
    """Whether the checkout's sources differ from commit SHA: tracked files changed
    (committed or not) or untracked files present, `experiments/` excluded. Nest packages
    the working tree at every submit attempt, so a job that waits for admission must still
    match the commit it records."""
    root = root or repo_root()
    spec = ["--", ".", ":(exclude)experiments"]
    diff = subprocess.run(["git", "diff", "--quiet", sha, *spec], cwd=root).returncode
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", *spec],
        cwd=root,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return diff != 0 or bool(untracked)


def _retry(fn, *args, **kwargs):
    """Calls a Nest API, waiting out the controller's per-account rate limit."""
    # Admission refusals ("retry once a Run finishes") wait for a free Run slot: with a
    # per-user limit of 2 active Runs and several groups submitting, that can take hours.
    attempts = 400
    for attempt in range(attempts):
        try:
            return fn(*args, **kwargs)
        except nest.errors.ControllerRefusalError as exc:
            text = str(exc)
            transient = any(
                m in text for m in ("Too many calls", "retry shortly", "retry once a Run finishes")
            )
            if not transient or attempt == attempts - 1:
                raise
            delay = min(2 + 2 * attempt, 60) if "Too many calls" in text else 60
            print(f"nest: {exc}; retrying in {delay}s", file=sys.stderr, flush=True)
            time.sleep(delay)
    raise AssertionError("unreachable")


def source_manifest() -> dict:
    """The archive Nest would send for `h200_smoke`: digest and member names."""
    from nest import source as nest_source

    found = nest_source.discover(h200_smoke.func)
    if found is None:
        raise SystemExit("Nest found no source root")
    package = nest_source.package(found)
    with tarfile.open(fileobj=io.BytesIO(package.archive), mode="r:gz") as tar:
        names = sorted(m.name for m in tar.getmembers() if m.isfile())
    return {
        "root": str(package.root),
        "digest": package.digest,
        "files": names,
        "bytes": package.size,
        "archive_bytes": len(package.archive),
    }


def _now() -> str:
    return datetime.now(UTC).astimezone().isoformat(timespec="seconds")


def _records_dir(execution_id: str) -> Path:
    """Where an execution's record lives: found by id under any experiment."""
    for p in sorted((repo_root() / "experiments").glob(f"*/nest/{execution_id}.json")):
        return p.parent
    return repo_root() / RECORDS


def _write(
    execution_id: str, record: dict, log_text: str | None = None, records: Path | None = None
) -> Path:
    path = (records or _records_dir(execution_id)) / f"{execution_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str) + "\n")
    if log_text is not None:
        path.with_suffix(".log").write_text(log_text)
    return path


def _load(execution_id: str) -> dict:
    path = _records_dir(execution_id) / f"{execution_id}.json"
    return json.loads(path.read_text()) if path.exists() else {"execution_id": execution_id}


def submit_smoke(n: int, fresh: bool) -> nest.Execution:
    sha, dirty = git_commit()
    key = f"kestrel-bootstrap-smoke-{sha[:12]}{'-dirty' if dirty else ''}-n{n}"
    if fresh:
        key += f"-{int(time.time())}"
    existing = nest.Execution.find(key)
    job = existing or h200_smoke.submit_with_key(key, n=n, commit=sha)
    record = {
        **_load(job.id),
        "task": "bootstrap-smoke",
        "execution_id": job.id,
        "idempotency_key": key,
        "commit": sha,
        "dirty": dirty,
        "n": n,
        "submitted_at": _load(job.id).get("submitted_at", _now()),
        "reused_existing": existing is not None,
        "source": {k: v for k, v in source_manifest().items() if k != "files"},
    }
    path = _write(job.id, record)
    print(f"execution_id={job.id} key={key} record={path.relative_to(repo_root())}")
    return job


def submit_task(
    task: str, args: dict, fresh: bool, resources: dict | None = None
) -> nest.Execution:
    """Submits TASK with ARGS for the current checkout (idempotent per commit + args)."""
    mod = tasks.load(task)
    sha, dirty = git_commit()
    digest = hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()[:10]
    key = f"kestrel-{task}-{sha[:12]}{'-dirty' if dirty else ''}-{digest}"
    if dirty:
        # A dirty tree may change between submissions: key on the source digest too.
        key += "-" + source_manifest()["digest"][:10]
    if fresh:
        key += f"-{int(time.time())}"
    res = {
        **getattr(mod, "RESOURCES", {"gpu": 1, "cpu": 8, "time": "0:30:00"}),
        **(resources or {}),
    }
    remote = nest.remote(**res)(run_task)
    existing = _retry(nest.Execution.find, key)
    job = existing
    attempt = 0
    start_digest = source_manifest()["digest"] if dirty else None

    def submit(k: str) -> nest.Execution:
        # Every attempt (also after an admission refusal) sends the tree as it is now.
        if source_manifest()["digest"] != start_digest if dirty else sources_changed_since(sha):
            raise SystemExit(
                f"sources changed while waiting to submit (recorded commit {sha[:12]}); "
                "nothing was submitted: resubmit from the current checkout"
            )
        return remote.submit_with_key(k, task, args, commit=sha)

    while job is None:
        # A submission refused for admission still claims its key on the controller;
        # a retry then needs a new key (same prefix, so `find` by the base key misses it,
        # which only costs a duplicate run, never a wrong result).
        try_key = key if attempt == 0 else f"{key}-r{attempt}"
        try:
            job = _retry(submit, try_key)
            key = try_key
        except nest.errors.ControllerRefusalError as exc:
            if "idempotency_conflict" not in str(exc) or attempt >= 5:
                raise
            attempt += 1
    experiment = (
        mod.experiment(args)
        if hasattr(mod, "experiment")
        else args.get("experiment") or DEFAULT_EXPERIMENT
    )
    records = repo_root() / "experiments" / experiment / "nest"
    prior = _load(job.id)
    record = {
        **prior,
        "task": task,
        "args": args,
        "experiment": experiment,
        "execution_id": job.id,
        "idempotency_key": key,
        "commit": sha,
        "dirty": dirty,
        "resources": res,
        "submitted_at": prior.get("submitted_at", _now()),
        "reused_existing": existing is not None,
        "source": {k: v for k, v in source_manifest().items() if k != "files"},
    }
    path = _write(job.id, record, records=records)
    print(f"execution_id={job.id} key={key} record={path.relative_to(repo_root())}", flush=True)
    return job


def wait(execution_id: str) -> int:
    """Follows an execution to its end, then stores status, result and log."""
    job = nest.Execution.attach(execution_id)
    last = None
    while True:
        status = _retry(job.status)
        line = (status.state, status.slurm_job_id, status.slurm_state)
        if line != last:
            print(
                f"{_now()} state={status.state} slurm_job_id={status.slurm_job_id} "
                f"slurm_state={status.slurm_state} platform={status.platform}",
                flush=True,
            )
            record = {**_load(execution_id), "status": status.as_dict(), "updated_at": _now()}
            _write(execution_id, record)
            last = line
        if status.terminal or status.state in TERMINAL:
            break
        time.sleep(POLL_SECONDS)

    # Slurm accounting (exit code) lags the final state by about a minute.
    for _ in range(6):
        if status.exit_code is not None:
            break
        time.sleep(20)
        status = job.status()

    record = {**_load(execution_id), "status": status.as_dict(), "finished_at": _now()}
    try:
        record["result"] = job.result(timeout=60)
    except Exception as exc:  # FAILED / CANCELLED / UNKNOWN: keep the reason
        record["result_error"] = f"{type(exc).__name__}: {exc}"
    try:
        log_text = job.logs(tail=1 << 20).text
    except Exception as exc:
        log_text = f"(log unavailable: {type(exc).__name__}: {exc})\n"
    path = _write(execution_id, record, log_text)

    result = record.get("result") or {}
    task = record.get("task")
    if task and task != "bootstrap-smoke":
        return _finish_task(execution_id, record, status, path)
    summary = {
        "execution_id": execution_id,
        "state": status.state,
        "slurm_job_id": status.slurm_job_id,
        "exit_code": status.exit_code,
        "outcome": status.outcome,
        "passed": result.get("passed"),
        "checks": result.get("checks"),
        "nvcc_path": (result.get("nvcc_path") or {}).get("status"),
        "nvrtc_path": (result.get("nvrtc_path") or {}).get("status"),
        "record": str(path.relative_to(repo_root())),
    }
    print(json.dumps(summary, indent=2))
    return 0 if status.state == "SUCCEEDED" and result.get("passed") else 1


def _finish_task(execution_id: str, record: dict, status, path: Path) -> int:
    mod = tasks.load(record["task"])
    result = record.get("result") or {}
    if hasattr(mod, "save") and result.get("result"):
        out = path.parent.parent / "runs" / execution_id
        mod.save(result, out)
        print(f"records: {out.relative_to(repo_root())}")
    summary = mod.summary(result) if hasattr(mod, "summary") and result else {}
    head = {
        "execution_id": execution_id,
        "task": record["task"],
        "state": status.state,
        "slurm_job_id": status.slurm_job_id,
        "exit_code": status.exit_code,
        "ok": result.get("ok"),
        "error": (result.get("error") or record.get("result_error") or "")[-1500:] or None,
        "record": str(path.relative_to(repo_root())),
    }
    print(json.dumps({**head, "summary": summary}, indent=2, ensure_ascii=False, default=str))
    return 0 if status.state == "SUCCEEDED" and result.get("ok") else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m kestrel.launch",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("smoke", help="submit the Rust + CUDA toolchain smoke test")
    p.add_argument("--n", type=int, default=smoke.DEFAULT_N, help="vector length")
    p.add_argument("--no-wait", action="store_true", help="submit and return")
    p.add_argument("--fresh", action="store_true", help="new execution even if one exists")
    for name in ("wait", "status"):
        sub.add_parser(name).add_argument("execution_id")
    sub.add_parser("sources", help="list the files Nest would send")
    sub.add_parser("tasks", help="list tasks")
    run_p = sub.add_parser("run", help="submit a task: run TASK --help for its flags")
    task_sub = run_p.add_subparsers(dest="task", required=True)
    for name in tasks.names():
        mod = tasks.load(name)
        tp = task_sub.add_parser(name, help=getattr(mod, "HELP", ""))
        mod.add_arguments(tp)
        tp.add_argument("--no-wait", action="store_true", help="submit and return")
        tp.add_argument("--fresh", action="store_true", help="new execution even if one exists")
        tp.add_argument("--time", help="override the Slurm time limit, e.g. 2:00:00")
        tp.add_argument("--gpu-count", type=int, dest="gpu_count", help="override GPUs")
    args = parser.parse_args(argv)

    if args.command == "tasks":
        for name in tasks.names():
            mod = tasks.load(name)
            print(
                f"{name:12s} {getattr(mod, 'HELP', '')}  resources={getattr(mod, 'RESOURCES', {})}"
            )
        return 0
    if args.command == "run":
        skip = {"command", "task", "no_wait", "fresh", "time", "gpu_count"}
        targs = {k: v for k, v in vars(args).items() if k not in skip}
        res = {}
        if args.time:
            res["time"] = args.time
        if args.gpu_count is not None:
            res["gpu"] = args.gpu_count
        job = submit_task(args.task, targs, args.fresh, res)
        return 0 if args.no_wait else wait(job.id)

    if args.command == "smoke":
        job = submit_smoke(args.n, args.fresh)
        return 0 if args.no_wait else wait(job.id)
    if args.command == "wait":
        return wait(args.execution_id)
    if args.command == "status":
        print(json.dumps(nest.Execution.attach(args.execution_id).status().as_dict(), indent=2))
        return 0
    if args.command == "sources":
        print(json.dumps(source_manifest(), indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())

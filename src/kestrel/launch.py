"""
Nest entry point: submits Kestrel jobs to the H200 platform and records them.

Seed of the shared entry 00 builds out (register a model, give a config, pick a task).
Today it has one task, the bootstrap toolchain smoke test.

    uv run python -m kestrel.launch smoke              # submit, wait, record
    uv run python -m kestrel.launch smoke --no-wait    # submit, print the execution ID
    uv run python -m kestrel.launch wait <execution-id>
    uv run python -m kestrel.launch status <execution-id>
    uv run python -m kestrel.launch sources            # what Nest would send

Submissions are detached (`.submit_with_key`): the job survives this process, and
running the same command again for the same commit returns the same execution instead
of a second job (pass `--fresh` for a new one). Records go to
`experiments/00-framework/nest/<execution-id>.json` (+ `.log`), committed as evidence.

GPU type and partition come from Nest's own settings, not from code:
`NEST_GPU_TYPE=h200` or `uv run nest gpu-types use h200`, and `nest partitions use`.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path

import nest

from kestrel import smoke
from kestrel.toolchain import repo_root

RECORDS = Path("experiments") / "00-framework" / "nest"
POLL_SECONDS = 30
TERMINAL = {"SUCCEEDED", "FAILED", "CANCELLED", "UNKNOWN"}


@nest.remote(gpu=1, cpu=8, time="0:30:00")
def h200_smoke(n: int = smoke.DEFAULT_N, commit: str | None = None) -> dict:
    """Builds and runs the Rust + CUDA smoke test on one GPU of the platform."""
    from kestrel.smoke import run_smoke

    return run_smoke(n=n, commit=commit)


def git_commit() -> tuple[str, bool]:
    """HEAD of the checkout and whether the work tree differs from it."""
    root = repo_root()
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True
        ).stdout.strip()
    )
    return sha, dirty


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


def _write(execution_id: str, record: dict, log_text: str | None = None) -> Path:
    path = repo_root() / RECORDS / f"{execution_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str) + "\n")
    if log_text is not None:
        path.with_suffix(".log").write_text(log_text)
    return path


def _load(execution_id: str) -> dict:
    path = repo_root() / RECORDS / f"{execution_id}.json"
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


def wait(execution_id: str) -> int:
    """Follows an execution to its end, then stores status, result and log."""
    job = nest.Execution.attach(execution_id)
    last = None
    while True:
        status = job.status()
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
    args = parser.parse_args(argv)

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

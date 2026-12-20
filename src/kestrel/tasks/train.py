"""
Train with `kestrel train` on one GPU: one or more configs, optionally repeated and
interleaved (A B A B ...) for performance comparisons on the same node.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

HELP = "train configs on one GPU (interleaved repeats for comparisons; --profile A:B)"
RESOURCES = {"gpu": 1, "cpu": 16, "time": "1:00:00"}


def add_arguments(p) -> None:
    p.add_argument(
        "--config", action="append", required=True, help="configs/<model>/<name>.yaml (repeatable)"
    )
    p.add_argument("--set", action="append", default=[], help="override key=value for every config")
    p.add_argument("--steps", type=int)
    p.add_argument(
        "--repeat", type=int, default=1, help="interleaved repetitions of the config list"
    )
    p.add_argument("--profile", help="per-kernel timing of updates A:B")
    p.add_argument("--fault", help="skip-update:N | drop-row:N")


def run(args: dict) -> dict:
    from kestrel.runtime import prepare, read_run

    rt = prepare(args.get("_commit"))
    runs = []
    base = Path(tempfile.mkdtemp(prefix="kestrel-runs-"))
    for rep in range(args.get("repeat") or 1):
        for i, cfg in enumerate(args["config"]):
            out = base / f"r{rep}-c{i}"
            cmd = ["train", "--config", cfg, "--out", str(out), "--quiet"]
            for s in args.get("set") or []:
                cmd += ["--set", s]
            if args.get("steps"):
                cmd += ["--steps", str(args["steps"])]
            if args.get("profile"):
                cmd += ["--profile", args["profile"]]
            if args.get("fault"):
                cmd += ["--fault", args["fault"]]
            res = rt.run(cmd, check=False)
            entry = {
                "config": cfg,
                "repeat": rep,
                "exit_code": res["exit_code"],
                "stderr_tail": res["stderr_tail"][-3000:],
            }
            if (out / "run.json").exists():
                entry.update(read_run(out))
            runs.append(entry)
    return {"ok": all(r["exit_code"] == 0 for r in runs), "build": rt.facts, "runs": runs}


def save(result: dict, directory: Path) -> None:
    for r in result.get("result", {}).get("runs", []):
        if "run" not in r:
            continue
        name = Path(r["config"]).stem + f"-r{r['repeat']}"
        d = directory / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.json").write_text(json.dumps(r["run"], indent=2, ensure_ascii=False) + "\n")
        (d / "steps.jsonl").write_text("".join(json.dumps(s) + "\n" for s in r["steps"]))


def summary(result: dict) -> dict:
    rows = []
    for r in result.get("result", {}).get("runs", []):
        run = r.get("run", {})
        t = run.get("timing_ms", {})
        rows.append(
            {
                "config": r["config"],
                "repeat": r["repeat"],
                "exit": r["exit_code"],
                "steps": run.get("steps"),
                "final_loss": run.get("final_loss"),
                "step_ms_median": t.get("median"),
                "step_ms_p10_p90": [t.get("p10"), t.get("p90")],
                "tokens_per_s": run.get("tokens_per_s"),
                "mfu_percent": run.get("mfu_percent"),
                "peak_reserved_gib": run.get("peak_reserved_gib"),
                "launches_per_step": (r.get("steps") or [{}])[-1].get("launches"),
                "allocs_last_step": (r.get("steps") or [{}])[-1].get("allocs"),
                "error": r["stderr_tail"][-400:] if r["exit_code"] else None,
            }
        )
    return {"ok": result.get("result", {}).get("ok"), "runs": rows}


def experiment(args: dict) -> str:
    """The experiment a run records under: the first config's `experiment:`."""
    import yaml

    from kestrel.toolchain import repo_root

    path = repo_root() / args["config"][0]
    seen = set()
    while path and path not in seen:
        seen.add(path)
        doc = yaml.safe_load(path.read_text()) or {}
        if "experiment" in doc:
            return str(doc["experiment"])
        path = path.parent / doc["extends"] if "extends" in doc else None
    return "scratch"

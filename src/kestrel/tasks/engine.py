"""
Engine A/B on one GPU: build `kestrel` from the shipped commit ("head") and from older
commits ("--build NAME=COMMIT"), then, on every build,

- train each `--train` config and compare the per-update loss and gradient norm with
  head's bitwise (a refactor that must not change numerics);
- run each `--bench OP[:K=V,..]` op benchmark (before/after numbers from one node);

and on head, compile and check the `--check` ops and run the 50-update HF parity
(`kestrel.tasks.parity`, defaults) of each `--parity` config, so several checks share
one Nest Run (use `--time` for long batches).

Nest ships the sources of one commit without git history, so an older build is head's
tree with the Rust build inputs (`crates/`, `Cargo.*`, `rust-toolchain.toml`) that
differ replaced by their content at that commit. The submitting side reads them from
git when the flags are parsed (`--build` stores the files, compressed, in the args).
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import tempfile
import zlib
from pathlib import Path
from unittest import mock

HELP = "A/B of kestrel builds (head vs --build NAME=COMMIT): bitwise train records, op benches"
RESOURCES = {"gpu": 1, "cpu": 16, "time": "1:00:00", "memory": "128G"}

BUILD_INPUTS = ["crates", "Cargo.toml", "Cargo.lock", "rust-toolchain.toml"]


def _snapshot(spec: str) -> dict:
    """`NAME=COMMIT` → the build inputs that differ between COMMIT and HEAD (read locally)."""
    from kestrel.toolchain import repo_root

    name, sep, commit = spec.partition("=")
    if not sep or not name or not commit:
        raise argparse.ArgumentTypeError(f"--build {spec!r}: expected NAME=COMMIT")
    root = repo_root()

    def git(*a: str, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *a], cwd=root, capture_output=True, check=check)

    sha = git("rev-parse", "--verify", f"{commit}^{{commit}}").stdout.decode().strip()
    paths = git("diff", "--name-only", sha, "HEAD", "--", *BUILD_INPUTS).stdout.decode().split()
    files: dict[str, str | None] = {}
    for p in paths:
        r = git("show", f"{sha}:{p}", check=False)
        files[p] = base64.b64encode(r.stdout).decode() if r.returncode == 0 else None
    blob = base64.b64encode(zlib.compress(json.dumps(files).encode(), 9)).decode()
    return {"name": name, "commit": sha, "paths": paths, "files": blob}


def add_arguments(p) -> None:
    p.add_argument("--build", action="append", default=[], type=_snapshot, metavar="NAME=COMMIT")
    p.add_argument("--train", action="append", default=[], metavar="CONFIG")
    p.add_argument("--set", action="append", default=[], help="override for every --train")
    p.add_argument("--steps", type=int)
    p.add_argument("--bench", action="append", default=[], metavar="OP[:K=V,..]")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--check", action="append", default=[], metavar="OP")
    p.add_argument("--parity", action="append", default=[], metavar="CONFIG")
    p.add_argument("--experiment", default="03-gemma")


def _overlay(src: Path, build: dict) -> Path:
    dst = Path(tempfile.mkdtemp(prefix=f"kestrel-src-{build['name']}-")) / "src"
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("target", ".venv", "experiments"))
    files = json.loads(zlib.decompress(base64.b64decode(build["files"])))
    for rel, content in files.items():
        f = dst / rel
        if content is None:
            f.unlink(missing_ok=True)
        else:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(base64.b64decode(content))
    return dst


def run(args: dict) -> dict:
    from kestrel import toolchain
    from kestrel.runtime import log, prepare, read_run

    head = prepare(args.get("_commit"))
    builds = {"head": head}
    for b in args.get("build") or []:
        root = _overlay(head.root, b)
        log(f"build {b['name']} = {b['commit'][:12]} ({len(b['paths'])} files differ)")
        with mock.patch.object(toolchain, "repo_root", lambda root=root: root):
            builds[b["name"]] = prepare(b["commit"])
    out: dict = {
        "builds": {
            n: {"commit": r.commit, "facts": r.facts}
            | (
                {"paths": next(b["paths"] for b in args["build"] if b["name"] == n)}
                if n != "head"
                else {}
            )
            for n, r in builds.items()
        }
    }
    ok = True

    if args.get("check"):
        comp = head.run(["op", "compile", "--target", "sm_90", *args["check"]], check=False)
        chk = head.run(["op", "check", *args["check"]], check=False)
        failed = [c for c in chk["lines"] if not c.get("passed", False)]
        out["check"] = {
            "compile_exit": comp["exit_code"],
            "exit": chk["exit_code"],
            "cases": len(chk["lines"]),
            "failed": failed,
            "lines": chk["lines"],
        }
        ok &= comp["exit_code"] == 0 and chk["exit_code"] == 0 and not failed

    work = Path(tempfile.mkdtemp(prefix="kestrel-engine-"))
    out["train"] = []
    for i, cfg in enumerate(args.get("train") or []):
        runs = {}
        for name, rt in builds.items():
            d = work / f"t{i}-{name}"
            cmd = ["train", "--config", cfg, "--out", str(d), "--quiet"]
            for s in args.get("set") or []:
                cmd += ["--set", s]
            if args.get("steps"):
                cmd += ["--steps", str(args["steps"])]
            res = rt.run(cmd, check=False)
            entry = {"exit_code": res["exit_code"], "stderr_tail": res["stderr_tail"][-2000:]}
            if (d / "run.json").exists():
                r = read_run(d)
                entry["loss"] = [s["loss"] for s in r["steps"]]
                entry["grad_norm"] = [s["grad_norm"] for s in r["steps"]]
                entry["step_ms_median"] = r["run"]["timing_ms"]["median"]
                entry["mfu_percent"] = r["run"].get("mfu_percent")
                entry["tokens_per_step"] = r["run"].get("tokens_per_step")
            runs[name] = entry
        ref = runs["head"]
        cmp = {}
        for name, e in runs.items():
            if name == "head":
                continue
            same = (
                e["exit_code"] == 0
                and ref["exit_code"] == 0
                and e.get("loss") == ref.get("loss")
                and e.get("grad_norm") == ref.get("grad_norm")
            )
            cmp[name] = {"bitwise_identical": same, "updates": len(e.get("loss") or [])}
            ok &= same
        ok &= all(e["exit_code"] == 0 for e in runs.values())
        out["train"].append({"config": cfg, "runs": runs, "vs_head": cmp})

    out["bench"] = []
    for spec in args.get("bench") or []:
        op, _, dims = spec.partition(":")
        for name, rt in builds.items():
            cmd = ["op", "bench", op, "--iters", str(args.get("iters") or 20)]
            if dims:
                cmd += ["--dims", dims]
            res = rt.run(cmd, check=False)
            out["bench"].append(
                {
                    "build": name,
                    "op": op,
                    "dims": dims,
                    "exit_code": res["exit_code"],
                    "lines": res["lines"],
                    "stderr_tail": res["stderr_tail"][-1500:] if res["exit_code"] else "",
                }
            )
    out["parity"] = []
    for cfg in args.get("parity") or []:
        from kestrel.tasks import parity

        log(f"parity {cfg}")
        try:
            res = parity.run(
                {"config": cfg, "set": [], "hf_reruns": 3, "_commit": args.get("_commit")}
            )
        except Exception as exc:  # one failed parity must not lose the others
            res = {"ok": False, "error": repr(exc)[-3000:]}
        out["parity"].append({"config": cfg, "result": res})
        ok &= bool(res.get("ok"))
    out["ok"] = bool(ok)
    return out


def save(result: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    r = dict(result.get("result", {}))
    for p in r.pop("parity", []):
        (directory / f"parity-{Path(p['config']).stem}.json").write_text(
            json.dumps(p["result"], indent=1, ensure_ascii=False) + "\n"
        )
        r.setdefault("parity_configs", []).append(p["config"])
    (directory / "engine.json").write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n")


def summary(result: dict) -> dict:
    from kestrel.tasks.parity import summary as parity_summary

    r = result.get("result", {})
    return {
        "ok": r.get("ok"),
        "builds": {n: (b.get("commit") or "")[:12] for n, b in r.get("builds", {}).items()},
        "check": {k: r["check"][k] for k in ("compile_exit", "exit", "cases")}
        | {"failed": [f"{c.get('op')} {c.get('case', '')}" for c in r["check"]["failed"]]}
        if "check" in r
        else None,
        "train": [
            {
                "config": t["config"],
                "vs_head": t["vs_head"],
                "step_ms": {n: e.get("step_ms_median") for n, e in t["runs"].items()},
                "final_loss": {n: (e.get("loss") or [None])[-1] for n, e in t["runs"].items()},
            }
            for t in r.get("train", [])
        ],
        "parity": [
            {"config": p["config"], "error": p["result"].get("error")}
            | parity_summary({"result": p["result"]})
            for p in r.get("parity", [])
        ],
        "bench": [
            {"build": b["build"], "exit": b["exit_code"]}
            | {
                x.get("bench"): {
                    "ms": round(x.get("ms", {}).get("median", 0), 3),
                    "gbps": round(x.get("gbps") or 0, 1),
                }
                for x in b["lines"]
                if "bench" in x
            }
            for b in r.get("bench", [])
        ],
    }


def experiment(args: dict) -> str:
    return args.get("experiment") or "03-gemma"

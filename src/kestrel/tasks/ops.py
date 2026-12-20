"""Kernel ops on the GPU: NVRTC compile, numerical checks, benchmarks."""

from __future__ import annotations

HELP = "compile, check and benchmark kernel ops (kestrel op ...)"
RESOURCES = {"gpu": 1, "cpu": 8, "time": "0:30:00"}


def add_arguments(p) -> None:
    p.add_argument("ops", nargs="*", help="op names (family/op); default all")
    p.add_argument(
        "--bench",
        action="append",
        default=[],
        metavar="OP[:K=V,..]",
        help="benchmark OP (repeatable), dims optional, e.g. norm/rmsnorm:T=8192,D=4096",
    )
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--no-check", action="store_true")
    p.add_argument(
        "--experiment",
        default="00-framework",
        help="experiments/<name>/ to record under (00.5 uses 00.5-common)",
    )


def run(args: dict) -> dict:
    from kestrel.runtime import prepare

    rt = prepare(args.get("_commit"))
    out: dict = {"build": rt.facts}
    out["compile"] = rt.run(["op", "compile", "--target", "sm_90", *args["ops"]], check=False)
    if not args.get("no_check"):
        out["check"] = rt.run(["op", "check", *args["ops"]], check=False)
    benches = []
    for spec in args.get("bench") or []:
        name, _, dims = spec.partition(":")
        cmd = ["op", "bench", name, "--dtype", args["dtype"], "--iters", str(args["iters"])]
        if dims:
            cmd += ["--dims", dims]
        benches.append(rt.run(cmd, check=False))
    out["bench"] = benches
    checks = out.get("check", {}).get("lines", [])
    out["ok"] = out["compile"]["exit_code"] == 0 and (
        args.get("no_check") or out["check"]["exit_code"] == 0
    )
    out["failed_cases"] = [c for c in checks if not c.get("passed", False)]
    return out


def experiment(args: dict) -> str:
    return args.get("experiment") or "00-framework"


def summary(result: dict) -> dict:
    r = result.get("result", {})
    checks = r.get("check", {}).get("lines", [])
    return {
        "ok": r.get("ok"),
        "compiled": sum(
            1 for x in r.get("compile", {}).get("lines", []) if x.get("status") == "ok"
        ),
        "check_cases": len(checks),
        "check_failed": [f"{c.get('op')} {c.get('case', '')}" for c in r.get("failed_cases", [])],
        "bench": [
            {k: x.get(k) for k in ("op", "bench", "shape", "tflops", "gbps")}
            | {"ms_median": x.get("ms", {}).get("median")}
            for b in r.get("bench", [])
            for x in b.get("lines", [])
        ],
    }

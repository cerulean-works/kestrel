"""Launch abstraction cost: framework op call vs direct cuLaunchKernel (A/A, ABBA A/B, CI)."""

from __future__ import annotations

HELP = "framework vs direct kernel launch cost (equivalence test)"
RESOURCES = {"gpu": 1, "cpu": 8, "time": "0:30:00"}


def add_arguments(p) -> None:
    p.add_argument("--n", default="4096,2097152,16777216", help="elements per launch (comma list)")
    p.add_argument("--launches", type=int, default=2000)
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--margin-us", type=float)


def run(args: dict) -> dict:
    from kestrel.runtime import prepare

    rt = prepare(args.get("_commit"))
    cmd = [
        "overhead",
        "--n",
        args["n"],
        "--launches",
        str(args["launches"]),
        "--rounds",
        str(args["rounds"]),
    ]
    if args.get("margin_us") is not None:
        cmd += ["--margin-us", str(args["margin_us"])]
    res = rt.run(cmd, check=False)
    return {"ok": res["exit_code"] == 0, "build": rt.facts, "overhead": res}


def summary(result: dict) -> dict:
    out = []
    for x in result.get("result", {}).get("overhead", {}).get("lines", []):
        out.append(
            {
                "n": x.get("n"),
                "direct_us": x.get("direct_us_per_launch", {}).get("mean"),
                "framework_us": x.get("framework_us_per_launch", {}).get("mean"),
                "diff_ci95_us": x.get("ab_diff_us", {}).get("ci95"),
                "margin_us": x.get("margin_us"),
                "verdict": x.get("verdict"),
                "same_function": x.get("same_function"),
                "framework_call": x.get("framework_call"),
                "host_diff_ns_ci95": x.get("host_path_ns", {}).get("diff", {}).get("ci95"),
                "host_direct_ns": x.get("host_path_ns", {}).get("direct", {}).get("mean"),
                "host_framework_ns": x.get("host_path_ns", {}).get("framework", {}).get("mean"),
                "host_ns": x.get("host_ns"),
            }
        )
    return {"ok": result.get("result", {}).get("ok"), "sizes": out}

"""
HF Trainer comparison: the same config through `kestrel train` and through
`transformers.Trainer` (BF16 autocast, same weights, data, optimizer and schedule) on
one GPU, with MFU from the same FLOP count (the Rust model's effective FLOPs).
"""

from __future__ import annotations

import json
import statistics
import tempfile
from pathlib import Path

HELP = "speed and loss of kestrel train vs HF Trainer on the same config (same FLOP count)"
RESOURCES = {"gpu": 1, "cpu": 16, "time": "1:00:00", "memory": "128G"}


def add_arguments(p) -> None:
    p.add_argument("--config", default="configs/tiny/base.yaml")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--attn", default="sdpa", help="HF attention implementation")


def run(args: dict) -> dict:
    from kestrel.hf_trainer import run_hf
    from kestrel.runtime import prepare, read_run
    from kestrel.tasks.parity import _config

    rt = prepare(args.get("_commit"))
    cfg = _config(rt.root / args["config"], args.get("set") or [])
    tr = cfg["train"]
    steps = int(args["steps"])
    work = Path(tempfile.mkdtemp(prefix="kestrel-hf-"))
    b, s = int(tr["batch_size"]), int(tr["seq_len"])
    accum = int(tr.get("grad_accum", 1) or 1)
    data = work / "data"
    rt.run(
        [
            "data",
            "synth",
            "--vocab",
            str(cfg["model_config"]["vocab"]),
            "--rows",
            str(b * accum * steps),
            "--seq",
            str(s),
            "--seed",
            str(cfg.get("data", {}).get("seed", 1234)),
            *(
                ["--eos", str(dc["eos"]), "--mean-doc", str(dc.get("mean_doc", 512))]
                if (dc := cfg.get("data", {})).get("eos") is not None
                else []
            ),
            "--out",
            str(data),
        ]
    )
    sets = list(args.get("set") or []) + [
        f"train.steps={steps}",
        "data.kind=tokens",
        f"data.path={data}",
    ]
    sargs = [x for kv in sets for x in ("--set", kv)]
    init = work / "w0"
    rt.run(["init", "--config", args["config"], *sargs, "--out", str(init)])
    rt.run(
        [
            "train",
            "--config",
            args["config"],
            *sargs,
            "--init",
            str(init),
            "--out",
            str(work / "rust"),
            "--quiet",
        ]
    )
    rust = read_run(work / "rust")
    describe = json.loads((init / "model.json").read_text())
    hf = run_hf(
        cfg["model"],
        describe,
        str(init),
        str(data),
        tr,
        steps,
        tr.get("precision", "bf16"),
        str(work / "hf"),
        attn=args.get("attn", "sdpa"),
        dump=False,
        eos=cfg.get("data", {}).get("eos"),
        doc_masking=bool(cfg.get("data", {}).get("doc_masking", False)),
    )
    flops = rust["run"]["flops_per_step"]
    peak = (rust["run"]["device"].get("peak_bf16_tflops") or 989.5) * 1e12
    warm = int(tr.get("timing_warmup", 5))
    hf_ms = statistics.median(hf["step_ms"][warm:])
    rust_ms = rust["run"]["timing_ms"]["median"]
    tokens = b * s * accum
    return {
        "ok": True,
        "build": rt.facts,
        "flops_per_step": flops,
        "rust": {
            "step_ms_median": rust_ms,
            "tokens_per_s": tokens / (rust_ms / 1e3),
            "mfu_percent": 100 * flops / (rust_ms / 1e3 * peak),
            "loss": [x["loss"] for x in rust["steps"]],
            "peak_reserved_gib": rust["run"].get("peak_reserved_gib"),
        },
        "hf": {
            "step_ms_median": hf_ms,
            "tokens_per_s": tokens / (hf_ms / 1e3),
            "mfu_percent": 100 * flops / (hf_ms / 1e3 * peak),
            "loss": hf["loss"],
            "peak_allocated_gib": hf["peak_allocated_gib"],
            "attn": hf["attn"],
            "torch": hf["torch"],
        },
        "speedup": hf_ms / rust_ms,
        "max_abs_loss_diff": max(
            abs(a - b) for a, b in zip([x["loss"] for x in rust["steps"]], hf["loss"], strict=False)
        ),
    }


def save(result: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "hf_compare.json").write_text(
        json.dumps(result.get("result", {}), indent=1) + "\n"
    )


def summary(result: dict) -> dict:
    r = result.get("result", {})
    pick = ("step_ms_median", "tokens_per_s", "mfu_percent")
    return {
        "ok": r.get("ok"),
        "rust": {k: r.get("rust", {}).get(k) for k in pick},
        "hf": {k: r.get("hf", {}).get(k) for k in pick},
        "speedup": r.get("speedup"),
        "max_abs_loss_diff": r.get("max_abs_loss_diff"),
    }


def experiment(args: dict) -> str:
    from kestrel.tasks.train import experiment as exp

    return exp({"config": [args["config"]]})

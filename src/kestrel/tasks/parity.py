"""
50-update numerical parity on one GPU (the acceptance check of 00):

1. data and initial weights from Rust (`kestrel data synth`, `kestrel init`);
2. HF FP32 (reference, TF32 off), HF BF16 (tolerance scale), `--hf-reruns` more HF
   BF16 runs and HF BF16 with eager attention (calibration), all through
   `transformers.Trainer`;
3. Rust BF16 with dumps (`kestrel train --dump`), plus negative controls
   (`--fault skip-update:N`, `--fault drop-row:N`) that must fail;
4. `kestrel.parity.compare` for each candidate, strict (one HF BF16 run sets the
   tolerance) and calibrated (largest deviation over all HF BF16 runs);
5. spread: per tensor, the deviations of every HF BF16 run and of `--samples` extra
   Rust runs of `--sample-config` (a valid but non-reproducible Rust variant), so a
   failure can be told apart from sampling noise.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

HELP = "50-update HF FP32/BF16 vs Rust parity with negative controls (acceptance)"
RESOURCES = {"gpu": 1, "cpu": 16, "time": "1:30:00", "memory": "128G"}


def add_arguments(p) -> None:
    p.add_argument("--config", default="configs/tiny/base.yaml")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--steps", type=int, help="updates compared (default: train.steps)")
    p.add_argument("--no-controls", action="store_true", help="skip the negative controls")
    p.add_argument("--candidates", default="", help="extra Rust configs to compare (comma list)")
    p.add_argument("--hf-reruns", type=int, default=3, help="extra HF BF16 sdpa runs")
    p.add_argument("--samples", type=int, default=0, help="Rust runs of --sample-config")
    p.add_argument("--sample-config", default="", help="Rust config sampled for the spread")


def _config(path: Path, sets: list[str]) -> dict:
    import yaml

    def load(p: Path) -> dict:
        doc = yaml.safe_load(p.read_text()) or {}
        if "extends" in doc:
            base = load(p.parent / doc.pop("extends"))
            for k, v in doc.items():
                if isinstance(v, dict) and isinstance(base.get(k), dict):
                    base[k] = {**base[k], **v}
                else:
                    base[k] = v
            return base
        return doc

    doc = load(path)
    for s in sets:
        k, v = s.split("=", 1)
        cur = doc
        parts = k.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = yaml.safe_load(v)
    return doc


def _rust_scalars(run_dir: Path) -> dict:
    steps = [json.loads(x) for x in (run_dir / "steps.jsonl").read_text().splitlines() if x.strip()]
    return {
        "loss": [s["loss"] for s in steps],
        "grad_norm": [s["grad_norm"] for s in steps],
        "lr": [s["lr"] for s in steps],
        "targets": [s.get("targets") for s in steps],
        "step_ms": [s["ms"] for s in steps],
    }


def _bitwise(a: Path, b: Path) -> dict:
    import numpy as np

    from kestrel import tensors

    ta, tb = tensors.load(a), tensors.load(b)
    same, diff = [], {}
    for k in ta:
        if np.array_equal(ta[k].view(np.uint32), tb[k].view(np.uint32)):
            same.append(k)
        else:
            d = np.abs(ta[k].astype(np.float64) - tb[k].astype(np.float64))
            n = float(np.linalg.norm(ta[k].astype(np.float64)))
            diff[k] = {
                "max_abs": float(d.max()),
                "rel": float(np.linalg.norm(d)) / n if n else None,
            }
    return {
        "identical": len(same),
        "total": len(ta),
        "different": diff,
        "ok": all(k.endswith("embed_tokens.weight") for k in diff),
    }


def run(args: dict) -> dict:
    from kestrel import parity
    from kestrel.hf_trainer import run_hf
    from kestrel.runtime import log, prepare

    rt = prepare(args.get("_commit"))
    root = rt.root
    cfg = _config(root / args["config"], args.get("set") or [])
    tr = cfg["train"]
    steps = int(args.get("steps") or tr.get("steps", 50))
    sets = list(args.get("set") or []) + [f"train.steps={steps}"]
    work = Path(tempfile.mkdtemp(prefix="kestrel-parity-"))
    out: dict = {"build": rt.facts, "config": cfg, "steps": steps}

    # 1. Shared data (rows for every update) and initial weights.
    b, s = int(tr["batch_size"]), int(tr["seq_len"])
    accum = int(tr.get("grad_accum", 1) or 1)
    vocab = int(cfg["model_config"]["vocab"])
    data_dir = work / "data"
    rt.run(
        [
            "data",
            "synth",
            "--vocab",
            str(vocab),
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
            str(data_dir),
        ]
    )
    data_sets = ["data.kind=tokens", f"data.path={data_dir}"]
    init = work / "w0"
    sargs = [x for kv in sets + data_sets for x in ("--set", kv)]
    rt.run(["init", "--config", args["config"], *sargs, "--out", str(init)])
    describe = json.loads((init / "model.json").read_text())

    # 2. HF references.
    hf = {}
    reruns = [
        (f"hf_bf16_r{k}", "bf16", "sdpa") for k in range(1, int(args.get("hf_reruns", 3)) + 1)
    ]
    for name, prec, attn in [
        ("hf_fp32", "fp32", "sdpa"),
        ("hf_bf16", "bf16", "sdpa"),
        *reruns,
        ("hf_bf16_eager", "bf16", "eager"),
    ]:
        log(f"HF {name}")
        hf[name] = run_hf(
            cfg["model"],
            describe,
            str(init),
            str(data_dir),
            tr,
            steps,
            prec,
            str(work / name),
            attn=attn,
            eos=cfg.get("data", {}).get("eos"),
            doc_masking=bool(cfg.get("data", {}).get("doc_masking", False)),
            label_boundary=str(cfg.get("data", {}).get("label_boundary", "row")),
        )
    out["hf"] = {
        k: {
            kk: v[kk]
            for kk in (
                "loss",
                "grad_norm",
                "lr",
                "step_ms",
                "wall_s",
                "peak_allocated_gib",
                "torch",
                "device",
                "attn",
                "precision",
            )
        }
        for k, v in hf.items()
    }

    # 3. Rust runs.
    def rust(name: str, config: str, extra: list[str]) -> Path:
        d = work / name
        rt.run(
            [
                "train",
                "--config",
                config,
                *sargs,
                "--init",
                str(init),
                "--out",
                str(d),
                "--dump",
                "--quiet",
                *extra,
            ]
        )
        return d

    cands = {"rust_bf16": rust("rust_bf16", args["config"], [])}
    for extra in [c for c in (args.get("candidates") or "").split(",") if c]:
        cands[f"rust:{Path(extra).stem}"] = rust(f"rust_{Path(extra).stem}", extra, [])
    controls = {}
    if not args.get("no_controls"):
        controls["skip-update:25"] = rust("ctl_skip", args["config"], ["--fault", "skip-update:25"])
        controls["drop-row:10"] = rust("ctl_drop", args["config"], ["--fault", "drop-row:10"])
    samples = {}
    if args.get("sample_config"):
        for k in range(int(args.get("samples") or 0)):
            samples[f"sample{k + 1}"] = rust(f"sample{k + 1}", args["sample_config"], [])

    # 4. Compare. Strict: the tolerance comes from hf_bf16 alone. Calibrated: the
    # largest deviation over the HF BF16 runs (rerun, eager attention).
    ref_dir = work / "hf_fp32"
    tol_names = ["hf_bf16", *[n for n, _, _ in reruns], "hf_bf16_eager"]
    tol_dirs = [work / n for n in tol_names]
    ref_sc, tol_sc = hf["hf_fp32"], [hf[n] for n in tol_names]
    out["rust_scalars"] = {}
    results = {}
    for name, d in {**cands, **{f"control:{k}": v for k, v in controls.items()}}.items():
        sc = _rust_scalars(d)
        out["rust_scalars"][name] = sc
        results[name] = parity.compare(init, ref_dir, tol_dirs, d / "dump", ref_sc, tol_sc, sc)
        results[name]["run"] = json.loads((d / "run.json").read_text())
        results[name]["run"].pop("config", None)
        results[name]["run"].pop("profile", None)
    # HF BF16 variants scored against the strict bound: how noisy the bound itself is.
    for n in tol_names[1:]:
        results[f"calibration:{n}"] = parity.compare(
            init, ref_dir, tol_dirs[:1], work / n, ref_sc, tol_sc[:1], hf[n]
        )
    # Fused vs unfused kernels in the training path: gradients must agree bitwise
    # (with the sorted embedding backward the whole run is reproducible).
    out["fusion_grad1"] = {}
    out["fusion_w_final"] = {}
    for name, d in cands.items():
        if name == "rust_bf16":
            continue
        base = cands["rust_bf16"] / "dump"
        out["fusion_grad1"][name] = _bitwise(base / "grad1", d / "dump" / "grad1")
        out["fusion_w_final"][name] = _bitwise(base / "w_final", d / "dump" / "w_final")
    out["results"] = results
    # Loss normalisation: Rust's targets per update must equal HF's num_items_in_batch.
    hf_items = hf["hf_fp32"].get("num_items") or []
    rust_items = out["rust_scalars"]["rust_bf16"].get("targets") or []
    out["num_items"] = {
        "grad_accum": accum,
        "hf_model_accepts_loss_kwargs": hf["hf_fp32"].get("model_accepts_loss_kwargs"),
        "hf": hf_items[:3],
        "rust": rust_items[:3],
        "equal": bool(hf_items) and hf_items == rust_items,
    }
    controls_caught = all(not results[f"control:{k}"]["ok_calibrated"] for k in controls)
    out["verdict"] = {
        "candidates_pass_strict": all(results[n]["ok"] for n in cands),
        "candidates_pass_calibrated": all(results[n]["ok_calibrated"] for n in cands),
        "controls_caught": controls_caught,
        "targets_match_hf_num_items": out["num_items"]["equal"],
        "hf_bf16_variants_pass_strict": {
            n: results[f"calibration:{n}"]["ok"] for n in tol_names[1:]
        },
    }
    out["spread"] = parity.spread(
        init,
        ref_dir,
        {n: work / n for n in tol_names},
        {"rust_bf16": cands["rust_bf16"] / "dump", **{k: v / "dump" for k, v in samples.items()}},
        ref_sc,
        dict(zip(tol_names, tol_sc, strict=True)),
        {
            "rust_bf16": out["rust_scalars"]["rust_bf16"],
            **{k: _rust_scalars(v) for k, v in samples.items()},
        },
    )
    out["ok"] = out["verdict"]["candidates_pass_calibrated"] and (controls_caught or not controls)
    return out


def save(result: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "parity.json").write_text(
        json.dumps(result.get("result", {}), indent=1, ensure_ascii=False) + "\n"
    )


def summary(result: dict) -> dict:
    r = result.get("result", {})
    rows = {}
    for name, x in r.get("results", {}).items():
        rows[name] = {
            "ok": x["ok"],
            "ok_calibrated": x.get("ok_calibrated"),
            "tensors": {
                q: {
                    "ok": v["ok"],
                    "worst": (
                        v["worst"][0]["tensor"],
                        round(v["worst"][0]["e_cand"], 6),
                        round(v["worst"][0]["bound"], 6),
                    ),
                }
                for q, v in x["tensors"].items()
            },
            "scalars": {
                k: {kk: v.get(kk) for kk in ("ok", "max_dev_cand", "bound", "worst_step")}
                for k, v in x["scalars"].items()
            },
            "step_ms": (x.get("run", {}).get("timing_ms") or {}).get("median"),
        }
    hf = {
        k: {
            "final_loss": v["loss"][-1] if v.get("loss") else None,
            "step_ms_median": sorted(v["step_ms"][5:])[len(v["step_ms"][5:]) // 2]
            if len(v.get("step_ms", [])) > 6
            else None,
        }
        for k, v in r.get("hf", {}).items()
    }
    return {
        "ok": r.get("ok"),
        "verdict": r.get("verdict"),
        "results": rows,
        "hf": hf,
        "fusion_grad1": {
            k: {kk: v[kk] for kk in ("ok", "identical", "total")}
            for k, v in r.get("fusion_grad1", {}).items()
        },
        "fusion_w_final": {
            k: {kk: v[kk] for kk in ("ok", "identical", "total")}
            for k, v in r.get("fusion_w_final", {}).items()
        },
        "spread": {
            "overall": r.get("spread", {}).get("overall"),
            "flagged": r.get("spread", {}).get("flagged"),
        },
    }


def experiment(args: dict) -> str:
    from kestrel.tasks.train import experiment as exp

    return exp({"config": [args["config"]]})

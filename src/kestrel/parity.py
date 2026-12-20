"""
Numerical parity of a Rust run against the HF references, per the acceptance method:

- R = HF FP32 (reference), B = HF BF16 (tolerance scale), X = candidate (Rust BF16);
- per tensor, e(X) = ||X - R|| / ||R|| must satisfy e(X) <= max(1.25 e(B), 1e-5), for
  the update over the window (dW = W_end - W0), the step-1 pre-clip gradients and the
  AdamW moments m, v;
- per step, |loss_X - loss_R| <= 3 max_t |loss_B - loss_R|, same for the pre-clip
  gradient norm.

Negative controls (a skipped update, a dropped loss term) must fail it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kestrel import tensors

QUANTITIES = ("delta_w", "grad1", "adam_m", "adam_v")


def _rel(x: np.ndarray, r: np.ndarray) -> float:
    d = float(np.linalg.norm((x.astype(np.float64) - r.astype(np.float64)).ravel()))
    n = float(np.linalg.norm(r.astype(np.float64).ravel()))
    return d / n if n > 0 else (0.0 if d == 0 else float("inf"))


def _quantity(run_dir: Path, w0: dict, q: str) -> dict:
    if q == "delta_w":
        w = tensors.load(run_dir / "w_final")
        return {k: w[k] - w0[k] for k in w0}
    return tensors.load(run_dir / q)


def compare(
    w0_dir: str | Path,
    ref: str | Path,
    tols: list[str | Path],
    cand: str | Path,
    ref_scalars: dict,
    tol_scalars: list[dict],
    cand_scalars: dict,
) -> dict:
    """
    Runs every check. Directories hold w_final/, grad1/, adam_m/, adam_v/ tensor dirs.

    `tols[0]` is the HF BF16 run that sets the tolerance (strict verdict, `ok`).
    The calibrated verdict (`ok_calibrated`) uses, per tensor and per scalar, the
    largest deviation over all HF BF16 runs in `tols` (reruns, other attention
    backends), as the acceptance method's calibration step prescribes.
    """
    w0 = tensors.load(w0_dir)
    report: dict = {}
    ok = ok_cal = True
    worst = {}
    for q in QUANTITIES:
        R = _quantity(Path(ref), w0, q)
        Bs = [_quantity(Path(t), w0, q) for t in tols]
        X = _quantity(Path(cand), w0, q)
        rows = []
        for name in R:
            eb = [_rel(B[name], R[name]) for B in Bs]
            ex = _rel(X[name], R[name])
            bound = max(1.25 * eb[0], 1e-5)
            bound_cal = max(1.25 * max(eb), 1e-5)
            rows.append(
                {
                    "tensor": name,
                    "e_bf16": eb[0],
                    "e_bf16_max": max(eb),
                    "e_cand": ex,
                    "bound": bound,
                    "bound_cal": bound_cal,
                    "ok": ex <= bound,
                    "ok_cal": ex <= bound_cal,
                    "ratio": ex / bound,
                }
            )
        rows.sort(key=lambda r: -r["ratio"])
        q_ok = all(r["ok"] for r in rows)
        q_cal = all(r["ok_cal"] for r in rows)
        ok &= q_ok
        ok_cal &= q_cal
        worst[q] = rows[0]
        report[q] = {
            "ok": q_ok,
            "ok_calibrated": q_cal,
            "failed": [r for r in rows if not r["ok"]],
            "failed_calibrated": [r for r in rows if not r["ok_cal"]],
            "worst": rows[:5],
            "n": len(rows),
        }
    scalars = {}
    for key in ("loss", "grad_norm"):
        r = np.asarray(ref_scalars[key], dtype=np.float64)
        x = np.asarray(cand_scalars[key], dtype=np.float64)
        bs = [np.asarray(t[key], dtype=np.float64) for t in tol_scalars]
        if len(x) != len(r) or any(len(b) != len(r) for b in bs) or len(r) == 0:
            lens = [len(r), len(x), *map(len, bs)]
            scalars[key] = {"ok": False, "ok_calibrated": False, "reason": f"lengths {lens}"}
            ok = ok_cal = False
            continue
        dev_x = np.abs(x - r)
        devs = [float(np.abs(b - r).max()) for b in bs]
        bound, bound_cal = 3.0 * devs[0], 3.0 * max(devs)
        bad = [int(i) + 1 for i in np.nonzero(dev_x > bound)[0]]
        s_ok, s_cal = not bad, bool((dev_x <= bound_cal).all())
        ok &= s_ok
        ok_cal &= s_cal
        scalars[key] = {
            "ok": s_ok,
            "ok_calibrated": s_cal,
            "bound": bound,
            "bound_cal": bound_cal,
            "max_dev_bf16": devs[0],
            "max_dev_cand": float(dev_x.max()),
            "worst_step": int(dev_x.argmax()) + 1,
            "failed_steps": bad[:20],
        }
    return {
        "ok": bool(ok),
        "ok_calibrated": bool(ok_cal),
        "tensors": report,
        "scalars": scalars,
        "worst": worst,
    }


def spread(
    w0_dir: str | Path,
    ref: str | Path,
    hf_runs: dict[str, Path],
    rust_runs: dict[str, Path],
    ref_scalars: dict,
    hf_scalars: dict[str, dict],
    rust_scalars: dict[str, dict],
) -> dict:
    """
    Deviation from the FP32 reference of every HF BF16 run and every Rust run, per
    tensor and per scalar series. `overall[q]` is the median over tensors of
    mean(Rust e) / mean(HF e): about 1 when Rust is as accurate as HF BF16, and
    systematically above 1 when it is not. `flagged` lists the tensors whose Rust
    mean exceeds 1.25 x the HF mean, with every sample.
    """
    w0 = tensors.load(w0_dir)
    overall: dict = {}
    flagged: list = []
    for q in QUANTITIES:
        R = _quantity(Path(ref), w0, q)
        H = {n: _quantity(Path(d), w0, q) for n, d in hf_runs.items()}
        X = {n: _quantity(Path(d), w0, q) for n, d in rust_runs.items()}
        ratios = []
        for name in R:
            eh = [_rel(h[name], R[name]) for h in H.values()]
            ex = [_rel(x[name], R[name]) for x in X.values()]
            mh, mx = float(np.mean(eh)), float(np.mean(ex))
            ratio = mx / mh if mh > 0 else float("inf") if mx > 0 else 1.0
            ratios.append(ratio)
            if ratio > 1.25:
                flagged.append(
                    {"quantity": q, "tensor": name, "ratio": ratio, "hf": eh, "rust": ex}
                )
        overall[q] = {
            "median_ratio": float(np.median(ratios)),
            "max_ratio": float(np.max(ratios)),
            "n": len(ratios),
        }
    for key in ("loss", "grad_norm"):
        r = np.asarray(ref_scalars[key], dtype=np.float64)
        dh = [float(np.abs(np.asarray(v[key]) - r).max()) for v in hf_scalars.values()]
        dx = [float(np.abs(np.asarray(v[key]) - r).max()) for v in rust_scalars.values()]
        overall[key] = {"hf": dh, "rust": dx, "ratio": float(np.mean(dx) / np.mean(dh))}
    flagged.sort(key=lambda f: -f["ratio"])
    return {
        "hf_runs": list(hf_runs),
        "rust_runs": list(rust_runs),
        "overall": overall,
        "flagged": flagged[:20],
    }

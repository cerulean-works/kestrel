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
    tol: str | Path,
    cand: str | Path,
    ref_scalars: dict,
    tol_scalars: dict,
    cand_scalars: dict,
) -> dict:
    """Runs every check; dirs hold w_final/, grad1/, adam_m/, adam_v/ tensor dirs."""
    w0 = tensors.load(w0_dir)
    tensors_report = {}
    all_ok = True
    worst = {}
    for q in QUANTITIES:
        R = _quantity(Path(ref), w0, q)
        B = _quantity(Path(tol), w0, q)
        X = _quantity(Path(cand), w0, q)
        rows = []
        for name in R:
            eb = _rel(B[name], R[name])
            ex = _rel(X[name], R[name])
            bound = max(1.25 * eb, 1e-5)
            ok = ex <= bound
            all_ok &= ok
            rows.append(
                {
                    "tensor": name,
                    "e_bf16": eb,
                    "e_cand": ex,
                    "bound": bound,
                    "ok": ok,
                    "ratio": ex / bound,
                }
            )
        rows.sort(key=lambda r: -r["ratio"])
        worst[q] = rows[0]
        tensors_report[q] = {
            "ok": all(r["ok"] for r in rows),
            "failed": [r for r in rows if not r["ok"]],
            "worst": rows[:5],
            "n": len(rows),
        }
    scalars = {}
    for key in ("loss", "grad_norm"):
        r = np.asarray(ref_scalars[key], dtype=np.float64)
        b = np.asarray(tol_scalars[key], dtype=np.float64)
        x = np.asarray(cand_scalars[key], dtype=np.float64)
        n = min(len(r), len(b), len(x))
        if n == 0 or len(x) != len(r):
            scalars[key] = {
                "ok": False,
                "reason": f"lengths ref={len(r)} bf16={len(b)} cand={len(x)}",
            }
            all_ok = False
            continue
        dev_b = np.abs(b[:n] - r[:n])
        dev_x = np.abs(x[:n] - r[:n])
        bound = 3.0 * float(dev_b.max())
        bad = [int(i) + 1 for i in np.nonzero(dev_x > bound)[0]]
        ok = not bad
        all_ok &= ok
        scalars[key] = {
            "ok": ok,
            "bound": bound,
            "max_dev_bf16": float(dev_b.max()),
            "max_dev_cand": float(dev_x.max()),
            "worst_step": int(dev_x.argmax()) + 1,
            "failed_steps": bad[:20],
        }
    return {"ok": bool(all_ok), "tensors": tensors_report, "scalars": scalars, "worst": worst}

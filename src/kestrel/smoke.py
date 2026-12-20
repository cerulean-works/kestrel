"""
Bootstrap smoke test body: runs on the Nest worker (or locally, for debugging).

From the source Nest sent, it builds the Rust binary on the GPU node and runs the
SAXPY kernel against the CPU reference:

1. records the node: GPU, driver, Slurm job, Python stack, `transformers.Trainer` import;
2. finds CUDA (locked `cuda-toolkit` wheels), a host C++ compiler, and Rust (pinned
   by `rust-toolchain.toml`, installed into a per-account cache when missing);
3. nvcc path: `cargo build --locked --release --features kestrel-cli/cuda` when a host
   C++ compiler exists, then `kestrel smoke --backend nvcc --require-cuda`;
4. NVRTC path: runs `kestrel smoke --backend nvrtc --require-cuda`, which compiles the
   same kernel source at run time (no host C++ compiler needed);
5. returns one JSON-ready record. Nothing built on the submitting machine is used:
   `target/` is never sent, and every build goes to a fresh directory on the node.

Standard library at import time; torch and transformers are imported inside.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from kestrel import toolchain

DEFAULT_N = 1 << 24
EXPECTED_GPU = "H200"
CUDA_ARCH = "90"  # H200 (Hopper) is compute capability 9.0


def _log(message: str) -> None:
    print(f"[kestrel-smoke {time.strftime('%H:%M:%S')}] {message}", flush=True)


def _sh(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kwargs)


def node_facts() -> dict:
    """Host, Slurm and GPU facts as the node reports them."""
    facts: dict = {
        "hostname": socket.gethostname(),
        "python": sys.version.split()[0],
        "machine": platform.machine(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if shutil.which("nvidia-smi"):
        q = _sh(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,compute_cap,pci.bus_id",
                "--format=csv,noheader",
            ]
        )
        facts["nvidia_smi"] = q.stdout.strip().splitlines() if q.returncode == 0 else q.stderr
        banner = _sh(["nvidia-smi"])
        line = next((ln for ln in banner.stdout.splitlines() if "CUDA Version" in ln), "")
        facts["nvidia_smi_banner"] = " ".join(line.strip("| ").split())
    else:
        facts["nvidia_smi"] = None
    return facts


def python_stack() -> dict:
    """PyTorch / Transformers / Accelerate versions, CUDA visibility, Trainer import."""
    out: dict = {}
    try:
        import torch

        out["torch"] = torch.__version__
        out["torch_cuda"] = torch.version.cuda
        out["torch_cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            out["torch_device"] = torch.cuda.get_device_name(0)
            out["torch_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
            out["torch_bf16_supported"] = torch.cuda.is_bf16_supported()
            a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
            ref = (a.float().cpu() @ a.float().cpu()).cuda()
            out["torch_bf16_matmul_max_rel_err"] = float(
                ((a @ a).float() - ref).abs().max() / ref.abs().max()
            )
    except Exception as exc:  # recorded, not raised: the record says what is missing
        out["torch_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import accelerate
        import transformers
        from transformers import Trainer, TrainingArguments

        out["transformers"] = transformers.__version__
        out["accelerate"] = accelerate.__version__
        out["trainer_import"] = f"{Trainer.__module__}.{Trainer.__name__}"
        out["training_arguments_import"] = TrainingArguments.__name__
    except Exception as exc:
        out["trainer_error"] = f"{type(exc).__name__}: {exc}"
    return out


def _build(cargo: str, root: Path, env: dict, features: list[str], log: list[str]) -> Path:
    target = Path(tempfile.mkdtemp(prefix="kestrel-target-"))
    cmd = [cargo, "build", "--locked", "--release", "-p", "kestrel-cli", *features]
    env = {**env, "CARGO_TARGET_DIR": str(target)}
    _log(f"$ {' '.join(cmd)}  (CARGO_TARGET_DIR={target})")
    started = time.monotonic()
    proc = _sh(cmd, cwd=root, env=env)
    log.append(f"$ {' '.join(cmd)}\n{proc.stdout}{proc.stderr}")
    if proc.returncode != 0:
        raise RuntimeError(f"cargo build exited {proc.returncode}:\n{proc.stderr[-6000:]}")
    _log(f"built in {time.monotonic() - started:.1f}s")
    return target / "release" / "kestrel"


def _run_binary(binary: Path, args: list[str], env: dict) -> dict:
    proc = _sh([str(binary), *args], env=env)
    _log(f"$ kestrel {' '.join(args)} -> exit {proc.returncode}")
    record: dict = {"exit_code": proc.returncode, "args": args}
    try:
        record["result"] = json.loads(proc.stdout.strip().splitlines()[-1])
    except IndexError, json.JSONDecodeError:
        record["stdout"] = proc.stdout[-4000:]
    if proc.stderr:
        record["stderr"] = proc.stderr[-4000:]
    return record


def run_smoke(n: int = DEFAULT_N, commit: str | None = None) -> dict:
    """Runs the whole smoke test here and returns its record (never raises)."""
    root = toolchain.repo_root()
    record: dict = {"commit": commit, "n": n, "source_root": str(root)}
    build_log: list[str] = []
    try:
        record["node"] = node_facts()
        _log(f"node: {record['node']}")
        record["python_stack"] = python_stack()
        _log(f"python stack: {record['python_stack']}")

        home = toolchain.cuda_home()
        cxx = toolchain.host_cxx()
        record["toolchain"] = {
            "cuda_home": str(home) if home else None,
            "nvcc": toolchain.nvcc_version(home),
            "host_cxx": cxx,
            "cc": shutil.which("cc"),
            "cuda_arch": CUDA_ARCH,
        }
        linker = toolchain.linker_env()
        record["toolchain"]["linker"] = next(iter(linker.values()), "cc")
        rust = toolchain.ensure_rust(root)
        record["toolchain"].update(
            rustc=rust.rustc_version, cargo=rust.cargo_version, rust_source=rust.source
        )
        _log(f"toolchain: {record['toolchain']}")

        env = {**rust.env, **linker}
        if home:
            env["CUDA_HOME"] = str(home)
            env["LD_LIBRARY_PATH"] = f"{home / 'lib'}{os.pathsep}{env.get('LD_LIBRARY_PATH', '')}"
        env["KESTREL_CUDA_ARCH"] = CUDA_ARCH
        smoke_args = ["smoke", "--require-cuda", "--n", str(n)]

        # nvcc ahead-of-time path.
        binary = None
        if home is None or record["toolchain"]["nvcc"] is None:
            record["nvcc_path"] = {"status": "blocked", "reason": "nvcc not found"}
        elif cxx is None:
            record["nvcc_path"] = {
                "status": "blocked",
                "reason": "no host C++ compiler (g++) in the runtime image; nvcc needs one",
            }
        else:
            env["NVCC_CCBIN"] = cxx
            try:
                binary = _build(rust.cargo, root, env, ["--features", "cuda"], build_log)
                run = _run_binary(binary, [*smoke_args, "--backend", "nvcc"], env)
                ok = run["exit_code"] == 0 and run.get("result", {}).get("status") == "pass"
                record["nvcc_path"] = {"status": "pass" if ok else "fail", **run}
            except Exception as exc:
                record["nvcc_path"] = {"status": "fail", "error": str(exc)[-6000:]}
                _log(record["nvcc_path"]["error"])
                binary = None
        _log(f"nvcc path: {record['nvcc_path'].get('status')}")

        # NVRTC run-time path, same kernel source; reuses the nvcc binary when built.
        try:
            if binary is None:
                binary = _build(rust.cargo, root, env, [], build_log)
            run = _run_binary(binary, [*smoke_args, "--backend", "nvrtc"], env)
            ok = run["exit_code"] == 0 and run.get("result", {}).get("status") == "pass"
            record["nvrtc_path"] = {"status": "pass" if ok else "fail", **run}
        except Exception as exc:
            record["nvrtc_path"] = {"status": "fail", "error": str(exc)[-6000:]}
            _log(record["nvrtc_path"]["error"])
        _log(f"nvrtc path: {record['nvrtc_path'].get('status')}")
    except Exception:
        record["error"] = traceback.format_exc()[-6000:]
        _log(record["error"])

    record["build_log_tail"] = "\n".join(build_log)[-8000:]
    record["checks"] = checks(record)
    record["passed"] = all(record["checks"].values())
    _log(f"checks: {record['checks']} passed={record['passed']}")
    # Plain JSON types only: the submitting machine has no torch to unpickle e.g.
    # torch.__version__ (a TorchVersion) with.
    return json.loads(json.dumps(record, default=str))


def _device_name(record: dict) -> str:
    """The GPU the kernel ran on; else what torch or nvidia-smi saw on the node."""
    for path in ("nvcc_path", "nvrtc_path"):
        name = record.get(path, {}).get("result", {}).get("device", {}).get("name")
        if name:
            return name
    smi = record.get("node", {}).get("nvidia_smi") or [""]
    return record.get("python_stack", {}).get("torch_device") or str(smi[0])


def checks(record: dict) -> dict[str, bool]:
    """
    Pass criteria. The kernel must have run on an H200 and matched the CPU reference
    through at least one path; the nvcc path's own result is reported separately
    (`nvcc_path.status`) and is not hidden by an NVRTC pass.
    """
    stack = record.get("python_stack", {})
    return {
        "gpu_is_h200": EXPECTED_GPU in _device_name(record),
        "kernel_matches_cpu": any(
            record.get(p, {}).get("status") == "pass" for p in ("nvcc_path", "nvrtc_path")
        ),
        "trainer_imports": "trainer_import" in stack,
        "torch_sees_gpu": bool(stack.get("torch_cuda_available")),
    }


if __name__ == "__main__":
    result = run_smoke(int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_N)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)

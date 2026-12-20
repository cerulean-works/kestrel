"""
Remote-side helpers shared by every task: build the `kestrel` binary from the source
Nest sent, point it at the CUDA libraries of the locked environment, and run it.

Nothing built on the submitting machine is used; each job builds into a fresh
directory (about 15 s on the H200 nodes) with the kernel cache in the account cache.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from kestrel import toolchain


def log(message: str) -> None:
    print(f"[kestrel {time.strftime('%H:%M:%S')}] {message}", flush=True)


def _find_lib(home: Path | None, pattern: str) -> str | None:
    roots = [home / "lib"] if home else []
    import site

    for sp in site.getsitepackages():
        roots.append(Path(sp) / "nvidia")
    for r in roots:
        if r.is_dir():
            hits = sorted(r.rglob(pattern))
            if hits:
                return str(hits[-1])
    return None


@dataclass
class Runtime:
    root: Path
    binary: Path
    env: dict
    commit: str | None
    facts: dict = field(default_factory=dict)

    def run(self, args: list[str], check: bool = True, timeout: float | None = None) -> dict:
        """Runs `kestrel ARGS`; returns exit code, parsed JSON stdout lines and stderr."""
        started = time.monotonic()
        proc = subprocess.run(
            [str(self.binary), *args],
            env=self.env,
            capture_output=True,
            text=True,
            cwd=self.root,
            timeout=timeout,
        )
        lines = []
        for ln in proc.stdout.splitlines():
            ln = ln.strip()
            if ln.startswith("{"):
                try:
                    lines.append(json.loads(ln))
                except json.JSONDecodeError:
                    lines.append({"unparsed": ln})
        took = time.monotonic() - started
        log(f"$ kestrel {' '.join(args)} -> exit {proc.returncode} ({took:.1f}s)")
        out = {
            "args": args,
            "exit_code": proc.returncode,
            "lines": lines,
            "stderr_tail": proc.stderr[-6000:],
            "seconds": took,
        }
        if check and proc.returncode != 0:
            raise RuntimeError(
                f"kestrel {' '.join(args)} exited {proc.returncode}:\n{proc.stderr[-4000:]}"
            )
        return out


def prepare(commit: str | None = None) -> Runtime:
    """Builds `kestrel` (release, NVRTC kernels) and returns how to run it."""
    root = toolchain.repo_root()
    home = toolchain.cuda_home()
    rust = toolchain.ensure_rust(root)
    env = {**os.environ, **rust.env, **toolchain.linker_env()}
    if home:
        env["CUDA_HOME"] = str(home)
        env["LD_LIBRARY_PATH"] = f"{home / 'lib'}{os.pathsep}{env.get('LD_LIBRARY_PATH', '')}"
    for var, pattern in (
        ("KESTREL_NVRTC_LIB", "libnvrtc.so.*"),
        ("KESTREL_CUBLAS_LIB", "libcublas.so.*"),
    ):
        if var not in env:
            lib = _find_lib(home, pattern)
            if lib:
                env[var] = lib
    env["KESTREL_CACHE_DIR"] = str(toolchain.cache_dir())
    if commit:
        env["KESTREL_COMMIT"] = commit
    target = Path(tempfile.mkdtemp(prefix="kestrel-target-"))
    cmd = [rust.cargo, "build", "--locked", "--release", "-p", "kestrel-cli"]
    log(f"$ {' '.join(cmd)}")
    started = time.monotonic()
    proc = subprocess.run(
        cmd, cwd=root, env={**env, "CARGO_TARGET_DIR": str(target)}, capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise RuntimeError(f"cargo build exited {proc.returncode}:\n{proc.stderr[-6000:]}")
    build_s = time.monotonic() - started
    log(f"built in {build_s:.1f}s")
    facts = {
        "build_seconds": build_s,
        "rustc": rust.rustc_version,
        "nvrtc_lib": env.get("KESTREL_NVRTC_LIB"),
        "cublas_lib": env.get("KESTREL_CUBLAS_LIB"),
    }
    return Runtime(
        root=root, binary=target / "release" / "kestrel", env=env, commit=commit, facts=facts
    )


def read_run(directory: str | Path) -> dict:
    """run.json and steps.jsonl of a `kestrel train --out` directory."""
    d = Path(directory)
    run = json.loads((d / "run.json").read_text())
    steps = [json.loads(ln) for ln in (d / "steps.jsonl").read_text().splitlines() if ln.strip()]
    return {"run": run, "steps": steps}

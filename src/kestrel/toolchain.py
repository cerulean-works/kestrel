"""
Locate or install the build toolchain on a Nest worker: CUDA from the locked
`cuda-toolkit` wheels, Rust from rustup at the version `rust-toolchain.toml` pins.

Standard library only, so it imports on the worker before anything is built.

    python -m kestrel.toolchain cuda-home     # print the CUDA root (for CUDA_HOME)
    python -m kestrel.toolchain report        # JSON: CUDA, host compiler, Rust
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

RUSTUP_INIT_URL = "https://static.rust-lang.org/rustup/dist/{triple}/rustup-init"
RUST_TRIPLES = {"x86_64": "x86_64-unknown-linux-gnu", "aarch64": "aarch64-unknown-linux-gnu"}


def repo_root() -> Path:
    """The checkout (or the extracted Nest source) this module lives in."""
    return Path(__file__).resolve().parents[2]


def cuda_home(paths: Sequence[str] | None = None) -> Path | None:
    """
    The CUDA root: `CUDA_HOME`/`CUDA_PATH` if set, else the `nvidia/cu13` directory the
    `cuda-toolkit` wheels install into a site-packages on `sys.path` (it holds
    `bin/nvcc` with the `nvcc` extra and `lib/` with the runtime and NVRTC).
    """
    for var in ("CUDA_HOME", "CUDA_PATH"):
        if os.environ.get(var):
            return Path(os.environ[var])
    for entry in paths if paths is not None else sys.path:
        candidate = Path(entry) / "nvidia" / "cu13"
        if (candidate / "lib").is_dir() or (candidate / "bin" / "nvcc").is_file():
            return candidate
    return None


def host_cxx() -> str | None:
    """
    The host C++ compiler nvcc will use: `NVCC_CCBIN` or `CXX` if set, else `g++`,
    `c++` or `clang++` on PATH. `None` when there is none, as in the stock Nest
    runtime image (Debian `gcc` without `g++`).
    """
    for var in ("NVCC_CCBIN", "CXX"):
        if os.environ.get(var):
            return os.environ[var]
    for name in ("g++", "c++", "clang++"):
        found = shutil.which(name)
        if found:
            return found
    return None


ZIG_TARGETS = {"x86_64": "x86_64-linux-gnu.2.28", "aarch64": "aarch64-linux-gnu.2.28"}


def linker_env(cache: Path | None = None) -> dict[str, str]:
    """
    Environment that gives cargo a linker. With `cc` on PATH, nothing. Otherwise (as
    on Nest images built before `gcc` was added) a wrapper around `zig cc` from the
    locked `ziglang` wheel, which links against its own glibc 2.28 stubs and needs no
    system C toolchain. Empty when neither is available: cargo then names the problem.
    """
    if shutil.which("cc"):
        return {}
    try:
        import ziglang  # noqa: F401
    except ImportError:
        return {}
    wrapper = (cache or cache_dir()) / f"zig-cc-{platform.machine()}"
    target = ZIG_TARGETS[platform.machine()]
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" -m ziglang cc -target {target} "$@"\n')
    wrapper.chmod(0o755)
    triple = RUST_TRIPLES[platform.machine()].upper().replace("-", "_")
    return {f"CARGO_TARGET_{triple}_LINKER": str(wrapper)}


def pinned_rust(root: Path | None = None) -> dict:
    """The `[toolchain]` table of `rust-toolchain.toml`."""
    with open((root or repo_root()) / "rust-toolchain.toml", "rb") as f:
        return tomllib.load(f)["toolchain"]


def cache_dir() -> Path:
    """
    A persistent per-account cache for rustup: `KESTREL_CACHE_DIR`, else
    `~/.cache/kestrel` when the home directory is writable, else a temporary directory.
    """
    if os.environ.get("KESTREL_CACHE_DIR"):
        path = Path(os.environ["KESTREL_CACHE_DIR"])
    else:
        home = Path.home()
        path = (
            home / ".cache" / "kestrel"
            if os.access(home, os.W_OK)
            else Path(tempfile.gettempdir()) / "kestrel-cache"
        )
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    """An exclusive lock on `path`, so concurrent jobs install into the cache once."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _download_verified(url: str, dest: Path) -> str:
    """Downloads `url` to `dest` and checks it against the published `url.sha256`."""
    with urllib.request.urlopen(url + ".sha256", timeout=60) as response:
        expected = response.read().decode().split()[0]
    with urllib.request.urlopen(url, timeout=300) as response:
        data = response.read()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise RuntimeError(f"checksum mismatch for {url}: {actual} != {expected}")
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.chmod(0o755)
    tmp.replace(dest)
    return actual


@dataclass
class Rust:
    """A usable Rust toolchain and the environment that selects it."""

    env: dict[str, str]
    cargo: str
    rustc_version: str
    cargo_version: str
    source: str  # "path" or "rustup-cache"
    notes: list[str] = field(default_factory=list)


def ensure_rust(root: Path | None = None, base_env: Mapping[str, str] | None = None) -> Rust:
    """
    Returns the Rust toolchain pinned by `rust-toolchain.toml`. Uses `rustup` on PATH
    when there is one; otherwise installs rustup (checksum-verified) and the pinned
    toolchain into `cache_dir()`, reused by later jobs.
    """
    root = root or repo_root()
    env = dict(base_env if base_env is not None else os.environ)
    pin = pinned_rust(root)
    notes: list[str] = []

    if shutil.which("rustup", path=env.get("PATH")):
        source = "path"
    else:
        cache = cache_dir()
        env["RUSTUP_HOME"] = str(cache / "rustup")
        env["CARGO_HOME"] = str(cache / "cargo")
        env["PATH"] = f"{cache / 'cargo' / 'bin'}{os.pathsep}{env.get('PATH', '')}"
        source = "rustup-cache"
        with _locked(cache / "rustup.lock"):
            if not (cache / "cargo" / "bin" / "rustup").exists():
                triple = RUST_TRIPLES[platform.machine()]
                init = cache / "rustup-init"
                digest = _download_verified(RUSTUP_INIT_URL.format(triple=triple), init)
                notes.append(f"installed rustup-init sha256={digest}")
                _run(
                    [
                        str(init),
                        "-y",
                        "--no-modify-path",
                        "--profile",
                        "minimal",
                        "--default-toolchain",
                        "none",
                    ],
                    env=env,
                )
    rustup = shutil.which("rustup", path=env["PATH"])
    assert rustup, "rustup missing after install"
    components = [arg for c in pin.get("components", []) for arg in ("-c", c)]
    with _locked(cache_dir() / "toolchain.lock"):
        _run(
            [rustup, "toolchain", "install", pin["channel"], "--profile", "minimal", *components],
            env=env,
        )
    env["RUSTUP_TOOLCHAIN"] = pin["channel"]
    cargo = shutil.which("cargo", path=env["PATH"])
    assert cargo, "cargo missing after install"
    return Rust(
        env=env,
        cargo=cargo,
        rustc_version=_run(["rustc", "--version"], env=env, cwd=root).strip(),
        cargo_version=_run([cargo, "--version"], env=env, cwd=root).strip(),
        source=source,
        notes=notes,
    )


def _run(cmd: Sequence[str], env: Mapping[str, str] | None = None, cwd: Path | None = None) -> str:
    """Runs `cmd`, returning stdout; raises with the output tail on failure."""
    proc = subprocess.run(
        list(cmd), env=dict(env) if env else None, cwd=cwd, capture_output=True, text=True
    )
    if proc.returncode != 0:
        tail = (proc.stdout + proc.stderr)[-4000:]
        raise RuntimeError(f"{' '.join(cmd)} exited {proc.returncode}:\n{tail}")
    return proc.stdout


def nvcc_version(home: Path | None) -> str | None:
    """The `release` line of `nvcc --version`, or `None` without nvcc."""
    if home is None or not (home / "bin" / "nvcc").is_file():
        return None
    out = _run([str(home / "bin" / "nvcc"), "--version"])
    return next((line.strip() for line in reversed(out.splitlines()) if "release" in line), out)


def report() -> dict:
    """What this machine offers for the Kestrel build, without installing anything."""
    home = cuda_home()
    return {
        "python": sys.version.split()[0],
        "machine": platform.machine(),
        "cuda_home": str(home) if home else None,
        "nvcc": nvcc_version(home),
        "host_cxx": host_cxx(),
        "cc": shutil.which("cc"),
        "linker_env": linker_env(),
        "rustup": shutil.which("rustup"),
        "cargo": shutil.which("cargo"),
        "rust_pin": pinned_rust(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args == ["cuda-home"]:
        home = cuda_home()
        if home is None:
            print("no CUDA root: set CUDA_HOME or `uv sync --group cuda-build`", file=sys.stderr)
            return 1
        print(home)
        return 0
    if args == ["report"]:
        print(json.dumps(report(), indent=2))
        return 0
    print("usage: python -m kestrel.toolchain cuda-home|report", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

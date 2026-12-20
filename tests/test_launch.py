import pytest

launch = pytest.importorskip("kestrel.launch", reason="needs the dispatch group (Nest SDK)")


def test_nest_sends_sources_not_build_output():
    manifest = launch.source_manifest()
    files = set(manifest["files"])
    for needed in (
        "pyproject.toml",
        "uv.lock",
        "Cargo.toml",
        "Cargo.lock",
        "rust-toolchain.toml",
        "crates/kestrel-cuda/build.rs",
        "crates/kestrel-cuda/kernels/saxpy.cuh",
        "crates/kestrel-cuda/kernels/smoke.cu",
        "crates/kestrel-cli/src/main.rs",
        "src/kestrel/smoke.py",
    ):
        assert needed in files, needed
    assert not any(f.startswith(("target/", ".venv/", ".git/")) for f in files)
    assert not any(f == ".env" or f.endswith((".pem", ".key")) for f in files)
    assert manifest["archive_bytes"] < 3 * 1024 * 1024


def test_smoke_resources():
    assert launch.h200_smoke.resources is not None

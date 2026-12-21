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
        "crates/kestrel-cuda/kernels/smoke/saxpy/saxpy.cuh",
        "crates/kestrel-cuda/kernels/common/kestrel.cuh",
        "crates/kestrel-cuda/kernels/norm/rmsnorm/rmsnorm.cu",
        "crates/kestrel-cuda/kernels/norm/rmsnorm/mod.rs",
        "crates/kestrel-models/src/tiny/mod.rs",
        "crates/kestrel-engine/src/train.rs",
        "crates/kestrel-cuda/kernels/smoke/saxpy/smoke_host.cu",
        "crates/kestrel-cli/src/main.rs",
        "src/kestrel/smoke.py",
    ):
        assert needed in files, needed
    assert not any(f.startswith(("target/", ".venv/", ".git/")) for f in files)
    assert not any(f == ".env" or f.endswith((".pem", ".key")) for f in files)
    assert manifest["archive_bytes"] < 3 * 1024 * 1024


def test_smoke_resources():
    assert launch.h200_smoke.resources is not None


def test_sources_changed_since(tmp_path):
    """A job waiting for admission is re-packaged from the working tree at each attempt:
    the launcher must notice source changes since the recorded commit, but not records."""
    import subprocess

    from kestrel.launch import sources_changed_since

    def git(*a):
        return subprocess.run(
            ["git", *a], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "src.rs").write_text("a\n")
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments" / "events.jsonl").write_text("{}\n")
    git("add", "-A")
    git("commit", "-qm", "c0")
    sha = git("rev-parse", "HEAD")
    assert not sources_changed_since(sha, tmp_path)
    (tmp_path / "experiments" / "events.jsonl").write_text("{}\n{}\n")
    git("commit", "-qam", "record")  # a record commit moves HEAD, not the sources
    assert not sources_changed_since(sha, tmp_path)
    (tmp_path / "new.rs").write_text("b\n")  # untracked source
    assert sources_changed_since(sha, tmp_path)
    (tmp_path / "new.rs").unlink()
    (tmp_path / "src.rs").write_text("a2\n")  # edited, uncommitted
    assert sources_changed_since(sha, tmp_path)
    git("commit", "-qam", "c1")  # and committed
    assert sources_changed_since(sha, tmp_path)

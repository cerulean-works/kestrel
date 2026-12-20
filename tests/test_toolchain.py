import tomllib
from pathlib import Path

from kestrel import smoke, toolchain

ROOT = Path(__file__).resolve().parents[1]


def test_rust_pin_matches_toolchain_file():
    pin = toolchain.pinned_rust(ROOT)
    assert pin["channel"].count(".") == 2, "pin an exact Rust release"
    assert {"rustfmt", "clippy"} <= set(pin["components"])


def test_cuda_home_finds_wheel_layout(tmp_path, monkeypatch):
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    (tmp_path / "nvidia" / "cu13" / "bin").mkdir(parents=True)
    (tmp_path / "nvidia" / "cu13" / "bin" / "nvcc").write_text("")
    assert toolchain.cuda_home([str(tmp_path)]) == tmp_path / "nvidia" / "cu13"
    assert toolchain.cuda_home([str(tmp_path / "missing")]) is None
    monkeypatch.setenv("CUDA_HOME", "/opt/cuda")
    assert toolchain.cuda_home([str(tmp_path)]) == Path("/opt/cuda")


def test_host_cxx_honours_override(monkeypatch):
    monkeypatch.setenv("NVCC_CCBIN", "/custom/g++")
    assert toolchain.host_cxx() == "/custom/g++"


def test_remote_environment_groups():
    """Nest builds with `uv sync --frozen --no-dev --no-install-project`: every default
    group except `dev` lands on the worker, so the GPU stack must be in default groups."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    groups = project["dependency-groups"]
    defaults = set(project["tool"]["uv"]["default-groups"])
    remote = {g for g in defaults if g != "dev"}
    remote_reqs = " ".join(r for g in remote for r in groups[g])
    for name in ("torch==", "transformers==", "accelerate==", "cuda-toolkit[", "cerulean-nest=="):
        assert name in remote_reqs, name
    assert "pytest" not in remote_reqs
    assert project["project"]["requires-python"].startswith(">=3.14")


def test_checks_require_h200_and_a_matching_kernel():
    good = {
        "python_stack": {"trainer_import": "x", "torch_cuda_available": True},
        "nvcc_path": {"status": "blocked"},
        "nvrtc_path": {"status": "pass", "result": {"device": {"name": "NVIDIA H200"}}},
    }
    assert all(smoke.checks(good).values())
    wrong_gpu = {**good, "nvrtc_path": {"status": "pass", "result": {"device": {"name": "A100"}}}}
    assert not smoke.checks(wrong_gpu)["gpu_is_h200"]
    node_only = {
        **good,
        "nvrtc_path": {"status": "fail"},
        "node": {"nvidia_smi": ["NVIDIA H200, 580"]},
    }
    assert smoke.checks(node_only)["gpu_is_h200"]
    no_kernel = {**good, "nvrtc_path": {"status": "fail"}}
    assert not smoke.checks(no_kernel)["kernel_matches_cpu"]


def test_linker_env_falls_back_to_zig(tmp_path, monkeypatch):
    pytest = __import__("pytest")
    pytest.importorskip("ziglang")
    monkeypatch.setattr(toolchain.shutil, "which", lambda name, path=None: None)
    env = toolchain.linker_env(tmp_path)
    ((key, wrapper),) = env.items()
    assert key.startswith("CARGO_TARGET_") and key.endswith("_LINKER")
    assert "ziglang cc -target" in Path(wrapper).read_text()

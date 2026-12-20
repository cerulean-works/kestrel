# Local checks and Nest commands. Every target works on a machine without a GPU or
# CUDA Toolkit except `cuda-build` (needs `make setup-cuda` first) and `smoke`
# (needs `uv run nest login`).

UV_LOCAL := --locked --no-default-groups --group dev --group dispatch
# --inexact: `uv run` keeps the optional cuda-build wheels instead of uninstalling them.
UV_RUN := uv run $(UV_LOCAL) --inexact
CUDA_HOME_CMD := $(UV_RUN) --group cuda-build python -m kestrel.toolchain cuda-home

.PHONY: setup setup-cuda fmt fmt-check lint test build cuda-build kernels check smoke sources tasks ops parity clean

setup:            ## local env: dev tools + Nest SDK, no GPU stack
	uv sync $(UV_LOCAL)

setup-cuda:       ## add nvcc/cudart/NVRTC wheels (~0.3 GB) for local CUDA builds
	uv sync $(UV_LOCAL) --group cuda-build

fmt:
	cargo fmt --all
	$(UV_RUN) ruff format .
	$(UV_RUN) ruff check --fix .

fmt-check:
	cargo fmt --all --check
	$(UV_RUN) ruff format --check .

lint:
	cargo clippy --workspace --all-targets --locked -- -D warnings
	$(UV_RUN) ruff check .

test:
	cargo test --workspace --locked
	$(UV_RUN) pytest

build:
	cargo build --workspace --locked --release

cuda-build:       ## compile + link the nvcc path (no GPU needed to build)
	CUDA_HOME=$$($(CUDA_HOME_CMD)) cargo build --locked --release --features kestrel-cli/cuda
	CUDA_HOME=$$($(CUDA_HOME_CMD)) cargo clippy --workspace --all-targets --locked --features kestrel-cli/cuda -- -D warnings

kernels:          ## NVRTC-compile every kernel for sm_90 (needs setup-cuda; no GPU)
	cargo build --locked -p kestrel-cli
	LD_LIBRARY_PATH=$$($(CUDA_HOME_CMD))/lib ./target/debug/kestrel op compile --target sm_90

check: fmt-check lint test build

smoke:            ## H200 smoke test through Nest (submit, wait, record)
	$(UV_RUN) python -m kestrel.launch smoke

tasks:            ## Nest tasks (run any with: uv run ... python -m kestrel.launch run TASK)
	$(UV_RUN) python -m kestrel.launch tasks

ops:              ## all kernel checks on an H200
	$(UV_RUN) python -m kestrel.launch run ops

parity:           ## 50-update HF parity of the tiny model on an H200
	$(UV_RUN) python -m kestrel.launch run parity --config configs/tiny/base.yaml

sources:          ## files Nest sends with a remote call
	$(UV_RUN) python -m kestrel.launch sources

clean:
	cargo clean

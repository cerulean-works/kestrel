# Kestrel

Cerulean 文字預訓練引擎。Rust 驅動 CUDA 執行完整訓練步，Python 透過
[Nest](https://github.com/cerulean-works/nest) 把工作派送到 H200 SXM，並以 Hugging Face
Trainer 產生參考結果。全案目標是 H200 SXM BF16 正式訓練端到端 75% MFU。

目前是 **Bootstrap** 階段，只驗證工具鏈和執行路徑，尚無訓練步、模型 kernel 或 MFU 數據。
規格與進度見 Notion：[專案規格](https://app.notion.com/p/43caca4a7ce2819ea642f2c2764ec1d3)、
[Optimization Loop](https://app.notion.com/p/43caca4a7ce281cea5c3c68ec9f4e4ed)。

## 目錄

```text
Cargo.toml, Cargo.lock        Rust workspace（resolver 3，edition 2024，無外部 crate）
rust-toolchain.toml           固定 Rust 1.100.1 + rustfmt + clippy
crates/kestrel-cuda/          CUDA 建置與連結範例
  build.rs                    feature `cuda`：nvcc 編 kernels/*.cu，靜態連結 cudart
  kernels/saxpy.cuh           兩條 GPU 路徑共用的 device kernel
  kernels/smoke.cu            nvcc 路徑的 host wrapper（C ABI）
  src/lib.rs                  安全 API；無 `cuda` feature 時回傳 NotBuilt
  src/nvrtc.rs                執行期 NVRTC 編譯 + driver API（dlopen，不需編譯器）
crates/kestrel-cli/           `kestrel` binary：`info`、`smoke`
pyproject.toml, uv.lock       Python 3.14，uv 依賴群組（見下）
src/kestrel/launch.py         Nest 入口：提交、追蹤、記錄工作（00 擴充成共用入口）
src/kestrel/smoke.py          在節點上建置並執行 Rust + CUDA smoke test 的工作本體
src/kestrel/toolchain.py      節點上找 CUDA、安裝固定版本 Rust
experiments/00-framework/     實驗紀錄：events.jsonl（回報事件）、nest/<execution-id>.json
```

## 依賴與環境

| 群組 | 內容 | 本機 | Nest 遠端 |
| --- | --- | --- | --- |
| `dev` | pytest 9.2.0、ruff 0.17.8 | ✓ | ✗（遠端以 `--no-dev` 建置） |
| `dispatch` | cerulean-nest 0.1.0b1 | ✓ | Nest 本體由 worker 提供，只裝其依賴 |
| `cuda-build` | cuda-toolkit[nvcc,cudart,nvrtc] 13.2.2、ziglang 0.17.1（無 `cc` 時當 cargo linker） | 選用（`make setup-cuda`） | ✓ |
| `train` | torch 2.16.0、transformers 5.27.1、accelerate 1.16.0 | ✗ | ✓ |

- Nest 以 `uv sync --frozen --no-dev --no-install-project` 依提交的 `pyproject.toml` 與
  `uv.lock` 建遠端環境，會裝 `dev` 以外的所有預設群組，所以 GPU 套件必須在預設群組。本機
  一律加 `--no-default-groups --group dev --group dispatch`（`make setup`），約 90 MB，
  不下載 PyTorch 或 CUDA。
- Python 固定 3.14：Nest 以 cloudpickle 傳送呼叫，兩端 minor 版本必須相同，Nest 執行
  映像是 Python 3.14。原先的 3.12 設定因此改為 3.14。
- CUDA 版本跟隨 PyTorch：torch 2.16.0 依賴 `cuda-toolkit==13.2.2`，nvcc、cudart、NVRTC
  釘同一版。CUDA 13.x 需要 driver ≥ 580。
- `cargo build` 不需要網路：workspace 沒有外部 crate。

## 安裝

```bash
# 需要 uv ≥ 0.14 與 rustup（https://rustup.rs）；rust-toolchain.toml 決定 Rust 版本
rustup toolchain install          # 依 rust-toolchain.toml 安裝 1.100.1 + rustfmt + clippy
make setup                        # = uv sync --locked --no-default-groups --group dev --group dispatch
cp .env.example .env              # 選用；不放任何密鑰
```

## 本機檢查（不需要 GPU 或 CUDA Toolkit）

```bash
make check        # 以下全部
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo build --workspace --locked --release
uv run --locked --no-default-groups --group dev --group dispatch ruff format --check .
uv run --locked --no-default-groups --group dev --group dispatch ruff check .
uv run --locked --no-default-groups --group dev --group dispatch pytest
./target/release/kestrel smoke --n 1024             # status=cpu_only, exit 0
./target/release/kestrel smoke --require-cuda       # 明確要求 CUDA：exit 3 並說明原因
```

## CUDA 建置（本機可編譯連結，執行需要 GPU）

```bash
make setup-cuda   # 加裝 nvcc/cudart/NVRTC wheel（約 0.3 GB）
make cuda-build   # CUDA_HOME=<wheel 的 nvidia/cu13> cargo build --features kestrel-cli/cuda + clippy
```

- 要求 `cuda` feature 而缺 nvcc 或 `libcudart_static.a` 時，build 直接失敗並說明缺什麼，
  不會退回 CPU。`KESTREL_CUDA_ARCH`（預設 `90`）、`NVCC_CCBIN`、`CUDA_HOME` 見 `.env.example`。
- nvcc 需要 host C++ 編譯器（g++）。Nest 執行映像沒有 `g++`；目前 H200 平台的映像（2026-12-21
  實測）連 `cc` 都沒有。因此遠端：cargo 以鎖定的 `ziglang` wheel 當 linker（`kestrel.toolchain.linker_env`），
  kernel 走 NVRTC 路徑（執行期編譯同一份 `kernels/saxpy.cuh`，不需編譯器）。nvcc 路徑在映像加入
  `g++` 前會記為 blocked，兩條路徑的結果分開記錄。

## Nest H200 smoke test

```bash
uv run --locked --no-default-groups --group dispatch nest login            # 瀏覽器核准
uv run --locked --no-default-groups --group dispatch nest projects current
uv run --locked --no-default-groups --group dispatch nest gpu-types list   # 平台有強制型別時：
#   uv run ... nest gpu-types use h200   或   export NEST_GPU_TYPE=h200
make smoke        # = uv run ... python -m kestrel.launch smoke
```

`kestrel.launch smoke` 以 `.submit_with_key()` 非同步提交（同一 commit 重跑會取回同一個
execution，`--fresh` 才開新的），每 30 秒輪詢狀態，結束後把 execution ID、Slurm job ID、
退出狀態、結果與 log 寫到 `experiments/00-framework/nest/`。程序中斷後用
`python -m kestrel.launch wait <execution-id>` 接續。

遠端工作（`kestrel.smoke.run_smoke`）只用 Nest 傳送的原始碼，不用本機編譯產物
（`target/` 不會送出；`python -m kestrel.launch sources` 列出實際送出的檔案）：

1. 記錄節點、`nvidia-smi`（GPU、driver）、Slurm job、torch/transformers/accelerate 版本，
   並實際 `from transformers import Trainer, TrainingArguments`。
2. 從鎖定的 wheel 找 nvcc（CUDA 13.2），依 `rust-toolchain.toml` 安裝 Rust 到帳號快取
   （rustup-init 驗證 sha256）。
3. 有 g++ 時：`cargo build --locked --release --features cuda`，執行 `kestrel smoke --backend nvcc`。
4. 執行 `kestrel smoke --backend nvrtc`。兩者都以 FMA 比對 CPU 參考值，要求逐位元相同。
5. 通過條件：GPU 為 H200、至少一條路徑的 kernel 與 CPU 一致、Trainer 可 import、torch 看得到 GPU。

## 交給 00

- 共用入口：`src/kestrel/launch.py`（Nest 任務註冊、提交、記錄），工作本體範例
  `src/kestrel/smoke.py`，Rust 入口 `crates/kestrel-cli/src/main.rs`，CUDA 建置
  `crates/kestrel-cuda/build.rs`。
- 訓練步、模型 kernel、HF 參考訓練、MFU 計算器尚未實作。

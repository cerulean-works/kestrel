# Kestrel

Cerulean 文字預訓練引擎。Rust 驅動 CUDA 執行完整訓練步，Python 透過
[Nest](https://github.com/cerulean-works/nest) 把工作派送到 H200 SXM，並以 Hugging Face
Trainer 產生參考結果。全案目標是 H200 SXM BF16 正式訓練端到端 75% MFU。

目前階段：**00 框架**。共用訓練步、kernel 函式庫、模型插件、Nest 共用任務、MFU 與實驗紀錄、
HF 數值對照都已就緒；微型模型 `tiny` 用來驗證整條路徑，不是 MFU 目標。各組怎麼插入模型見
[docs/plugin.md](docs/plugin.md)。
規格與進度見 Notion：[專案規格](https://app.notion.com/p/43caca4a7ce2819ea642f2c2764ec1d3)、
[Optimization Loop](https://app.notion.com/p/43caca4a7ce281cea5c3c68ec9f4e4ed)。

## 目錄

```text
Cargo.toml, Cargo.lock          Rust workspace（members = crates/*，edition 2024，無外部 crate）
crates/kestrel-cuda/            GPU 執行層 + 共用 kernel
  src/gpu.rs                    Gpu（driver API：stream、快取配置器、kernel 快取、事件、
                                逐 launch profiler、CUDA graph、計數器）與 Tensor
  src/blas.rs                   cuBLAS（dlopen）GEMM，row-major 介面
  src/registry.rs               op 的 check / bench 介面
  src/overhead.rs               框架呼叫 vs 直接 cuLaunchKernel 的抽象成本實驗
  build.rs                      掃 kernels/{family}/{op}/mod.rs 產生 ops::*、OPS、HEADERS
  kernels/common/kestrel.cuh    共用 device 工具（bf16、warp/block reduce）
  kernels/{family}/{op}/        一個 op 一個目錄：*.cu + mod.rs（輸入/輸出/保存狀態、
                                wrapper、CPU 參考、check、bench）
crates/kestrel-engine/          共用訓練步：Model trait、參數（FP32 master + BF16 copy）、
                                AdamW/grad clip（裝置上）、LR schedule（對齊 HF）、資料、
                                YAML 子集設定、JSON 紀錄、MFU、張量 dump、故障注入
crates/kestrel-models/          模型，一個 YAML key 一個目錄 src/{key}/，build.rs 自動登錄
  src/tiny/                     微型 Llama 架構模型（端到端驗證與插件範例）
crates/kestrel-cli/             `kestrel` binary：train / init / op / overhead / data / smoke
configs/{model}/*.yaml          執行設定（extends 繼承、--set 覆寫）
src/kestrel/launch.py           Nest 共用入口：run TASK、wait、status、sources、tasks
src/kestrel/tasks/              Nest 任務，一個檔案一個（依檔名發現）：ops、train、overhead、
                                parity、hf
src/kestrel/remote.py           每個任務的遠端入口；runtime.py 在節點上建置並執行 kestrel
src/kestrel/reference/{key}.py  模型的 HF 對照實作（參數名與 Rust 相同）
src/kestrel/hf_trainer.py       HF Trainer 對照訓練（同權重、同批次、同優化器與排程）
src/kestrel/parity.py           數值對照準則（ΔW、第一步梯度、m、v、loss、grad norm）
experiments/{experiment}/       nest/<id>.json(.log)、runs/<id>/（run.json、steps.jsonl…）、
                                events.jsonl（回報事件）
docs/plugin.md                  模型、kernel、任務的插件方式與重跑指令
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

## 框架（00）

```bash
L="uv run --locked --no-default-groups --group dispatch python -m kestrel.launch"
$L tasks                                                        # 可用任務
$L run ops                                                      # 全部 kernel：NVRTC 編譯 + 數值檢查
$L run ops norm/rmsnorm --bench norm/rmsnorm:T=8192,D=4096      # 單一 op 檢查 + bench
$L run train --config configs/tiny/base.yaml                    # 訓練（紀錄、MFU）
$L run train --config configs/tiny/base.yaml --config configs/tiny/unfused.yaml --repeat 3
                                                                # 同節點交錯比較
$L run train --config configs/tiny/base.yaml --steps 30 --profile 21:30   # 逐 kernel 時間
$L run parity --config configs/tiny/base.yaml                   # 50 次更新 HF 對照（驗收）
$L run hf --config configs/tiny/base.yaml                       # 與 HF Trainer 比速度
$L run overhead                                                 # 框架 launch 抽象成本
```

- 每個任務都會在節點上從 Nest 送出的原始碼建置 `kestrel`（release，約 15 秒），kernel 以
  NVRTC 編譯並快取在帳號快取。
- 紀錄：`experiments/<experiment>/nest/<execution-id>.json`（+ `.log`），任務自己的紀錄在
  `experiments/<experiment>/runs/<execution-id>/`。`experiment` 來自設定檔。
- MFU = 100 × 每步有效模型 FLOPs ÷（步時 × GPU 數 × 989.5 TFLOP/s）。有效 FLOPs = 3 × 前向
  矩陣乘（含 causal attention 只算可見的 query-key 對），不含 padding、重算與優化器。步時從取
  batch 到參數更新完成（含讀回 loss 的同步）。
- 本機不需 GPU：`kestrel op compile` 用 NVRTC 編全部 kernel；`cargo test` 驗設定、排程、資料、
  檢查點格式。

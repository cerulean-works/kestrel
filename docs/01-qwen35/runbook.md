# 01 Qwen3.5：重跑手冊

所有 GPU 工作都經 Nest（`kestrel.launch`），在**已 commit 的樹**上送出；紀錄寫到
`experiments/01-qwen35/nest/<id>.json|log` 與 `experiments/01-qwen35/runs/<id>/`。每個帳號同時最多 2 個
active Run（七組共用）：`Admission limit reached` 時 launcher 每 60 s 自動重試，不是錯誤；連線中斷後用
`python -m kestrel.launch wait <id>` 接回。`nest auth status` 顯示 "Not signed in" 時需要使用者 `nest login`。

```bash
L="uv run --locked --no-default-groups --group dispatch python -m kestrel.launch"
```

## 0. 本機（不需 GPU）

```bash
export PATH=$HOME/.cargo/bin:$PATH
make setup && make setup-cuda            # 一次
cargo build && cargo test --workspace
cargo clippy --workspace --all-targets --locked -- -D warnings && cargo fmt --all --check
make kernels                             # NVRTC sm_90 編譯全部 kernel
uv run --locked ruff check src tests && uv run --locked ruff format --check src tests
# HF 參考（需要 torch + transformers：用主 checkout 的 venv）
PYTHONPATH=src /home/nathan/kestrel/.venv/bin/python -m pytest -q tests/test_reference_qwen35.py
```

`test_reference_qwen35.py` 在 CPU 上驗證：packed = 逐文件（sdpa < 1e-12；eager < 1e-6，HF eager 的 softmax
是 float32），stock HF 會跨文件洩漏，前面的文件不影響後面的 logits，以及 HF Trainer 路徑（Rust 名稱載入
權重、綁定頭、文件邊界 label、step-1 loss = 每份文件單獨計算的平均）。

## 1. Kernel check 與 bench

```bash
# 01 專屬 op（main）
$L run ops recurrent/gdn_gate norm/gated_rmsnorm activation/sigmoid_gate --experiment 01-qwen35 \
   --bench recurrent/gdn_gate --bench norm/gated_rmsnorm --bench activation/sigmoid_gate
# tensor-core GDN（branch 01-qwen35/integ 或 01-qwen35/gdn；var=0|1|2 = fp32|tf32|bf16）
B="recurrent/gdn:Hk=16,Hv=16"
$L run ops recurrent/gdn --experiment 01-qwen35 --bench $B,B=4,S=2048,var=0 \
   --bench $B,B=4,S=2048,var=1 --bench $B,B=4,S=2048,var=2 --bench $B,B=1,S=8192,var=1 --bench $B,docs=1,var=1
# 融合用的 kernel 變體（branch 01-qwen35/fuse）
$L run ops activation/sigmoid_gate norm/rmsnorm conv/short_conv --experiment 01-qwen35
```

## 2. 正確性：50 次有效更新對 HF Trainer

```bash
$L run parity --config configs/qwen35/base.yaml
# 候選（同一工作內與 rust_bf16 逐位比較 grad1 / w_final，並各自對 HF 評分）：
$L run parity --config configs/qwen35/base.yaml \
   --candidates configs/qwen35/base_fused.yaml,configs/qwen35/base_gdn_tf32.yaml
```

判準：每個張量 e(X) ≤ max(1.25·e(HF BF16), 1e-5)（ΔW、step-1 梯度、Adam m/v），加上每步 loss 與 grad norm；
負對照（`skip-update:25`、`drop-row:10`）必須失敗。結果在紀錄的 `summary.verdict`。

## 3. 整步 MFU（正式配置）

```bash
$L run train --config configs/qwen35/full.yaml --profile 36:40            # 基線
# A/B（同一工作內交錯，--repeat 2）
$L run train --config configs/qwen35/full.yaml --config configs/qwen35/full_fused.yaml \
   --config configs/qwen35/full_fused_gdn_tf32.yaml --config configs/qwen35/full_fused_gdn_bf16.yaml \
   --repeat 2 --profile 36:40
```

`runs/<id>/<config>-r<k>/run.json` 有 `step_ms_median`、`mfu_percent`、`peak_reserved_gib` 與 `profile`
（每 kernel 的 launches/ms，除以 profile 步數）。MFU = 每步 FLOPs ÷（步時 × 989.5 TFLOP/s）。

## 開關（`model_config`）

| 開關 | 預設 | 作用 |
| --- | --- | --- |
| `head_loss` | fused | `fused` / `chunked` 頭＋CE |
| `fuse_gdn_proj` | false | in_proj qkv\|z\|b\|a 一個 GEMM（N = 8224） |
| `fuse_attn_proj` | false | q\|k\|v 一個 GEMM |
| `fuse_gate_up` | false | gate\|up 一個 GEMM + 列式 SwiGLU |
| `fuse_dres_cast` | false | RMSNorm backward 直接輸出 BF16 dres |
| `conv_wide` | false | short_conv 每執行緒 8 通道 |
| `gdn_variant` | fp32 | `fp32`（00.5）、`tf32`、`bf16` tensor-core GDN |

融合與 tensor-core 開關在 `01-qwen35/fuse`、`01-qwen35/gdn`，整合在 `01-qwen35/integ`；通過 kernel check
與 50 步對照後才併入 main 並改變正式配置。

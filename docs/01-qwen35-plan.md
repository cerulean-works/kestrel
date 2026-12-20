# 01 Qwen3.5-2B：計畫與分工

起點：00.5 交付 `de832b1`（程式碼 = 整合 `a704672`）。分支 `01-qwen35/main`，worktree `/home/nathan/kestrel-01-qwen35`。
實驗紀錄 `experiments/01-qwen35/`，事件 ID `01-QW-NNNN`。

## 規格（HF `Qwen/Qwen3.5-2B` revision `15852e8c16360a2fea060d615a32b45270f8a8fc`，text_config）

| 項目 | 值 |
| --- | --- |
| D、V、層數 | 2048、248320、24（`layer_types` = 6 × [GDN, GDN, GDN, full]） |
| gated GQA | Hq 8、Hkv 2、d 256；`q_proj` 輸出 `[T, 8, 2·256]`，每頭前半 q、後半 gate；`o_proj(attn · sigmoid(gate))` |
| QK-Norm | per-head zero-centered RMSNorm `(1+w)`，eps 1e-6 |
| RoPE | 部分 0.25 → 前 64 維 rotate_half，θ = 1e7；純文字時 M-RoPE 三段位置相同 = 一般 RoPE |
| GDN | Hk = Hv = 16，dk = dv = 128，conv 6144 寬 4（SiLU，無 bias）；`g = −exp(A_log)·softplus(a + dt_bias)`，`beta = sigmoid(b)`；輸出 gated RMSNorm（`w`，ones init）× SiLU(z) |
| FFN | SwiGLU F = 6144 |
| Norm | zero-centered RMSNorm `(1+w)`（zeros init），eps 1e-6 |
| 頭 | 綁定 `model.embed_tokens.weight`；MTP（`mtp_num_hidden_layers: 1`）HF 不訓練（`_keys_to_ignore_on_load_unexpected = mtp.*`），不實作，列為缺口 |

## 配置

- **代表配置（50 步正確性）** `configs/qwen35/base.yaml`：第 0–3 層（3 GDN + 1 gated GQA），完整 V 與綁定頭，
  4 × 2048，packed 文件（eos、文件內位置、GDN／conv 狀態與注意力在文件邊界重置、標籤不跨文件）。
- **正式配置（MFU）** `configs/qwen35/full.yaml`：完整 24 層，單卡 H200，4 × 2048 packed（之後依實測調 micro-batch）。

每步 FLOPs（4 × 2048，24 層）：dense ≈ 2 · 8192 · 1.88 G = 30.8 TFLOP/前向，×3 ≈ 92 TFLOP；75% MFU ⇔ 整步 ≈ 125 ms。

## HF 對照的差異

HF `torch_chunk_gated_delta_rule` 與 `causal_conv1d_fn` 的 torch 路徑不讀 `cu_seqlens`，packed 時
GDN 狀態與卷積會跨文件。參考實作（`src/kestrel/reference/qwen35.py`）把每列依 `position_ids`
切成文件，逐文件跑原本的 HF GDN 層（= FLA `cu_seqlens` 語意）。注意力由 transformers 依 `position_ids`
偵測 packed 序列遮罩。

## 分工（sub-agent 各一個 worktree：`/home/nathan/kestrel-wt/01-<unit>`，分支 `01-qwen35/<unit>`）

| 單元 | 內容 | 目錄 |
| --- | --- | --- |
| orchestrator | 模型組裝、HF 參考、配置、50 步對照、整步 MFU 與 profile、整合、回報 | `crates/kestrel-models/src/qwen35/`、`src/kestrel/reference/qwen35.py`、`configs/qwen35/` |
| ops | 模型差異 op：GDN gate（g、beta）、gated RMSNorm（C147）、注意力輸出 sigmoid gate（C038） | `kernels/recurrent/gdn_gate/`、`kernels/norm/gated_rmsnorm/`、`kernels/activation/sigmoid_gate/` |
| gdn | GDN tensor-core（BF16／TF32）分塊前反向，qwen35 形狀；與 FP32 版並存 | `kernels/recurrent/gdn/`（新變體） |

整步 MFU 實測後依瓶頸再派（注意力 D=256 反向、投影融合、逐元素融合等）。

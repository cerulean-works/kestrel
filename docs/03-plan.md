# 03 Gemma 4 E2B：計畫與分工

起點：00.5 交付 `de832b1`（程式碼 = 整合 `a704672`）。整合分支 `03-gemma/main`
（worktree `/home/nathan/kestrel-03-gemma`）。實驗 `experiments/03-gemma/`，事件 ID `03-GM-NNNN`。

## 1. 模型（HF `Gemma4ForCausalLM`，transformers 5.27.1，config `google/gemma-4-E2B` text_config）

| 項目 | 值 |
| --- | --- |
| D / V / 層數 | 1536 / 262144 / 35（`layer_types`：每 5 層 4 sliding + 1 full，第 4、9、…、34 層為 full） |
| attention | 8Q / 1KV（MQA）；sliding `head_dim` 256、W=512；full `global_head_dim` 512；`scaling = 1.0`；無 bias |
| QK/V norm | q_norm、k_norm（`Gemma4RMSNorm`，權重 `w`，ones init，eps 1e-6）；v_norm 無權重 |
| RoPE | sliding：default θ=1e4，256 全轉；full：proportional θ=1e6，0.25 → 前 64 對非零（分母 512） |
| 共用 KV | `num_kv_shared_layers = 20`：第 15–34 層無 k/v/k_norm/v_norm，重用第 13 層（sliding）或第 14 層（full）的已 norm+rope K/V |
| MLP | GeGLU，`gelu_pytorch_tanh(gate)·up`；F = 6144，共用 KV 的層（15–34）加倍為 12288 |
| 層結構 | `h += post_attn_norm(attn(input_norm(h)))`；`h += post_ff_norm(mlp(pre_ff_norm(h)))`；PLE：`h += post_ple_norm(ple_proj(gelu(ple_gate(h)) · ple_i))`；`h *= layer_scalar`（buffer，恆 1） |
| PLE | `embed_tokens_per_layer` [262144, 35·256]·√256；`per_layer_model_projection` [35·256, 1536]·D^-0.5 → reshape → `per_layer_projection_norm`(256)；`ple = (proj + tok)·2^-0.5` |
| 嵌入 / 頭 | `embed_tokens`·√1536（F32）；綁定頭；最後 `norm`；logits softcap 30（tanh），再 CE |

## 2. 驗收配置

- **50 步對照（代表配置，`configs/gemma/slice.yaml`）**：7 層 = 原第 13–19 層的型別
  `[S, F, S, S, S, S, F]`，`num_kv_shared_layers = 5` → 第 0 層（原 13）存 sliding KV、第 1 層（原 14）
  存 full KV，第 2–6 層（原 15–19）重用並用 12288 寬 FFN。V、D、頭數、head dim、W、softcap、PLE 列數
  皆為原生；PLE 寬度 = 層數 × 256（HF 結構限制，記為縮模差異）。4 × 2048 獨立文件。HF FP32、
  HF BF16（+ 重跑校準）、Rust BF16 各 50 次有效更新，加兩個負對照。
- **另測**：packed 不等長文件（C154）、window S ∈ {511, 512, 513}（op 層已過，模型層補一次）。
- **正式配置（MFU，`configs/gemma/e2b.yaml`）**：完整 35 層，單卡 H200，BF16，4 × 2048 起步。
  估算：每 token 前向 4.78 GFLOP（矩陣 2.28B 參數，attention 4.6%），75% MFU 時 4×2048 一步 158 ms；
  AdamW 走過 4.63B 參數（PLE 表 2.35B）約 140 GB ≈ 30 ms，所以正式配置需要梯度累積來攤提 optimizer。

## 3. 分工（worktree `/home/nathan/kestrel-wt/03-<pkg>`，分支 `03-gemma/<pkg>`）

| 包 | 內容 | Notion 列 |
| --- | --- | --- |
| `model` | `crates/kestrel-models/src/gemma/`、`src/kestrel/reference/gemma.py`、`configs/gemma/*.yaml`、FLOPs、parity | C002 C003 C004 C006 C009 C039 C131 C140 C148 C150 C151 C154、C012 |
| `ple` | `activation/geglu`、`embedding/ple`（介面見 §4） | C010、C011 |
| `attn` | `attention/flash_mqa`：MQA（1 KV 頭 × 8 Q 頭）D=256 W=512 與 D=512 全因果的特化前／反向 | C007、C008、C151 |
| `engine` | `train.grad_accum`（對 HF `gradient_accumulation_steps`）、4.63B 參數下 optimizer 的量測與加速 | 整步列 |
| `perf`（整合後） | 依整步 profile：GEMM 形狀、融合（qkv、gate+up）、CUDA graph、optimizer、norm/殘差融合 | 整步列 |

GPU 規則：Nest 每人同時最多 2 個 Run，且多組共用。每個 Run 盡量合併多個 op／config；先本機
`cargo build`、`cargo test`、`kestrel op compile`，通過再送。送出前先 commit（Nest 依 commit 取原始碼）。

## 4. 固定介面（各包依此平行開發）

### `activation/geglu`（同 `activation/swiglu` 形式）

```rust
pub fn forward_into(gpu: &Gpu, g: &Tensor, u: &Tensor, h: &Tensor) -> Result<()>;   // h = gelu_tanh(g)·u，[T,F]，BF16 或 F32
pub fn forward(gpu: &Gpu, g: &Tensor, u: &Tensor) -> Result<Tensor>;
pub fn backward_into(gpu: &Gpu, g: &Tensor, u: &Tensor, dh: &Tensor, dg: &Tensor, du: &Tensor) -> Result<()>;
pub fn backward(gpu: &Gpu, g: &Tensor, u: &Tensor, dh: &Tensor) -> Result<(Tensor, Tensor)>;
// 打包版：gu = [T, 2F]（前 F 欄 gate、後 F 欄 up，一次 GEMM 產生）；dgu 同形狀（一次 dX GEMM）
pub fn forward_packed(gpu: &Gpu, gu: &Tensor, h: &Tensor) -> Result<()>;
pub fn backward_packed(gpu: &Gpu, gu: &Tensor, dh: &Tensor, dgu: &Tensor) -> Result<()>;
```

數值依 HF autocast：`a = bf16(gelu_tanh(f32(g)))`，`h = bf16(a·u)`；反向依 torch autograd：
`da = bf16(dh·u)`、`du = bf16(dh·a)`、`dg = bf16(gelu_tanh'(g)·da)`。

### `embedding/ple`

```rust
/// ple[T, L·P] F32 = (bf16(norm_P(bf16(proj·D^-0.5)))  +  table[id]·√P) · 2^-0.5
/// proj：per_layer_model_projection 的 GEMM 輸出 BF16 [T, L·P]；table：F32 master [V, L·P]；
/// w：per_layer_projection_norm 權重 F32 [P]；rstd 保存給反向（F32 [T·L]）。
pub fn combine_forward(gpu: &Gpu, ids: &Tensor, table: &Tensor, proj: &Tensor, w: &Tensor,
                       layers: usize, p: usize, d_model: usize, eps: f32) -> Result<(Tensor /*ple*/, Tensor /*rstd*/)>;
/// dple F32 [T, L·P] → dproj BF16 [T, L·P]（已乘 D^-0.5，直接進 GEMM 反向）；dw += ；
/// dtable += √P·2^-0.5·dple 依 token 排序散射（batch.tok_uniq / tok_offsets / tok_order / n_uniq，逐位元可重現）。
pub fn combine_backward(gpu: &Gpu, sorted: &SortedIds<'_>, table_grad: &Tensor, proj: &Tensor, w: &Tensor,
                        rstd: &Tensor, dple: &Tensor, dproj: &Tensor, dw: &Tensor,
                        layers: usize, p: usize, d_model: usize, eps: f32) -> Result<()>;
/// 第 i 層：m = bf16(f32(bf16(gelu_tanh(gate))) · ple[:, i, :])，gate BF16 [T,P] → m BF16 [T,P]（進 per_layer_projection GEMM）
pub fn gate_forward(gpu: &Gpu, gate: &Tensor, ple: &Tensor, layer: usize, layers: usize, p: usize, m: &Tensor) -> Result<()>;
/// dm BF16 [T,P] → dgate BF16 [T,P]；dple[:, i, :] += dm·f32(a)（F32）
pub fn gate_backward(gpu: &Gpu, gate: &Tensor, ple: &Tensor, layer: usize, layers: usize, p: usize,
                     dm: &Tensor, dgate: &Tensor, dple: &Tensor) -> Result<()>;
```

`SortedIds` 由 `embedding/ple` 定義（包 `uniq`、`offsets`、`order`、`n_uniq`，對應 `DeviceBatch` 欄位）。

### `attention/flash_mqa`

與 `attention/flash` 相同的 `Config`（`Heads`、`window`、`scale`）、`forward`／`forward_into`、
`backward`／`backward_into(Targets { dq, dk, dv, accumulate, dsinks: None })`、`Saved`；只支援
`hkv = 1`、`dh ∈ {256, 512}`、BF16。模型以 `model_config.attention: flash | flash_mqa` 選擇。

## 5. 回報

`experiments/03-gemma/events.jsonl`（`03-GM-NNNN`）→ Workflow 更新 Notion「整步表現」03 Gemma 列與
「元件進度」組別 03 Gemma 的 17 列。執行或排隊期間至少每 30 分鐘一次。

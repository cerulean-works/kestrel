# 03 Gemma：`activation/geglu` 與 `embedding/ple`

給 03 Gemma 4 E2B 模型接入用（Notion C010 GeGLU、C011 PLE）。兩個 op 目錄：
`crates/kestrel-cuda/kernels/activation/geglu/`、`crates/kestrel-cuda/kernels/embedding/ple/`，可單獨
`kestrel op check/bench`、`$L run ops`，介面依 `docs/03-plan.md` §4。

## 1. 數值依據（HF 原始碼與 torch 規則逐一核對）

參考為 HF Trainer `bf16=True`（CUDA autocast，FP32 參數）。`bf16(·)` 表示該處存成 BF16。

GeGLU（`Gemma4TextMLP`：`down_proj(act_fn(gate_proj(x)) * up_proj(x))`，`act_fn = GELUTanh` =
`F.gelu(·, approximate="tanh")`）：

```text
a  = bf16(gelu_tanh(f32(g)))          h  = bf16(f32(a)·f32(u))
da = bf16(f32(dh)·f32(u))             du = bf16(f32(dh)·f32(a))
dg = bf16(gelu_tanh'(f32(g))·f32(da))
```

裝置端 gelu 是 ATen `ActivationGeluKernel.cu` 的同一個運算式（`gelu_tanh.cuh`：同一個 `tanhf`、
同樣的 FMA 縮併，kBeta = `float(M_SQRT2·M_2_SQRTPI·0.5)`），反向重算 `a`，不多存張量。

PLE combine（`get_per_layer_inputs` + `project_per_layer_inputs`；T 個 token、L 層、P = 256、
W = L·P、D = 1536）：

```text
tok  = table[id]·16                      F32（embedding 不走 autocast；√256 = 16 精確）
s    = bf16(f32(proj)·f32(D^-0.5))       autocast linear → BF16；BF16 張量 × Python 純量 → BF16
r    = rsqrtf(mean(f32(s)²) + eps)       Gemma4RMSNorm 全 FP32（torch.pow(·,-0.5) 在 CUDA 走 rsqrt）
n    = bf16((f32(s)·r)·w)                .type_as → BF16
ple  = (f32(n) + tok)·f32(2^-0.5)        BF16 + F32 → F32，再 × 純量 → F32
```

反向（autograd）：`dn = bf16(dple·2^-0.5)`（加法反向轉回 n 的 dtype）；RMSNorm 反向 FP32 得 dx，
`.float()` 的反向轉 BF16，再乘純量 `dproj = bf16(f32(bf16(dx))·D^-0.5)`（兩次捨入）；
`dw += Σ_{t,l} dn·(x·r)`；`table_grad[id] += 16·Σ(dple·2^-0.5)`。
`nn.Embedding(padding_idx = pad_token_id = 0)`：**第 0 列不收梯度**（`SortedIds::padding_idx`）。

PLE gate（decoder layer 的 PLE 區塊，第 i 層）：

```text
a      = bf16(gelu_tanh(f32(gate)))     m = bf16(f32(a)·ple[:, i])     （BF16 × F32 → F32，再由
                                                                         per_layer_projection 的 autocast 轉 BF16）
da     = bf16(f32(dm)·ple[:, i])        dgate = bf16(gelu_tanh'(gate)·f32(da))
dple[:, i] += f32(dm)·f32(a)            （每個元素只來自一層：與 autograd 的切片累加逐位元相同）
```

## 2. API

```rust
use kestrel_cuda::ops::activation::geglu;
use kestrel_cuda::ops::embedding::ple::{self, SortedIds};

// GeGLU：分開的 g、u [T, F]，或一次 GEMM 的 gu [T, 2F]（前 F 欄 gate、後 F 欄 up；
// 權重疊成 [2F, D]，gate 列在前）。BF16 或 F32。
geglu::forward_into(gpu, &g, &u, &h)?;
geglu::backward_into(gpu, &g, &u, &dh, &dg, &du)?;        // dg、du 可就是 g、u
geglu::forward_packed(gpu, &gu, &h)?;                      // h [T, F]
geglu::backward_packed(gpu, &gu, &dh, &dgu)?;              // dgu [T, 2F]，可原地（dgu = gu）

// PLE combine：一次算全部 L 層
let (ple_all, rstd) = ple::combine_forward(gpu, &batch.tokens, &table, &proj, &w_norm, L, 256, 1536, 1e-6)?;
// 每層
ple::gate_forward(gpu, &gate_i, &ple_all, i, L, 256, &m_i)?;            // m_i → per_layer_projection GEMM
ple::gate_backward(gpu, &gate_i, &ple_all, i, L, 256, &dm_i, &dgate_i, &dple_all)?;   // dple_all 先歸零
// 反向
let sorted = SortedIds::new(&batch.tok_uniq, &batch.tok_offsets, &batch.tok_order, batch.n_uniq); // padding_idx = Some(0)
ple::combine_backward(gpu, &sorted, &table_grad, &proj, &w_norm, &rstd, &dple_all, &dproj, &dw_norm, L, 256, 1536, 1e-6)?;
// dproj [T, W] BF16 已乘 D^-0.5，直接進 per_layer_model_projection 的反向 GEMM；dw、table_grad 為 +=
```

| op | 輸入 | 輸出 | 反向保存 |
| --- | --- | --- | --- |
| `geglu` | g、u BF16/F32 [T,F]（或 gu [T,2F]） | h [T,F] | g、u（或 gu） |
| `ple::combine` | ids I32 [T]、table F32 [V,W]、proj BF16 [T,W]、w F32 [P] | ple F32 [T,W]、rstd F32 [T·L] | proj、rstd |
| `ple::gate` | gate BF16 [T,P]、ple F32 [T,W]、層號 | m BF16 [T,P] | gate（ple 已存） |

額外函式：`combine_forward_into`（重用 buffer）、`combine_backward_rows`（只算 dproj、dw）、
`scatter_table_grad`（只散射 table 梯度）。限制：P ∈ {128, 256, 512}；`ids` 超出 [0, V) 時 table 項
為 0，且不可出現在 `SortedIds`（`TokenGroups` 會丟掉）。

## 3. 檢查

（待 H200 結果）

## 4. 效能

（待 H200 結果）

# 00.5 共用元件 E：遞迴狀態（C013 Gated DeltaNet、C020 線性注意力、C035 短卷積、C154 狀態重置）

兩個 op，模型組直接呼叫，不寫 CUDA：

| op | 項目 | hosts | 目錄 |
| --- | --- | --- | --- |
| `recurrent/gdn` | C013 Gated DeltaNet、C020 線性注意力（同一個 kernel，`Rule::delta` 切換）、C154 | qwen35、qwen4 | `crates/kestrel-cuda/kernels/recurrent/gdn/` |
| `conv/short_conv` | C035 短卷積、C154 | qwen35、qwen4、nemotron | `crates/kestrel-cuda/kernels/conv/short_conv/` |

模型特有的部分留給模型組：`g = -exp(A_log) * softplus(a + dt_bias)`、`beta = sigmoid(b)`（逐元素，
F32），Qwen3.5/Qwen4 的輸出 gate（gated RMSNorm + SiLU(z)，C147），以及 Nemotron 的 Mamba-2 SSD
（C033/C034）。

## `recurrent/gdn`

數學與 HF `torch_recurrent_gated_delta_rule` / `torch_chunk_gated_delta_rule`
（`use_qk_l2norm_in_kernel=True`）相同。每個 value head `h` 用 key head `h / (Hv/Hk)`（HF 的
`repeat_interleave`），狀態 `S` 為 FP32 `[128, 128]`，每份文件開頭歸零：

```
q^ = q / sqrt(sum q^2 + 1e-6) * 128^-0.5,   k^ = k / sqrt(sum k^2 + 1e-6)
S_t = e^{g_t} S_{t-1} + k^_t * beta_t (v_t - e^{g_t} S_{t-1}^T k^_t)^T     (delta，C013)
S_t = e^{g_t} S_{t-1} + beta_t k^_t v_t^T                                  (線性注意力，C020)
o_t = S_t^T q^_t
```

C020 是同一個 op 關掉 delta（`Rule { delta: false, .. }`）：分塊公式中 `A = 0`、`W = 0`，共用全部
狀態機制與 kernel；`beta = 1` 即一般的 decayed linear attention。

### 張量格式

| | 張量 | 形狀 | dtype |
| --- | --- | --- | --- |
| in | `qkv`：HF 卷積後的 `mixed_qkv`，列 = `[q (Hk*128) \| k (Hk*128) \| v (Hv*128)]` | `[B*S, 2*Hk*128 + Hv*128]` | BF16 或 F32 |
| in | `g`（log decay，≤ 0） | `[B*S, Hv]` | F32 |
| in | `beta` | `[B*S, Hv]` | F32 |
| in | `Docs { s, doc_start }`（引擎 batch 的 `doc_start`；`None` = 每列一份文件） | `[B*S]` | I32 |
| out | `o`（gate 前的 core attention 輸出） | `[B*S, Hv*128]` | BF16 或 F32 |
| out | 最終狀態（選用） | `[B, Hv, 128, 128]` | F32 |
| bwd in | `d_o` | `[B*S, Hv*128]` | BF16 或 F32 |
| bwd out | `dqkv`（覆寫所有欄）、`dg`、`dbeta` | 同 `qkv`；`[B*S, Hv]` F32 | |

**保存狀態：無。** backward 只需要 forward 的輸入（`qkv`、`g`、`beta`、`doc_start`），自行重算
分塊矩陣與每塊起點的狀態（FLA 也這麼做）。暫存在一次 backward 內配置、用完歸還 pool。

### 演算法

- 塊長 C = 64（YAML：塊長由實作決定）。每列切成固定的 64-token 塊；文件在塊內開始時，從那裡起
  是新的「段」。token 只與同段互動；只有塊內第一段、且其文件在塊前就開始時（carry）讀入前一塊狀態。
  段內累積 log decay `gc` 從段首重算，所有 `exp` 的指數都 ≤ 0。這讓每份文件的計算只依賴自己的
  token：替換前一份文件，後面文件的輸出與梯度逐位元不變（check 驗證）。
- 前向：`prep`（l2norm、轉 head-major F32、段碼與 `gc`）→ cuBLAS 批次 FP32 GEMM（`KK^T`、`QK^T`）→
  `tri_fwd`（遮罩與 decay、`T = (I + A)^-1` 前代）→ GEMM（`U = T diag(beta) V`、
  `W = T diag(beta c e^gc) K`）→ `scan_fwd`（每 head 每 32 個 value 欄一個 block，依序走塊：
  `Vn = U - W S`、`O = Qd S + P Vn`、`S = a S + Kd^T Vn`）。
- 反向：重算上面各步並存每塊起點狀態與 `Vn` → `scan_bwd`（反向走塊：`dVn = P^T dO + Kd dS'`、
  `dS = a dS' + Qd^T dO - W^T dVn`）→ 11 個批次 GEMM → `tri_bwd`（經 `T`、`A`、`P` 回傳到 `beta`、
  `gc`）→ `chunk_final`（`dq^`、`dk^`、`dv`、段內反向累加得 `dg`）→ `qk_final`（同組 value head 加總、
  經 scale 與 l2norm 回傳）。
- 另有逐 token 的前向 kernel `forward_recurrent`（每 warp 32 個 value 欄、狀態在暫存器），作為參考
  與 fallback；check 驗證分塊 = 逐 token。
- 全程 FP32（HF fallback 也是 FP32；cuBLAS 關 TF32）。
- 推導先以 host 端 f64 鏡像（`chunk_sim.rs`，測試專用，塊長 4）對逐 token 參考驗證，再寫 CUDA。

### 模型接線（qwen35 / qwen4）

```rust
use kestrel_cuda::ops::conv::short_conv::{self, Act, Cols, Docs};
use kestrel_cuda::ops::recurrent::gdn::{self, Dims, Rule};

let docs = Docs { s: batch_s, doc_start: Some(&batch.doc_start) };
// in_proj_qkv: hidden [T, 2048] -> mixed [T, conv_dim] BF16（模型的 GEMM）
// conv1d.weight [conv_dim, 1, 4] 以 [conv_dim, 4] F32 登記（Qwen 無 bias）
short_conv::forward(gpu, Cols::all(&mixed), &conv_w, None, Act::Silu, docs, &qkv)?;     // qkv [T, conv_dim] BF16
// g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b)：模型的逐元素 kernel，F32 [T, Hv]
let dims = Dims { b, s, hk: 16, hv: 32, dk: 128, dv: 128 };   // qwen35: hv = 16
gdn::forward(gpu, &dims, &Rule::qwen(), &qkv, &g, &beta, docs, &core, None)?;             // core [T, Hv*128] BF16
// gated RMSNorm(core, z)（C147，模型）→ out_proj

// backward
gdn::backward(gpu, &dims, &Rule::qwen(), &qkv, &g, &beta, docs, &d_core, &d_qkv, &dg, &dbeta)?;
short_conv::backward(gpu, &d_qkv, Cols::all(&mixed), &conv_w, None, Act::Silu, docs,
                     Cols::all(&d_mixed), false, &d_conv_w, None, true)?;               // dw 累加
// dg、dbeta → d(A_log)、d(dt_bias)、d(a)、d(b)：模型的逐元素 kernel
```

保存 `mixed`（卷積前）與 `qkv`（卷積後；也可在 backward 用 `short_conv::forward` 重算，約 0.1 ms）。
C020 線性注意力：`Rule { delta: false, ..Rule::qwen() }`，其餘相同。

### 模型接線（nemotron 的 Mamba-2 卷積）

`in_proj` 輸出 `[T, 8192 + 10240 + 128]` 中 `xBC` 是欄 8192..18432（conv_dim = 128·64 + 2·8·128 =
10240，有 bias，SiLU）。`Cols` 直接讀這段，不用複製：

```rust
short_conv::forward(gpu, Cols { t: &proj, col: 8192 }, &conv_w, Some(&conv_b), Act::Silu, docs, &xbc)?;
short_conv::backward(gpu, &d_xbc, Cols { t: &proj, col: 8192 }, &conv_w, Some(&conv_b), Act::Silu, docs,
                     Cols { t: &d_proj, col: 8192 }, false, &d_conv_w, Some(&d_conv_b), true)?;
```

## `conv/short_conv`

`y[t,c] = act(bias[c] + sum_k w[c,k] x[t-3+k, c])`，文件開始前的輸入當作 0（HF `causal_conv1d_fn`
＋文件重置）。`x`、`dx` 可為 `[T, ld]` 矩陣的欄區段（`Cols`）；`y`、`dy` 為 `[T, C]`。`w` `[C, W]` F32
（`W ≤ 4`）、`bias` `[C]` F32 選用。反向重算 pre-activation，不保存狀態；`dw`、`db` 以固定順序歸約
（可重現）。C、ld、欄位移都是 4 的倍數時走向量化路徑（每 thread 4 個 channel、滑動視窗，x 約讀一次），
否則走逐 channel 路徑；check 兩條都驗。

## 驗證（`kestrel op check recurrent/gdn conv/short_conv`，H200）

RESULTS

## 重跑

```bash
L="uv run --locked --no-default-groups --group dispatch python -m kestrel.launch"
git checkout <commit>
$L run ops recurrent/gdn conv/short_conv --experiment 00.5-common             # 全部 check
$L run ops recurrent/gdn --no-check --experiment 00.5-common \
   --bench recurrent/gdn:B=4,S=2048,Hk=16,Hv=32 --bench recurrent/gdn:B=1,S=8192,Hk=16,Hv=32 \
   --bench recurrent/gdn:docs=1,Hk=16,Hv=32,rec=1                             # qwen4；qwen35 用 Hv=16
$L run ops conv/short_conv --no-check --experiment 00.5-common \
   --bench conv/short_conv:B=4,S=2048,C=8192 \
   --bench conv/short_conv:B=1,S=8192,C=10240,bias=1,ld=18560,col=8192       # nemotron
```

本機（無 GPU）：`cargo test -p kestrel-cuda recurrent conv`（CPU 參考的有限差分、HF 數值、
分塊鏡像 = 逐 token）、`make kernels`（NVRTC 編譯）。HF 數值由
`crates/kestrel-cuda/kernels/recurrent/gdn/hf_values.py` 產生（需 torch + transformers）。

bench 參數：`recurrent/gdn:B=,S=,Hk=,Hv=,delta=0|1,docs=1(YAML packed),rec=1(逐 token 前向),prof=0|1`；
`conv/short_conv:B=,S=,C=,bias=,ld=,col=,packed=1`。GDN bench 附每個 kernel 的時間（`profile ...` 列）。

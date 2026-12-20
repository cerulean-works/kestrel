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

最新：Nest `1081c20bd3304178b6cbd9b149bc1331`（commit 527b050），H200 SXM，`ok=true`。
`recurrent/gdn` 20/20 項 check 通過，`conv/short_conv` 12/12 項 check 通過。紀錄在
`experiments/00.5-common/nest/1081c20bd3304178b6cbd9b149bc1331.json`。歷次執行：65816aaa（19/19 + 9/9）、
ae5c8c71（20/20 + 12/12）、e8747550（20/20 + 12/12）、e73fcb46（20/20），全部通過。

### `recurrent/gdn`（C013、C020、C154）

| case | 比對 | 觀測最大絕對誤差 |
| --- | --- | --- |
| qwen35 Hk=Hv=16、qwen4 Hk=16 Hv=32；delta 與 linear；輸出 F32 與 BF16；docs `[1,70,79\|150]`（B=2）（8 項） | o、最終狀態、dq、dk、dv、dg、dbeta 對 CPU f64（HF 公式、原生 head 數） | F32：o ≤ 5e-8、梯度 ≤ 6e-8（max\|ref\| 約 0.02）；BF16 輸出：o、dq、dk ≤ 1.1e-4 |
| 塊邊界：S = 63、64、65；docs `[1,63,2,65,69\|130,67,3]`（文件跨塊、短的首尾文件、未填滿的末塊）delta 與 linear（5 項） | 同上 | ≤ 7e-8 |
| 原生 head、docs `[1,500,499\|1000]`（4 項） | 分塊 kernel = 逐 token GPU kernel | o ≤ 7e-8、狀態 ≤ 1.4e-7 |
| YAML packed（21 份文件，T = 8192，Hk=1 Hv=2） | 對 CPU f64 | o 3.4e-8、dg 1.9e-7 |
| YAML packed：每份文件單獨跑 = packed | o、dq、dk、dv、dg、dbeta | ≤ 2.5e-7（不同塊對齊下的 FP32 捨入） |
| YAML packed：替換前面的文件 | 後面文件的 o、dqkv、dg、dbeta | 0，逐位元相同 |

容差（`check.rs`）：F32 是 `2e-5·max|ref| + 1e-3·|ref|`；BF16 輸出是 `1e-3·max + 8e-3·|ref|`（BF16
捨入）；dg 是 `1e-4·max + 1e-2·|ref|`，因為 dg 是段內反向累加。觀測誤差比容差小一個數量級以上。

### `conv/short_conv`（C035、C154）

| case | 觀測最大絕對誤差 |
| --- | --- |
| qwen35 C=6144、qwen4 C=8192、nemotron C=10240（有 bias，`x` 是 ld 18560 的欄 8192 起），docs `[1,70,86,3\|160]`；各跑 F32 向量化、BF16 向量化、F32 逐 channel 三種（9 項），對 CPU f64 比 y、dx、dw、db | F32：y 4.8e-7、dx 1.8e-7、dw 7.6e-6；BF16：y 7.8e-3、dx 3.9e-3（BF16 半 ulp） |
| YAML packed C=256 對 CPU | y 4.8e-7、dw 3.4e-5 |
| 每份文件單獨跑 = packed | y、dx 0（逐位元）；dw、db 為加總順序差異 |
| 替換前面的文件 | 後面文件的 y、dx 逐位元相同 |

### Bench（BF16 I/O，`--iters 20` 的中位數）

GDN，前向與反向（反向含整段重算）：

| host | 配置 | fwd | bwd | fwd+bwd |
| --- | --- | --- | --- | --- |
| qwen35 Hk=Hv=16 | scan 8×1024 | 1.32 ms | 3.50 ms | 4.82 ms |
| qwen35 | base 4×2048 | 1.32 ms | 3.50 ms | 4.82 ms |
| qwen35 | long 1×8192 | 2.50 ms | 5.48 ms | 7.98 ms |
| qwen4 Hk=16 Hv=32 | scan 8×1024 | 2.52 ms | 6.62 ms | 9.14 ms |
| qwen4 | base 4×2048 | 2.53 ms | 6.62 ms | 9.15 ms |
| qwen4 | long 1×8192 | 2.94 ms | 7.48 ms | 10.42 ms |
| qwen4 | long，YAML packed（21 份文件） | 2.94 ms | 7.48 ms | 10.42 ms |
| qwen4 | base，linear（C020） | 2.47 ms | 6.35 ms | 8.82 ms |
| qwen4 | 逐 token 前向，long packed | 14.8 ms | – | – |

packed 與 unpacked 一樣快。第一版（65816aaa）的 qwen4 base 是 4.76 / 10.82 ms，現在 fwd 快 1.9 倍、
bwd 快 1.6 倍。以下改進都依實測 profile 決定：

1. scan 改成暫存器分塊（4×2、8×2）。
2. 以 cp.async 雙緩衝讀入。
3. P^T dO 改用批次 GEMM，scan 的共享記憶體縮到能讓兩個 block 共用一個 SM。
4. 下一塊的資料提前一個階段讀進暫存器。
5. tri_fwd 改成每 thread 一欄、整欄放在暫存器做前代。
6. tri_bwd 的矩陣乘法改用 4×4 分塊。

目前 profile（qwen4 base，fwd+bwd 共 9.2 ms）：

| 部分 | 時間 | 佔比 |
| --- | --- | --- |
| FP32 批次 GEMM（15 個） | 3.25 ms | 35% |
| scan（fwd 輸出 1.58 ms、bwd 1.43 ms、bwd 重算 0.98 ms） | 4.0 ms | 43% |
| tri_bwd、tri_fwd | 0.52 / 0.39 ms | |
| chunk_final | 0.42 ms | 接近 HBM 頻寬 |

下一步的瓶頸是 FP32 GEMM 與 scan，可走的方向見下面的缺口。

conv（三種 B×S 的時間相同，所以只列一次）：

| host | fwd | bwd |
| --- | --- | --- |
| qwen35 C=6144 | 125 µs（1.6 TB/s） | 265 µs |
| qwen4 C=8192 | 147 µs（1.8 TB/s） | 344 µs |
| nemotron C=10240，有 bias，ld 18560 | 185 µs（1.8 TB/s） | 485 µs |

bwd 會重讀 x 並寫出 dx，以及 dw、db 的部分和。

### 缺口與限制（未驗證或不支援，明示）

- 不支援初始狀態的輸入與梯度：每份文件都從 0 開始，這是預訓練的需求。最終狀態可以輸出，但沒有梯度。
- 只支援 dk = dv = 128（兩個 host 都是），Hv 必須是 Hk 的倍數，conv 只支援 W ≤ 4。
- GEMM 全程 FP32、不開 TF32，以對齊 HF 的 FP32 參考。改用 BF16 或 TF32 tensor core（FLA 的做法）
  可以再快不少，但要另外驗證精度，留給整合時依 MFU 需求決定。
- long 配置（B=1）的 GDN scan 只有 Hv·4 個 block：qwen35 是 64 個、qwen4 是 128 個，填不滿 132 個 SM。
  要再快，得把 value 欄切得更細，或把狀態沿 dk 方向切分。
- 反向的暫存記憶體：qwen4 base 每次呼叫約 3 GB FP32，用完即還給 pool。不保存前向狀態。
- 輸出 gate（C147）、g 與 beta 的公式、Mamba-2 SSD（C033/C034）都不在本組，由模型組或其他組負責。
- 端到端的梯度（經過 gate、in_proj 等）要由模型組接上後驗證。本組只驗證 op 本身的輸出與梯度。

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

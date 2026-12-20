# 00.5 共用元件 C：dense_and_norm（C004 RMSNorm、C002 QK-Norm、C005 SwiGLU）

給 01–07 模型組接入用。三個 op 目錄：`norm/rmsnorm`（擴充）、`norm/qk_norm`（新）、
`activation/swiglu`（擴充）。00 的既有介面（`rmsnorm::forward_into/forward/backward`、
`add_rmsnorm::forward_into`、`swiglu::forward/backward`）不變，`tiny` 照用。

## 1. 每個模型傳什麼（HF 原始碼逐一核對）

`NormSpec { eps, offset, cast }`，`offset` 加在存的權重上（0 = `w`，1 = `(1 + w)`），`cast` 是 BF16
捨入相對於乘權重的位置。預設值都在 `kestrel_cuda::ops::norm::rmsnorm::NormSpec::*`。

| 模型（HF 類別） | preset | 權重 | eps | cast | 備註 |
| --- | --- | --- | --- | --- | --- |
| gemma（`Gemma4RMSNorm`） | `GEMMA4` | `w`（ones init；Gemma 4 已不是 1+w） | 1e-6 | `AfterWeight`：FP32 算完乘 w 再轉 | q_norm/k_norm 每頭 256/512；v_norm `with_scale=False` → `w = None`；pre/post（sandwich）norm、PLE norm 256 |
| qwen35（`Qwen3_5RMSNorm`，`RMSNormZeroCentered`） | `QWEN35` | `(1 + w)`（zeros init） | 1e-6 | `AfterWeight` | q 在 q_proj 輸出 `[T, H, 2·Dh]` 每頭 `q | gate` 的前半（`qk_norm::qwen35_q_view`） |
| qwen4（`Qwen4TextRMSNorm`） | `QWEN4` | `(1 + w)` | 1e-6 | `AfterWeight` | `hc_norm(group_size=D)`：`Groups{heads: R, group: D}` + `Weight::Full([R·D])` |
| deepseek（`DeepseekV4RMSNorm`，FP32 權重） | `DEEPSEEK_V4` | `w` | 1e-6 | `AfterWeight` | q_a_norm 1280、kv_norm 512 為 BF16 輸入 |
| deepseek（`DeepseekV4UnweightedRMSNorm`） | `DEEPSEEK_V4_UNWEIGHTED` | 無 | 1e-6 | `RstdToInput`：rstd 先轉成輸入 dtype | q_b_norm 每頭 512（BF16）；mHC input norm 4×5120 FP32（`big` kernel） |
| maverick（`Llama4TextRMSNorm`） | `LLAMA4` | `w` | 1e-5 | `BeforeWeight`：x̂ 先轉 BF16 再乘 w | 128E 不用 qk_norm |
| huginn（`RMSNorm`，`RMSNorm_llama`） | `HUGINN` | `w` | 1e-6 | `BeforeWeight` | sandwich `norm_2/norm_4` 的輸出就是殘差流（可輸出 F32） |
| nemotron（`NemotronHRMSNorm`，非 C004 host） | `NEMOTRON_H` | `w` | 1e-5 | `AfterWeight` | |

本機單元測試 `cpu_reference_matches_hf_modules` 證明：每個 preset 的 CPU 參考與 HF 模組 BF16 輸出
逐位元相同（12 個有權重例共 53,920 元素中 1 個差 1 ulp；2 個無權重例皆 ≤ 1 ulp），換成另一種 cast order
則約 25% 元素不同，換 offset 則過半不同；
FP32 autograd 的 dx、dw 吻合。

SwiGLU 版面：Huginn `GatedMLP.fc(x).chunk(2, -1)`、Llama 4 experts `gate_up_proj` → `chunk(2, -1)`
都是 **前半 gate、後半 up**（halves），不是交錯；Qwen3.5 與 Llama 4 dense/shared MLP 是分開的
`gate_proj`/`up_proj`（可把兩個權重疊成 `[2F, D]`，gate 在前，一次 GEMM 寫出 halves 版面）。

## 2. API

```rust
use kestrel_cuda::ops::norm::rmsnorm::{self, NormSpec, Groups, Strided, Weight};
use kestrel_cuda::ops::norm::qk_norm;
use kestrel_cuda::ops::activation::swiglu;

// RMSNorm：x F32|BF16 [T, D]、w F32 [D] 或 None、y F32|BF16、rstd F32 [T]
rmsnorm::forward_ex(gpu, &x, Some(&w), &NormSpec::QWEN35, &y, &rstd)?;
rmsnorm::backward_ex(gpu, &dy, &x, Some(&w), &NormSpec::QWEN35, &rstd, &dx, /*acc dx*/ true, Some(&dw), /*acc dw*/ true)?;
// 融合殘差加：h_out = h + r（h_out 可為 h）、y = norm(h_out)；與 residual_add + forward_ex 逐位元相同
rmsnorm::add_forward_ex(gpu, &h, &r, &h, Some(&w), &NormSpec::HUGINN, &y, &rstd)?;
// 一般形式：分組（每頭）、strided view、全寬權重
rmsnorm::forward_general(gpu, Groups { rows: t, heads: 4, group: 2048 }, &NormSpec::QWEN4,
    Strided::dense(&x, g), Weight::Full(&w_hc), Strided::dense(&y, g), &rstd, None)?;

// QK-Norm：q 直接從 qwen35 的 q|gate 投影輸出讀，dq 寫回同一個 buffer 的 q 半邊
qk_norm::forward(gpu, t, 8, 256, &NormSpec::QWEN35, qk_norm::qwen35_q_view(&qg, 8, 256), Some(&wq),
    qk_norm::dense(&q, t, 8, 256), &rstd_q)?;
qk_norm::backward(gpu, t, 8, 256, &NormSpec::QWEN35, qk_norm::dense(&dq, t, 8, 256),
    qk_norm::qwen35_q_view(&qg, 8, 256), Some(&wq), &rstd_q, qk_norm::qwen35_q_view(&dqg, 8, 256),
    false, Some(&dwq), true)?;
// gemma v_norm（無權重）
qk_norm::forward(gpu, t, 1, 256, &NormSpec::GEMMA4, qk_norm::dense(&v, t, 1, 256), None, qk_norm::dense(&vn, t, 1, 256), &rstd_v)?;

// SwiGLU：一次 gate_up GEMM 輸出 [T, 2F]（halves）
let h = swiglu::fused_forward(gpu, &gu)?;                 // [T, F]
swiglu::fused_backward_into(gpu, &gu, &dh, &gu)?;         // dgu 可原地覆寫 gu
// 任意 row view（分開的 g、u 或其他 stride）
swiglu::forward_rows(gpu, t, f, swiglu::Rows::dense(&g, f), swiglu::Rows::dense(&u, f), swiglu::Rows::dense(&h, f))?;
```

格式與限制：
- 權重一律 F32（引擎的 master）；`dw` F32，可累加；`dx` F32 或 BF16，可累加，可為 strided view。
- `rstd` `[rows·heads]` F32 是唯一要存的狀態（加上 `x`）。
- `G % 4 == 0`、view 的 offset 與 stride 為 4 的倍數（向量化存取）；SwiGLU 要 `F % 8 == 0`。
- kernel：`G ≤ 512` 每 warp 一組（QK-norm、kv_norm）、`G ≤ 8192` 每 block 一列（暫存器快取）、
  更大（mHC 20480）走不快取的 `big` kernel。`dw` 以每 block 部分和 + 固定順序 colsum 歸約，結果可重現。
- `BeforeWeight` 的 `dw` 用 BF16 捨入後的 x̂（與 HF BF16 一致）；`dx` 不受 cast 影響。

## 3. 驗證（`check`，H200）

`$L run ops norm/rmsnorm norm/qk_norm activation/swiglu norm/add_rmsnorm elementwise/residual_add`
（紀錄在 `experiments/00.5-common/nest/`）：

| Nest execution | commit | checks |
| --- | --- | --- |
| `a0f1e4ccba134b8f80382e13da9c56ea` | 67738cf | 76/79：3 個 `BeforeWeight` 例（maverick、huginn）的 CPU 參考在 BF16 捨入邊界翻位（f64 x̂ 與 kernel 的 f32 x̂ 差 1 ulp），參考改用 kernel 的 rstd（rstd 另以 2e-6 驗證）後修正 |
| `eaec581275bf4dd0ae44af75de23b977` | 5c3f7d9 | **79/79**：rmsnorm 42、qk_norm 19、swiglu 13、add_rmsnorm 3、residual_add 2 |
| `5316a0c586384a849b3a5112b902fc54` | 679e189 | **79/79** |
| `32fa4d7777304d7da634a0c1624870fa` | 405772f | **79/79** |
| `69c268222da64796851e2afc04bde71a` | 3224c77（最終 kernel） | **79/79**：rmsnorm 42、qk_norm 19、swiglu 13、add_rmsnorm 3、residual_add 2 |

每個 host 模型的項目（CPU f64 參考依 HF 公式寫，含該模型的 BF16 捨入；dx、dw 都以「累加到非零
buffer」驗 `+=` 路徑）：

| 項目 | host | check 內容 |
| --- | --- | --- |
| C004 RMSNorm | gemma | D=1536 pre-norm（F32→BF16）、post-norm（BF16→BF16，dx BF16）、PLE norm D=256、final norm F32 輸出；300/130 列；HF golden y 逐位元 3072/3072 |
| | qwen35 | D=2048 `(1+w)`；BF16 輸入 F32 dx（T=128）；融合殘差加逐位元；dγ 有限差分；HF golden 4096/4096 |
| | qwen4 | D=2048 `(1+w)`；`hc_norm` R=4×2048 全寬權重；dγ 有限差分；HF golden（含 hc_norm 8192/8192） |
| | deepseek | D=5120、q_a_norm 1280、kv_norm 512（BF16）、mHC input norm 20480 無權重 F32；HF golden |
| | maverick | D=5120 eps 1e-5 `BeforeWeight`（F32 與 BF16 輸入）；融合殘差加 F32 輸出逐位元；HF golden 5120/5120 |
| | huginn | D=5280 `BeforeWeight`；sandwich F32 輸出；融合殘差加逐位元；HF golden 5280/5280 |
| C002 QK-Norm | gemma | local q [8×256]、k [1×256]、v_norm 無權重；global q [8×512]、k、v（dx 累加）；HF golden（q 256/512、v） |
| | qwen35 | q 從 q|gate 投影輸出讀（per head 2·Dh）、dq 寫回且 gate 梯度與輸入不變；dq 累加；k [2×256]；dense q；HF golden |
| | 額外 | qwen4 q|gate [16×256]、index q 128；deepseek q_b_norm [64×512] rstd 先轉 BF16；head 96 |
| C005 SwiGLU | qwen35、maverick、huginn | F = 6144、8192、16384、17920，BF16（67 列）與 F32（16 列）：halves 版面對 CPU f64；與 00 kernel（分開 g、u）h/dg/du **逐位元相同**；分開 view 逐位元；原地反向逐位元；HF golden（Huginn chunk、Llama 4 experts chunk、Qwen3.5 分開）h ≤ HF 的雙重捨入、dgu 對 FP32 autograd |

容差（BF16 理由）：BF16 輸出 rtol 8e-3（一次 BF16 捨入 ≤ 2^-8 相對誤差，加 FP32 運算）；F32 輸出 rtol 4e-6；
dx F32 atol 2e-5 + rtol 1e-4（`mean(g·x̂)` 的 G 項 FP32 歸約，項大小約 1）、BF16 dx rtol 8e-3；
dw atol 2e-7·n（n 項 FP32 部分和最壞情況）+ rtol 1e-4；rstd rtol 2e-6；融合／版面比較 0（逐位元）。

## 4. Benchmark（H200 SXM，BF16，30 次中位數；百分比對 4.8 TB/s）

RMSNorm、QK-Norm：Nest `69c268222da64796851e2afc04bde71a`（commit 3224c77，最終 kernel）。SwiGLU：Nest
`5316a0c586384a849b3a5112b902fc54`（commit 679e189；之後 SwiGLU 程式未改）。位元組只算一次必要讀寫（RMSNorm
前向 x + y，反向 x + dy + dx；QK-Norm 2/3 × BF16；SwiGLU 3/5 × BF16）。「00」是 00 組 kernel 在同形狀的時間。

| T | D | x→y | ex forward µs | ex backward µs | 00 forward µs | 00 backward µs |
|---|---|---|---|---|---|---|
| 128 | 1536 | f32→bf16 | 6.4 (0.18 TB/s, 4%) | 9.2 (0.21 TB/s, 4%) | 6.9 (0.17 TB/s, 4%) | 14.0 (0.14 TB/s, 3%) |
| 128 | 2048 | f32→bf16 | 6.5 (0.24 TB/s, 5%) | 9.4 (0.28 TB/s, 6%) | 7.0 (0.22 TB/s, 5%) | 15.4 (0.17 TB/s, 4%) |
| 128 | 4096 | f32→bf16 | 7.0 (0.45 TB/s, 9%) | 10.7 (0.49 TB/s, 10%) | 7.3 (0.43 TB/s, 9%) | 21.0 (0.25 TB/s, 5%) |
| 128 | 5120 | f32→bf16 | 7.5 (0.53 TB/s, 11%) | 11.0 (0.60 TB/s, 12%) | 7.6 (0.52 TB/s, 11%) | 22.7 (0.29 TB/s, 6%) |
| 128 | 5280 | f32→bf16 | 7.5 (0.54 TB/s, 11%) | 11.1 (0.61 TB/s, 13%) | 7.9 (0.52 TB/s, 11%) | 23.8 (0.28 TB/s, 6%) |
| 2048 | 1536 | f32→bf16 | 10.7 (1.77 TB/s, 37%) | 19.3 (1.63 TB/s, 34%) | 12.8 (1.47 TB/s, 31%) | 74.3 (0.42 TB/s, 9%) |
| 2048 | 2048 | f32→bf16 | 12.2 (2.06 TB/s, 43%) | 22.5 (1.86 TB/s, 39%) | 15.0 (1.68 TB/s, 35%) | 94.9 (0.44 TB/s, 9%) |
| 2048 | 4096 | f32→bf16 | 22.6 (2.22 TB/s, 46%) | 38.6 (2.17 TB/s, 45%) | 35.6 (1.42 TB/s, 29%) | 190.3 (0.44 TB/s, 9%) |
| 2048 | 5120 | f32→bf16 | 30.4 (2.07 TB/s, 43%) | 59.3 (1.77 TB/s, 37%) | 42.4 (1.48 TB/s, 31%) | 238.9 (0.44 TB/s, 9%) |
| 2048 | 5280 | f32→bf16 | 30.9 (2.10 TB/s, 44%) | 73.1 (1.48 TB/s, 31%) | 44.7 (1.45 TB/s, 30%) | 256.3 (0.42 TB/s, 9%) |
| 8192 | 1536 | f32→bf16 | 29.6 (2.55 TB/s, 53%) | 47.7 (2.64 TB/s, 55%) | 47.8 (1.58 TB/s, 33%) | 272.3 (0.46 TB/s, 10%) |
| 8192 | 2048 | f32→bf16 | 36.6 (2.75 TB/s, 57%) | 58.9 (2.85 TB/s, 59%) | 61.1 (1.65 TB/s, 34%) | 326.7 (0.51 TB/s, 11%) |
| 8192 | 2048 | f32→bf16 fused add (+r, h_out) | 54.9 (3.67 TB/s, 76%) | | | |
| 8192 | 4096 | f32→bf16 | 70.9 (2.84 TB/s, 59%) | 115.2 (2.91 TB/s, 61%) | 126.5 (1.59 TB/s, 33%) | 687.8 (0.49 TB/s, 10%) |
| 8192 | 5120 | f32→bf16 | 96.4 (2.61 TB/s, 54%) | 189.5 (2.21 TB/s, 46%) | 148.1 (1.70 TB/s, 35%) | 892.2 (0.47 TB/s, 10%) |
| 8192 | 5280 | f32→bf16 | 100.3 (2.59 TB/s, 54%) | 247.9 (1.74 TB/s, 36%) | 157.0 (1.65 TB/s, 34%) | 973.3 (0.44 TB/s, 9%) |
| 8192 | 1536 | bf16→bf16 | 27.1 (1.86 TB/s, 39%) | 48.4 (1.56 TB/s, 33%) |  |  |
| 8192 | 5120 | bf16→bf16 | 90.3 (1.86 TB/s, 39%) | 223.7 (1.13 TB/s, 23%) |  |  |
| 8192 | 5280 | f32→bf16 BeforeWeight | 114.5 (2.27 TB/s, 47%) | 255.9 (1.69 TB/s, 35%) | 156.8 (1.65 TB/s, 34%) | 973.2 (0.44 TB/s, 9%) |

| QK-Norm (T=8192) | forward µs | backward µs |
|---|---|---|
| gemma local q T=8192 H=8 Dh=256 | 35.1 (1.91 TB/s, 40%) | 52.9 (1.90 TB/s, 40%) |
| gemma global q T=8192 H=8 Dh=512 | 47.7 (2.81 TB/s, 59%) | 112.3 (1.79 TB/s, 37%) |
| gemma global k T=8192 H=1 Dh=512 | 10.6 (1.59 TB/s, 33%) | 20.0 (1.26 TB/s, 26%) |
| qwen35 q (q|gate) T=8192 H=8 Dh=256 | 35.0 (1.92 TB/s, 40%) | 53.0 (1.90 TB/s, 40%) |
| qwen35 k T=8192 H=2 Dh=256 | 11.8 (1.42 TB/s, 30%) | 21.5 (1.17 TB/s, 24%) |


| SwiGLU (BF16) | fused fwd µs | fused bwd µs | 00 separate fwd µs | 00 separate bwd µs | gate_up GEMM µs | down GEMM µs |
|---|---|---|---|---|---|---|
| qwen35 T=128 F=6144 bf16 | 7.0 (0.68 TB/s, 14%) | 7.6 (1.03 TB/s, 21%) | 8.4 (0.56 TB/s, 12%) | 8.5 (0.92 TB/s, 19%) |  |  |
| qwen35 T=8192 F=6144 bf16 | 82.0 (3.68 TB/s, 77%) | 125.8 (4.00 TB/s, 83%) | 143.8 (2.10 TB/s, 44%) | 202.0 (2.49 TB/s, 52%) | 517 (798 TFLOP/s) | 262 (786 TFLOP/s) |
| maverick expert/shared T=128 F=8192 bf16 | 7.5 (0.84 TB/s, 17%) | 8.4 (1.25 TB/s, 26%) | 9.1 (0.69 TB/s, 14%) | 9.5 (1.11 TB/s, 23%) |  |  |
| maverick expert/shared T=8192 F=8192 bf16 | 106.5 (3.78 TB/s, 79%) | 166.8 (4.02 TB/s, 84%) | 188.5 (2.14 TB/s, 45%) | 267.5 (2.51 TB/s, 52%) | 1704 (806 TFLOP/s) | 995 (691 TFLOP/s) |
| maverick dense T=128 F=16384 bf16 | 10.0 (1.26 TB/s, 26%) | 11.8 (1.77 TB/s, 37%) | 11.9 (1.06 TB/s, 22%) | 13.6 (1.55 TB/s, 32%) |  |  |
| maverick dense T=8192 F=16384 bf16 | 206.3 (3.90 TB/s, 81%) | 329.7 (4.07 TB/s, 85%) | 370.3 (2.17 TB/s, 45%) | 530.8 (2.53 TB/s, 53%) | 3850 (714 TFLOP/s) | 2003 (686 TFLOP/s) |
| huginn T=128 F=17920 bf16 | 10.6 (1.30 TB/s, 27%) | 12.9 (1.78 TB/s, 37%) | 11.3 (1.22 TB/s, 25%) | 13.3 (1.73 TB/s, 36%) |  |  |
| huginn T=8192 F=17920 bf16 | 224.2 (3.93 TB/s, 82%) | 360.4 (4.07 TB/s, 85%) | 407.8 (2.16 TB/s, 45%) | 584.0 (2.51 TB/s, 52%) | 4486 (691 TFLOP/s) | 2099 (739 TFLOP/s) |

調整過程（同一組 bench，每次都 79/79）：Nest `eaec5812`（5c3f7d9）→ `5316a0c5`（679e189，前向 block 形狀：
D=5120/5280 前向 105→96 µs）→ `32fa4d77`（405772f，加大反向 grid：T=8192 D=1536 反向 70.7→57.2 µs，但
QK-Norm 與 T=2048 變慢）→ `69c26822`（3224c77，dγ 欄加總改 32 欄 × 16 列組平行、固定順序：QK-Norm 反向
56→53 µs、gemma k 28→20 µs、T=8192 D=2048 反向 78→59 µs、T=128 反向 11→9 µs）。

相鄰投影（cuBLAS BF16，FP32 累加，同一 run）：qwen35 每層 MLP 的 SwiGLU 前+反 208 µs，對 gate_up + down GEMM
前向 779 µs（前+反約 3 倍 ≈ 2.3 ms）約 9%（00 kernel 為 15%）；huginn 584 µs 對約 19.8 ms、maverick dense
536 µs 對約 17.6 ms，各約 3%。RMSNorm D=2048 前+反約 95 µs（00 kernel 388 µs）。
融合殘差加（T=8192，D=2048）55 µs / 3.66 TB/s（多讀 r、多寫 h_out），取代 `residual_add` + 前向（前向單獨 36.6 µs；
`residual_add` 未在本 run 量測）。

## 5. 缺口與未做項目（未驗證者不列為完成）

- **頻寬**：RMSNorm 在 T=8192 前向約 2.3–2.8 TB/s、反向約 1.7–2.9 TB/s（4.8 TB/s 的 35–61%），比 00 kernel
  前向快 1.4–1.8 倍、反向快 3.8–6 倍；最弱的是 D=5120/5280 反向（4 chunk/thread，1.7–2.2 TB/s）與 BF16 輸入的
  D=5120 反向（1.13 TB/s）、QK-Norm 單頭 k 反向（1.2 TB/s），但離 SwiGLU 的 80%+ 還有距離。再往上要 persistent block + 下一列預取
  （或 cluster 歸約），本階段沒做。T=128 探針全是 launch 延遲（6–12 µs），要靠與相鄰 op 融合或 CUDA graph。
- 00 的 `rmsnorm::forward_into/backward`、`swiglu::forward/backward` 未改（`tiny` 的逐位元對照不受影響）；新模型請用
  `_ex` / `fused_*` / `*_rows`。00 的 SwiGLU 若改走向量化 kernel 結果逐位元相同（check 已證），但沒有切換。
- 沒做的融合：Gemma 的 post-norm 後殘差加（`h += norm(r)`）、QK-Norm + RoPE（屬 `position/rope`）、
  Qwen3.5/Qwen4 GDN 輸出的 gated RMSNorm（`Qwen3_5RMSNormGated`，屬包 E 或模型組，可用本 kernel 的
  `forward_general` 加閘門實作）。交錯（interleaved）gate/up 版面沒有 host 使用，未實作。
- HF golden 是 HF 模組在 CPU（torch 2.16）上的輸出；H200 上 GPU 結果再與之比對。沒有在 GPU 上跑 HF 模組本身。
- `rmsnorm_ex.cu` 的 NVRTC 編譯約 7 秒（一次，之後走 `~/.cache/kestrel/kernels`）。

## 6. 共用檔案變更

- `pyproject.toml`：`[tool.nest.source] include = ["crates/kestrel-cuda/testdata/*.bin"]`（Nest 預設丟掉 `*.bin`；
  `include_bytes!` 需要 golden 檔，約 0.24 MB，壓縮後 0.2 MB）。
- `norm/rmsnorm/mod.rs`、`activation/swiglu/mod.rs`：新增子模組與 re-export、`ENTRY.modules` 多一個 .cu、`check` 追加、
  `bench` 預設改為 00.5 原生掃描（`LEGACY=1` 取回舊行為）。既有函式簽名不變。

## 7. 重跑

```bash
L="uv run --locked --no-default-groups --group dispatch python -m kestrel.launch"
$L run ops norm/rmsnorm norm/qk_norm activation/swiglu norm/add_rmsnorm elementwise/residual_add \
    --experiment 00.5-common --iters 30 \
    --bench norm/rmsnorm --bench norm/rmsnorm:T=8192,D=5280,CAST=1 \
    --bench norm/rmsnorm:T=8192,D=2048,ADD=1 --bench norm/rmsnorm:T=8192,D=1536,X=16 \
    --bench norm/qk_norm --bench activation/swiglu
cargo test -p kestrel-cuda                     # CPU 參考 = HF 模組（golden）、有限差分
python crates/kestrel-cuda/testdata/hf_norm_golden.py   # 重產 HF golden（需 torch + transformers）
```

bench 參數：`norm/rmsnorm` 不給維度跑原生掃描（T ∈ {128, 2048, 8192} × D ∈ {1536, 2048, 4096, 5120, 5280}，
並列 00 kernel）；`T=,D=` 單一形狀，`X=16` BF16 輸入，`CAST=1` cast-before-weight，`ADD=1` 融合殘差加，
`LEGACY=1` 只跑 00 kernel。`norm/qk_norm` 預設 gemma local/global、qwen35 q|gate、k 於 T=8192；
`activation/swiglu` 預設 F ∈ {6144, 8192, 16384, 17920} × T ∈ {128, 8192}，T=8192 附相鄰 cuBLAS 投影時間。

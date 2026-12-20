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

（待 Nest 結果填入）

## 4. Benchmark

（待 Nest 結果填入）

## 5. 重跑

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

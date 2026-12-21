# 01 Qwen3.5：模型差異 op（gdn_gate、gated_rmsnorm、sigmoid_gate）

分支 `01-qwen35/ops`。三個 op 各一個目錄（`*.cu` + `mod.rs` + `hf_values.py` + `golden.rs`），NVRTC，
前反向、`check`、`bench` 都可單獨用 `kestrel op check|bench <op>` 或 `run ops <op>` 抽出執行。
`Cols` 是 `kestrel_cuda::ops::conv::short_conv::Cols`（`gdn_gate::Cols`、`gated_rmsnorm::Cols` 為 re-export），
即 row-major `[T, ld]` 矩陣（`ld = t.dim(-1)`）的欄 `[col, col + width)`，可直接指向融合
`in_proj_qkv | in_proj_z | in_proj_b | in_proj_a` 的 GEMM 輸出 `[T, 6144+2048+16+16]`（ld 8224：z@6144、b@8192、a@8208）。

精度：照 `torch.autocast(bfloat16)` 套在 FP32 參數上的 HF 計算，BF16 張量的捨入點逐一重現；F32 輸入（計算 dtype F32）不捨入。
三個 op 的 CPU f64 參考都與 torch autograd（`hf_values.py`，CPU torch 2.16 產生 `golden.rs`）比對：BF16 捨入點完全一致
（單元測試 `reference_matches_torch`，BF16 最大誤差 0），GPU check 也再與 golden 比一次。

## recurrent/gdn_gate

| | tensor | shape | dtype |
|---|---|---|---|
| in | `a`、`b`：`Cols` 欄視圖（任意 `ld` 與欄偏移，純量存取） | `[T, Hv]` | BF16 或 F32（同 dtype） |
| in | `A_log`、`dt_bias` | `[Hv]` | F32 |
| out | `g = -exp(A_log)·softplus(a + dt_bias)`（FP32 計算，threshold 20） | `[T, Hv]` dense | F32 |
| out | `beta = sigmoid(b)`（BF16 輸入：值捨入為 BF16，同 HF 的 BF16 `b.sigmoid()`） | `[T, Hv]` dense | F32 |
| saved | 無（反向由 `a`、`b` 重算） | | |

反向：`dg`、`dbeta`（F32 dense）→ 覆寫 `da`、`db`（`Cols`，同 `a` dtype，欄外不動），**累加** `d_A_log`、`d_dt_bias`。
`db = bf16(bf16(dbeta)·(1−β)·β)`、`du = dg·(−e^{A_log})·σ(u)`（u > 20 為恆等）、`da = bf16(du)`、
`d_dt_bias += Σ_t du`、`d_A_log += (−Σ_t dg·softplus(u))·e^{A_log}`。參數梯度：每 block 固定列區段的部分和 → 固定順序欄加總，
無 atomics，逐位元可重現。`Hv ≤ 256`。

## norm/gated_rmsnorm（C147）

| | tensor | shape | dtype |
|---|---|---|---|
| in | `x`（GDN 輸出，dense） | `[T, H·128]` | BF16 或 F32 |
| in | `z`：`Cols` 欄視圖 | `[T, H·128]` | 同 `x` |
| in | `w`（plain w，ones init） | `[128]` | F32 |
| out | `y = ((w · bf16(x·r)) · silu(z)).to(x.dtype)`（dense） | `[T, H·128]` | 同 `x` |
| saved | `rstd = rsqrt(mean(x²) + eps)` | `[T·H]` | F32 |

`w · bf16(..)` 依型別提升為 F32，只有 `x·r` 與結果捨入。反向（autograd 的 dtype）：`dq = dy·s`、`dz = bf16(dy·q·silu'(z))`、
`dw += Σ dq·nb`、`dn = bf16(dq·w)`（BF16 張量 `nb` 的梯度）、`dx = bf16(dn·r + 2x·(−0.5·Σ(dn·x)·r³)/128)`。
`dx` dense 覆寫、`dz`（`Cols`）覆寫、`dw` 累加（固定分割部分和 + 固定順序欄加總，block 數上限固定 1024，與裝置無關）。
對齊：`z`/`dz` 的 `col`、`ld` 須為 4 的倍數；兩者皆為 8 的倍數時走 16-byte 向量路徑（每 lane 8 元素、16 lanes 一頭），否則 4 元素路徑。

## activation/sigmoid_gate（C038）

| | tensor | shape | dtype |
|---|---|---|---|
| in | `att`（注意力輸出，dense） | `[T, Hq·Dh]` | BF16 或 F32 |
| in | `qg`（`q_proj` 輸出，每頭 `q \| gate`） | `[T, Hq, 2·Dh]` | 同 |
| out | `y = bf16(att · bf16(sigmoid(gate)))` | `[T, Hq·Dh]` | 同 |
| saved | 無（反向重讀 `att`、`qg`） | | |

反向：`datt = bf16(dy·s)`（dense 覆寫），`dgate = bf16(bf16(dy·att)·(1−s)·s)` 寫入 `dqg` 每頭的 gate 半，q 半（qk_norm 反向寫）不動。
`Dh % 8 == 0`，16-byte 向量。

## check

每個 op：BF16 與 F32；qwen35 原生形狀 T = 8192（4 × 2048）與小 T、奇數 T；融合投影的欄偏移（ld 8224，偏移 6144／8192／8208 等）；
輸出視圖外的元素與輸入不被改動（sentinel）；累加型參數梯度（預填基值）與重跑逐位元相同；F32 路徑的中央有限差分
（裝置前向 vs 裝置反向）；torch autograd golden。BF16 參考在會翻轉 BF16 捨入的地方取裝置的中間值（sigmoid、rstd）
並另行檢查該中間值在 1 BF16 ulp（rstd 2e-6）內；gated_rmsnorm 的 `dn` 若落在 BF16 捨入中點 ±2e-6 內，`dx` 給 `r·ulp(dn)` 的額外容差
（報告中列出數量）。

結果（H200，Nest）：尚未取得——Nest 於 2026-12-21 先閘道中斷（HTTP 502），~10:45 起 session 過期（需 `nest login`），`run ops` 未能送出。本機：CPU 參考與 torch autograd golden 一致（BF16 誤差 0），`cargo test`／`clippy -D warnings`／`fmt`／`make kernels`（sm_90 NVRTC）通過。

## bench（H200 SXM，BF16，T = 8192，qwen35 形狀，`run ops --bench`）

（待 Nest 結果。重跑：`$L run ops recurrent/gdn_gate norm/gated_rmsnorm activation/sigmoid_gate --experiment 01-qwen35 --bench recurrent/gdn_gate --bench norm/gated_rmsnorm --bench activation/sigmoid_gate`；位元組模型：gdn_gate 前向 12 B/元素、反向 16 B/元素（BF16，T·Hv = 131072）；gated_rmsnorm 前向 3×、反向 5× 33.5 MB；sigmoid_gate 前向 3×、反向 5× 33.5 MB。）

# 00.5 共用元件 D：experts（C019 MoE Top-k 路由、C017 共享專家）

給 01–07 模型組接入用。五個 op 目錄，都在 `crates/kestrel-cuda/kernels/moe/`：

| op | 內容 |
| --- | --- |
| `moe/router` | 分數函數 + top-k（不重複專家）+ 歸一化 + routed scale，前向與對 logits 的反向 |
| `moe/dispatch` | 決定性 counting sort（剛好 T·k 列）、gather、combine（含共享專家合併）及其反向 |
| `moe/grouped_gemm` | 依專家分組的 GEMM：fwd、dX、dW（`cublasGemmGroupedBatchedEx`，不支援的型別組合退回逐專家迴圈） |
| `moe/expert_act` | 專家 activation：SwiGLU、clamped SwiGLU、ReLU²，fwd/bwd |
| `moe/layer` | 整個 MoE block（router GEMM → top-k → dispatch → expert FFN → combine，+ 共享專家），四個 host preset、CPU f64 參考、bench |

**範圍：單 GPU。** Expert parallel（EP）的 all-to-all 通訊不在本階段範圍內；所有 E 個專家都在同一張卡上。
接 EP 時，`Routing` 的 counts/offsets 就是 all-to-all 要交換的大小，gather/combine 之間插入通訊即可。

Aux loss（Qwen 的 load-balancing loss、DeepSeek/Nemotron 的 bias 更新）與 Maverick 的 top-1 打分細節由模型組負責；
本元件交出它們需要的量：router 分數 `[T, E]`（`MoeSaved::scores()`，Qwen 是全 E 的 softmax 機率）、
選中的專家 `idx()`、每個專家的列數 `counts()`（GPU）/ `counts_host()`，以及 `backward` 的 `extra_dscores`
讓 aux loss 的梯度流回 router logits。

共用檔案的改動只有 `crates/kestrel-cuda/src/blas.rs`（純新增：`gemm_grouped`、`gemm_raw`、`GroupedProblem`、
`GroupedPath`；既有介面不變）。

## 1. 每個模型傳什麼（HF 原始碼逐一核對）

| | qwen4（`Qwen4MoeTextTopKRouter`） | deepseek（`DeepseekV4TopKRouter`） | nemotron（`NemotronHTopkRouter`） | maverick（`Llama4Router`） |
| --- | --- | --- | --- | --- |
| preset | `MoeSpec::qwen4()` | `MoeSpec::deepseek()` | `MoeSpec::nemotron()` | `MoeSpec::maverick()` |
| E / k | 256 / 8 | 384 / 6 | 512 / 22 | 128 / 1 |
| 分數 | softmax（FP32，全 E） | `sqrt(softplus(l))` | `sigmoid(l)` | `sigmoid(l)`（選擇用 logit） |
| 選擇鍵 | 分數 | 分數 + `e_score_correction_bias` | 分數 + `e_score_correction_bias` | logit |
| 權重 | 選中分數 / 和（`norm_topk_prob`，無 eps） | / (和 + 1e-20) × 1.5 | / (和 + 1e-20) × 5.0 | sigmoid，不歸一化 |
| 權重乘在 | 專家輸出 | 專家輸出 | 專家輸出 | **專家輸入**（`weight_at_input`） |
| router dtype | BF16 GEMM、BF16 logits | BF16 | **FP32**（權重與輸入都轉 FP32） | BF16 |
| D / expert_D / F | 2048 / 2048 / 512 | 5120 / 5120 / 2304 | 4096 / **1024**（latent）/ 2688 | 5120 / 5120 / 8192 |
| activation | SwiGLU | clamped SwiGLU，limit 10 | ReLU²（不 gated） | SwiGLU |
| 專家版面 | `gate_up_proj [E, 2F, D]`（gate 在前）、`down_proj [E, D, F]` → `Layout::OutIn` | 同 qwen4 | `up_proj [E, F, 1024]`、`down_proj [E, 1024, F]` → `OutIn` | `gate_up_proj [E, D, 2F]`、`down_proj [E, F, D]` → `Layout::InOut` |
| 共享專家 | SwiGLU 512 × `sigmoid(shared_expert_gate(x))`（Linear(D,1)） | clamped SwiGLU 2304，無 gate | ReLU² 5376（在 D=4096） | SwiGLU 8192 |

細節：
- 選擇：分數函數都單調，所以無 bias 時以 logit 選、有 bias 時以 score+bias 選，與 HF 選出相同集合。
  同值取較小 index（`torch.topk` 在 CUDA 上不保證，這裡固定下來）、NaN 視為 -inf、slot 依選中順序排列。
- DeepSeek 的 hash routing 層（`DeepseekV4HashRouter`，`tid2eid` 查表）：把查到的 index 當 `fixed` 傳入，
  權重照樣由 sqrtsoftplus 分數歸一化 × 1.5 算出。
- DeepSeek clamped SwiGLU：`gate.clamp(max=10)`、`up.clamp(-10, 10)`，等於邊界時梯度通過（同 `torch.clamp`）。
- Nemotron：`n_group = topk_group = 1` 的分組選擇是 no-op；`fc1_latent_proj`（4096→1024）與 `fc2_latent_proj`
  （1024→4096）屬模型組：把 latent 輸入當 `xe` 傳入，routed 輸出 `y` 是 `[T, 1024]`，共享專家輸出另外放在
  `y_shared [T, 4096]`，由模型組在 `fc2_latent_proj` 之後相加。
- Maverick：`routed_in = x * sigmoid(logit)`；共享專家輸出與 routed 輸出相加（`combine` 內融合）。
  不在 MoE 的層（`interleave_moe_layer_step = 2`）用一般 dense MLP，不經過本元件。

## 2. API

```rust
use kestrel_cuda::ops::moe::layer::{self as moe, MoeSpec, MoeParams, SharedParams, Phases};
use kestrel_cuda::ops::moe::{router, dispatch, grouped_gemm as gg, expert_act};

let spec = MoeSpec::qwen4();               // 或 deepseek()/nemotron()/maverick()，欄位可改
let p = MoeParams {
    router: &wr,                           // [E, D]，dtype = spec.router_dtype
    bias: None,                            // deepseek/nemotron：Some(&bias) F32 [E]，只用於選擇
    w1: &w1, w2: &w2,                      // BF16，形狀 spec.w1_shape() / spec.w2_shape()
    shared: Some(SharedParams { gate: Some(&sg), up: &su, down: &sd, gate_w: Some(&sgw) }),
};
// x BF16 [T, D]；xe：routed 專家的輸入（nemotron latent [T, 1024]），None = 用 x
let (out, saved) = moe::forward(gpu, &spec, &p, &x, None, /*fixed*/ None, None)?;
// out.y [T, Dx]（已含共享專家，當 Dx == D）；out.y_shared 只有 Dx != D 時為 Some
// aux loss 用：saved.scores() [T, E] F32、saved.idx() [T, k] I32、saved.counts() [E] I32

let g = MoeParams { router: &gwr, bias: None, w1: &gw1, w2: &gw2, shared: Some(SharedParams { .. }) }; // F32 梯度
moe::backward(gpu, &spec, &p, &g, &x, None, &saved, &dy, /*dy_shared*/ None,
    /*extra_dscores*/ Some(&daux), &dx, /*dxe*/ None, /*accumulate dx*/ false, None)?;
```

組件可單獨使用（例如模型組自己寫 block，或接 EP）：

```rust
let r = router::forward(gpu, &router::RouterSpec::deepseek(), &logits, Some(&bias), None)?; // idx, w, scores
let rt = dispatch::Routing::build(gpu, &r.idx, e)?;      // 一次 host sync（offsets 下載）
let groups = rt.groups(gpu)?;
dispatch::gather(gpu, &rt, &x, None, &xp)?;               // xp [T·k, D]，依專家排序
gg::forward(gpu, "w1", &groups, &xp, &w1, gg::Layout::OutIn, &h)?;
expert_act::forward(gpu, expert_act::Act::SwiGluClamped(10.0), expert_act::ActIn::Fused(&h), &a)?;
gg::forward(gpu, "w2", &groups, &a, &w2, gg::Layout::OutIn, &yp)?;
dispatch::combine(gpu, &rt, &yp, Some(&r.w), Some((&s, None)), &y)?;   // y = Σ w·yp + s
// 反向：combine_backward → gg::backward_input / backward_weight → expert_act::backward
//       → gather_backward → router::backward → router GEMM 的 dX/dW
```

格式與限制：
- 活化值與專家權重用 compute dtype（BF16）；參數梯度 F32、預設累加（`+=`）；`dx` F32。
- `MoeSpec::overwrite_expert_grads = true`：routed 專家的 `dW` 以 beta = 0 寫入（空專家清零）而不累加。
  一個 optimizer step 內該 block 只做一次 backward 時可用（沒有 gradient accumulation 或 activation 重算重複），
  省下讀整個 F32 梯度的頻寬；見 §4。
- 保存的狀態（`MoeSaved`）：router 的 `idx/w/scores`、`Routing`（counts、offsets、row↔slot 對照）、
  `xp`（gather 後的輸入）、`h`（w1 輸出）、`a`（activation 輸出）、`yp`（專家輸出），共享專家的 `g/u/a/s/gate_logits`，
  以及 F32 router 時轉好的 `xr`。重算策略（丟 `h`/`a` 再算）由模型組決定。
- `forward` 同步一次（routing offsets 下載到 host，給 grouped GEMM 的 host shape 陣列用）。
- 決定性：dispatch 是穩定 counting sort，combine/gather 反向是每 token 依 slot 順序加總，不用 atomics；
  routing 重建逐位元相同（check 驗證），其餘 kernel 也沒有依執行順序而變的加總。
- BF16 且 `D % 8 == 0`、16-byte 對齊時，gather/combine 用 16-byte 向量 kernel，與 scalar kernel 逐位元相同
  （check 驗證）。
- Grouped GEMM：`cublasGemmGroupedBatchedEx` 接受 BF16→BF16、F32→F32；**BF16→F32 在 H200 上被拒**（回傳 not supported），
  自動退回逐專家 `cublasGemmEx`（`gg::*` 回傳 `GroupedPath`，`Blas::grouped_rejected()` 列出被拒的組合）。
  dW 寫 F32 梯度，所以 dW 目前一律走迴圈。

## 3. 驗證（`check`，H200）

最終 commit `2b85b56` 的 Nest 執行 **9ac2b604452b4777b3c0f81084b8c4fd**：76 個 case 全過（`moe/router` 21/21、
`moe/dispatch` 12/12、`moe/grouped_gemm` 12/12、`moe/expert_act` 10/10、`moe/layer` 21/21），共 429 項比較。
前一版 `df5bd02` 的 2cae1d39 同樣全過。

`moe/layer`：CPU f64 參考跑整個 block，**E、k、D、expert_D、F、shared F 都是各 host 原生值**，只縮小 T
（qwen4 48、deepseek 12、nemotron 16、maverick 16，各跑「router 自然選擇」與「skew：固定選擇，專家 0 被每個 token
選、3/4 專家為空」；qwen4 與 nemotron 另跑 skew + `overwrite_expert_grads`，梯度 buffer 先填亂數）。
權重以 index hash 產生（與 `registry::rand_vec` 逐位元相同，已檢查），參考實作逐專家串流，不需要把 13.6G 參數放進 RAM。
每個 host 的 C019 報告比較：

| 項目 | 規則 | 實測最大（4 host、所有分佈） |
| --- | --- | --- |
| 選擇 | 每 token k 個不重複的合法專家；列數 = T·k；與 f64 選擇不同時，只允許落在 f64 第 k 個鍵的 key tol 內（BF16 router 5e-2、FP32 router 1e-4），之後一律用 GPU 的選擇（fixed-selection 方法） | 0 個 token 與 f64 不同 |
| routing 權重 | relL2 ≤ 2e-2 | 1.4e-7 |
| 每個被選中專家的 dW1、dW2 | 隨機投影 / ‖dW_e‖ 誤差 ≤ 2e-2；Σ dW² 比 ≤ 4e-2；空專家的 Σ dW² 必須恰為 0（覆寫模式下梯度 buffer 先填亂數） | 7.5e-3；5.6e-3；0 |
| 3 個專家（含最熱、只有 1 列者）的完整 dW1、dW2 | relL2 ≤ 2e-2 | 4.2e-3 |
| router 權重梯度 | relL2 ≤ 3e-2 | 4.0e-3 |
| y、dx（含 router 路徑） | relL2 ≤ 1e-2 / 2e-2 | 4.4e-3 / 3.6e-3 |
| nemotron latent 輸入的 dxe | relL2 ≤ 2e-2 | 3.7e-3 |

C017 報告：共享專家 gate/up/down 的 dW（relL2 ≤ 2e-2）、qwen4 `shared_expert_gate` 的 dW（≤ 3e-2）、
合併後的 y 與 dx；全部 ≤ 4.4e-3。

組件 check：
- `moe/router`：四個 preset + identity，各跑 FP32 logits、BF16 logits、4 階同值（tie：取小 index）、
  fixed selection + 額外 dscores；f64 有限差分驗證四種分數函數、歸一化開/關的反向公式。
- `moe/dispatch`：四個 host 原生 E/k 的 routing 結構（平衡與 skew，列對照逐一相等、重建逐位元相同）；
  gather（含 x·w）、四種 combine（有/無權重、有/無共享、有/無 gate）、各反向、共享 gate 反向，F32 與 BF16；
  BF16 的 16-byte kernel 與 scalar 逐位元相同。
- `moe/grouped_gemm`：counts `[0, 37, 1, 0, 130, 5, 0]`（含空專家）× 兩種版面 × grouped/loop × 三種型別，dW 累加與覆寫。
- `moe/expert_act`：三種 activation × fused/split × F32/BF16，含剛好等於 clamp 邊界的值；BF16 16-byte 與 scalar 逐位元相同。

check 過程中修掉的兩個參考端問題（GPU kernel 未改）：BF16 router 的 logits 先捨入成 BF16（HF `F.linear` 在 BF16
就是如此，否則權重漂移 ~0.7%）；clamped SwiGLU 的 clamp 判斷用 BF16 的 h（邊界 10 附近 BF16 間距 0.0625，f64 判斷會讓整個梯度元素翻轉）。

## 4. Benchmark

H200 SXM、BF16、`--iters 20`，中位數 µs，Nest 9ac2b604（`2b85b56`）。平衡 = 每專家剛好 T·k/E 列；
skew = 專家 0 有 T 列、其餘只在前 1/4 專家、3/4 專家為空。「dW」欄 `+=` 是預設累加、`=` 是 `overwrite_expert_grads`。
TF/s 以實際 FLOP 計（GEMM fwd = 2·R·(Dx·w·F + F·Dx)，dX、dW 各同量；layer 含 router 與共享專家）。
peak 含 BF16 參數 + F32 梯度（單 GPU 放全部 E 個專家：deepseek 25.4 + 50.8 GiB、maverick 30.2 + 60.5 GiB）。

| host | T | 分佈 | dW | router+bwd | dispatch+bwd | combine+bwd | GEMM fwd µs / TF/s | GEMM dX | GEMM dW | act+bwd | shared fwd+bwd | layer fwd+bwd µs / TF/s | peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen4 | 2048 | 平衡 | += | 53 | 94 | 75 | 501 / 206 | 481 / 214 | 4,180 / 25 | 50 | 165 | 5,600 / 63 | 4.9 |
| qwen4 | 8192 | 平衡 | += | 116 | 226 | 264 | 1,408 / 293 | 1,367 / 302 | 4,578 / 90 | 159 | 467 | 8,584 / 165 | 5.9 |
| qwen4 | 32768 | 平衡 | += | 382 | 775 | 1,015 | 5,671 / 291 | 5,489 / 300 | 5,768 / 286 | 597 | 1,640 | 21,340 / 266 | 9.7 |
| qwen4 | 8192 | skew | += | 117 | 255 | 286 | 1,420 / 290 | 1,387 / 297 | 1,472 / 280 | 159 | 471 | 5,567 / 255 | 5.9 |
| qwen4 | 2048 | 平衡 | = | 53 | 93 | 75 | 500 / 206 | 481 / 214 | 2,911 / 35 | 50 | 166 | 4,332 / 82 | 4.9 |
| qwen4 | 8192 | 平衡 | = | 118 | 229 | 264 | 1,403 / 294 | 1,358 / 304 | 3,422 / 120 | 158 | 466 | 7,421 / 191 | 5.9 |
| qwen4 | 32768 | 平衡 | = | 385 | 778 | 1,020 | 5,725 / 288 | 5,534 / 298 | 5,001 / 330 | 599 | 1,645 | 20,681 / 274 | 9.7 |
| qwen4 | 8192 | skew | = | 118 | 259 | 285 | 1,394 / 296 | 1,357 / 304 | 2,741 / 150 | 157 | 468 | 6,782 / 209 | 5.9 |
| deepseek | 2048 | 平衡 | += | 104 | 134 | 127 | 6,958 / 125 | 6,591 / 132 | 46,502 / 19 | 144 | 719 | 61,287 / 50 | 77.0 |
| deepseek | 8192 | 平衡 | += | 275 | 385 | 454 | 12,265 / 284 | 12,512 / 278 | 47,252 / 74 | 538 | 2,511 | 76,187 / 161 | 79.3 |
| deepseek | 32768 | 平衡 | += | 1,023 | 1,386 | 1,845 | 48,857 / 285 | 48,480 / 287 | 58,448 / 238 | 2,391 | 10,240 | 172,841 / 284 | 88.4 |
| deepseek | 8192 | skew | += | 298 | 463 | 525 | 12,862 / 270 | 12,773 / 272 | 14,633 / 238 | 595 | 2,780 | 44,323 / 277 | 79.3 |
| deepseek | 2048 | 平衡 | = | 103 | 135 | 127 | 6,971 / 125 | 6,588 / 132 | 19,233 / 45 | 144 | 719 | 34,031 / 90 | 77.0 |
| deepseek | 8192 | 平衡 | = | 300 | 391 | 464 | 12,723 / 273 | 12,595 / 276 | 21,870 / 159 | 599 | 2,780 | 51,827 / 237 | 79.3 |
| deepseek | 32768 | 平衡 | = | 1,061 | 1,399 | 1,837 | 50,578 / 275 | 49,780 / 280 | 38,174 / 365 | 2,431 | 10,745 | 156,403 / 314 | 88.4 |
| deepseek | 8192 | skew | = | 293 | 460 | 524 | 12,378 / 281 | 12,450 / 279 | 19,741 / 176 | 586 | 2,682 | 49,306 / 249 | 79.3 |
| nemotron | 2048 | 平衡 | += | 596 | 112 | 92 | 2,356 / 211 | 2,330 / 213 | 12,439 / 40 | 323 | 799 | 19,048 / 108 | 17.3 |
| nemotron | 8192 | 平衡 | += | 2,232 | 296 | 326 | 6,912 / 287 | 6,893 / 288 | 14,434 / 137 | 1,262 | 2,916 | 35,314 / 233 | 21.1 |
| nemotron | 32768 | 平衡 | += | 9,232 | 1,037 | 1,296 | 26,375 / 301 | 27,371 / 290 | 21,868 / 363 | 5,030 | 11,480 | 103,592 / 317 | 36.1 |
| nemotron | 8192 | skew | += | 2,375 | 320 | 355 | 6,800 / 292 | 6,758 / 294 | 5,418 / 366 | 1,261 | 2,956 | 26,256 / 313 | 21.1 |
| nemotron | 2048 | 平衡 | = | 598 | 110 | 93 | 2,354 / 211 | 2,336 / 212 | 7,857 / 63 | 323 | 801 | 14,480 / 142 | 17.3 |
| nemotron | 8192 | 平衡 | = | 2,291 | 298 | 328 | 7,019 / 283 | 7,025 / 282 | 10,373 / 191 | 1,262 | 2,927 | 31,529 / 261 | 21.1 |
| nemotron | 32768 | 平衡 | = | 9,308 | 1,035 | 1,293 | 26,447 / 300 | 27,327 / 290 | 18,865 / 421 | 5,034 | 11,505 | 100,800 / 326 | 36.1 |
| nemotron | 8192 | skew | = | 2,303 | 317 | 352 | 6,571 / 302 | 6,481 / 306 | 8,426 / 235 | 1,259 | 2,938 | 28,590 / 288 | 21.1 |
| maverick | 2048 | 平衡 | += | 77 | 76 | 39 | 7,612 / 68 | 8,054 / 64 | 50,134 / 10 | 86 | 2,245 | 68,329 / 45 | 91.2 |
| maverick | 8192 | 平衡 | += | 212 | 181 | 119 | 8,013 / 257 | 8,516 / 242 | 50,047 / 41 | 309 | 8,327 | 75,713 / 164 | 92.5 |
| maverick | 32768 | 平衡 | += | 750 | 598 | 462 | 31,066 / 265 | 31,944 / 258 | 51,282 / 161 | 1,346 | 34,805 | 152,116 / 326 | 97.8 |
| maverick | 8192 | skew | += | 220 | 189 | 124 | 7,785 / 265 | 7,663 / 269 | 3,149 / 655 | 347 | 9,733 | 29,277 / 424 | 92.5 |
| maverick | 2048 | 平衡 | = | 78 | 81 | 39 | 7,640 / 67 | 8,130 / 63 | 18,447 / 28 | 88 | 2,270 | 36,786 / 84 | 91.2 |
| maverick | 8192 | 平衡 | = | 216 | 187 | 121 | 8,123 / 254 | 8,690 / 237 | 18,804 / 110 | 334 | 9,081 | 45,513 / 272 | 92.5 |
| maverick | 32768 | 平衡 | = | 759 | 610 | 471 | 31,938 / 258 | 32,173 / 256 | 28,816 / 286 | 1,376 | 37,453 | 133,816 / 371 | 97.8 |
| maverick | 8192 | skew | = | 216 | 184 | 120 | 7,155 / 288 | 7,225 / 285 | 17,564 / 117 | 329 | 9,010 | 41,772 / 297 | 92.5 |

本階段做過的改善（同一 Nest 環境前後對照）：

| 改動 | 量測 | 前 → 後 |
| --- | --- | --- |
| gather/combine 16-byte BF16 kernel（`moe/dispatch` bench，T=32768 k=8 D=2048，2cae1d39） | gather / combine / combine_bwd / gather_bwd | 1077 / 886 / 1406 / 463 → 539 / 296 / 777 / 338 µs |
| expert activation 16-byte BF16 kernel（`moe/expert_act`，9ac2b604） | ReLU² R=720896 F=2688 fwd / bwd；SwiGLU R=262144 F=512 fwd / bwd | 5268 / 6147 → 2023 / 2994 µs；478 / 655 → 210 / 377 µs（~3.8 TB/s） |
| `overwrite_expert_grads`（dW beta = 0） | layer fwd+bwd 平衡 T=2048：deepseek / maverick / nemotron / qwen4 | 61.3 / 68.3 / 19.0 / 5.6 → 34.0 / 36.8 / 14.5 / 4.3 ms |

整體（3e1996c7 → 9ac2b604，`+=`）：qwen4 T=32768 23.1 → 21.3 ms、nemotron T=32768 111.5 → 103.6 ms；
加上覆寫 dW 為 20.7、100.8 ms。

瓶頸分析：
- **小 T 的 routed dW 是最大瓶頸**：每個 step 要讀寫全部 E 個專家的 F32 梯度（deepseek 50.8 GiB），T·k/E 小時 GEMM 本身很少，
  `+=` 等於整個梯度的讀改寫。覆寫模式只寫不讀，deepseek T=2048 dW 46.5 → 19.2 ms、maverick 50.1 → 18.4 ms，
  已接近 HBM 寫入下限（50.8 GiB、60.5 GiB ÷ ~3.5 TB/s）。skew 時覆寫反而較慢（要把 3/4 空專家的梯度清零，而累加可直接跳過）：
  預期多數專家有列時用覆寫，否則用累加。真正的解是 EP（每卡只放 E/EP 個專家），不在本階段。
- qwen4/nemotron 的小 T dW 是 **逐專家 cuBLAS 呼叫的 host 開銷**（qwen4 512 次、nemotron 1024 次 `cublasGemmEx`）：
  `cublasGemmGroupedBatchedEx` 在 H200 上拒絕 BF16→F32。可行的下一步是 cuBLASLt 的 grouped matrix layout
  （CUDA 13.2 U1 起 Hopper 支援 BF16 輸入、FP32 輸出，shape 放 device 陣列，也能省掉 forward 的一次 host sync）；
  它仍是 experimental，release notes 列有 Hopper 上 workspace 重用可能 hang、host pointer mode >2 waves 結果錯誤（13.4 U1 修正）等問題，
  本階段未接。
- 大 T 時 grouped GEMM fwd/dX 在 ~280–300 TF/s（cuBLAS grouped），dW 286–421 TF/s；這部分是 cuBLAS 本身的效率。
- nemotron 的 FP32 router（HF 設計）在 T=32768 fwd+bwd 9.2 ms（FP32 GEMM 無 tensor core），約占 layer 9%；
  是否改用 TF32/BF16 router 是模型組的數值決策。

## 5. 重跑

```bash
L="uv run --locked --no-default-groups --group dispatch python -m kestrel.launch"
$L run ops moe/router moe/dispatch moe/grouped_gemm moe/expert_act moe/layer --experiment 00.5-common \
    --iters 20 --time 1:00:00 \
    --bench moe/layer:H=0 --bench moe/layer:H=1 --bench moe/layer:H=2 --bench moe/layer:H=3 \
    --bench moe/layer:H=0,OVERWRITE=1 --bench moe/dispatch:T=32768,K=8,E=256,D=2048
cargo test -p kestrel-cuda          # CPU 參考的有限差分、hash 與 rand_vec 一致
```

bench 參數：
- `moe/layer`：`H=0..3`（qwen4、deepseek、nemotron、maverick）；不給 `T` 跑 T ∈ {2048, 8192, 32768} 平衡 + 8192 skew；
  `T=`、`SKEW=1` 單一情況；`LOOP=1` 逐專家 GEMM；`OVERWRITE=1` 專家 dW beta = 0。平衡分佈固定每專家 T·k/E 列，
  skew 是專家 0 每個 token 都選、其餘只從前 1/4 專家選（3/4 專家為空）。
- `moe/dispatch`：`T,K,E,D,SKEW=1,SCALAR=1`（scalar kernel 對照）。
- `moe/grouped_gemm`：`E,M,N,K,LOOP=1`。`moe/router`：`T,E,K,S,BIAS`。`moe/expert_act`：`R,F,A,SCALAR=1`。

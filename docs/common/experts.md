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

（待填）

## 4. Benchmark

（待填）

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

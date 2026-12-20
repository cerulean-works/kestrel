# 00.5 共用元件 F：vocab_loss（C140、C006、C089、C154 標籤）

給 01–07 模型組：大詞表輸出頭 + 交叉熵（不必實體化 `[T, V]` logits）、輸入／輸出權重綁定、
多 token 預測（MTP）的標籤與共享輸出頭、不跨文件的標籤。全部是 `kestrel_cuda::ops::loss::*`
的 op，check 對 CPU f64 參考，在 H200 上以 Nest `run ops` 驗證。

| 項目 | op／位置 | hosts |
| --- | --- | --- |
| C140 大詞表 CE | `loss/linear_cross_entropy`（`materialized`／`chunked`／`fused`，softcap） | gemma、qwen35、qwen4、deepseek、maverick、nemotron、huginn |
| C006 權重綁定 | 同上（head dW 累加進 embedding 的 F32 梯度）＋ `tiny` 的 `tie_word_embeddings` | gemma、huginn、qwen35 |
| C089 多 token 預測 | `loss/mtp_labels`（標籤、`depth_scales`、`heads_forward_backward`） | qwen4（深度 1）、deepseek（3）、nemotron（1） |
| C154（標籤部分） | `loss/mtp_labels::Boundary`、`data.label_boundary` | 全部 7 個 |

## 1. `loss/linear_cross_entropy`

```text
logits = x · Wᵀ                     x [T, D]、W [V, D]（BF16 運算副本或 F32）
z      = softcap ? c·tanh(logits/c) : logits      （softcap 在 softmax 之前）
loss  (+)= scale · Σ_t [ logsumexp(z_t) − z_t[target_t] ]      target = −1 忽略
dx    (+)= scale · (softmax(z) − onehot) · dz/dlogits · W       F32 [T, D]
dW    (+)= 同上ᵀ · x                                           F32 [V, D]，跨 chunk 以 cuBLAS β=1 累加
回傳 row_loss F32 [T]（未乘 scale，忽略列為 0）
```

- `scale` 同時乘 loss 與梯度：一般是 `1 / 有效 target 數`；MTP 深度 k 是 `weight_k / count_k`。
- softcap 導數 `1 − (z/c)²`（tanh 用 SFU：`1 − 2/(1+e^{2y})`，絕對誤差 ~1e-6；HF 在 BF16 做 softcap，
  相對誤差 4e-3）。
- logits／dlogits 存成 GEMM 的 dtype（訓練時 BF16，與 HF autocast 相同），softmax 全程 FP32。
- 不保存任何狀態：一次呼叫做完前向與反向，回傳時 logits 緩衝區已釋放。

變體（數學相同）：

| 變體 | 作法 | 額外峰值記憶體 |
| --- | --- | --- |
| `materialized` | 整個 `[T, V]` logits；三趟 CE kernel（`loss/cross_entropy` 的演算法，無 softcap 時逐位元相同，check 驗證） | `T·V·2` B |
| `chunked` | 每 `C` 列：GEMM → 三趟 CE（就地）→ `dx` 該段 → `dW` F32 累加 | `C·V·2` B |
| `fused` | `chunked` 的迴圈，CE 換成單一 online-softmax kernel：一趟讀出 max 與 sum，一趟讀寫梯度，softcap 與其導數在 kernel 內，BF16 16-byte 向量存取 | `C·V·2` B |

預設 `C`：logits 不超過 2 GiB 的最大 256 倍數列（gemma/qwen 4096、maverick 5120、deepseek/nemotron/huginn
8192），可用 `chunk_rows` 改。沒有做 CCE 式「GEMM epilogue 內算 CE」：實測 CE 已只佔 fused 的 3–14%，
瓶頸在 GEMM（見 §5）。

### API

```rust
use kestrel_cuda::ops::loss::linear_cross_entropy::{self as head_ce, Grads, HeadLoss, Variant};

let hl = HeadLoss::new(Variant::Fused)          // Materialized | Chunked | Fused
    .softcap(Some(30.0))                        // Gemma；其他 None
    .chunk_rows(None);                          // None = 預設（2 GiB logits）
let dx = gpu.empty(&[t, d], DType::F32)?;
let g = Grads {
    loss, loss_accumulate: false,               // loss: F32 [1]
    dx: &dx, dx_accumulate: false,              // 最後一層 norm 輸出的梯度
    dw: ps.grad(head), dw_accumulate: true,     // 參數梯度：一律累加
};
let row_loss = head_ce::forward_backward(gpu, &hl, &y_final, ps.w(head), &batch.targets, loss_scale, &g)?;
```

`head_ce::HOSTS`／`head_ce::host("gemma")` 列出各模型的 V、D、softcap、是否綁定、embedding √D、MTP 深度：

| host | V | D | softcap | 綁定 | embedding × √D | MTP 深度 |
| --- | --- | --- | --- | --- | --- | --- |
| gemma | 262144 | 1536 | 30 | 是 | 是（√1536，F32） | – |
| qwen35 | 248320 | 2048 | – | 是 | – | – |
| qwen4 | 248320 | 2048 | – | 否 | – | 1 |
| deepseek | 129280 | 5120 | – | 否 | – | 3 |
| maverick | 202048 | 5120 | – | 否 | – | – |
| nemotron | 131072 | 4096 | – | 否 | – | 1 |
| huginn | 65536 | 5280 | – | 是 | – | – |

## 2. C006 權重綁定

HF：`_tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}`，`lm_head.weight` 就是
embedding 張量，`named_parameters()` 只列一次。Kestrel 的作法（`tiny` 為範例）：

```rust
// 只登記一個參數；綁定時保留 BF16 副本給輸出頭 GEMM 用。
let embed = ps.add(gpu, "model.embed_tokens.weight", &[v, d], init, true, /*low_precision*/ tied)?;
let head = if tied { embed } else { ps.add(gpu, "lm_head.weight", &[v, d], init, true, true)? };
// 前向：embedding 讀 F32 master（Gemma scale = √D），輸出頭讀 ps.w(head)（BF16 副本）。
// 反向：先 head_ce（dw = ps.grad(head)，累加），再 embedding backward（同一個梯度 += scale·scatter(dx)）。
```

- 一個參數 → 一個 F32 梯度、一組 AdamW m/v、一次更新（`ParamStore` 不需改）。
- Gemma：`Gemma4TextScaledWordEmbedding` 只把 **embedding 輸出** 乘 `hidden_size**0.5`（以權重 dtype；
  F32 master 下是 F32 √D，BF16 權重下會變成 BF16 的 √D），**輸出頭不乘**。HF 註解提到 BF16 下
  √3072 會變 55.5。
- 其他 host 的 embedding 不縮放（qwen3_5、qwen4、deepseek_v4、llama4、nemotron_h 的 HF 程式碼皆然）。
- check（`tied <host>`）：同一個梯度緩衝區 = 只跑 head 的 dW + 只跑 embedding 的 dW（逐位元），且等於
  CPU f64 的「head dW + √D·scatter(dx)」。
- `tiny`：`model_config.tie_word_embeddings: true`（`configs/tiny/tied.yaml`），HF 對照
  `LlamaForCausalLM(tie_word_embeddings=True)`；`hf_trainer` 載入時不把 tied key 當缺漏。

## 3. C089 多 token 預測與 C154 標籤

```rust
use kestrel_cuda::ops::loss::mtp_labels::{self as labels, Boundary, Depth};

// 深度 k 的 target：tokens[t + 1 + k]，同一列內，Document 時還要同一文件，否則 −1。
let tgt_k = labels::build(gpu, &batch.tokens, &batch.doc_start, batch.s, k, Boundary::Document)?;
// MTP 模組 k（1 起算，DeepSeek-V3 編號）的輸入 token = labels(depth k−1)（−1 → embedding 零列、無梯度）。
let ids_k = labels::build(gpu, &batch.tokens, &batch.doc_start, batch.s, k - 1, Boundary::Document)?;
// 每深度各自平均再乘權重：scale_k = weight_k / count_k（count 由 host 端 doc_lengths 算，不需同步）。
let counts: Vec<usize> = (0..=depth).map(|k| labels::count(&batch.doc_lengths, batch.b, batch.s, k, policy)).collect();
let scales = labels::depth_scales(&[1.0, 0.1, 0.1, 0.1], &counts);   // 例：deepseek λ=0.3 → 0.3/3
// 共享輸出頭：所有深度累加到同一個 dW，loss 也加總；每個深度的 logits 在下一深度前釋放。
labels::heads_forward_backward(gpu, &hl, ps.w(head), &[
    Depth { x: &y_main, targets: &batch.targets, scale: scales[0], dx: &dy_main },
    Depth { x: &y_mtp1, targets: &tgt_1, scale: scales[1], dx: &dy_mtp1 },
    // ...
], loss, ps.grad(head), true)?;
```

- 主頭（depth 0）與各 MTP 深度共用 `lm_head`（及 embedding）：一個 F32 梯度、一次更新。MTP 的
  transformer 區塊、norm、投影由模型組實作；此處只給標籤、權重與共享頭迴圈。
- 深度不縮減：qwen4 1、deepseek 3、nemotron 1。HF 的 qwen4／deepseek_v4／nemotron_h 都不訓練 MTP
  （載入時忽略 `mtp.*`），所以標籤定義依 DeepSeek-V3 論文（模組 k 在位置 t 預測 t+1+k，損失 λ/D·Σ_k L_k，
  λ = 0.3 → 0.1）與 Megatron MTP（各深度 loss mask 隨標籤一起平移，`mtp_loss_scaling_factor` 預設 0.1，
  除以深度數）。權重是設定值，由模型組依各自訓練配方給。

### 文件邊界策略（`Boundary`）

| 策略 | 規則 | 對應 |
| --- | --- | --- |
| `Row`（預設） | 標籤只在列尾停；EOS 的 target 是下一份文件的第一個 token | 目前 `HostBatch` 的 targets（逐位元相同）；HF `ForCausalLMLoss` 對 packed 列也這樣算（`position_ids` 只遮注意力，不遮 loss）。**7 個 host 的 HF 參考都是 `Row`** |
| `Document` | 標籤不跨文件：每份文件最後 `1 + depth` 個 token 沒有 target | YAML `correctness.packing`「標籤不跨界」；MTP 在 packed 資料上的建議設定 |

- 訓練器：`data.label_boundary: document`（需 `data.eos` 與 `data.doc_masking`）把 depth 0 targets 換成
  `Document`；預設 `row`，`tiny` 與 00 的對照不受影響。HF 端 `hf_trainer` 對同一設定把每個 EOS 之後的
  label 設為 −100，兩邊的有效 target 數相同。
- 選哪個是模型組的決定：要與 HF 逐步對照用 `row`；要符合 YAML packed 規則用 `document`。

## 4. 驗證（H200，Nest）

| 執行 | commit | 內容 | 結果 |
| --- | --- | --- | --- |
| `06d13bf733a345c0825a1a8ff3b30cd6` | cb75fee | `run ops loss/linear_cross_entropy loss/mtp_labels loss/cross_entropy` + 兩個 bench | **27/27 check 通過** |
| `9438e730f62146fc8d8e2e2b784cea6d` | 056ec36 | 第一輪 | 19/20；tied huginn 的 loss 差 1.6e-4 > 1e-4：測試資料讓自身 token 的 logit ≈ 110（不實際），已改成 ≈ 8 |
| `c1635df417ab4a0ab2919275711d9bed` | 33427b9 | `run parity` tiny：綁定輸出頭 + packed 文件（eos 0、平均 512）+ `label_boundary: document`；候選 materialized／chunked／fused（`head_loss`，chunk 2048） | 4 個 Rust 候選 **strict 與校準都通過**；負對照 `skip-update:25`、`drop-row:10` 都抓出 |

`run parity`（50 次有效更新，HF FP32／BF16 ×4／eager 對 Rust BF16）細節：

- 綁定後 38 個張量（沒有 `lm_head.weight`），HF `LlamaForCausalLM(tie_word_embeddings=True)` 的
  `named_parameters()` 也是 38 個；ΔW、step-1 梯度、AdamW m／v 都在容差內（最差比值 0.83–0.997），
  `model.embed_tokens.weight` 的梯度含 head 與 embedding 兩部分 → C006 經 `ParamStore`／AdamW 端到端驗證。
- 標籤：Rust `data.label_boundary: document` 與 HF 在 EOS 後設 −100 的 loss 每步差 ≤ 6.0e-4（界限 1.4e-3）。
- `loss/linear_cross_entropy` 進訓練：materialized 與原本的 GEMM + `loss/cross_entropy` 路徑 step-1 梯度與
  50 步後權重 38/38 逐位元相同；chunked、fused 不逐位元（dW 分段累加、CE 演算法不同），但都通過 HF 對照
  （loss 差 5.5e-4／6.0e-4，grad norm 差 6.9e-3／1.29e-2，界限 2.5e-2）。
- 步時（tiny，V=8192，不是本 op 的目標尺寸）：原路徑 5.30 ms、materialized 5.28、chunked 5.37、fused 5.33；
  HF BF16 13.6 ms。
- HF 自己的第 3 次 BF16 重跑不過 strict（`input_layernorm` 的 v），與 00 交接記錄的 strict 雜訊相同；
  判定用校準容差。

`loss/linear_cross_entropy` check（每個案例三個變體都比）：

- CPU f64 參考，**原生 V、D**、T = 37（chunk 16 → 16、16、5 列，含 5 個忽略列、重複 id、id 0 與 V−1），
  模擬 GPU 的 BF16 logits／dlogits 捨入：loss 相對誤差 ≤ 1e-4；對未捨入 logits ≤ 5e-3；`dx` 全部、
  `dW` 抽樣列（所有 target 列 + 256 隨機列 + 0、1、V/2、V−1）rel-norm ≤ 3e-3。
  W 由 hash 在 GPU 與 CPU 各自生成（同一位元），CPU 不需存 V×D。
- chunked／fused 的整個 `dW` 對 materialized（GPU 上比）rel-norm ≤ 1e-2。
- 案例：gemma（softcap 30，logit std 3 與 40；40 時另驗「拿掉 softcap 的 loss 差異 > 0.1」作負對照）、
  qwen35/qwen4（同 V、D）、deepseek、maverick、nemotron、huginn；小尺寸 V=1000（純量路徑）與 1024（向量路徑）
  的 BF16 與 F32。
- 三趟 CE kernel 與 `loss/cross_entropy` 逐位元相同（BF16、F32）；`loss`／`dx`／`dW` 的累加旗標。
- 綁定：gemma（×√1536）、qwen35、huginn，見 §2。
- CPU 的參考本身另有單元測試：softcap 下對有限差分（`cargo test`）。

`loss/mtp_labels` check：

- YAML packed（1×8192）、同長度切成 4×2048（文件在列尾被切）、未 packed 2×4096；depth 0–3、兩種策略：
  host 版、device kernel 都等於逐文件走訪的參考；有效數 = `count(doc_lengths)`；`Document` 時沒有任何標籤跨文件
  （`Row` 時 YAML 佈局下 depth 0–3 各有 20／39／57／74 個跨文件標籤）。
- 替換第 4、5、13、17、20 份文件的 token：`Document` 下其他文件的標籤全不變；`Row` 下必定改變（正對照）。
- 共享頭（qwen4 主頭+1、deepseek 主頭+3、nemotron 主頭+1，原生 V、D，T=591 / 11 份短文件）：共享 dW =
  各深度單獨 dW 之和（rel-norm ≤ 1e-6）、總 loss = 各深度加權 loss 之和、各深度 dx 與單獨執行逐位元相同、
  所有深度的峰值 = 單一深度的峰值（差 2.5 KB 的 row_loss，logits 逐深度釋放）。

## 5. Benchmark（H200，BF16，`06d13bf7`，中位數 ms，20 次）

T = 8192，head GEMM 3 次 `2·T·V·D`；TFLOP/s 以 `6·T·V·D / 時間` 計：

| host (V, D) | materialized | chunked | fused | fused TFLOP/s | 只有 GEMM | 三趟 CE | online CE | 峰值 MiB mat./fused |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemma (262144, 1536, cap 30) | 39.90 | 40.42 | **34.84** | 568 | 30.19 | 13.48 | 4.71 | 4160 / 2048 |
| qwen35 (248320, 2048) | 45.83 | 46.66 | **40.87** | 612 | 37.92 | 11.65 | 3.22 | 3880 / 1940 |
| qwen4 (248320, 2048) | 46.04 | 46.34 | **40.77** | 613 | 38.09 | 11.65 | 3.22 | 3880 / 1940 |
| deepseek (129280, 5120) | 53.03 | 53.16 | **49.76** | 654 | 48.47 | 6.16 | 1.66 | 2020 / 2020 |
| maverick (202048, 5120) | 81.07 | 84.18 | **78.46** | 648 | 77.12 | 9.52 | 2.67 | 3157 / 1973 |
| nemotron (131072, 4096) | 43.35 | 43.97 | **40.82** | 646 | 39.45 | 6.25 | 1.67 | 2048 / 2048 |
| huginn (65536, 5280) | 26.50 | 26.90 | **26.15** | 650 | 24.22 | 3.27 | 0.87 | 1024 / 1024 |

端點（只改傳給輸出頭的列數）：

| host | T | materialized | chunked | fused | 峰值 MiB mat./fused |
| --- | --- | --- | --- | --- | --- |
| huginn | 2048 | 6.92 | 6.99 | 6.55 | 256 / 256 |
| huginn | 8192 | 26.50 | 26.90 | 26.15 | 1024 / 1024 |
| huginn | 32768 | 105.87 | 108.28 | 102.10 | 4096 / 2048 |
| gemma | 2048 | 10.56 | 10.74 | 9.32 | 1024 / 1024 |
| gemma | 8192 | 39.90 | 40.42 | 34.84 | 4160 / 2048 |
| gemma | 32768 | 164.39 | 160.10 | 138.71 | 16384 / 2048 |

gemma T=8192 fused 的 chunk 掃描：C=1024 39.72 ms（512 MiB）、2048 36.29、4096 34.84、8192 34.34（4096 MiB）。

MTP 共享頭（fused，T=8192）：qwen4 主+1 79.66 ms、deepseek 主+3 195.32 ms、nemotron 主+1 79.78 ms；
峰值與單一深度相同（2004／2020／2048 MiB）。標籤 kernel 8192 token 0.01 ms。

瓶頸與改善：

- 原本（materialized，`tiny` 的路徑）CE 三趟 kernel 只有 1.3–1.4 TB/s，佔 13–29% 時間。fused 的 online
  kernel 到 3.7–3.9 TB/s（無 softcap，接近 HBM 上限）；gemma 的 softcap 原用 `tanhf` 是 2.25 TB/s（5.71 ms），
  改成 SFU 公式後 2.73 TB/s（4.71 ms）。fused 比 materialized 快 6–14%（大詞表）、記憶體減半到 1/8。
- 現在 fused 的 86–97% 是三個 cuBLAS GEMM（656–702 TFLOP/s，H200 BF16 峰值的 66–71%）。再往上要改
  GEMM（cuBLASLt 演算法選擇、dW 的 F32 β=1 讀寫、CE 與下一段 GEMM 用第二條 stream 重疊），
  屬 `gemm/cublas` 共用層，未做。
- chunk 越大 GEMM 越有效率（dW 每段要讀寫一次 F32 `V×D`）；預設 2 GiB 的 logits 預算在 gemma 上比
  C=8192 慢 1.5%，省 2 GiB。

## 6. 重跑

```bash
L="uv run --locked --no-default-groups --group dispatch python -m kestrel.launch"
git checkout <commit>
$L run ops loss/linear_cross_entropy loss/mtp_labels loss/cross_entropy --experiment 00.5-common \
    --bench loss/linear_cross_entropy --bench loss/mtp_labels --iters 20
# 單一形狀：--bench loss/linear_cross_entropy:V=262144,D=1536,T=8192,cap=30,C=4096,variant=2
$L run parity --config configs/tiny/tied_doclabels.yaml \
    --candidates configs/tiny/tied_doclabels_materialized.yaml,configs/tiny/tied_doclabels_chunked.yaml,configs/tiny/tied_doclabels_fused.yaml
cargo test --workspace --locked      # 本機：CPU 參考對有限差分、標籤對逐文件參考、data.label_boundary
```

## 7. 共用檔案的改動（皆為新增、預設不變）

- `crates/kestrel-models/src/tiny/mod.rs`：`tie_word_embeddings`（預設 false）、`head_loss` /
  `head_chunk_rows`（預設沒有 → 原本的 GEMM + `loss/cross_entropy` 路徑）；`describe` 多 `head_loss` 欄位，
  `tie_word_embeddings` 改成反映設定。
- `crates/kestrel-engine/src/{config,data}.rs`：`data.label_boundary`（預設 `row`）、
  `HostBatch::apply_label_boundary`。
- `src/kestrel/reference/tiny.py`：`tie_word_embeddings` 取自 describe；`src/kestrel/hf_trainer.py`：
  綁定時不把 tied key 當缺漏、`label_boundary="document"` 時遮 EOS 後的 label；`tasks/parity.py` 傳入
  `label_boundary`。
- 新設定：`configs/tiny/tied.yaml`、`tied_doclabels{,_materialized,_chunked,_fused}.yaml`。

## 8. 缺口

- MTP 的標籤與權重以 DeepSeek-V3 論文與 Megatron MTP 為準：三個 host 的 HF 程式碼都不訓練 MTP，各家實際
  權重（λ）與 packed 時的標籤處理沒有可對照的官方訓練碼，由模型組確認。
- 沒有做 GEMM epilogue 內的 CE 融合（CCE 式）；依實測 CE 已不是瓶頸。
- huginn 的綁定與 V、D 取自 YAML（`tied_head_ce`）；HF 本機沒有 huginn 原始碼可核對。

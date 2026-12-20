# 00.5 包 G：多路殘差、N-gram 查表、文件邊界（C016、C018、C154）

給 01–07 模型組。三項共用實作的介面、格式、各模型怎麼接、重跑指令與結果。模型特有的公式
（Qwen4 的閘、DeepSeek 的 Sinkhorn、雜湊參數）留在模型組，這裡只做共用的資料操作。

| 項目 | 位置 | hosts |
| --- | --- | --- |
| C016 多路殘差 | `crates/kestrel-cuda/kernels/residual/streams/`（`ops::residual::streams`） | qwen4 gated residual R=4 D=2048、deepseek mHC R=4 D=5120 |
| C018 N-gram 查表 | `crates/kestrel-cuda/kernels/embedding/ngram/`（`ops::embedding::ngram`） | qwen4 16×128、deepseek Engram 24×256 |
| C154 文件邊界 | `crates/kestrel-cuda/src/registry.rs`（`registry::packed`） | 全部 7 個 |
| HF 對照 fixture | `src/kestrel/fixtures/streams_docs.py` → `kernels/residual/streams/hf_*.txt`、`kernels/embedding/ngram/hf_qwen4_ids.txt` | |

## C016 `residual/streams`

殘差狀態 `x [T, R, D]`（F32 或 BF16，`R ≤ 4`，`D % 4 = 0`）。三個資料操作，正反向都有，全部決定性
（需要歸約的 kernel 一個 block 一個 token，固定歸約順序）。

| 函式 | 計算 | 反向 |
| --- | --- | --- |
| `expand(gpu, e, x)` | `x[t,r] = e[t]` | `read_backward(.., Coef::One, ..)` 或 `read(dx, Coef::One)` 得 `de = Σ_r dx` |
| `read(gpu, x, coef, scale, h)` | `h[t] = scale · Σ_r A[t,r,(d)] · x[t,r]` | `read_backward(gpu, dh, x, coef, scale, dx, accumulate_dx, dcoef)` |
| `write(gpu, x, &Update{mix, gate, branch}, out, stats, copy)` | `out[t,r] = (Σ_s M[t,s,r] x[t,s] 或 x[t,r]) + b[t,r] · y[t]` | `write_backward(gpu, g, x, &update, dstats, &UpdateGrads{..})` |

- `Coef::One`、`Coef::PerStream(&[T,R] F32)`、`Coef::Elementwise(&[T,R,D] F32|BF16)`。
- `mix` 是 DeepSeek `comb` 的版面 `[T, R_in, R_out]`（`combᵀ @ residual` 直接傳 `comb`）。`gate` `[T,R]` F32，
  `branch` `[T,D]` F32 或 BF16。`out` 可以就是 `x`（原地）。
- `stats`（選用，`[T,R]` F32）：`Σ_d out²`（以實際存下的值計），`copy`（選用，BF16 `[T,R,D]`）：下一個係數
  GEMM 的輸入。兩者省掉下一個子層再讀一次整個狀態。反向給 `dstats` 時 kernel 內重算 `out` 加上 `2·dss·out`。
- `write_backward` 的 `dx` 可以就是 `g`（原地）；沒有 `mix` 也沒有 `dstats` 時 `dx = g`，傳 `None` 直接沿用 `g`。
- 梯度一律 F32；`Coef::Elementwise` 的 `dA` 用 A 的 dtype。

### Qwen4（`Qwen4MoeTextGatedResidual`，hc_count 4）

```rust
use kestrel_cuda::ops::residual::streams::{self as rs, Coef, Update, UpdateGrads};
rs::expand(gpu, &embeds, &x)?;                                   // hidden.repeat(1,1,R)
// 每個子層：模型算 xn = hc_norm(x)（每路 RMSNorm，可用 write 的 stats），
// a = sigmoid(up(silu(down(xn)/R)))、inj = 2·sigmoid(inject(xn)/R)
rs::read(gpu, &xn, Coef::Elementwise(&a), 1.0 / R as f32, &h)?;  // mixed_input = mean_r(a ⊙ xn)
// y = attention / linear_attn / MoE(h)
rs::write(gpu, &x, &Update { mix: None, gate: Some(&inj), branch: Some(&y) }, &x, Some(&ss), None)?;
// 下一個 hc_norm：xn = x · rsqrt(ss[t,r]/D + eps) · (1 + w)
// 反向：write_backward(g, x_old, .., UpdateGrads{dgate, dbranch, ..})（dx = g），
//       read_backward(dh, xn, Elementwise(a), 1/R, Some(dxn), .., Some(da))
// 最後 hyper_connection_mixer：read(xn, Elementwise(a), 1/R)
```

PLE n-gram 注入（`hidden + ple(...)`）也是 `write`（無 mix、gate 全 1 或模型算的閘）。

### DeepSeek-V4（`DeepseekV4HyperConnection`，hc_mult 4，Sinkhorn 20）

```rust
rs::expand(gpu, &embeds, &x)?;                                    // unsqueeze(2).expand
// 模型算 pre/post/comb：mixes = rsqrt(Σ_r ss/(R·D) + eps) · (x_bf16 @ fnᵀ)，sigmoid、softmax、Sinkhorn
rs::read(gpu, &x, Coef::PerStream(&pre), 1.0, &h)?;              // collapsed = Σ_r pre · x
// y = attn(input_layernorm(h))
rs::write(gpu, &x, &Update { mix: Some(&comb), gate: Some(&post), branch: Some(&y) }, &x_next, Some(&ss), Some(&x_bf16))?;
// 反向：write_backward(g, x, .., UpdateGrads{dx: Some(&g) /*原地*/, dmix, dgate, dbranch})
//       read_backward(dh, x, PerStream(pre), 1.0, Some(&g), true, Some(&dpre))
// HyperHead：read(x, PerStream(pre_head), 1.0)
```

Engram 的 `h + gate[t,r] · value[t]` 是 `write`（無 mix，`gate = Engram 閘`，`branch = value`）。

## C018 `embedding/ngram`

Qwen4 的 `Qwen4MoeTextNGramEmbedding` 與 DeepSeek `engram.py` 用同一種規則：當前 token 與同文件內前
`N−1` 個 token 依序乘上 multiplier 後 XOR，對每個（n-gram 階、head）取一個質數的餘數再加 offset。共用部分：

| 函式 | 說明 |
| --- | --- |
| `NgramHash { n, heads, pad, mult, modulus, offset }` | 規則參數（模型給）。`lookups() = (N−1)·heads`、`rows()`、`host_ids`、`host_contexts`、`upload` |
| `contexts(gpu, tokens, positions, map, n, pad, ctx)` | `ctx[t,k]`：同文件第 k 個前 token（k=0 是自己），文件開頭前填 `pad`；`map` 選用（DeepSeek 壓縮 token 表） |
| `hash(gpu, tokens, positions, map, &dev_hash, ids)` | `ids [T, L]` I32，與 `host_ids` 逐位相同 |
| `gather(gpu, ids, L, table, Combine::Concat\|Sum, scale, out)` | table F32/BF16 `[V, W]`（W ≤ 512），out `[T, L·W]` 或 `[T, W]` F32/BF16 |
| `IdGroups::new(ids, V, chunk)` | 主機端分組（依 (id, p) 排序，O(n log n)，與表大小無關），附 `unique_ratio()`、`hottest`、熱列切塊計畫 |
| `backward(gpu, &groups.upload(gpu)?, dout, L, W, combine, scale, GradTarget::Dense(&dtable)\|Sparse(&rows))` | 決定性 scatter-add：dense `[V,W]` 累加，或 sparse `[U,W]`（每個不同 id 一列，搭配 `groups.uniq`） |

- 文件邊界只看 `positions`（`DocLayout::positions` 或訓練批次的 `positions`）：`positions[t] < k` 的槽位填 pad，
  所以 hash 不跨文件（C154）。Qwen4：`pad = eos`，`DocLayout::from_tokens(.., Some(eos))` 與 HF
  `_shift_right_ignore_eos` 的分段一致（eos 屬於它結束的那份文件）。
- 參數：`ngram::qwen4_like(vocab, n, heads, base, layer, seed, pad)` 照 HF 轉寫（splitmix64 multiplier、第 g+1 個
  ≥ base 的質數、累加 offset），check 驗證與 HF buffer 完全相同；這是測試用轉寫，正式參數由 qwen4 組持有。
  DeepSeek 的 multiplier（`seed 10007·layer_id` 的 RNG）、質數與壓縮 token 表由 deepseek 組依 `engram.py` 填入
  同一個 `NgramHash`。
- 熱列：同一 id 超過 `chunk`（`DEFAULT_CHUNK = 64`）個位置時分塊並行加總，再依塊序合併；`chunk = 0` 是一個 warp
  做完一個 id（基準）。兩者都決定性（同輸入逐位相同），但彼此加總順序不同。
- 分組在主機做（與 `embedding/lookup::TokenGroups` 同樣的資料流程：批次載入時算好 ids 與分組再上傳）。

## C154 `registry::packed`

`DocLayout`（`b` 列 × `s` token）：`positions`、`doc_start`（列內）、`cu_seqlens`、`doc_id`、`lengths`。

| 建構 / 方法 | 用途 |
| --- | --- |
| `DocLayout::single_row(&YAML_DOC_LENGTHS)`、`rows(lengths, s)`、`unpacked(b, s)` | 測試版面（YAML packed 長度總和 8192） |
| `DocLayout::from_tokens(tokens, b, s, eos)` | 與訓練批次（`HostBatch::from_rows`）相同的切法，`crates/kestrel-engine/tests/doc_layout.rs` 驗證逐位相同 |
| `n_docs()`、`doc_range(d)`、`is_doc_end(t)`、`doc_end_mask()`、`global_doc_start()` | 文件範圍、末 token 遮罩、全域文件起點 |
| `targets(tokens, ignore)` | 不跨文件的下一 token 標籤（文件末 token 設 `ignore`）。注意訓練批次目前在 eos 處仍預測下一文件首 token，只在列尾忽略 |
| `upload(gpu) -> DeviceDocLayout` | `positions`、`doc_start`、`cu_seqlens`（varlen attention）、`doc_id`、`doc_end`（I32）、`n_docs`、`max_len` |

隔離測試工具 `registry::packed::isolation::check(name, &layout, Tolerance, replace, |run| ...)`：closure 依 `run.layout`
與 `run.tokens`（全域 token 索引）、`run.alt`（是否用替代輸入）執行 op，回傳 `Output::per_token(name, rows)` 或
`Output::summed(name, tensor)`。工具檢查：(1) 每份文件單獨執行 = packed 執行（逐 token 列；summed 為各文件和），
(2) 把第 d 份文件換成替代輸入，其他文件的輸出不變（預設 d 走過除最後一份外的所有文件）。
`Tolerance::exact(summed_atol, summed_rtol)` 要求逐位相同。範例見 `residual/streams` 與 `embedding/ngram` 的
`isolation_case`；attention、RoPE 位置、卷積、遞迴狀態、標籤各組在自己的 op 裡呼叫。

## 重跑

```bash
L="uv run --locked --no-default-groups --group dispatch python -m kestrel.launch"
$L run ops residual/streams embedding/ngram --experiment 00.5-common \
    --bench residual/streams --bench embedding/ngram --iters 30 --time 1:00:00
# 單一形狀：--bench residual/streams:T=8192,D=5120,BF16=0   --bench embedding/ngram:T=8192,M=2,P=1000003
cargo test --workspace --locked          # 本機：DocLayout、隔離工具、CPU 參考 vs 有限差分、HF fixture、主機 hash
make kernels                             # 本機 NVRTC sm_90 編譯
/home/nathan/kestrel/.venv/bin/python -m kestrel.fixtures.streams_docs   # 於 src/ 下，重產 HF fixture（需 torch + transformers）
```

## 驗證內容（`check`）

- `residual/streams`：read（三種係數、h F32/BF16）、write（mix/無 mix、stats、BF16 copy、原地）與全部梯度
  （dx 累加、dA、dM、db、dy、dss、dx 原地覆蓋 g）對 CPU f64；qwen4 `T=64/8192 D=2048`、deepseek `T=32/8192 D=5120`
  （T=8192 時 CPU 參考取每 61 個 token 抽樣）、奇數寬度與 R=1–3；兩次執行逐位相同；expand 與其反向；
  HF Qwen4 gated residual（attn、mlp、mixer）與 HF DeepSeek mHC（attn、ffn、HyperHead，Sinkhorn 20）以這些 op
  組成後前向與 torch fp64 autograd 梯度相符；write stats 重建 Qwen4 hc_norm 與 DeepSeek ffn_hc mixes；
  YAML packed 文件隔離。
- `embedding/ngram`：HF Qwen4 ids（真實 vocab 248320、N=3、8 heads、base 2e7、兩個 PLE layer）主機與裝置逐位相同；
  contexts/hash（N=4、token map）不越過文件起點；gather/backward 對 CPU f64：qwen4 16×128、deepseek 24×256
  （N=3、12 heads 的假設切法）、T=2048/8192、id 模式 corpus/uniform/hot、BF16/F32 表與梯度、concat/sum、
  dense/sparse、分塊與否、逐位重現；YAML packed 文件隔離（ids、rows、dtable）。

## 結果

H200 SXM，`experiments/00.5-common/nest/`：

| execution | commit | 結果 |
| --- | --- | --- |
| `7fae7b2e01f64a3e95a205e8e673c6b4` | 34e0875 | **全部通過**：`residual/streams` 16/16、`embedding/ngram` 15/15；ngram bench |
| `62bd21a652594cd8b70a1e8170bac47f` | d25327b | streams 15/16（HF DeepSeek fixture 的 atol 1e-6 對 F32 太緊：F32 對 fp64 誤差到 8e-6；改為 2e-5 後通過）、ngram 15/15；streams 與 ngram bench |

每個 host 的通過狀態（7fae7b2e）：

| 項目 | qwen4 | deepseek | 其他 host |
| --- | --- | --- | --- |
| C016 | op 層 D=2048（T=64、8192）+ HF `Qwen4MoeTextGatedResidual` 組合前向/梯度 ✔ | op 層 D=5120（T=32、8192）+ HF mHC（Sinkhorn 20、HyperHead）前向/梯度 ✔ | — |
| C018 | HF ids 逐位相同、16×128 gather/bwd（corpus/uniform/hot、T=2048/8192）✔ | 24×256 gather/bwd 同上 ✔（縮表；head 切法假設） | — |
| C154 | ngram 與 streams 的 YAML packed 隔離 ✔，DocLayout = 訓練批次切法 ✔ | 同左 | 共用 DocLayout 與隔離工具已交付；attention、RoPE、conv、GDN、labels 的隔離 check 由各包自行呼叫 |

### Bench：`residual/streams`（T=8192、R=4，μs / GB/s，62bd21a6）

| 操作 | D=2048 F32 | D=2048 BF16 | D=4096 F32 | D=5120 F32 | D=5120 BF16 |
| --- | --- | --- | --- | --- | --- |
| read per-stream（deepseek pre） | 78 / 3867 | 50 / 3336 | 149 / 4063 | 184 / 4099 | 116 / 3620 |
| read elementwise BF16 gate（qwen4） | 106 / 4104 | 76 / 3966 | 206 / 4232 | 256 / 4254 | 180 / 4200 |
| read bwd per-stream（dx、dpre） | 173 / 3496 | 148 / 3184 | 331 / 3648 | 411 / 3671 | 349 / 3366 |
| read bwd elementwise（dx、da） | 229 / 3810 | 206 / 3592 | 455 / 3839 | 565 / 3860 | 503 / 3669 |
| write mix（deepseek post/comb） | 162 / 3533 | 106 / 2840 | 295 / 3874 | 361 / 3950 | 225 / 3354 |
| write mix + stats + BF16 copy | 202 / 3493 | 145 / 3019 | 370 / 3808 | 454 / 3883 | 310 / 3518 |
| write inject（qwen4 / Engram） | 150 / 3810 | 92 / 3286 | 281 / 4060 | 347 / 4111 | 206 / 3672 |
| write bwd mix（dx、dcomb、dpost、dy） | 247 / 3674 | 257 / 2999 | 438 / 4138 | 541 / 4189 | 541 / 3570 |
| write bwd inject（dinj、dy；dx = g） | 132 / 2788 | 132 / 2802 | 212 / 3484 | 254 / 3640 | 252 / 3657 |
| expand | 86 / 3522 | 50 / 3345 | 166 / 3633 | 207 / 3643 | 117 / 3591 |

都是記憶體頻寬受限，2.8–4.3 TB/s（H200 峰值 4.8）。寬度效應：同一 op 從 D=2048 到 4096/5120，F32 狀態的
GB/s 提高 5–30%（D=2048 每個 token 的 block 只跑兩輪，歸約與排程開銷佔比較大）。`stats + copy` 多寫一份 BF16、
省掉下一個子層再讀整個狀態（F32 D=5120 時讀一次狀態約 165 μs）。

### Bench：`embedding/ngram`（縮小的本機表：每 head 1 000 003 列，BF16 表，F32 梯度；7fae7b2e）

| 形狀 | T | id 模式 | 唯一列比 | 最熱列更新數 | gather μs | bwd dense μs（分塊 / 一 warp 一 id） | bwd sparse μs | 主機分組 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen4 16×128（V=16.0M） | 2048 | corpus | 0.986 | 7 | 11.6 | 16.7 / 16.7 | 13.8 | 0.88 |
| | 2048 | hot | 0.597 | 9829 | 11.5 | 28.1 / 1224 | 26.3 | 0.58 |
| | 8192 | corpus | 0.970 | 23 | 31.8 | 87.0 / 87.0 | 63.7 | 3.86 |
| | 8192 | uniform | 0.996 | 3 | 32.0 | 88.8 / 88.6 | 64.8 | 2.78 |
| | 8192 | hot | 0.596 | 39417 | 30.4 | 89.8 / 9693 | 74.8 | 2.53 |
| deepseek 24×256（V=24.0M） | 2048 | corpus | 0.986 | 7 | 24.5 | 50.3 / 49.7 | 32.2 | 1.02 |
| | 2048 | hot | 0.598 | 14740 | 23.7 | 64.7 / 5332 | 54.7 | 0.90 |
| | 8192 | corpus | 0.970 | 23 | 82.7 | 176.1 / 175.9 | 110.1 | 5.96 |
| | 8192 | uniform | 0.994 | 3 | 82.8 | 179.7 / 179.6 | 112.0 | 4.42 |
| | 8192 | hot | 0.596 | 59116 | 77.5 | 157.2 / 22246 | 116.5 | 3.93 |

hash（contexts + ids）10–14 μs。最大的實測瓶頸是熱列反向：一個 warp 依序加完一個 id 時，deepseek T=8192 hot
要 22.2 ms。改成分塊（64 個位置一塊）後 334 μs（62bd21a6），再把各塊部分和的合併從單一 warp 改成每個熱 id
一個 16-warp block（固定順序）後 157 μs（7fae7b2e），比 uniform 還快（唯一列少）；整體快 141 倍，仍逐位可重現。
主機分組（排序 196k 個 (id, p)）3–6 ms，單核；批次載入時與 GPU 重疊即可（11-bit LSD radix 實測不比 pdqsort 快）。

## 缺口（未驗證，不算通過）

- **Engram 原表**：DeepSeek Engram 每層 384M 列 × 256（BF16 共 393 GB），單卡放不下。本包只在縮小的本機表
  （每 head 約 1M 列）上驗證與量測；分片或 offload 的完整表、遠端比例、prefetch 等待、梯度回傳通訊都未驗證。
  YAML 規定縮表不能代替原工作量，這部分列為缺口。
- **Qwen4 n-gram 原表大小**（約 41 GB BF16）在單卡可放，但 dense F32 梯度與 optimizer state 另計；本包量測用縮表。
- **DeepSeek Engram 的 head 切法**：24 lookups/token 以 N=3、12 heads 假設；實際 `n_heads`、`max_ngram_size`、
  壓縮 token 表與 FP8 表格式（推論碼用 float8 + scale）由 deepseek 組確認。
- 係數計算（Sinkhorn、gates、norm、projection）與其反向不在本包；只驗證到「係數為葉節點」的梯度。
- 單卡；EP / 資料平行不在範圍。

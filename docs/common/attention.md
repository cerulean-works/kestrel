# 00.5 共用元件 A：attention（`attention/flash`）

涵蓋 C001 GQA、C008 滑窗注意力、C009 共用 KV，以及 C154 的注意力部分（文件遮罩）。
一個 op：`crates/kestrel-cuda/kernels/attention/flash/`（`flash.cuh` 共用 device 程式、
`fwd.cu`、`bwd.cu`、`mod.rs`）。不改 `attention/naive` 與其他既有 op 的介面。

## API

```rust
use kestrel_cuda::ops::attention::flash::{self, Config, Heads, Targets};

let cfg = Config::new(Heads { b, s, hq, hkv, dh })   // scale 1/sqrt(dh)、無滑窗
    .window(w)                                        // 可選：滑窗 W（含 query 本身），0 = 無
    .scale(1.0);                                      // 可選：softmax scale（Gemma 4 用 1.0）

let (out, saved) = flash::forward(gpu, &cfg, &q, &k, &v, &doc_start, sinks)?;   // sinks: Option<&Tensor>
let grads = flash::backward(gpu, &saved, &dout)?;          // 新 BF16 dQ、dK、dV（dsinks 若有 sinks）
flash::backward_into(gpu, &saved, &dout, &Targets {       // 寫進呼叫端的緩衝
    dq: &dq, dk: &dk, dv: &dv,                              // dk/dv 可為 BF16 或 F32；可為同一張量（K == V）
    accumulate: true,                                       // 共用 KV：加到既有梯度上
    dsinks: Some(&dsinks),                                  // 參數梯度，一律累加
})?;
flash::forward_into(gpu, &cfg, &q, &k, &v, &doc_start, sinks, &out, &lse)?;   // 呼叫端緩衝
flash::forward_flops(&cfg, &doc_lengths);                 // 4·Dh·可見對·Hq（反向約定 2.5×）
flash::visible_pairs(&doc_lengths, window);
```

| | 張量 | 形狀 | dtype |
|---|---|---|---|
| in | `q` | `[B, Hq, S, Dh]`（`position/rope` 的輸出） | BF16 |
| in | `k`, `v`（可為同一張量） | `[B, Hkv, S, Dh]`，`Hkv` 整除 `Hq` | BF16 |
| in | `doc_start` | `[B*S]`，列內第一個可見 key | I32 |
| in | `sinks`（可選） | `[Hq]`，每頭 sink logit | F32 |
| out | `out` | `[B*S, Hq*Dh]`（直接接 o_proj） | BF16 |
| saved | `q`, `k`, `v`, `out`（Rc 參照，不複製）、`lse` | `lse: [B, Hq, S]`（自然對數） | F32 |
| grad | `dq` | `[B, Hq, S, Dh]` | BF16 |
| grad | `dk`, `dv`（已對 query 頭組加總） | `[B, Hkv, S, Dh]` | BF16 或 F32 |
| grad | `dsinks` | `[Hq]` | F32 |

head dim：64、96、128、256、512（其他值 panic）。只支援 BF16 輸入；F32 精度的模型（tiny
的 F32 設定）仍用 `attention/naive`。保存狀態只有 LSE，沒有 S×S 矩陣。

### 遮罩語意

query `q` 看得到 key `k` 若且唯若 `lo(q) <= k <= q`，其中
`lo(q) = max(doc_start[q], q - W + 1)`（`W = 0` 表示無滑窗）。也就是：

- causal、不跨文件（`doc_start` 由引擎的 batch 提供，C154）。
- 滑窗 `W` 含 query 本身，共 `W` 個 key：key `j` 可見若且唯若 `i - j < W`。這與 HF
  `masking_utils.sliding_window_overlay`（`kv_idx > q_idx - sliding_window`）相同；Gemma 4
  （`sliding_window = 512`）與 DeepSeek V4（`sliding_window = 128`）都用
  `create_sliding_window_causal_mask`，flash 後端給 `window_size = (W-1, ...)`，語意一致。
- `doc_start` 在一列內須非遞減且 `doc_start[q] <= q`（packed 文件天然滿足）。tile 範圍依此
  計算。Llama 4（maverick）的 chunked attention 可由模型組傳入
  `max(doc_start[q], q 所在 chunk 的起點)`，同樣滿足條件。

### softmax 與 sinks

`P = softmax(scale · Q Kᵀ)`，FP32；`P` 轉 BF16 後乘 `V`（同 flash attention），所有累加 FP32。
可選的 sink（DeepSeek V4 `self.sinks`）是每頭一個額外 softmax 欄，logit = `sinks[h]`（不乘
scale）、value = 0；與 HF `eager_attention_forward` 的 `cat([attn_weights, sinks])` 相同。
`dsinks[h] = -Σ_q exp(sinks[h] - lse_q) · Di_q`。

### 反向

`Di = rowsum(dO ∘ out)`；`dS = P (dO Vᵀ - Di)`；`dQ = scale · dS K`（每個 query tile 一個 CTA）；
`dK = scale · dSᵀ Q`、`dV = Pᵀ dO`（每個 key tile 一個 CTA，迴圈走過該 KV 頭整組 query 頭與
所有看得到它的 query tile，GQA 的 dK/dV 歸約在暫存器內完成，不用 atomics，結果確定）。

- `accumulate`：dK/dV 以 `old + new`（F32 或 BF16，明確捨入）寫回，供共用 KV 的多個消費層
  累加到來源層的梯度。
- `dk` 與 `dv` 是同一張量（K == V）：寫入 `dK + dV`（與分開算出的 F32 結果相加逐位元相同）。

## 各模型接法

```rust
// qwen35 [8,2,256]、qwen4 [16,2,256]、nemotron [32,2,128]、maverick [40,8,128]、huginn [55,55,96]
let g = Heads { b, s, hq: 8, hkv: 2, dh: 256 };
let (qh, kh, vh) = rope::forward(gpu, g, &table, &batch.positions, &q, &k, &v)?;
let (att, saved) = flash::forward(gpu, &Config::new(g), &qh, &kh, &vh, &batch.doc_start, None)?;
// ... backward:
let gr = flash::backward(gpu, &saved, &d_att)?;
let (dq, dk, dv) = rope::backward(gpu, g, &table, &batch.positions, &gr.dq, &gr.dk, &gr.dv)?;
```

- **qwen35**：gated attention 的 gate 在 `out` 之後由模型組套用；部分 RoPE 由 position 組。
- **maverick**：NoPE 層的 temperature tuning 作用在 q（模型組）；chunked 層傳 chunk 化的 `doc_start`。
- **gemma local / global**：`Config::new(g).window(512).scale(1.0)`（local，`[8,1,256]`）、
  `Config::new(g).scale(1.0)`（global，`[8,1,512]`）。QK-norm 在 rope 前（C002），scale 1.0
  依 HF `Gemma4TextAttention.scaling = 1.0`。
- **gemma 共用 KV（C009）**：來源層 13（local）/14（global）保留 `kh`, `vh`；消費層直接傳同一組
  張量給 `forward`。反向時來源層的 dK/dV 緩衝（建議 F32，`gpu.zeros`）由每個消費層
  `backward_into(.., Targets { dk: &src_dk, dv: &src_dv, accumulate: true, .. })` 累加，來源層
  自己也以 `accumulate: true` 累加，最後一起進 rope/k_norm 反向。
- **deepseek（CSA2 主滑窗部分）**：`Config::new(Heads { hq: 64, hkv: 1, dh: 512, .. }).window(128)`，
  `flash::forward(gpu, &cfg, &q, &kv, &kv, &doc_start, Some(&sinks))`；反向
  `Targets { dk: &dkv, dv: &dkv, accumulate, dsinks: Some(&dsinks) }` 得 dK + dV。輸出的反向
  RoPE、壓縮 KV（compressor/indexer 的額外 key）與 block mask 是 deepseek 組的模型特有部分；
  同一份 `kv` 在 CSA2 的多層重用時同樣以 `accumulate` 累加。

## 驗證（`kestrel op check attention/flash`，H200 上 `run ops`）

所有 check 在 Nest 上執行，結果見下方「結果」。

1. **對 CPU f64**（小形狀，含兩份文件、非 64 倍數長度）：D ∈ {64, 96, 128, 256, 512}；小滑窗
   W ∈ {1, 3, 5, 17, 64, 65} 配上 1、2、3、5、9、40 長的文件（每個 key 佔一列 ≥ 1/W，遮罩
   錯一格就會被抓到）；各 host 原生頭數/寬度：qwen35、maverick、nemotron、huginn、gemma global
   （scale 1）。同時記錄 `attention/naive` 對 f64 的誤差作對照（flash 誤差與 naive 同級）。
2. **滑窗邊界**：gemma local `[8,1,256]` W=512 scale 1，S ∈ {511, 512, 513}；deepseek
   `[64,1,512]` W=128 + sinks + K==V，S ∈ {127, 128, 129}，對 f64。另有**遮罩探針**：Q = 0 時
   每個可見 key 分數為 0，`exp(lse)` 必須等於可見 key 數（逐一精確），且 dO = 1 時
   `dV[k] = Σ bf16(1/count)`（F32 目標，誤差界 0.1/W），任何一格多看或少看都會改變 ≥ 1/W。
3. **原生尺寸對 `attention/naive`**（GPU，base 4×2048；deepseek 為 1×2048 以控制 host 記憶體）：
   qwen35、maverick、nemotron、gemma local W=512、gemma global d=512、deepseek W=128、huginn、
   mha_probe d ∈ {64 (short 16×512), 96, 128, 256}、gqa_ratio_probe Hkv ∈ {2, 8, 32}。naive 以
   K/V 重複成 MHA、滑窗折進 `doc_start`、dK/dV 在 host 依組加總（測試輔助，不改 naive API）。
4. **packed 文件**（YAML 21 份、T = 8192）：packed 執行 = 每份文件單獨執行（out、dQ、dK、dV），
   以及「替換所有偶數序文件後，奇數序文件的 out/dQ/dK/dV 逐位元不變」；三組設定：GQA
   `[4,2,128]`、gemma local `[2,1,256]` W=512、deepseek `[4,1,512]` W=128 + sinks + K==V。
   另有 packed 前 15 份文件（S = 1870）對 f64，以及 T = 8192 的遮罩探針。
5. **共用 KV**：gemma local 16 個消費層、gemma global 4 個消費層（對應完整模型 15–34 的 16 local
   + 4 global），F32 與 BF16 累加 = 各消費層單獨結果依序相加（逐位元）；deepseek K == V：
   `dKV = dK + dV`（逐位元）且兩個消費層累加正確，並對 f64。

容差（BF16 對 f64）：逐元素 `|x - r| <= max(2e-2·max|r|, 1e-5) + 2e-2·|r|`，且相對 L2
`‖x - r‖/‖r‖ <= 1e-2`。輸出捨入到 BF16（2⁻⁹ 相對），P 與 dS 進 matmul 前捨入到 BF16；實測相對
L2 約 2–4e-3，與 naive 相同等級，界限約為其 3–5 倍。flash 對 naive：相對 L2 ≤ 1e-2、逐元素
≤ 5%·max。packed 對單獨：相對 L2 ≤ 5e-3（只差 tile 對齊造成的 FP32 求和順序與 BF16 捨入）。
LSE ≤ 1e-4 相對。check 輸出 `errors[].max_rel` 對 flash 的各項是相對 L2（名稱中註明）。

## 重跑

```bash
L="uv run --locked --no-default-groups --group dispatch python -m kestrel.launch"
$L run ops attention/flash --experiment 00.5-common              # 全部 check
F=attention/flash
$L run ops $F --experiment 00.5-common --no-check \
  --bench "$F:B=4,S=2048,Hq=8,Hkv=2,D=256,naive=1"                       # qwen35 base（含 naive 對照）
  --bench "$F:B=1,S=8192,Hq=8,Hkv=1,D=256,W=512"                         # gemma local long
  --bench "$F:B=4,S=2048,Hq=64,Hkv=1,D=512,W=128,sinks=1,kv_same=1"      # deepseek base
  --bench "$F:B=1,S=8192,Hq=8,Hkv=2,D=256,packed=1"                      # YAML packed 文件
```

bench 維度：`B S Hq Hkv D W sinks kv_same packed naive`；預設 qwen35 base。FLOPs：前向
`4·Dh·可見對·Hq`（滑窗與文件只算可見對），反向依慣例記為前向的 2.5 倍（本實作的 dQ kernel
另外重算 `QKᵀ` 與 `dO Vᵀ`，實際執行的 matmul 較多）。naive 欄是 MHA 等價問題、完整 causal
（無滑窗）的時間。本機：`make kernels`（NVRTC sm_90）、`cargo test -p kestrel-cuda flash`。

## 實作摘要

- mma.sync m16n8k16 BF16（FP32 累加）、ldmatrix、cp.async；NVRTC 編譯，無系統標頭。
- 前向：每 CTA 64 個 query × 一個頭，4 warps 各 16 列；K/V tile 64，V 載入與 `QKᵀ` 重疊、
  下一個 K 載入與 softmax/`PV` 重疊；完整可見的 tile 跳過遮罩；P 留在暫存器（C→A fragment）。
  D = 512 時 `out` 分兩個 256 欄的 CTA（各自重算分數），其餘 D 無重算。
- dQ：每 CTA 64 query，K/V tile 64（D = 256、512 為 32，使 D = 256 每 SM 兩個 CTA）。
- dK/dV：每 CTA 64 key × 一個 KV 頭；D ≤ 128 為 4 warps、Pᵀ/dSᵀ 在暫存器；D = 256、512 為
  8 warps（4 列組 × 2 欄組），Pᵀ/dSᵀ 經 shared memory 交換，D = 256 不重算；D = 512 分兩個
  256 欄的 CTA。Q/dO tile 雙緩衝（D = 512 因 shared memory 單緩衝）。
- 文件/滑窗範圍：每個 tile 依 `doc_start` 單調性算出需要的 key（或 query）tile 範圍，整塊不可見
  的 tile 不載入也不計算。

## 結果

（見下節，由 Nest 紀錄填入。）

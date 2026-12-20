# 00.5 共用元件 B：position / RoPE（C003 RoPE、C039 部分 RoPE）

`crates/kestrel-cuda/kernels/position/rope/`（`kestrel_cuda::ops::position::rope`）。旋轉本身共用；
頻率（`inv_freq`、θ、縮放）與每個 token 的位置由模型提供。`tiny` 用的舊介面
（`forward`/`backward`/`RopeTable::new`、rotate_half 前 `rot` 維）不變，新功能全是新增的函式與型別。

## 依 HF 程式碼核對的事實（transformers 5.27.1；Huginn 為 `raven_modeling_minimal.py`）

| host | 頭 [Hq, Hkv, Dh] | 配對 | 哪些維度轉 | 頻率 | HF 出處 |
| --- | --- | --- | --- | --- | --- |
| gemma local（sliding） | [8, 1, 256] | rotate_half | 全 256 | default θ=1e4 | `Gemma4TextRotaryEmbedding`，`rope_parameters.sliding_attention` |
| gemma global（full） | [8, 1, 512] | rotate_half **跨整個 512**（配對 j ↔ j+256） | 只有前 64 對（j<64，即維度 0–63 與 256–319）；其餘 192 對頻率為 0＝恆等 | proportional：θ=1e6，指數分母是 **512**（`1/θ^(2j/512)`），`int(0.25·512//2)=64` 個非零 | `_compute_proportional_rope_parameters` |
| qwen35 | [8, 2, 256] | rotate_half | 前 64（0.25·256；配對 j ↔ j+32） | default θ=1e7，分母 64 | `Qwen3_5TextRotaryEmbedding`，`apply_rotary_pos_emb` 的 `q[..., :rotary_dim]` |
| qwen4 | [16, 2, 256] | 同 qwen35 | 前 64 | θ=1e7 | `Qwen4TextRotaryEmbedding`（QSA indexer 的 q 與壓縮 k 也用同一張表） |
| deepseek main（純滑窗層） | [64, 1, 512] | interleaved（`x[...,0::2]`、`x[...,1::2]`） | **最後 64 維**（448–511） | default θ=1e4，分母 64 | `DeepseekV4RotaryEmbedding` `main`，`apply_rotary_pos_emb` 的 `x.split([D-rd, rd])` |
| deepseek compress（CSA/HCA 層） | [64, 1, 512] | 同上 | 最後 64 維 | yarn：θ=160000、factor 16、original 65536、β 32/1，`attention_factor` 強制 1.0 | config `rope_scaling` + `compress_rope_theta` |
| huginn | [55, 55, 96] | interleaved（`unflatten(-1,(-1,2))`） | 全 96 | θ=50000（`rope_base`） | `precompute_freqs_cis`、`apply_rotary_emb_complex_like` |
| maverick（RoPE 層） | [40, 8, 128] | interleaved（`view_as_complex`） | 全 128 | default θ=5e5；**`rope_scaling: null`**（見下） | `Llama4TextRotaryEmbedding`、`apply_rotary_emb` |
| maverick NoPE（每第 4 層） | [40, 8, 128] | 無 | 無 | 無 | `no_rope_layers` = [1,1,1,0]… |

其他要點：
- DeepSeek V4 在注意力輸出上做反旋轉：`apply_rotary_pos_emb(attn_output, cos, -sin)`，即本 op 的
  `inverse = true`（= 轉置 = 反向）。
- Maverick 128E 的 `config.json`（官方 repo 需授權；讀的是公開鏡像 `unsloth/Llama-4-Maverick-17B-128E-Instruct`）
  `rope_scaling` 為 null，`no_rope_layers` 每 4 層一個 0，`attention_chunk_size` 8192，
  `attn_temperature_tuning` true（只作用在 NoPE 層的 q，屬模型組）。llama3 縮放（Scout：factor 16、low=high=1、
  original 8192）已實作並對 HF 驗證，若 Maverick 組要開就用 `RopeFreqs::llama3`。
- Qwen3.5/Qwen4 的 M-RoPE（`mrope_section`）在純文字時三段位置相同，等於一般 RoPE；多模態分段留給模型組。
- HF 在 BF16 時把 cos/sin 轉成 BF16 再乘（Gemma、Qwen、DeepSeek），Llama 4 與 Huginn 用 FP32。本 op 一律用
  FP32 表、FP32 乘加（不 FMA）、最後一次捨入到 T；check 驗證誤差不大於 HF 自己 BF16 路徑的誤差。
- Huginn 的 `freqs_cis` 是 persistent buffer；HF 端若整個模型 `.to(bfloat16)`，那張表也會變 BF16（Huginn 組的
  HF 對照需注意）。

## API

```rust
use kestrel_cuda::ops::position::rope::{self, Rope, RopeFreqs, RopeLayout, Heads, Geom, HeadView};

// 頻率（HF 公式逐運算轉寫，FP32）
RopeFreqs::default(theta, rotary_dim)                       // 1/θ^(2j/dim)
RopeFreqs::proportional(theta, head_dim, 0.25, 1.0)         // Gemma 4 global（只回傳非零的 64 個）
RopeFreqs::llama3(theta, dim, Llama3 { .. })
RopeFreqs::yarn(theta, dim, Yarn { .. })                    // attention_scaling 乘在 cos/sin
RopeFreqs::none()                                           // NoPE
// 配對佈局
RopeLayout::half(rot)                 // rotate_half 前 rot 維（全 RoPE rot = Dh；Qwen rot = 64）
RopeLayout::proportional(512, 64)     // Gemma 4 global
RopeLayout::interleaved(rot)          // Llama 4、Huginn
RopeLayout::interleaved_tail(512, 64) // DeepSeek V4
RopeLayout::NONE                      // NoPE
// 旋轉 = 表 + 佈局；表長 max_pos 要大於所有位置（32768 涵蓋 stress）
let rope = Rope::new(gpu, &freqs, layout, 32768)?;

// 1) 融合 q、k 旋轉 + v 重排，[B*S, H*Dh] -> [B, H, S, Dh]，一次 launch；反向為轉置
let (q4, k4, v4) = rope::forward_qkv(gpu, Heads { b, s, hq, hkv, dh }, &rope, &batch.positions, &q, &k, &v)?;
let (dq, dk, dv) = rope::backward_qkv(gpu, g, &rope, &batch.positions, &dq4, &dk4, &dv4)?;
// （*_into 版本寫入既有張量）

// 2) 單一張量、任意 (batch, 位置, 頭) stride：例如 q|gate 融合投影中的 q、單獨的 q 或 k
rope::apply(gpu, Geom { b, s, heads, dh }, &rope, &pos, &x, HeadView::rows(g, row_stride, head_stride, offset),
            &y, HeadView::split(g), /*inverse=*/false)?;
let y = rope::forward_split(gpu, g, &rope, &pos, &x)?;      // [B*S, H*Dh] -> [B, H, S, Dh]
let dx = rope::backward_split(gpu, g, &rope, &pos, &dy)?;

// 3) 原地：只動配對的維度，其他位元不碰（DeepSeek 的 q/kv 尾端 64 維、輸出反旋轉）
rope::apply_inplace(gpu, g, &rope, &pos, &q, HeadView::tokens(g), false)?;
rope::apply_inplace(gpu, g, &rope, &pos, &attn_out, HeadView::tokens(g), true)?;   // cos, -sin
// 反向：同一呼叫把 inverse 取反
```

- `pos`：I32 `[B*S]`，每個 token 在文件內的位置（`batch.positions`，或 `DocLayout::positions`）。
  任意位置陣列都可以，例如 Qwen4 QSA／DeepSeek 壓縮 k 用的「群組起點位置」。
- 公式：配對 (a, b)、`c = cos[pos, j]`、`s = sin[pos, j]`：`a' = a·c − b·s`、`b' = b·c + a·s`；inverse 用 −s。
- 向量寬度：host 端自動選最大的 V ∈ {8,4,2,1}（BF16）／{4,2,1}（F32），讓每個 chunk 不跨旋轉／直通邊界且對齊；
  所有 host 配置都是 V=8（BF16）。
- `RopeTable::from_freqs` 與 `Rope::from_table(RopeTable::new(..))`（舊表 + 對應佈局）也可用。

## 各 host 組要傳的設定（`rope::hosts` 有現成函式，可直接呼叫或複製兩行）

```rust
// gemma：兩張表，依層型別選
let local  = Rope::new(gpu, &RopeFreqs::default(10_000.0, 256), RopeLayout::half(256), max_pos)?;
let global = Rope::new(gpu, &RopeFreqs::proportional(1_000_000.0, 512, 0.25, 1.0), RopeLayout::proportional(512, 64), max_pos)?;
// qwen35 / qwen4：partial 0.25 of 256
let rope = Rope::new(gpu, &RopeFreqs::default(10_000_000.0, 64), RopeLayout::half(64), max_pos)?;
// deepseek：main（滑窗層）與 compress（CSA/HCA 層、壓縮器、indexer）兩張表，原地作用在 q/kv 尾端 64 維
let main = Rope::new(gpu, &RopeFreqs::default(10_000.0, 64), RopeLayout::interleaved_tail(512, 64), max_pos)?;
let comp = Rope::new(gpu, &RopeFreqs::yarn(160_000.0, 64, rope::hosts::DEEPSEEK_YARN), RopeLayout::interleaved_tail(512, 64), max_pos)?;
// huginn
let rope = Rope::new(gpu, &RopeFreqs::default(50_000.0, 96), RopeLayout::interleaved(96), max_pos)?;
// maverick：RoPE 層與 NoPE 層
let rope = Rope::new(gpu, &RopeFreqs::default(500_000.0, 128), RopeLayout::interleaved(128), max_pos)?;
let nope = Rope::nope();   // forward_qkv 只做重排；apply_inplace 為 no-op
```

## 驗證（`kestrel op check position/rope`，H200）

1. **HF fixture**（`hf_fixture.txt`，由 `src/kestrel/reference/rope_fixture.py` 用真的 `transformers`
   模組產生：每個 host 配置的 `inv_freq`、位置 0,1,2,511,4095,8191,8192,8193,32767 的 cos/sin、
   HF FP32 與 BF16 的 `apply_rotary_pos_emb` 輸出）：
   - FP32 kernel 用 HF 自己的 cos/sin 列當表：與 HF FP32 輸出**逐位元相同**；
   - BF16 kernel 對 HF FP32 的最大誤差 ≤ HF 自己 BF16 路徑的最大誤差；
   - FP32 kernel 用 `RopeFreqs` 建的表、真實位置（到 32767）：在捨入加上 `inv_freq` 1-ulp 差異的影響內。
2. **每個 host 原生頭數**（F32、BF16；B=2、S=48；第一列打包文件、第二列位置 8184–8207 與 32744–32767）：
   Q、K 對逐字轉寫 HF 公式的 CPU 參考（`check.rs::hf_apply`，不讀 kernel 的佈局）；V 逐位元；
   直通維度逐位元；反向對轉置旋轉；F32 adjoint `<dY, Jx> = <Jᵀ dY, x>`；`forward_split`、
   `backward_split`、`apply_inplace`、q|gate 切片與融合版逐位元相同；`apply_inplace` 正反向還原。
3. **打包文件**（BF16，`DocLayout::single_row(&YAML_DOC_LENGTHS)`，T=8192，21 份）：每份單獨執行 =
   packed 的切片（前向 Q/K/V、反向 dq/dk 逐位元）；替換第 17 份文件後其他 token 輸出不變。頭數上限 8。
4. **舊介面相容**：通用 kernel 以 `RopeLayout::half(rot)` 與舊 kernel 逐位元相同；舊 check 保留。

CPU 單元測試（`cargo test -p kestrel-cuda rope`）：`RopeFreqs` 對 HF `inv_freq`（≤1 ulp）、cos/sin 表、
CPU 參考在 HF 自己的表上重現 HF 輸出（逐位元）、佈局旋轉 = HF 公式（逐位元）、kernel 工作分解的 host 模擬。

`inv_freq`：本實作以 f64 計算 `θ^e` 再捨入（正確捨入）。PyTorch CPU 的 `pow` 在兩個值上差 1 ulp
（gemma local j=111、gemma global j=29），其餘全部相同；位置 32767 時這會讓 cos/sin 差到 3.8e-4（gemma global）。
若模型組需要與 HF CPU 初始化逐位元一致，可直接用 HF 的 `inv_freq` 建 `RopeFreqs { inv_freq, attention_scaling }`。

## 重跑

```bash
L="uv run --locked --no-default-groups --group dispatch python -m kestrel.launch"
$L run ops position/rope --experiment 00.5-common \
    --bench position/rope:B=4,S=2048 --bench position/rope:B=1,S=8192 --iters 30
cargo test -p kestrel-cuda rope                     # CPU：HF fixture、表、參考公式
/home/nathan/kestrel/.venv/bin/python -I src/kestrel/reference/rope_fixture.py \
    crates/kestrel-cuda/kernels/position/rope/hf_fixture.txt   # 重產 fixture（需 torch + transformers）
```

bench 參數：`B`、`S`、`HOST=i`（`hosts::all()` 的索引：0 gemma_local、1 gemma_global、2 qwen35、3 qwen4、
4 deepseek_main、5 deepseek_compress、6 huginn、7 maverick、8 maverick_nope）。

## 結果（H200 SXM，BF16）

最終 commit 409ebff：Nest `1eb39a2fc04f4e88911ac0dc4240dcfd`（`experiments/00.5-common/nest/`），
`run ops position/rope` 編譯 2/2 模組、**check 42/42 通過**：

| check | 數量 | 結果 |
| --- | --- | --- |
| HF fixture（6 個 host 的 8 種表 + 2 個 llama3 變體） | 10 | FP32 kernel 用 HF 的 cos/sin：與 HF FP32 **逐位元相同**；BF16 kernel 最大誤差 6.8e-3–7.8e-3，HF 自己 BF16 路徑 7.6e-3–1.75e-2（Gemma/Qwen/DeepSeek 的 HF 會把 cos/sin 轉 BF16，誤差約大一倍；Llama 4、Huginn 相同） |
| 各 host 原生頭數 F32/BF16（位置到 32767、文件重置） | 18 | Q/K/dq/dk 與 HF 公式 CPU 參考 **0 個位元不同**；直通維度逐位元；adjoint 相對誤差 ≤ 2.6e-7；strided／原地／q\|gate 切片與融合版逐位元相同 |
| 打包 YAML 文件（21 份、T=8192） | 9 | 每份單獨 = packed（Q/K/V/dq/dk 逐位元）；替換一份文件其他 token 不變 |
| 通用 kernel = 舊 kernel；舊 check | 2 + 3 | 逐位元相同；通過 |

同樣 42/42 也在 f282697（`054f20b116a844c7a1684873c83b5f3a`）與 09d881f（`e3c44915a24a404e91315584c26ced3e`）通過。

### bench（`--iters 30` 中位數；bytes = 讀寫 q,k,v 各一次 + pos；原地 = 只讀寫旋轉的維度）

| host | B×S | qkv fwd µs (GB/s) | qkv bwd µs (GB/s) | q,k in place µs (GB/s) |
| --- | --- | --- | --- | --- |
| gemma_local | 4×2048 | 44.5 (1885) | 44.7 (1876) | 34.1 (2215) |
| gemma_global | 4×2048 | 78.7 (2133) | 78.6 (2134) | 20.9 (1808) |
| qwen35 | 4×2048 | 65.5 (1538) | 66.1 (1524) | 15.5 (1359) |
| qwen4 | 4×2048 | 96.0 (1748) | 96.5 (1738) | 20.8 (1812) |
| deepseek_main | 4×2048 | 455.6 (2431) | 449.6 (2463) | 68.6 (1986) |
| deepseek_compress | 4×2048 | 455.5 (2431) | 449.6 (2463) | 69.2 (1969) |
| huginn | 4×2048 | 186.1 (2789) | 192.2 (2701) | 140.8 (2458) |
| maverick | 4×2048 | 88.4 (2658) | 88.8 (2646) | 84.6 (2381) |
| maverick_nope | 4×2048 | 73.2 (3209) | 73.7 (3186) | — |
| gemma_local | 1×8192 | 45.1 (1861) | 45.3 (1854) | 37.6 (2011) |
| gemma_global | 1×8192 | 79.2 (2118) | 79.1 (2120) | 21.1 (1789) |
| qwen35 | 1×8192 | 66.5 (1515) | 66.6 (1512) | 15.4 (1360) |
| qwen4 | 1×8192 | 96.7 (1736) | 97.5 (1721) | 21.0 (1801) |
| deepseek_main | 1×8192 | 458.3 (2416) | 452.0 (2450) | 70.5 (1935) |
| deepseek_compress | 1×8192 | 458.9 (2413) | 452.0 (2450) | 70.9 (1923) |
| huginn | 1×8192 | 188.5 (2753) | 193.7 (2680) | 144.5 (2395) |
| maverick | 1×8192 | 88.6 (2653) | 88.9 (2644) | 88.6 (2272) |
| maverick_nope | 1×8192 | 73.9 (3179) | 73.9 (3177) | — |

- 第一版（f282697）融合 q,k,v 只有 550–790 GB/s：每 16 bytes 一次 64-bit 整數除法、直通項目有一半閒置。改成
  「每個 block = (每 token 的項目) × (幾個 token)」、每項目只一次 32-bit 除法、直通 chunk 精確計數、cos/sin 用 float4 讀後，
  09d881f 提升 2.3–4.4 倍，409ebff 平均分攤超過 256 項的 token 後再提升 gemma global 19%、qwen35 12%、qwen4 10%、maverick 8%。
- 同一 gemma local 形狀，舊 kernel（`tiny` 用的）78.8 µs，通用 kernel 44.5 µs。
- NoPE（純重排）3.2 TB/s 是這個 kernel 的複製上限參考。qwen35（每 token 344 項、Hkv=2）最低 1.5 TB/s。RoPE 每層前向
  約 15–460 µs，相對注意力與 GEMM 很小；再省的方向是與 QK-Norm（包 C）或注意力前處理融合，而非單獨再調。

## 缺口與注意事項

- C003/C039 是共用旋轉本身；模型的整層對照（HF parity）由各模型組接入後驗證。
- `inv_freq`：PyTorch CPU `pow` 在 gemma local j=111、gemma global j=29 比正確捨入差 1 ulp（本實作用正確捨入）；
  HF 若在 GPU 上建 rotary module 又會不同。需要與某次 HF 初始化逐位元一致時，用 HF 的 buffer 建 `RopeFreqs`。
- Maverick 的 `rope_scaling` 讀自公開鏡像（官方 repo 需授權），為 null；若官方不同，改用 `RopeFreqs::llama3`（已驗證）。
- Huginn 的 `freqs_cis` 是 persistent buffer，HF 端轉 BF16 時那張表也會變 BF16（Huginn 組 HF 對照需留意）。
- 位置必須 < `max_pos`（kernel 不檢查，越界讀到錯的表列）；文件內位置最多 S−1，stress 用 32768。

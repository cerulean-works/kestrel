# 03 Gemma：MQA 注意力特化（`attention/flash_mqa`）

涵蓋 C007（MQA：1 個 KV 頭 × 8 個 Q 頭）、C008（滑窗 512）、C151（D=256 local / D=512 global）。
一個 op：`crates/kestrel-cuda/kernels/attention/flash_mqa/`（`mqa.cuh` device 程式、`wgmma.cuh`
wgmma 包裝、`fwd.cu`、`bwd.cu`、`mod.rs`）。共用的 `attention/flash` 不動；本 op 只服務 Gemma 4
的兩種注意力形狀，介面與 `attention/flash` 相同，模型以 `model_config.attention: flash | flash_mqa`
切換。

## API

```rust
use kestrel_cuda::ops::attention::flash_mqa::{self, Config, Heads, Targets};

let g = Heads { b, s, hq: 8, hkv: 1, dh: 256 };                 // local；global 為 dh: 512
let cfg = Config::new(g).window(512).scale(1.0);                  // global：Config::new(g).scale(1.0)
let (out, saved) = flash_mqa::forward(gpu, &cfg, &q, &k, &v, &doc_start, None)?;
flash_mqa::backward_into(gpu, &saved, &dout, &Targets {
    dq: &dq, dk: &src_dk, dv: &src_dv, accumulate: true, dsinks: None,
})?;
```

`Config`、`Heads`、`Targets`、`Grads`、`Saved`、`forward_flops`、`visible_pairs` 直接沿用
`attention::flash` 的型別，`forward`／`forward_into`／`backward`／`backward_into` 的簽章與語意
（遮罩、`doc_start`、LSE 自然對數、`accumulate` 為 `old + new` 明確捨入、F32 或 BF16 的
dK/dV 目標）完全相同，所以模型只換模組名稱。張量形狀：q `[B,8,S,D]`、k/v `[B,1,S,D]` BF16，
out `[B·S, 8·D]` BF16，LSE `[B,8,S]` F32。

支援範圍：`hkv = 1`、`hq = 8`、`dh ∈ {256, 512}`、BF16、無 sinks、`dk` 與 `dv` 不同張量。其他
設定回傳 `CudaError::Runtime`（不 panic、不給錯誤結果）；需要時改用 `attention/flash`。只能在
Hopper（sm_90a）上執行。

反向使用一塊暫存區存 dSᵀ（BF16），大小 `flash_mqa::backward_scratch_bytes(&cfg)`：
local（W=512）約 `B·S·9·8·64·2` bytes（4×2048：≈ 75 MB），global 為三角形
`B·(S/8)·(S/64)/2·8 KB`（4×2048：≈ 138 MB；1×32768：≈ 8.6 GB，見「待處理」）。

## 設計

形狀特性：8 個 Q 頭共用同一組 K/V，`D` 很大（256、512），scale 1.0。

- **MQA 打包**：一個 64 列的 tile = 8 個頭 × 8 個位置（列 `r = 8·head + pos`）。同一塊 K/V
  tile 對 8 個頭一次相乘，K/V 的載入量是逐頭做法的 1/8，且所有 matmul 都是 M=64 的 wgmma。
- **wgmma + sm_90a**：所有 matmul 用 Hopper 的 `wgmma.mma_async`（SS：兩個運算元都在
  shared memory；RS：A 在暫存器）。shared memory 為 128B swizzle 影像（列 × 256 bf16 = 4 個
  128B 欄塊），K-major / MN-major 描述子由 layout probe check 在 H200 上驗證。NVRTC 只在
  `sm_90a` 接受 wgmma，因此框架加了一個標記：模組原始碼含 `KESTREL_SM90A` 時以 `sm_90a` 編譯
  （`kestrel_cuda::gpu::module_target`，`op compile`、執行期與 `build.rs` 的 nvcc 路徑一致）。
- **前向**（`mqa_fwdws_d{256,512}`，384 threads）：每個 CTA 16 個位置 × 8 頭 = 128 列；
  warpgroup 0 是 producer（cp.async 把 K、V tile 填進 3 格（D=512：2 格）的環形緩衝，以
  mbarrier 通知），warpgroup 1、2 各算 64 列。consumer 內部軟體流水：`S = Q·K_i` 與
  `P_{i-1}·V_{i-1}` 同時在 tensor core 上，softmax 與上一個 PV 重疊；只有列最大值改變時才
  rescale O。K/V tile 從 CTA 第一個可見 key 開始（不對齊 64），滑窗只走 ⌈(W+15)/64⌉ 個 tile。
- **反向**：三個 kernel，全部確定性（無 atomics），不重算（每個可見對 10·D flops）。
  1. `mqa_dot`：`Di = rowsum(dO ∘ O)`。
  2. `mqa_dkvws`（每 64 個 key 一個 CTA，key 與 V 常駐）：producer 載入 Q、dO、LSE、Di 的 64 列
     tile（2 格環）；consumer 0 算 `Sᵀ = K·Qᵀ → Pᵀ`、`dV += Pᵀ·dO`；consumer 1 算
     `dPᵀ = V·dOᵀ`、`dSᵀ = Pᵀ ∘ (dPᵀ − Di)`、`dK += dSᵀ·Q`，並把 dSᵀ（BF16）寫進帶狀／三角形
     暫存區。Pᵀ 經 shared memory（fragment 順序 F32）交給 consumer 1，兩者只以 named barrier
     同步。
  3. `mqa_dqws`：`dQ = scale·dS·K`，每 CTA 16 個位置，讀暫存區的 dS 區塊（與 dK/dV kernel 相同的
     走訪規則，由 dK/dV kernel 寫出每個 key tile 的最後一個 query）；producer warpgroup 以 4 格
     環形緩衝預取 K tile 與 dS 區塊。
- **D=512**：每個 CTA 只放 256 欄（2-CTA cluster，`__cluster_dims__(2,1,1)`），部分分數
  （前向 S、反向 Sᵀ 與 dPᵀ）經 DSMEM 交換（`st.shared::cluster` + cluster 範圍 mbarrier）；
  `a + b == b + a`，兩個 CTA 得到逐位元相同的完整分數，所以分數不重算、每 SM 的 shared memory
  與暫存器用量與 D=256 相同。
- **共用 KV**：dK/dV 以 `old + new`（F32 或 BF16）寫回，16 個 local / 4 個 global 消費層依序累加
  到來源層的緩衝。

舊的 lockstep kernel（`mqa_fwd_*`、`mqa_dkv_*`、`mqa_dq_*`，所有 thread 一起載入、每個 tile
`__syncthreads`）保留作對照：check 要求兩代 kernel 的 out、LSE、dQ、dK、dV 逐位元相同，bench
以 `ws=0` 計時舊版；`v1.cu`（`v1/mqa.cuh`）是第一版（dfb2301）凍結的副本，bench 預設在同一個
Run 內一併計時（`v1=0` 關閉）。

## 驗證（`kestrel op check attention/flash_mqa`）

容差與 `attention/flash` 相同（BF16 對 f64：逐元素 `|x−r| ≤ max(2e-2·max|r|, 1e-5) + 2e-2·|r|`、
相對 L2 ≤ 1e-2；對 `attention/flash`：相對 L2 ≤ 1e-2、逐元素 ≤ 5%·max）。所有輸出緩衝先填 NaN，
kernel 漏寫任何元素都會失敗。

1. wgmma layout probe（SS K-major、RS MN-major B、SS MN-major A/B）對 CPU。
2. 對 CPU f64：D ∈ {256, 512} × scale ∈ {1/√D, 1}，S=150、兩份文件；global `[8,1,512]` scale 1
   S=300。
3. 小滑窗 W ∈ {1, 3, 17, 64, 65, 100} 配 1、2、3、5、9、40 長的文件；gemma local W=512
   S ∈ {511, 512, 513} 對 f64，加遮罩探針（`exp(lse)` = 可見 key 數，逐一精確）；global 遮罩探針。
4. 原生尺寸對 `attention/flash`（local/global × base 4×2048、short 16×512、long 1×8192），F32 dK/dV；
   base 重跑逐位元相同（確定性）。
5. 兩代 kernel 逐位元相同（local/global base、W=100、global S=300、packed local/global；F32 與
   BF16 目標）。
6. packed 文件（YAML 21 份、T=8192）：packed = 每份單獨；替換偶數序文件後奇數序文件逐位元不變；
   packed 前 12 份 D=256 W=100 對 f64；packed 遮罩探針。
7. 共用 KV：16 個 local（B=2 S=700）、4 個 global（B=1 S=600）消費層，F32 與 BF16 累加 = 各層
   單獨結果依序相加（逐位元）。
8. 不支援的設定（hkv ≠ 1、D ∉ {256,512}、sinks、dk 與 dv 同一張量）回傳錯誤。

## 重跑

```bash
L="uv run --locked --no-default-groups --group dispatch python -m kestrel.launch"
F=attention/flash_mqa
$L run ops $F --experiment 03-gemma \
  --bench "$F:B=4,S=2048,D=256,W=512" --bench "$F:B=4,S=2048,D=512,W=0" \
  --bench "$F:B=16,S=512,D=256,W=512" --bench "$F:B=16,S=512,D=512,W=0" \
  --bench "$F:B=1,S=8192,D=256,W=512" --bench "$F:B=1,S=8192,D=512,W=0" \
  --bench "$F:B=1,S=32768,D=256,W=512" --bench "$F:B=1,S=32768,D=512,W=0" \
  --bench "$F:packed=1,D=256,W=512" --bench "$F:packed=1,D=512,W=0"
```

bench 維度：`B S D W packed flash ws dbg wgbench`。`flash=1`（預設）在同一個 Run 內也計時
`attention/flash`；`ws=0` 計時舊的 lockstep kernel；`dbg` 是診斷變體（位元：1 不做 wgmma、2 第一個
tile 之後不載入、4 不做 softmax/dS 算術、8 不做 cluster 交換、16 不寫 dS；結果錯誤，只看各 kernel
時間）；`wgbench=1` 量測所用 wgmma 形狀的純吞吐。FLOPs 與 `attention/flash` 相同：前向
`4·D·可見對·8`，反向記為前向 2.5 倍。本機：`cargo test -p kestrel-cuda flash_mqa`、
`kestrel op compile --target sm_90 attention/flash_mqa`（需要 `libnvrtc.so`）。

## 結果

（見下節，各數字均為同一個 Nest Run 內 `attention/flash` 與 `flash_mqa` 的中位數。）

## 待處理

- global S=32768 的 dS 暫存區約 8.6 GB；長序列需改成分段（按 query 區段分批跑 dK/dV + dQ）。
- 框架改動：`crates/kestrel-cuda/src/gpu.rs`（`SM90A_MARKER`、`module_target`）、
  `crates/kestrel-cuda/build.rs`（nvcc 路徑對含標記的模組用 `compute_90a`）、
  `crates/kestrel-cli/src/main.rs`（`op compile` 用 `module_target`）。

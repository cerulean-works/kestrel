# 在 Kestrel 插入模型、kernel 與任務

給 00.5 共用元件組與七個模型組。原則：**新增檔案，不改共用清單**。模型、kernel、任務、
設定、HF 對照都依目錄或檔名自動發現，各組不會同時編輯同一份清單。

| 要加的東西 | 放哪裡 | 誰發現它 |
| --- | --- | --- |
| 模型 | `crates/kestrel-models/src/<key>/mod.rs` | `kestrel-models/build.rs` → `MODELS` |
| kernel op | `crates/kestrel-cuda/kernels/<family>/<op>/{*.cu, mod.rs}` | `kestrel-cuda/build.rs` → `ops::<family>::<op>`、`OPS` |
| 共用 device header | `crates/kestrel-cuda/kernels/<family>/<op>/*.cuh` 或 `kernels/common/` | `build.rs` → `HEADERS`（NVRTC include） |
| 設定 | `configs/<key>/<name>.yaml` | `--config` 路徑 |
| HF 對照 | `src/kestrel/reference/<key>.py` | `kestrel.reference.build(key, …)` |
| Nest 任務 | `src/kestrel/tasks/<name>.py` | `kestrel.tasks.names()` |
| 實驗紀錄 | `experiments/<experiment>/` | 設定檔的 `experiment:` |

Cargo workspace 用 `members = ["crates/*"]`；要新 crate 時新增目錄即可。Nest 傳送整個
repo 的原始碼（排除 `target/` 與 `experiments/*/artifacts`），新檔案自動帶上。

## 1. 模型（最小範例：`tiny`）

`crates/kestrel-models/src/tiny/mod.rs` 是完整範例。一個模型目錄只需要：

```rust
pub const KEY: &str = "mymodel";                       // = 目錄名 = YAML 的 model:
pub const SUMMARY: &str = "一行說明";
pub fn build(gpu: &Gpu, cfg: &Value, ctx: &BuildContext) -> Result<Box<dyn Model>>;
```

並實作 `kestrel_engine::Model`：

- `params()`：以 **HF state-dict 名稱** 登記參數（`ParamStore::add(gpu, name, shape, init,
  decay, low_precision)`）。引擎持有 FP32 master、梯度、AdamW m/v，`low_precision`
  參數另有 BF16 copy 給 GEMM 用。
- `forward_backward(gpu, batch, loss_scale, loss)`：前向 + 反向，把 loss 寫入 `loss`
  （F32 `[1]`），把梯度累加到 `ps.grad(p)`（引擎每次更新先歸零一次；`train.grad_accum > 1` 時同一次更新的
  多個 microbatch 連續呼叫，所以每個梯度都必須累加、不可覆寫，見 `docs/03-engine.md`）。批次已在裝置上：
  `tokens`、`targets`（下一個 token，-1 忽略）、`positions`（文件內位置）、`doc_start`
  （注意力不跨文件）。
- `flops(b, s, doc_lengths)`：一次前向的有效 FLOPs（dense 矩陣乘 + 可見 attention 對）。
  引擎乘 3 得每步 FLOPs，算 MFU。
- `describe()`：架構摘要，寫進每次執行的 `run.json`，也是 HF 對照建模的依據。

模型只排列 `kestrel_cuda::ops::*` 的 kernel、保存反向需要的活化值，不寫 CUDA。
優化器、LR 排程、梯度裁切、計時、紀錄都在 `kestrel-engine`，模型看不到。

## 2. kernel op（抽出、測試、融合）

一個 op 一個目錄。`mod.rs` 寫清楚輸入、輸出、反向要保存的狀態（表格放在模組註解），並提供：

```rust
pub const MODULE: KernelModule = KernelModule { dir: super::DIR, file: "x.cu", source: include_str!("x.cu") };
pub const ENTRY: OpEntry = OpEntry { name: super::DIR, summary, modules: &[&MODULE], check: Some(check), bench: Some(bench) };
pub fn forward(...) / backward(...)                   // 給模型呼叫的 wrapper
fn check(gpu) -> Result<Vec<CheckReport>>            // 對 CPU 參考（f64）比對，含 BF16 容差
fn bench(gpu, &BenchArgs) -> Result<Vec<BenchReport>> // 可用 --dims 改形狀
```

範例：`norm/rmsnorm` 是單獨抽出的 op（check 含有限差分驗反向），`norm/add_rmsnorm` 把
residual add 融進 RMSNorm，check 要求與未融合版 **逐位元相同**；模型用設定
`model_config.fused_add_rmsnorm` 切換，兩條路徑可在同一節點交錯比較整步時間：

```bash
$L run ops norm/rmsnorm norm/add_rmsnorm --bench norm/add_rmsnorm:T=8192,D=4096
$L run train --config configs/tiny/base.yaml --config configs/tiny/unfused.yaml --repeat 3
$L run parity --config configs/tiny/base.yaml --candidates configs/tiny/unfused.yaml
```

本機（無 GPU）可先 `cargo build && ./target/debug/kestrel op compile` 讓 NVRTC 編過所有 kernel。

## 3. 設定

```yaml
extends: base.yaml           # 選用
model: mymodel
experiment: 03-mymodel       # 紀錄寫到 experiments/03-mymodel/
model_config: { ... }        # 只有模型讀
train: { precision: bf16, batch_size: 4, seq_len: 2048, steps: 50, total_steps: 1000,
         warmup_steps: 10, schedule: cosine, lr: 1.0e-3, weight_decay: 0.1,
         beta1: 0.9, beta2: 0.95, eps: 1.0e-8, grad_clip: 1.0 }
data: { kind: synthetic | tokens, path: ..., seed: 1234, eos: 2, doc_masking: true }
```

浮點數寫成 `1.0e-3`（含小數點），Rust 與 PyYAML 讀法才一致。命令列 `--set train.lr=3.0e-4`。

## 4. HF 對照與驗收

`src/kestrel/reference/<key>.py` 提供 `build(describe, attn_implementation=...)`，回傳參數名與
Rust 相同的 `transformers` 模型。之後：

```bash
$L run parity --config configs/<key>/base.yaml      # HF FP32、HF BF16、HF BF16 eager、Rust BF16、
                                                    # 兩個負對照，50 次有效更新
$L run hf --config configs/<key>/base.yaml          # 與 HF Trainer 比步時與 MFU（同 FLOPs 計數）
```

準則（`src/kestrel/parity.py`）：每個張量 e(X)=‖X−R‖/‖R‖ ≤ max(1.25·e(BF16), 1e-5)，比
ΔW=W50−W0、第一步裁切前梯度、AdamW m 與 v；loss 與裁切前 grad norm 每步偏差 ≤ 3 × HF BF16
對 FP32 的最大偏差。負對照（`skip-update:25`、`drop-row:10`）必須被抓到。

報兩種判定：
- **strict**：容差只來自一次 HF BF16 執行。
- **calibrated**（`ok`）：容差取所有 HF BF16 執行（`--hf-reruns N` 次重跑加 eager）的最大偏差，
  即驗收方法的校準步驟。

小而平均過很多 token 的張量（例如最後一層 norm 權重的 AdamW m/v）在 HF 自己的重跑之間就會差
3 倍以上，tiny 的 5 次 HF 重跑中有 2 次過不了 strict。要分辨真差異與取樣雜訊，加上：

```bash
$L run parity --config configs/<key>/base.yaml --hf-reruns 5 \
    --samples 6 --sample-config configs/<key>/<非逐位元重現的變體>.yaml
```

`spread` 給每個張量所有 HF 與 Rust 樣本的偏差，以及 Rust/HF 平均偏差比的中位數（約 1 表示
與 HF BF16 一樣準）。tiny 的變體是 `configs/tiny/atomic_embed.yaml`（embedding 反向用 atomics）。

## 5. 任務

`src/kestrel/tasks/<name>.py` 定義 `HELP`、`RESOURCES`、`add_arguments(p)`、`run(args) -> dict`
（在節點上執行，用 `kestrel.runtime.prepare()` 建置並執行 `kestrel`），選用 `save`、`summary`、
`experiment`。`python -m kestrel.launch run <name> ...` 立即可用。

## 6. 重跑

```bash
make setup                                   # 本機：dev + dispatch
L="uv run --locked --no-default-groups --group dispatch python -m kestrel.launch"
git checkout <commit>
$L run ops                                   # kernel 全部檢查
$L run train --config configs/tiny/base.yaml --steps 50
$L run parity --config configs/tiny/base.yaml
$L run overhead
$L wait <execution-id>                       # 中斷後接續
```

同一 commit 與參數重送會取回同一個 execution（`--fresh` 開新的）。

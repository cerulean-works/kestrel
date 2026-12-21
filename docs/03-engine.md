# 03 引擎：梯度累積與 optimizer 路徑

03 Gemma `engine` 包（分支 `03-gemma/engine`）對共用訓練步（`crates/kestrel-engine`）的兩項
改動。預設值不變：`train.grad_accum: 1` 與改動前逐位元相同（§3），其他組可直接 cherry-pick。

## 1. 梯度累積 `train.grad_accum`

| 鍵 | 預設 | 意義 |
| --- | --- | --- |
| `train.grad_accum` | 1 | 每次 optimizer 更新消耗的 microbatch 數（每個 `batch_size × seq_len`），即 HF `gradient_accumulation_steps` |

一次更新（`train.rs`）：

1. 依序取 `grad_accum` 個批次（`TokenRows`：更新 u 用批次 `u·A … u·A+A-1`，與 HF
   Trainer 的 sequential sampler 順序相同；合成資料列數也乘上 A）。
2. `scale = 1 / (整次更新所有 microbatch 的 target 數)`，每個 microbatch 的 loss 都乘這個
   scale（HF `num_items_in_batch`）。所以累積後的梯度是「整次更新所有 token 的平均 loss」
   的梯度，而不是各 microbatch 平均的平均；文件內標籤（`label_boundary: document`）使各
   microbatch target 數不同時兩者不同。
3. 梯度在第一個 microbatch 前歸零一次，之後各 microbatch 的 `forward_backward` 累加
   （**模型必須累加所有梯度，不可覆寫**，見 `docs/plugin.md`）。
4. grad norm、clip、AdamW、LR schedule 每次更新一次；`step` 與 `total_steps`、
   `warmup_steps` 都以更新計（HF `global_step`、`max_steps`）。
5. 紀錄（每次更新一行 `steps.jsonl`）：`loss` = 各 microbatch（已乘 scale）loss 依序以
   F32 相加（HF `tr_loss += tr_loss_step`，logging 每步時即為 HF 記錄的 loss）；
   `grad_norm` = 累積後、clip 前的全域 norm；`targets` = 整次更新的 target 數；`tokens`、
   `tokens_per_s`、`mfu` 與 `run.json` 的 `tokens_per_step`、`flops_per_step` 都是整次
   更新（FLOPs 為各 microbatch 相加），時間包含全部 microbatch 與 optimizer。`run.json`
   多記 `grad_accum`。
6. 負對照照舊以更新為單位：`skip-update:N` 不套用第 N 次更新；`drop-row:N` 丟掉第 N 次
   更新第一個 microbatch 的第 0 列 loss（分母仍是完整 target 數）。

### 與 HF Trainer 的對應（transformers 5.27.1 `trainer.py`）

- `get_batch_samples` 先取一次更新的 A 個批次，`_get_num_items_in_batch` 以
  `labels[..., 1:] != -100` 計數（因果 LM 會 shift）並相加，傳給每個 microbatch 的
  `compute_loss`；模型 `accepts_loss_kwargs`（`LlamaForCausalLM`、`Gemma4ForCausalLM`
  的 `forward(**kwargs)`）時 `ForCausalLMLoss` 用 `reduction="sum"` 再除以它，且
  `training_step` 不再除以 A。`hf_trainer.py` 在 A > 1 而模型不接受 loss kwargs 時直接
  報錯（那時 HF 會改成各 microbatch 平均再除以 A）。注意 `Gemma4Model`、
  `Gemma4ForConditionalGeneration` 設 `accepts_loss_kwargs = False`，對照必須用
  `Gemma4ForCausalLM`。
- `_clip_grad_norm` 與 `optimizer.step`、`lr_scheduler.step` 只在每次更新最後一個
  microbatch 後各一次；`on_step_begin` 在第一個 microbatch 前、`on_step_end` 在更新後。
- `hf_trainer.py` 傳 `gradient_accumulation_steps = A`、資料取 `B·A·steps` 列，記錄每次
  更新的 `num_items_in_batch`，在 `on_step_end` 把該次更新各 microbatch 的 loss 以 F32
  依序相加。`run parity` 比對 Rust 每次更新的 `targets` 與 HF `num_items_in_batch`
  （`verdict.targets_match_hf_num_items`）。

## 2. Optimizer 路徑（`optim/adamw`）

一次更新的 optimizer 路徑：`mt_grad_sumsq`（讀 g）→ `mt_grad_norm_finalize` → `mt_adamw`
（讀 g、p、m、v，寫 p、m、v 與 BF16 copy）。另外引擎每次更新先 memset 梯度 arena。
最低流量 = 4N（norm）+ 28N + 2N_bf16（step），N = 參數數。

**Bench**（`op bench optim/adamw`，`gemma_like(35, 262144)`：PLE 表 262144×8960 F32、嵌入
262144×1536 含 BF16 copy、276 個 2-D 矩陣 1.877 B 含 BF16 copy、227 個向量；合計
N = 4.630 B，BF16 copy 2.28 B；狀態 + 梯度約 79 GB）。H200 SXM，中位數，GB/s 以上述流量計：

| 項目 | 前（`3ced993`） | 後（`c64f492`） |
| --- | --- | --- |
| grad norm | 7.157 ms，2587 GB/s（54%） | 4.059 ms，4562 GB/s（95%） |
| AdamW step | 35.720 ms，3756 GB/s（78%） | 33.453 ms，4010 GB/s（84%） |
| **norm + clip + step** | **42.882 ms，3560 GB/s（74%）** | **37.491 ms，4072 GB/s（85%）** |
| 梯度 memset（參考） | 4.029 ms，4595 GB/s | 4.028 ms，4596 GB/s |

百分比相對 4.8 TB/s。Nest：前 `c3d3db29`、`b5724415`、`f7d4c14b`（三次一致），後 `f7d4c14b`
（與前同一節點同一 Run）。norm 已接近純讀頻寬上限；step 是 4 讀 4 寫混合流，84% 約為 H200
混合讀寫可達值，再往下要省 pass（例如在反向最後寫梯度時順便算平方和），屬模型／perf 包範圍。

改動：

- `mt_grad_sumsq`：每個 thread 一次發 8 個 load 再依序 `fmaf`。元素分配與相加順序不變，
  norm 逐位元相同（`b5724415` 前兩次更新的 loss、grad norm 完全相同即為佐證）。
- `mt_adamw`：16-byte 對齊的張量每 thread 4 個元素（float4 load/store、BF16 copy 一次寫
  8 bytes），不對齊或尾端走 scalar；`ParamSet` 依指標對齊設 `vec` 旗標（`TensorDesc`
  原 `pad` 欄位）。
- **數值改動**：第一版 float4 沿用原運算式，結果從第 2 次更新起與原 kernel 不同
  （`b5724415`）：PTX 裡的一般 `mul/add/sub` 可被 ptxas 依排程不同而收縮成 FMA，原 kernel
  的位元結果本來就取決於編譯器。現在每個 rounding 都顯式（`__fmul_rn` 等不可收縮、`fmaf`
  一次 rounding），依 torch 單張量 AdamW 的逐 op kernel 順序；唯一的公式差異是參數更新
  改為 `fma(-step_size, m / denom, p)`（torch `addcdiv_`），原為 `p + (-step_size·m) / denom`。
  float4 與 scalar 路徑逐位元相同（`op check optim/adamw` 新增此項）。tiny parity 重跑見 §3。

## 3. 驗證

RESULTS_VERIFY

## 4. 重跑指令

```bash
L="uv run --locked --no-default-groups --group dispatch python -m kestrel.launch"
# 梯度累積對照（HF FP32/BF16 vs Rust，含負對照）
$L run parity --config configs/tiny/accum.yaml
# A/B：base.yaml 在 00bc28d 與 HEAD 的逐位元比對、optimizer bench 前後、adamw 檢查
$L run engine --build base=00bc28d --build pre=3ced993 --train configs/tiny/base.yaml \
   --check optim/adamw --bench optim/adamw
# 只跑 bench（dims：layers、V）
$L run ops optim/adamw --bench optim/adamw:layers=35,V=262144 --iters 20 --experiment 03-gemma
```

`engine` 任務（`src/kestrel/tasks/engine.py`）：Nest 只送一個 commit 的原始碼、沒有 git
歷史，所以 `--build NAME=COMMIT` 在本機解析參數時把該 commit 與 HEAD 不同的 Rust 建置輸入
（`crates/`、`Cargo.*`、`rust-toolchain.toml`）壓縮放進參數；遠端以 HEAD 的樹覆蓋這些檔案
另建一個 `kestrel`。`--train` 的 config 在每個 build 上跑，per-update `loss`、`grad_norm`
與 head 逐位元比較；`--bench` 在每個 build 上跑（舊 build 沒有該 bench 時記為失敗，不影響
`ok`）。

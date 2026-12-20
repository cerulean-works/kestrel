# 00 → 00.5 交接

00 框架組交給 00.5 共用元件組的框架、最小插入範例與重跑指令。數字都有 Nest 紀錄，路徑在每項後面。

## 交接內容

| 項目 | 位置 |
| --- | --- |
| 框架 commit | 本檔所在 commit（`git log -1 -- docs/handoff-00.5.md`）；驗收量測在 5f3a44d 與 d2b7265 |
| 插入指南 | `docs/plugin.md` |
| 最小模型範例 | `crates/kestrel-models/src/tiny/mod.rs`、`configs/tiny/*.yaml`、`src/kestrel/reference/tiny.py` |
| 抽出再融合範例 | `norm/rmsnorm` + `elementwise/residual_add` → `norm/add_rmsnorm`（`configs/tiny/unfused.yaml` 切換） |
| 事件紀錄 | `experiments/00-framework/events.jsonl` |

## 驗收結果（H200 SXM，tiny：Llama 架構，vocab 8192、d 256、4 層、4×2048 tokens）

**50 次有效更新 HF 對照**（commit 5f3a44d：`runs/7f70e4aa2f0b4947b4360cba72abfc27/parity.json`；
前一輪 `runs/2d42dfeeda4d4bbf98275a25e19c8f90/`）
- strict 與校準判定都通過。校準判定的容差取 HF BF16 共 7 次執行（含 eager）的最大偏差。
- 負對照 `skip-update:25`、`drop-row:10` 都被抓出。
- 融合與未融合路徑 step-1 梯度、50 步後權重 39/39 逐位元相同。
- 39 張量 Rust/HF BF16 平均偏差比的中位數：ΔW 0.97、step-1 梯度 0.94、m 0.98、v 0.99；
  loss 0.58、grad norm 0.97。
- strict 判定（容差只取一次 HF BF16）本身很吵：同一輪 5 次 HF 重跑中有 3 次自己不過，
  前一輪的 Rust 也不過。原因在 `model.norm.weight` 的 m/v 取樣變異大（HF 0.00065–0.00237，
  Rust 0.00092–0.00256）；Rust 平均是 HF 的 1.27–1.34 倍，與 HF 樣本重疊。

**速度**（commit 5f3a44d：`runs/385bea9136b34cb7bbe3eed6570adf89/`，交錯 3 次；d2b7265 重測
`runs/b7bc757b0dff4cb7ab540c6e0a4e79b0/`：融合 5.464 vs 未融合 5.538 ms）
- tiny 整步 5.47 ms，1.50M tokens/s，MFU 6.7%，峰值 reserved 1.43 GiB；tiny 不要求 75%。
- 對照：HF Trainer BF16 12.9 ms（Rust 快 2.4 倍），FP32 19.5 ms。
- 融合 add+RMSNorm 對未融合：5.470 vs 5.512 ms（−0.8%），launch 數 74 vs 82，loss 相同。

**框架抽象成本**（`kestrel overhead`：直接 `cuLaunchKernel` 對框架 op 呼叫，先跑 A/A 定等價界限，
再跑 ABBA 交錯，取 95% t 信賴區間；另把 driver 的 launch 換成 stub，單獨量 host 路徑）
- 兩條路徑 launch 同一個 function，框架呼叫 0 次配置、0 次同步。
- host 路徑（d2b7265，`nest/1735e04a626d49dd890ee52fe5487936.json`）：直接 2.4 ns，框架 11.8 ns，
  差 9.4 ns/launch（95% CI 9.4–9.4）。原本是 34 ns：慢路徑（CString、format!）和主路徑寫在同一個
  函式，導致無法 inline，shape 檢查又重算 numel。這是 4096 元素 launch 時間（2.07 µs）的 0.45%，
  低於 1% 的界限下限。
- GPU 計時 A/B：2M、16M 元素無可偵測損失。4096 元素時 CI 為 −0.023 到 −0.021 µs（判定「框架較快」），
  不是損失，但也代表 launch-bound 尺寸下 GPU 計時有約 ±20 ns 的系統偏差，解析不了 9 ns 的差，
  所以以 host 路徑的量測為準。整步影響約 74 × 9.4 ns ≈ 0.7 µs / 5.46 ms（0.013%）。

## 重跑

```bash
make setup
L="uv run --locked --no-default-groups --group dispatch python -m kestrel.launch"
git checkout <commit>
$L run ops                                                   # 全部 kernel 檢查
$L run parity --config configs/tiny/base.yaml --candidates configs/tiny/unfused.yaml \
    --hf-reruns 5 --samples 6 --sample-config configs/tiny/atomic_embed.yaml
$L run train --config configs/tiny/base.yaml --config configs/tiny/unfused.yaml --repeat 3 --profile 21:30
$L run hf --config configs/tiny/base.yaml
$L run overhead
```

本機檢查（不需 GPU）：`make check`、`make kernels`（NVRTC 編 sm_90，需 `make setup-cuda`）。

## 已知限制與已處理項目（00.5 或模型組接手）

- **attention（交由 00.5 負責）**：attention 是共用元件，flash attention 與 GQA 由 00.5 共用元件組
  實作，00 不做。現有的 `attention/naive` 只支援 MHA，會實體化 S×S 分數；tiny 每步約 3.2 ms
  花在 softmax，是目前最大的成本。新實作請放在 `crates/kestrel-cuda/kernels/attention/<op>/`，
  介面沿用 `attention/naive` 的 `forward`/`backward`（含 `doc_start` 文件遮罩），check 對 naive
  或 CPU 參考比對。完成後用 `run parity`（含 `--set data.eos=0 --set data.doc_masking=true`）與
  `run train --repeat 3` 驗證數值與整步時間。
- **文件遮罩**：`data.eos` + `doc_masking` 時，Rust 重置位置、注意力不跨文件；HF 端給同規則的
  `position_ids`，不傳 attention mask，由 transformers 偵測 packed sequence 並逐文件遮罩。
  synthetic 資料可用 `data.eos`、`data.mean_doc` 產生文件（`configs/tiny/docs.yaml`）。
  50 次更新對照（7c585f5，`runs/38ef3d04f0c940fea8e55e224c17455e/parity.json`，eos=0、平均
  文件長 512）：strict 與校準都通過，6 次 HF BF16 變體也都過 strict，負對照抓出，融合/未融合
  39/39 逐位元，Rust/HF 偏差比中位數 0.95–0.96。Rust 5.28 ms/步，HF BF16 13.4 ms。
- **單 GPU**：沒有資料平行或張量平行，MFU 分母的 GPU 數固定為 1。
- **H200 映像沒有 C 編譯器**：kernel 一律走 NVRTC。本機可用 `--features kestrel-cli/cuda`
  走 nvcc 路徑建置。
- **Nest**：每人最多 2 個 active Run。環境建置遇 SSH 逾時的 execution 會卡在 UNKNOWN 並佔名額，
  需要 Nest 端對帳。

## 狀態

見 `experiments/00-framework/events.jsonl` 最後一筆。

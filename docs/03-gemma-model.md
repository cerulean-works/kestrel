# 03 Gemma 4 E2B：模型（`crates/kestrel-models/src/gemma/`）

`model` 包的交付：Rust 模型（前向 + 反向，所有參數）、HF 對照、設定、FLOPs 與 50 次更新對照。
op 介面見 `docs/03-plan.md` §4；共用 op 見 `docs/common/*.md`。

## 1. 結構與參數

HF `Gemma4ForCausalLM`（transformers 5.27.1）純文字部分，參數名即 HF state-dict 名稱：

| 參數 | 形狀 | 備註 |
| --- | --- | --- |
| `model.embed_tokens.weight` | [V, D] | ×√D（F32）；綁定頭（`tie_word_embeddings`），只有一個參數 |
| `model.embed_tokens_per_layer.weight` | [V, L·P] | PLE 表，×√P；只查表（無 BF16 副本） |
| `model.per_layer_model_projection.weight` | [L·P, D] | ×D^-0.5 |
| `model.per_layer_projection_norm.weight` | [P] | |
| `model.layers.{i}.self_attn.{q_proj,q_norm,o_proj}` | | 所有層 |
| `model.layers.{i}.self_attn.{k_proj,v_proj,k_norm}` | | 只有非共用 KV 層（i < L − `num_kv_shared_layers`）；v_norm 無權重 |
| `model.layers.{i}.mlp.{gate,up,down}_proj` | F 或 2F | 共用 KV 層 2F（`use_double_wide_mlp`） |
| `model.layers.{i}.{input,post_attention,pre_feedforward,post_feedforward}_layernorm` | [D] | sandwich norm |
| `model.layers.{i}.{per_layer_input_gate,per_layer_projection,post_per_layer_input_norm}` | [P,D]、[D,P]、[D] | PLE 分支 |
| `model.norm.weight` | [D] | |

`layer_scalar`（HF buffer，恆為 1、不訓練）在 Rust 省略；HF 對照把它設為 non-persistent。

## 2. 數值（對照 HF Trainer BF16 autocast + FP32 參數，逐行核對 `modeling_gemma4.py`）

| 位置 | HF | Rust |
| --- | --- | --- |
| 殘差流 | F32（embedding F32，`residual + bf16_branch` 升為 F32） | F32 |
| pre-norm（input、pre_ff） | F32 輸入 → F32 輸出，下一個 GEMM 轉 BF16 | `NormSpec::GEMMA4` F32→BF16（同一次捨入）；殘差加融合（`add_forward_ex`） |
| post-norm（attn、ff、PLE） | BF16 → BF16 | BF16 → BF16；反向 dy = bf16(dres) |
| q_norm / k_norm / v_norm | BF16 → BF16，每頭 | `qk_norm`（v 無權重） |
| RoPE | `rotary_emb(inputs_embeds)` → cos/sin 為 **F32**；BF16 q·F32 cos → F32，進 attention 時 autocast 轉 BF16 | FP32 表、FP32 運算、一次捨入到 BF16（同 HF） |
| attention | sdpa（BF16），scale 1，sliding 窗 512 | `attention/flash` `.window(512).scale(1.0)`，`doc_start` 文件遮罩 |
| 共用 KV 反向 | 來源 K 為 F32（rope 輸出）、各消費層梯度 F32 相加；V 為 BF16、梯度 BF16 相加 | 來源層 dK、dV 各一個 F32 緩衝（歸零），消費層與來源層都 `accumulate`；之後 RoPE 反向（F32，原地）→ k_norm / v_norm 反向（F32 dy → BF16 dx）→ k/v GEMM。比 HF 少兩次 BF16 捨入 |
| MLP | `bf16(gelu_tanh(g))·u` | `activation/geglu` |
| PLE | 見 `docs/03-plan.md` §4 | `embedding/ple`（`combine_*`、`gate_*`） |
| 頭 | BF16 logits，BF16 softcap（÷30、tanh、×30），F32 CE | `loss/linear_cross_entropy` fused，softcap 在 F32 |

## 3. HF 對照（`src/kestrel/reference/gemma.py`）的必要設定

- **`use_cache=False`**：Gemma4TextConfig 預設 `use_cache=True`，模型在訓練中也會建 `DynamicCache`；
  `masking_utils._preprocess_mask_arguments` 只在 `cache is None` 時從 `position_ids` 偵測 packed
  文件，所以預設設定下 packed 文件會跨文件注意。實測（7 層小模型，兩份文件）：`use_cache=True` 時
  packed 與逐文件 logits 最大差 0.85；`False` 時 eager、sdpa 都 ≤ 1e-5（`tests/test_reference_gemma.py`）。
  sliding 層的窗以文件內位置計算（`remap_positions_for_packed_sequence`），與 Rust 的
  `lo(q) = max(doc_start, q − W + 1)` 相同。
- **`pad_token_id=None`**：官方設定 `pad_token_id=0` 使兩個 embedding 都是 `padding_idx=0`，token 0
  的查表梯度為 0。預訓練 packed 資料沒有 padding，Rust 把每個 id 當一般 token；HF 對照因此不設
  padding_idx（與官方 config 唯一的差異）。
- `layer_scalar` 設為 non-persistent（`hf_trainer` 嚴格比對參數名）。

## 4. 設定（`configs/gemma/`）

| 檔案 | 用途 |
| --- | --- |
| `slice.yaml` | 50 次更新對照：7 層 `[S,F,S,S,S,S,F]`、`num_kv_shared_layers: 5`（第 0/1 層為 sliding/full 來源，2–6 層重用並用 12288 MLP），原生 V、D、頭、head dim、窗、RoPE、softcap、PLE 列數；PLE 寬 7×256；4×2048；init std 0.02、lr 1e-3（同 tiny） |
| `slice_docs.yaml` | packed 不等長文件（eos 1、平均 512） |
| `slice_unfused.yaml` | 殘差加不融合（應與 slice 逐位元相同） |
| `slice_atomic_embed.yaml` | embedding 反向用 atomics（`--sample-config` 的雜訊取樣） |
| `e2b.yaml` | 完整 35 層（MFU 正式配置） |

## 5. FLOPs

`dense = 2·T·(實際執行的 matmul 參數)`：每層 q、o，非共用層加 k、v（1 頭），MLP 3·D·F_i，PLE gate +
projection 2·D·P；另加 `per_layer_model_projection`（D·L·P）與輸出頭（V·D）。attention 每層
`4·dh·Hq·visible_pairs(doc_lengths, window_i)`（sliding 窗 512，full 只有 causal + 文件），共用 KV 層也算
（它們各自做一次 attention）。不含查表、重算、優化器。

## 6. 結果

（待 Nest 執行後填入）

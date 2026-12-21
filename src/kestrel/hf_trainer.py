"""
HF Trainer reference run: the same model, initial weights, batches, optimizer and
schedule as `kestrel train`, through `transformers.Trainer`, recording what the parity
check compares (per-step loss and pre-clip gradient norm, step-1 gradients, final
weights, AdamW moments) and per-step wall time.

Matching choices (see the project's acceptance method):
- explicit `torch.optim.AdamW(foreach=False, fused=False)` with decay only on 2-D
  weights, and `transformers.get_scheduler` with the formal total steps; training is
  stopped after `steps` updates by a callback (`should_training_stop`);
- sequential batches; labels = input ids with labels[:, 0] = -100 (HF shifts), so the
  token count is B x (S - 1) as in Rust;
- gradient accumulation (`train.grad_accum`, default 1) is Trainer's
  `gradient_accumulation_steps`: update u takes batches u*A .. u*A+A-1 in order; the
  model accepts loss kwargs, so each microbatch loss is sum / `num_items_in_batch`
  (targets over the whole update) and the recorded loss of an update is the F32 sum of
  its microbatch losses, as Trainer accumulates `tr_loss`;
- FP32 runs disable TF32; BF16 runs use Trainer's autocast over FP32 parameters;
- documents (`eos` with `doc_masking`): `position_ids` restart after each eos as in
  `HostBatch::from_rows`, and no attention mask is passed, so transformers detects
  the packed sequences and masks attention per document (sdpa and eager). Labels stay
  the shifted inputs, as in Rust.
"""

from __future__ import annotations

import json
import time
from pathlib import Path


def doc_positions(row, eos: int):
    """Position of each token within its document; a document ends at (and includes)
    an `eos` token, as in Rust's `HostBatch::from_rows`."""
    import numpy as np

    pos = np.empty(len(row), dtype=np.int64)
    start = 0
    for i, t in enumerate(row):
        pos[i] = i - start
        if t == eos:
            start = i + 1
    return pos


def run_hf(
    model_key: str,
    describe: dict,
    init_dir: str,
    data_dir: str,
    train: dict,
    steps: int,
    precision: str,
    out_dir: str,
    attn: str = "sdpa",
    dump: bool = True,
    seed: int = 0,
    eos: int | None = None,
    doc_masking: bool = False,
    label_boundary: str = "row",
) -> dict:
    import numpy as np
    import torch
    from transformers import Trainer, TrainerCallback, TrainingArguments, get_scheduler

    from kestrel import reference, tensors

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model = reference.build(model_key, describe, attn_implementation=attn)
    w0 = tensors.load(init_dir)
    sd = {k: torch.from_numpy(np.array(v)) for k, v in w0.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # A tied head (`tie_word_embeddings`) is the embedding tensor: Rust has one parameter.
    tied = getattr(model, "_tied_weights_keys", None) or {}
    if getattr(model.config, "tie_word_embeddings", False) and isinstance(tied, dict):
        missing = [k for k in missing if k not in tied]
    if missing or unexpected:
        raise RuntimeError(f"weight names differ: missing={missing} unexpected={unexpected}")
    model = model.to("cuda", dtype=torch.float32)

    toks, _meta = tensors.load_tokens(data_dir)
    b, s = int(train["batch_size"]), int(train["seq_len"])
    accum = int(train.get("grad_accum", 1) or 1)
    rows = toks[: b * accum * steps, :s].astype(np.int64)
    if rows.shape[0] < b * accum * steps:
        raise RuntimeError(
            f"data has {rows.shape[0]} rows, {steps} updates need {b * accum * steps}"
        )

    class Rows(torch.utils.data.Dataset):
        def __len__(self):
            return rows.shape[0]

        def __getitem__(self, i):
            ids = torch.from_numpy(rows[i])
            labels = ids.clone()
            labels[0] = -100
            if label_boundary == "document" and eos is not None:
                # No target crosses a document: the token after each eos is not predicted
                # (HF shifts labels by one inside the loss).
                ends = (ids[:-1] == eos).nonzero().flatten()
                labels[ends + 1] = -100
            item = {"input_ids": ids, "labels": labels}
            if doc_masking and eos is not None:
                item["position_ids"] = torch.from_numpy(doc_positions(rows[i], eos))
            return item

    decay, no_decay = [], []
    for _name, p in model.named_parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": float(train["weight_decay"])},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=float(train["lr"]),
        betas=(float(train["beta1"]), float(train["beta2"])),
        eps=float(train["eps"]),
        foreach=False,
        fused=False,
    )
    sched_name = train.get("schedule", "cosine")
    kw = {}
    if sched_name == "cosine" and float(train.get("min_lr_ratio", 0) or 0) > 0:
        sched_name = "cosine_with_min_lr"
        kw["scheduler_specific_kwargs"] = {"min_lr_rate": float(train["min_lr_ratio"])}
    sched = get_scheduler(
        sched_name,
        opt,
        num_warmup_steps=int(train.get("warmup_steps", 0)),
        num_training_steps=int(train["total_steps"]),
        **kw,
    )

    rec: dict = {"loss": [], "grad_norm": [], "lr": [], "step_ms": [], "num_items": []}
    pending: list = []  # microbatch losses of the current update
    grad1: dict = {}

    class Rec(Trainer):
        def training_step(self, model, inputs, num_items_in_batch=None):
            if accum > 1 and not self.model_accepts_loss_kwargs:
                # Without loss kwargs Trainer averages microbatch means instead.
                raise RuntimeError("grad_accum > 1 needs a model that accepts loss kwargs")
            loss = super().training_step(model, inputs, num_items_in_batch)
            if not pending:
                n = num_items_in_batch
                rec["num_items"].append(int(n.item()) if torch.is_tensor(n) else n)
            pending.append(float(loss))
            return loss

        def _clip_grad_norm(self, model):
            if dump and not grad1:
                for n, p in model.named_parameters():
                    if p.grad is not None:
                        grad1[n] = p.grad.detach().float().cpu().numpy().copy()
            norm = super()._clip_grad_norm(model)
            rec["grad_norm"].append(float(norm))
            return norm

    class Timer(TrainerCallback):
        t0 = 0.0

        def on_step_begin(self, args, state, control, **kw):
            torch.cuda.synchronize()
            Timer.t0 = time.perf_counter()

        def on_step_end(self, args, state, control, **kw):
            torch.cuda.synchronize()
            rec["step_ms"].append((time.perf_counter() - Timer.t0) * 1e3)
            total = np.float32(0.0)
            for x in pending:
                total = np.float32(total + np.float32(x))
            rec["loss"].append(float(total))
            pending.clear()
            rec["lr"].append(opt.param_groups[0]["lr"])
            if state.global_step >= steps:
                control.should_training_stop = True

    args = TrainingArguments(
        output_dir=str(out / "hf_trainer"),
        per_device_train_batch_size=b,
        gradient_accumulation_steps=accum,
        max_steps=int(train["total_steps"]),
        learning_rate=float(train["lr"]),
        weight_decay=float(train["weight_decay"]),
        max_grad_norm=float(train["grad_clip"]),
        bf16=precision == "bf16",
        tf32=False,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        dataloader_num_workers=0,
        dataloader_drop_last=True,
        train_sampling_strategy="sequential",
        remove_unused_columns=False,
        seed=seed,
        disable_tqdm=True,
    )
    trainer = Rec(
        model=model, args=args, train_dataset=Rows(), optimizers=(opt, sched), callbacks=[Timer()]
    )
    t0 = time.perf_counter()
    trainer.train()
    wall = time.perf_counter() - t0
    # rec["lr"] holds the rate *after* each scheduler step; the rate each update used:
    used_lr = [float(train["lr"]) * sched.lr_lambdas[0](i) for i in range(len(rec["loss"]))]

    if dump:
        named = dict(model.named_parameters())
        tensors.save(out / "grad1", grad1)
        tensors.save(
            out / "w_final", {n: p.detach().float().cpu().numpy() for n, p in named.items()}
        )
        st = opt.state
        tensors.save(
            out / "adam_m", {n: st[p]["exp_avg"].float().cpu().numpy() for n, p in named.items()}
        )
        tensors.save(
            out / "adam_v", {n: st[p]["exp_avg_sq"].float().cpu().numpy() for n, p in named.items()}
        )
    result = {
        "precision": precision,
        "attn": attn,
        "steps": len(rec["loss"]),
        "grad_accum": accum,
        "model_accepts_loss_kwargs": bool(trainer.model_accepts_loss_kwargs),
        "num_items": rec["num_items"],
        "loss": rec["loss"],
        "grad_norm": rec["grad_norm"],
        "lr": used_lr,
        "step_ms": rec["step_ms"],
        "wall_s": wall,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0),
    }
    (out / "hf.json").write_text(json.dumps(result) + "\n")
    return result

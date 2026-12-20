"""HF golden outputs for the 00.5 dense_and_norm ops (C004 RMSNorm, C002 QK-Norm, C005 SwiGLU).

Runs the Hugging Face modules of every host model on CPU and writes `hf_norm_golden.bin`, which
`kestrel_cuda::ops::norm::rmsnorm` (unit test and GPU check) and `activation/swiglu` read to
prove that the Kestrel formulas, parameter semantics and BF16 cast order match HF:

- `y`: the module run in BF16 (BF16 input, BF16 weights; DeepSeek keeps FP32 weights), so the
  cast order of each model shows up in the last bit.
- `dx`, `dw`: autograd of `sum(y * dy)` with the module and input in FP32 (formula check),
  sampled at 512 evenly spaced indices.

Inputs are regenerated on the Rust side from the seeds in the header (`rand_vec` below is the
same SplitMix64 as `kestrel_cuda::registry::rand_vec`), so the file holds outputs only.

Rerun (CPU, a few seconds; needs torch + transformers, e.g. the repo's .venv):
    python crates/kestrel-cuda/testdata/hf_norm_golden.py
"""

from __future__ import annotations

import pathlib
import struct

import numpy as np
import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4RMSNorm,
    DeepseekV4UnweightedRMSNorm,
)
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
from transformers.models.llama4.modeling_llama4 import Llama4TextRMSNorm
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHRMSNorm
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
from transformers.models.qwen4.modeling_qwen4 import Qwen4TextRMSNorm

OUT = pathlib.Path(__file__).with_name("hf_norm_golden.bin")
SAMPLES = 512


class HuginnRMSNorm(nn.Module):
    """Verbatim from huginn-0125 raven_modeling_minimal.py (`RMSNorm`, `RMSNorm_llama`)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        with torch.autocast(enabled=False, device_type=x.device.type):
            return self._norm(x.float()).type_as(x) * self.weight


def rand_vec(n: int, seed: int, scale: float) -> np.ndarray:
    """kestrel_cuda::registry::rand_vec: SplitMix64 -> f32 in [-scale, scale)."""
    m = (1 << 64) - 1
    s = seed
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        s = (s + 0x9E3779B97F4A7C15) & m
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
        z ^= z >> 31
        out[i] = np.float32(z >> 40) / np.float32(1 << 24) * np.float32(2.0) - np.float32(1.0)
    return out * np.float32(scale)


def bf16(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(a).to(torch.bfloat16)


# (case, model preset, module factory, rows, heads, group, weight: none|full|grouped-full, seed)
# `heads` > 1 with a [group] weight is the per-head QK-norm layout [rows, heads, group].
NORM_CASES = [
    ("gemma4_d1536", "gemma4", lambda: Gemma4RMSNorm(1536, eps=1e-6), 2, 1, 1536, "w", 11),
    ("gemma4_q_h8_d256", "gemma4", lambda: Gemma4RMSNorm(256, eps=1e-6), 2, 8, 256, "w", 12),
    ("gemma4_q_h8_d512", "gemma4", lambda: Gemma4RMSNorm(512, eps=1e-6), 1, 8, 512, "w", 13),
    (
        "gemma4_v_h1_d256",
        "gemma4",
        lambda: Gemma4RMSNorm(256, eps=1e-6, with_scale=False),
        4,
        1,
        256,
        "none",
        14,
    ),
    ("qwen35_d2048", "qwen35", lambda: Qwen3_5RMSNorm(2048, eps=1e-6), 2, 1, 2048, "w", 21),
    ("qwen35_q_h8_d256", "qwen35", lambda: Qwen3_5RMSNorm(256, eps=1e-6), 2, 8, 256, "w", 22),
    ("qwen4_d2048", "qwen4", lambda: Qwen4TextRMSNorm(2048, eps=1e-6), 2, 1, 2048, "w", 31),
    (
        "qwen4_hc_r4_d2048",
        "qwen4",
        lambda: Qwen4TextRMSNorm(8192, group_size=2048, eps=1e-6),
        1,
        4,
        2048,
        "wfull",
        32,
    ),
    (
        "deepseek_v4_d5120",
        "deepseek_v4",
        lambda: DeepseekV4RMSNorm(5120, eps=1e-6).to(torch.float32),
        1,
        1,
        5120,
        "w",
        41,
    ),
    (
        "deepseek_v4_qa_d1280",
        "deepseek_v4",
        lambda: DeepseekV4RMSNorm(1280, eps=1e-6).to(torch.float32),
        2,
        1,
        1280,
        "w",
        42,
    ),
    (
        "deepseek_v4_qb_h8_d512",
        "deepseek_v4_unweighted",
        lambda: DeepseekV4UnweightedRMSNorm(eps=1e-6),
        1,
        8,
        512,
        "none",
        43,
    ),
    ("llama4_d5120", "llama4", lambda: Llama4TextRMSNorm(5120, eps=1e-5), 1, 1, 5120, "w", 51),
    ("huginn_d5280", "huginn", lambda: HuginnRMSNorm(5280, eps=1e-6), 1, 1, 5280, "w", 61),
    (
        "nemotron_h_d4096",
        "nemotron_h",
        lambda: NemotronHRMSNorm(4096, eps=1e-5),
        1,
        1,
        4096,
        "w",
        71,
    ),
]
ZERO_CENTERED = {"qwen35", "qwen4"}


def norm_case(name, model, make, rows, heads, group, wkind, seed):
    n = rows * heads * group
    x = rand_vec(n, seed, 2.0)
    dy = rand_vec(n, seed + 1, 1.0)
    p = 0 if wkind == "none" else (heads * group if wkind == "wfull" else group)
    w = None
    if p:
        v = rand_vec(p, seed + 2, 1.0)
        w = v * np.float32(0.5) if model in ZERO_CENTERED else np.float32(1.0) + np.float32(0.5) * v
    # Round inputs to BF16 once; both runs see the same values.
    x = bf16(x).float().numpy()
    dy = bf16(dy).float().numpy()
    if w is not None:
        w = bf16(w).float().numpy()
    shape = (rows, heads * group) if wkind in ("wfull",) else (rows, heads, group)
    if heads == 1:
        shape = (rows, group)

    def build(dtype):
        m = make()
        if w is not None:
            with torch.no_grad():
                m.weight.copy_(torch.from_numpy(w))
        keep_fp32 = model.startswith("deepseek")
        return m if keep_fp32 else m.to(dtype)

    # BF16 forward: the cast order is visible here.
    m16 = build(torch.bfloat16)
    y16 = m16(torch.from_numpy(x).reshape(shape).to(torch.bfloat16)).to(torch.bfloat16)
    # FP32 forward + backward: formula and gradients.
    m32 = build(torch.float32)
    xt = torch.from_numpy(x).reshape(shape).clone().requires_grad_(True)
    y32 = m32(xt)
    (y32 * torch.from_numpy(dy).reshape(shape)).sum().backward()
    out = {
        "y": y16.reshape(-1),
        "dx": xt.grad.reshape(-1),
    }
    if w is not None:
        out["dw"] = m32.weight.grad.reshape(-1)
    meta = dict(
        kind="norm",
        name=name,
        model=model,
        rows=rows,
        heads=heads,
        group=group,
        weight=wkind,
        seed=seed,
    )
    return meta, out


# SwiGLU layouts: Huginn GatedMLP (fc -> chunk(2) halves, gate first), Llama 4 experts
# (gate_up_proj bmm -> chunk(2) halves), Qwen3.5 / Llama 4 dense MLP (separate gate_proj, up_proj).
SWIGLU_CASES = [
    ("huginn_fused_f17920", "halves", 1, 17920, 81),
    ("llama4_expert_fused_f8192", "halves", 1, 8192, 82),
    ("qwen35_separate_f6144", "separate", 1, 6144, 83),
]


def swiglu_case(name, layout, rows, f, seed):
    act = ACT2FN["silu"]
    gu = bf16(rand_vec(rows * 2 * f, seed, 4.0)).float().numpy()
    dh = bf16(rand_vec(rows * f, seed + 1, 1.0)).float().numpy()

    def mlp(t):
        if layout == "halves":
            g, u = t.chunk(2, dim=-1)  # HF: x_fc_1, x_fc_2 = self.fc(x).chunk(2, dim=-1)
        else:
            g, u = t[:, :f], t[:, f:]  # separate gate_proj / up_proj outputs, stored as halves here
        return act(g) * u

    h16 = mlp(torch.from_numpy(gu).reshape(rows, 2 * f).to(torch.bfloat16))
    t = torch.from_numpy(gu).reshape(rows, 2 * f).clone().requires_grad_(True)
    (mlp(t) * torch.from_numpy(dh).reshape(rows, f)).sum().backward()
    meta = dict(kind="swiglu", name=name, layout=layout, rows=rows, f=f, seed=seed)
    return meta, {"y": h16.reshape(-1), "dx": t.grad.reshape(-1)}


def main():
    cases = [norm_case(*c) for c in NORM_CASES] + [swiglu_case(*c) for c in SWIGLU_CASES]
    header, blob = [], bytearray()
    for meta, out in cases:
        # Gradients are sampled at SAMPLES evenly spaced indices k * len // SAMPLES (keeps the
        # file small; Nest ships at most 3 MB of sources). y is stored whole (BF16 bit check).
        lens = {k: v.numel() for k, v in out.items()}
        out = {
            k: (
                v
                if k == "y" or v.numel() <= SAMPLES
                else v[(torch.arange(SAMPLES) * v.numel()) // SAMPLES]
            )
            for k, v in out.items()
        }
        fields = " ".join(f"{k}={v}" for k, v in meta.items())
        sizes = " ".join(f"n_{k}={v.numel()} len_{k}={lens[k]}" for k, v in out.items())
        header.append(f"case {fields} {sizes}")
        for k, v in out.items():
            if k == "y":
                blob += v.to(torch.bfloat16).view(torch.int16).numpy().astype("<i2").tobytes()
            else:
                blob += v.to(torch.float32).numpy().astype("<f4").tobytes()
    text = (
        "# HF golden for kestrel dense_and_norm (generated by hf_norm_golden.py; "
        f"torch {torch.__version__}).\n" + "\n".join(header) + "\nEND\n"
    ).encode()
    OUT.write_bytes(struct.pack("<I", len(text)) + text + bytes(blob))
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {len(cases)} cases)")


if __name__ == "__main__":
    main()

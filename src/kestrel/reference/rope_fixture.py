"""Hugging Face RoPE fixture for `position/rope` (00.5 package B, C003/C039).

Builds each host model's actual `transformers` rotary module (or, for Huginn, which is
not in `transformers`, a verbatim transcription of `raven_modeling_minimal.py`), and
writes, per configuration:

- `inv_freq` as the module holds it, and the post-processing `attention_scaling`;
- `cos`/`sin` at a few positions, at the width of the rotated pairs (the module returns
  them duplicated to the full rotary width; the script asserts the duplicate halves
  match before keeping one);
- a BF16-representable head vector `x` per position, HF's FP32 output `y`
  (`apply_rotary_pos_emb` / `apply_rotary_emb` of the model file) and HF's BF16 output
  `ybf16` (cos/sin cast to BF16 as the module does, input BF16).

Values are written as FP32 bit patterns in hex, so the Rust side compares bits.

    /home/nathan/kestrel/.venv/bin/python -I src/kestrel/reference/rope_fixture.py \
        crates/kestrel-cuda/kernels/position/rope/hf_fixture.txt

`cargo test -p kestrel-cuda rope` checks the host tables against this file; the GPU
check of `position/rope` runs the kernel on `x` and compares with `y` and `ybf16`.
"""

from __future__ import annotations

import struct
import sys

import torch
import transformers
from transformers.models.deepseek_v4 import configuration_deepseek_v4 as dsc
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as dsm
from transformers.models.gemma4 import configuration_gemma4 as gc
from transformers.models.gemma4 import modeling_gemma4 as gm
from transformers.models.llama4 import configuration_llama4 as lc
from transformers.models.llama4 import modeling_llama4 as lm
from transformers.models.qwen3_5 import configuration_qwen3_5 as q35c
from transformers.models.qwen3_5 import modeling_qwen3_5 as q35m
from transformers.models.qwen4 import configuration_qwen4 as q4c
from transformers.models.qwen4 import modeling_qwen4 as q4m

POSITIONS = [0, 1, 2, 511, 4095, 8191, 8192, 8193, 32767]


def hexs(t: torch.Tensor) -> str:
    t = t.detach().to(torch.float32).reshape(-1).tolist()
    return " ".join(f"{struct.unpack('<I', struct.pack('<f', v))[0]:08x}" for v in t)


def bf16_vec(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(n, generator=g) * 4 - 2).to(torch.bfloat16).to(torch.float32)


def pos_ids() -> torch.Tensor:
    return torch.tensor([POSITIONS], dtype=torch.long)


def half_of(cos: torch.Tensor, pairing: str) -> torch.Tensor:
    """[P, W] duplicated cos/sin -> [P, W/2] (asserting the duplicate matches)."""
    w = cos.shape[-1]
    if pairing == "half":
        a, b = cos[..., : w // 2], cos[..., w // 2 :]
    else:
        a, b = cos[..., 0::2], cos[..., 1::2]
    assert torch.equal(a, b), "duplicated cos/sin halves differ"
    return a


# --- Gemma 4: apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=2) on [B, S, H, D] ---------

GEMMA_ROPE = {
    "full_attention": {
        "partial_rotary_factor": 0.25,
        "rope_theta": 1000000.0,
        "rope_type": "proportional",
    },
    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
}


def gemma(layer_type: str, dh: int):
    cfg = gc.Gemma4TextConfig(
        head_dim=256,
        global_head_dim=512,
        num_attention_heads=8,
        num_key_value_heads=1,
        hidden_size=1536,
        num_hidden_layers=5,
        layer_types=["sliding_attention"] * 4 + ["full_attention"],
        rope_parameters=GEMMA_ROPE,
    )
    rot = gm.Gemma4TextRotaryEmbedding(cfg)
    inv = getattr(rot, f"{layer_type}_inv_freq")
    scaling = getattr(rot, f"{layer_type}_attention_scaling")

    def run(x: torch.Tensor):  # x [P, dh]
        xx = x[None, :, None, :]
        cos, sin = rot(xx, pos_ids(), layer_type)
        y = gm.apply_rotary_pos_emb(xx, cos, sin, unsqueeze_dim=2)[0, :, 0]
        return cos[0], sin[0], y

    return inv, scaling, run, "half"


# --- Qwen3.5 / Qwen4: apply_rotary_pos_emb(q, k, cos, sin) on [B, H, S, D] ---------------


def qwen(cfg_mod, mod, heads: int):
    rope = {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "rope_type": "default",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
    }
    cls = cfg_mod.Qwen3_5TextConfig if cfg_mod is q35c else cfg_mod.Qwen4TextConfig
    cfg = cls(
        head_dim=256,
        num_attention_heads=heads,
        num_key_value_heads=2,
        hidden_size=2048,
        num_hidden_layers=4,
        rope_parameters=rope,
    )
    emb_cls = mod.Qwen3_5TextRotaryEmbedding if mod is q35m else mod.Qwen4TextRotaryEmbedding
    rot = emb_cls(cfg)

    def run(x: torch.Tensor):
        xx = x[None, None]  # [1, 1, P, D]
        cos, sin = rot(xx, pos_ids())
        q, _ = mod.apply_rotary_pos_emb(xx, xx.clone(), cos, sin)
        return cos[0], sin[0], q[0, 0]

    return rot.inv_freq, rot.attention_scaling, run, "half"


# --- DeepSeek V4: interleaved RoPE on the trailing 64 dims, main and compress tables ------


def deepseek(layer_type: str):
    cfg = dsc.DeepseekV4Config(
        head_dim=512,
        num_attention_heads=64,
        num_key_value_heads=1,
        hidden_size=5120,
        num_hidden_layers=4,
        max_position_embeddings=1048576,
        qk_rope_head_dim=64,
        rope_theta=10000,
        compress_rope_theta=160000,
        rope_scaling={
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 65536,
            "type": "yarn",
        },
    )
    rot = dsm.DeepseekV4RotaryEmbedding(cfg)
    inv = getattr(rot, f"{layer_type}_inv_freq")
    scaling = getattr(rot, f"{layer_type}_attention_scaling")

    def run(x: torch.Tensor):
        xx = x[None, None]  # [1, 1, P, D] (q after transpose)
        cos, sin = rot(xx, pos_ids(), layer_type)
        y = dsm.apply_rotary_pos_emb(xx, cos, sin)[0, 0]
        return cos[0], sin[0], y

    return inv, scaling, run, "interleaved"


# --- Llama 4 (Maverick): complex multiplication, freqs_cis -------------------------------


def llama4(rope_scaling):
    cfg = lc.Llama4TextConfig(
        head_dim=128,
        num_attention_heads=40,
        num_key_value_heads=8,
        hidden_size=5120,
        num_hidden_layers=4,
        rope_theta=500000.0,
        rope_scaling=rope_scaling,
        max_position_embeddings=1048576,
    )
    rot = lm.Llama4TextRotaryEmbedding(cfg)

    def run(x: torch.Tensor):
        xx = x[None, :, None, :]  # [B, S, H, D]
        fc = rot(xx, pos_ids())  # [1, P, 64] complex
        yq, _ = lm.apply_rotary_emb(xx, xx.clone(), fc)
        return fc.real[0], fc.imag[0], yq[0, :, 0]

    return rot.inv_freq, rot.attention_scaling, run, "llama4"


# --- Huginn-0125: verbatim from raven_modeling_minimal.py ---------------------------------


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0, condense_ratio: int = 1):
    with torch.autocast("cuda", enabled=False):
        inv_freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        t = torch.arange(end, dtype=torch.float32, device=inv_freqs.device) / condense_ratio
        freqs = torch.outer(t, inv_freqs).float()
        return torch.stack(
            [torch.cos(freqs)[None, :, None, :], torch.sin(freqs)[None, :, None, :]], dim=4
        )


def apply_rotary_emb_complex_like(q, k, freqs_cis):
    with torch.autocast("cuda", enabled=False):
        qk_r2 = torch.cat([q, k], dim=2).unflatten(dim=-1, sizes=(-1, 2)).float()
        rotated_qk_r2 = torch.stack(
            [
                qk_r2[..., 0] * freqs_cis[..., 0] - qk_r2[..., 1] * freqs_cis[..., 1],
                qk_r2[..., 1] * freqs_cis[..., 0] + qk_r2[..., 0] * freqs_cis[..., 1],
            ],
            -1,
        ).flatten(3)
        rotated_qk = rotated_qk_r2
        return torch.split(rotated_qk.type_as(q), q.shape[2], dim=2)


def huginn():
    dim, theta = 5280 // 55, 50000  # n_embd // n_heads, rope_base
    fc_all = precompute_freqs_cis(dim, max(POSITIONS) + 1, theta, 1)  # [1, end, 1, 48, 2]
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))

    def run(x: torch.Tensor):
        fc = fc_all[:, POSITIONS]  # [1, P, 1, 48, 2]
        xx = x[None, :, None, :]  # [B, S, H, D]
        # Huginn keeps freqs_cis in FP32 and rotates in FP32 whatever the input dtype.
        yq, _ = apply_rotary_emb_complex_like(xx, xx.clone(), fc)
        return fc[0, :, 0, :, 0], fc[0, :, 0, :, 1], yq[0, :, 0]

    return inv, 1.0, run, "huginn"


CONFIGS = {
    "gemma_local": lambda: gemma("sliding_attention", 256),
    "gemma_global": lambda: gemma("full_attention", 512),
    "qwen35": lambda: qwen(q35c, q35m, 8),
    "qwen4": lambda: qwen(q4c, q4m, 16),
    "deepseek_main": lambda: deepseek("main"),
    "deepseek_compress": lambda: deepseek("compress"),
    "huginn": huginn,
    "maverick": lambda: llama4(None),
    # Llama 4 Scout's published rope_scaling (Maverick's config has rope_scaling null).
    "llama4_scout_llama3": lambda: llama4(
        {
            "factor": 16.0,
            "high_freq_factor": 1.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3",
        }
    ),
    # Llama 3.1 parameters, to exercise the smoothed middle band of the llama3 formula.
    "llama31_llama3": lambda: llama4(
        {
            "factor": 8.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3",
        }
    ),
}

DIMS = {
    "gemma_local": 256,
    "gemma_global": 512,
    "qwen35": 256,
    "qwen4": 256,
    "deepseek_main": 512,
    "deepseek_compress": 512,
    "huginn": 96,
    "maverick": 128,
    "llama4_scout_llama3": 128,
    "llama31_llama3": 128,
}


def main(path: str) -> None:
    torch.set_num_threads(1)
    lines = [
        "# position/rope HF fixture: "
        f"torch {torch.__version__}, transformers {transformers.__version__}",
        "# generated by src/kestrel/reference/rope_fixture.py; FP32 bit patterns in hex",
    ]
    for ci, (name, make) in enumerate(CONFIGS.items()):
        inv, scaling, run, form = make()
        dh = DIMS[name]
        x = bf16_vec(len(POSITIONS) * dh, 1000 + ci).reshape(len(POSITIONS), dh)
        cos, sin, y = run(x.clone())
        _, _, ybf = run(x.to(torch.bfloat16))
        assert cos.dtype == torch.float32 and y.dtype == torch.float32
        pairing = "half" if form == "half" else "interleaved"
        if form in ("half", "interleaved"):
            cos, sin = half_of(cos, form), half_of(sin, form)
        lines.append(f"config {name}")
        lines.append(f"pairing {pairing}")
        lines.append(f"dh {dh}")
        lines.append(f"inv_freq {inv.numel()} {hexs(inv)}")
        lines.append(f"scaling {hexs(torch.tensor([float(scaling)]))}")
        lines.append(f"positions {len(POSITIONS)} {' '.join(map(str, POSITIONS))}")
        for i in range(len(POSITIONS)):
            lines.append(f"cos {i} {hexs(cos[i])}")
            lines.append(f"sin {i} {hexs(sin[i])}")
            lines.append(f"x {i} {hexs(x[i])}")
            lines.append(f"y {i} {hexs(y[i])}")
            lines.append(f"ybf16 {i} {hexs(ybf[i])}")
        lines.append("end")
        print(f"{name}: pairs={cos.shape[-1]} dh={dh} scaling={scaling}", file=sys.stderr)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])

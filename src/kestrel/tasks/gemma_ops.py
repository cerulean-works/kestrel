"""
03 Gemma ops with a torch-CUDA golden: `activation/geglu` and `embedding/ple` checked bit for bit
against the HF modules run by torch on the same GPU (not a CPU emulation), then the usual
`ops` body (NVRTC compile, checks, benchmarks).

The golden runs `transformers`' `GELUTanh`, `Gemma4RMSNorm` and `Gemma4TextScaledWordEmbedding`
under CUDA BF16 autocast with the dtype chain of `Gemma4TextMLP`, `project_per_layer_inputs` and
the decoder layer's PLE gate, on inputs regenerated from fixed seeds (`kestrel_cuda::registry::
rand_vec`, SplitMix64) on both sides; the file is handed to `kestrel op check` through
`KESTREL_TORCH_GOLDEN`, where `geglu`/`ple` compare against it.

    $L run gemma_ops activation/geglu embedding/ple --experiment 03-gemma --bench ...
"""

from __future__ import annotations

import os
import struct
import tempfile
from pathlib import Path

from kestrel.tasks import ops as _ops

HELP = (
    "03 Gemma ops (geglu, ple) vs a torch-CUDA golden of the HF modules, plus compile/check/bench"
)
RESOURCES = {"gpu": 1, "cpu": 8, "time": "0:45:00", "memory": "64G"}

add_arguments = _ops.add_arguments
experiment = _ops.experiment
summary = _ops.summary


def rand_vec(n: int, seed: int, scale: float):
    """kestrel_cuda::registry::rand_vec (SplitMix64 -> f32 in [-scale, scale)), vectorized."""
    import numpy as np

    with np.errstate(over="ignore"):
        s = np.arange(1, n + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(seed)
        z = s
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    f = (z >> np.uint64(40)).astype(np.float32) / np.float32(1 << 24) * np.float32(
        2.0
    ) - np.float32(1.0)
    return f * np.float32(scale)


# Shapes and seeds; `kestrel_cuda::ops::{activation::geglu, embedding::ple}` use the same.
GEGLU_N, GEGLU_SEED = 1 << 20, 901
GATE = dict(t=512, layers=3, p=256, layer=2, seed=911)
COMB = dict(t=256, layers=3, p=256, d=1536, v=50, seed=921)


def write_golden(path: Path, dev: str = "cuda") -> dict:
    import numpy as np
    import torch
    from transformers.activations import GELUTanh
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4RMSNorm,
        Gemma4TextScaledWordEmbedding,
    )

    recs: list[tuple[str, torch.Tensor]] = []

    def t(a, dtype, shape=None):
        x = torch.from_numpy(np.ascontiguousarray(a)).to(dev)
        x = x.to(dtype)
        return x.view(*shape) if shape else x

    act = GELUTanh()
    # GeGLU (Gemma4TextMLP): h = act(gate) * up, both BF16 linear outputs.
    n, sd = GEGLU_N, GEGLU_SEED
    g = t(rand_vec(n, sd, 6.0), torch.bfloat16).requires_grad_()
    u = t(rand_vec(n, sd + 1, 2.0), torch.bfloat16).requires_grad_()
    dh = t(rand_vec(n, sd + 2, 1.0), torch.bfloat16)
    with torch.autocast(dev, dtype=torch.bfloat16):
        h = act(g) * u
    h.backward(dh)
    recs += [("geglu.h", h), ("geglu.dg", g.grad), ("geglu.du", u.grad)]

    # PLE gate (decoder layer): m = per_layer_projection's autocast input cast of act(gate) * ple_i.
    c = GATE
    T, L, P, i, sd = c["t"], c["layers"], c["p"], c["layer"], c["seed"]
    gate = t(rand_vec(T * P, sd, 5.0), torch.bfloat16, (T, P)).requires_grad_()
    ple = t(rand_vec(T * L * P, sd + 1, 2.0), torch.float32, (T, L, P)).requires_grad_()
    dm = t(rand_vec(T * P, sd + 2, 1.0), torch.bfloat16, (T, P))
    with torch.autocast(dev, dtype=torch.bfloat16):
        x = act(gate) * ple[:, i, :]
        m = x.to(torch.bfloat16)
    m.backward(dm)
    recs += [("gate.m", m), ("gate.dgate", gate.grad), ("gate.dple", ple.grad)]

    # Combine (Gemma4TextModel.get_per_layer_inputs + project_per_layer_inputs).
    c = COMB
    T, L, P, D, V, sd = c["t"], c["layers"], c["p"], c["d"], c["v"], c["seed"]
    W = L * P
    ids = torch.tensor([(i * 7) % 13 * 3 for i in range(T)], device=dev)
    emb = Gemma4TextScaledWordEmbedding(V, W, 0, embed_scale=P**0.5).to(dev)
    norm = Gemma4RMSNorm(P, eps=1e-6).to(dev)
    with torch.no_grad():
        emb.weight.copy_(t(rand_vec(V * W, sd, 0.1), torch.float32, (V, W)))
        norm.weight.copy_(torch.from_numpy(1.0 + 0.5 * rand_vec(P, sd + 2, 1.0)).to(dev))
    proj = t(rand_vec(T * W, sd + 1, 3.0), torch.bfloat16, (T, W)).requires_grad_()
    dple = t(rand_vec(T * W, sd + 3, 1.0), torch.float32, (T, L, P))
    with torch.autocast(dev, dtype=torch.bfloat16):
        tok = emb(ids).reshape(T, L, P)
        s = (proj * D**-0.5).reshape(T, L, P)
        out = (norm(s) + tok) * (2.0**-0.5)
    out.backward(dple)
    with torch.no_grad():
        sf = s.float()
        rstd = torch.pow(sf.pow(2).mean(-1, keepdim=True) + 1e-6, -0.5)
    recs += [
        ("comb.ple", out),
        ("comb.rstd", rstd),
        ("comb.dproj", proj.grad),
        ("comb.dw", norm.weight.grad),
        ("comb.dtable", emb.weight.grad),
    ]

    with open(path, "wb") as f:
        for name, x in recs:
            x = x.detach().contiguous().flatten()
            code = {torch.float32: 0, torch.bfloat16: 1}[x.dtype]
            raw = (x.view(torch.int16) if code else x).cpu().numpy().tobytes()
            nb = name.encode()
            f.write(struct.pack("<I", len(nb)) + nb + struct.pack("<BQ", code, x.numel()) + raw)
    return {
        "path": str(path),
        "records": {name: [str(x.dtype), x.numel()] for name, x in recs},
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name() if dev == "cuda" else dev,
    }


def run(args: dict) -> dict:
    path = Path(tempfile.mkdtemp(prefix="kestrel-golden-")) / "gemma_ops_torch.bin"
    golden = write_golden(path)
    os.environ["KESTREL_TORCH_GOLDEN"] = str(path)
    out = _ops.run(args)
    out["torch_golden"] = golden
    return out

"""Prints the Hugging Face values used by cpu.rs `forward_matches_hugging_face`.

Run with the repo venv that has torch + transformers:  python -I hf_values.py
"""


import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule as chk
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule as rec

M = (1 << 64) - 1


def rand_vec(n, seed, scale):
    s = seed
    out = []
    for _ in range(n):
        s = (s + 0x9E3779B97F4A7C15) & M
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M
        z ^= z >> 31
        import numpy as np

        out.append(
            float(
                np.float32(
                    (
                        np.float32((z >> 40)) / np.float32(1 << 24) * np.float32(2.0)
                        - np.float32(1.0)
                    )
                    * np.float32(scale)
                )
            )
        )
    return out


b, s, hk, hv, dk, dv = 1, 6, 2, 4, 3, 2
T = b * s
W = 2 * hk * dk + hv * dv
qkv = torch.tensor(rand_vec(T * W, 1, 1.0), dtype=torch.float64).view(T, W)
g = torch.tensor([-0.3 - 0.5 * abs(v) for v in rand_vec(T * hv, 2, 1.0)], dtype=torch.float64).view(
    T, hv
)
beta = torch.tensor([0.5 + 0.4 * v for v in rand_vec(T * hv, 3, 1.0)], dtype=torch.float64).view(
    T, hv
)
q = qkv[:, : hk * dk].view(1, T, hk, dk)
k = qkv[:, hk * dk : 2 * hk * dk].view(1, T, hk, dk)
v = qkv[:, 2 * hk * dk :].view(1, T, hv, dv)
outs = []
for a, e in [(0, 2), (2, 6)]:
    o, _ = rec(
        q[:, a:e], k[:, a:e], v[:, a:e], g[None, a:e], beta[None, a:e], use_qk_l2norm_in_kernel=True
    )
    o2, _ = chk(
        q[:, a:e],
        k[:, a:e],
        v[:, a:e],
        g[None, a:e],
        beta[None, a:e],
        use_qk_l2norm_in_kernel=True,
        chunk_size=4,
    )
    assert torch.allclose(o, o2, atol=1e-12), (o - o2).abs().max()
    outs.append(o.reshape(-1))
o = torch.cat(outs)
print(", ".join(f"{x:.12e}" for x in o.tolist()))

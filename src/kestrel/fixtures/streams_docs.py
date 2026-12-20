"""HF-semantics fixtures for the 00.5 shared ops `residual/streams` and `embedding/ngram`.

Runs the actual transformers modules in float64 (CPU) and writes plain-text fixtures the
Rust checks embed:

- `residual/streams/hf_qwen4.txt`: Qwen4-MoE `Qwen4MoeTextGatedResidual` (attn, mlp, final
  mixer) around stand-in sublayers y = tanh(h), with the decoder layer's residual update
  `hyper_input + (y * injection_weights)`; gradients by autograd with the coefficients
  (normed streams, gates, injection weights) as leaves.
- `residual/streams/hf_deepseek.txt`: DeepSeek-V4 `DeepseekV4HyperConnection` (attn, ffn,
  Sinkhorn 20 iterations) and `DeepseekV4HyperHead`, residual update
  `post * y + comb^T @ residual`; gradients with pre/post/comb as leaves; the ffn
  connection's projected mixes (to check the fused write statistics).
- `embedding/ngram/hf_qwen4_ids.txt`: n-gram ids of `Qwen4MoeTextNGramEmbedding` for
  packed eos-delimited documents (real vocab, n-gram base, seed; two PLE layer indices).

Format: one tensor per line, `name dims v0 v1 ...` with dims comma-separated.

    /home/nathan/kestrel/.venv/bin/python -m kestrel.fixtures.streams_docs   # from src/
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

KERNELS = Path(__file__).resolve().parents[3] / "crates" / "kestrel-cuda" / "kernels"


def _write(path: Path, tensors: dict) -> None:
    lines = []
    for name, t in tensors.items():
        t = t.detach().double().contiguous()
        dims = ",".join(str(d) for d in t.shape) or "1"
        vals = " ".join(repr(float(v)) for v in t.reshape(-1).tolist())
        lines.append(f"{name} {dims} {vals}")
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path} ({len(tensors)} tensors)")


def qwen4(torch) -> dict:
    import torch.nn.functional as F
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual

    torch.manual_seed(0)
    T, R, D, rank = 5, 4, 64, 16
    cfg = SimpleNamespace(hc_count=R, hidden_size=D, rms_norm_eps=1e-6, hc_lowrank=rank)
    hcs = [Qwen4MoeTextGatedResidual(cfg).double() for _ in range(2)]
    hcs.append(Qwen4MoeTextGatedResidual(cfg, use_combine=False).double())
    for hc in hcs:
        for p in hc.parameters():
            torch.nn.init.normal_(p, std=0.2)
    x0 = torch.randn(1, T, R * D, dtype=torch.float64)
    out = {"x0": x0[0].view(T, R, D)}

    def coefs(hc, x):
        xn = hc.hc_norm(x)
        a = torch.sigmoid(hc.input_mix_weight_up(F.silu(hc.input_mix_weight_down(xn) / R)))
        b = 2 * torch.sigmoid(hc.block_inject_weight(xn) / R) if hc.block_inject_weight else None
        return xn, a, b

    # Forward through the HF modules and decoder-layer update.
    x = x0
    leaves = []
    for k, hc in enumerate(hcs[:2]):
        mixed, hyper, inj = hc(x)
        xn, a, b = coefs(hc, x)
        assert torch.allclose(
            mixed, (a.view(1, T, R, D) * xn.view(1, T, R, D)).mean(-2), atol=1e-12
        )
        assert torch.allclose(inj, b, atol=1e-12)
        y = torch.tanh(mixed)  # stand-in sublayer
        x = hyper + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        out[f"xn{k}"] = xn[0].view(T, R, D)
        out[f"a{k}"] = a[0].view(T, R, D)
        out[f"b{k}"] = b[0]
        out[f"h{k}"] = mixed[0]
        out[f"x{k + 1}"] = x[0].view(T, R, D)
        leaves.append((xn.detach(), a.detach(), b.detach()))
    final = hcs[2](x)
    xn, a, _ = coefs(hcs[2], x)
    out["xn2"] = xn[0].view(T, R, D)
    out["a2"] = a[0].view(T, R, D)
    out["out"] = final[0]
    out["hc_norm_w1"] = hcs[1].hc_norm.weight.detach()
    leaves.append((xn.detach(), a.detach(), None))

    # Gradients of L = <G, out> + <G2, x2> with the coefficients as leaves.
    G = torch.randn(T, D, dtype=torch.float64)
    G2 = torch.randn(T, R, D, dtype=torch.float64)
    xl = x0.detach().view(T, R, D).clone().requires_grad_(True)
    lv = []
    for xn_k, a_k, b_k in leaves:
        lv.append(
            [
                xn_k.view(T, R, D).clone().requires_grad_(True),
                a_k.view(T, R, D).clone().requires_grad_(True),
                None if b_k is None else b_k[0].clone().requires_grad_(True),
            ]
        )
    s = xl
    for k in range(2):
        xn_k, a_k, b_k = lv[k]
        h = (a_k * xn_k).mean(-2)
        s = s + b_k.unsqueeze(-1) * torch.tanh(h).unsqueeze(-2)
    xn_f, a_f, _ = lv[2]
    o = (a_f * xn_f).mean(-2)
    assert torch.allclose(o, final[0], atol=1e-12)
    loss = (G * o).sum() + (G2 * s).sum()
    loss.backward()
    out["G"] = G
    out["G2"] = G2
    out["dx0"] = xl.grad
    for k in range(3):
        out[f"dxn{k}"] = lv[k][0].grad
        out[f"da{k}"] = lv[k][1].grad
        if k < 2:
            out[f"db{k}"] = lv[k][2].grad
    return out


def deepseek(torch) -> dict:
    import torch.nn.functional as F
    from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
        DeepseekV4HyperConnection,
        DeepseekV4HyperHead,
    )

    torch.manual_seed(1)
    T, R, D = 5, 4, 64
    cfg = SimpleNamespace(
        hc_mult=R, hc_sinkhorn_iters=20, hc_eps=1e-6, rms_norm_eps=1e-6, hidden_size=D
    )
    hcs = [DeepseekV4HyperConnection(cfg).double() for _ in range(2)]
    head = DeepseekV4HyperHead(cfg).double()
    for m in [*hcs, head]:
        for p in m.parameters():
            torch.nn.init.normal_(p, std=0.3)
    x0 = torch.randn(1, T, R, D, dtype=torch.float64)
    out = {"x0": x0[0]}
    x = x0
    pres = []
    for k, hc in enumerate(hcs):
        post, comb, collapsed = hc(x)
        # pre, recomputed exactly as the module does (it only returns the collapse).
        flat = hc.input_norm(x.view(1, T, -1))
        mix = F.linear(flat, hc.fn)
        pre = torch.sigmoid(mix[..., :R] * hc.scale[0] + hc.base[:R]) + hc.hc_eps
        assert torch.allclose((pre.unsqueeze(-1) * x).sum(2), collapsed, atol=1e-12)
        if k == 1:
            out["fn1"] = hc.fn.detach()
            out["mix1"] = mix[0]
        y = torch.tanh(collapsed)  # stand-in sublayer
        x = post.unsqueeze(-1) * y.unsqueeze(-2) + torch.matmul(comb.transpose(-1, -2), x)
        out[f"pre{k}"] = pre[0]
        out[f"post{k}"] = post[0]
        out[f"comb{k}"] = comb[0]
        out[f"h{k}"] = collapsed[0]
        out[f"x{k + 1}"] = x[0]
        pres.append((pre.detach()[0], post.detach()[0], comb.detach()[0]))
    final = head(x)
    flat = head.input_norm(x.flatten(2))
    hpre = torch.sigmoid(F.linear(flat, head.hc_fn) * head.hc_scale + head.hc_base) + head.eps
    out["pre_head"] = hpre[0]
    out["out"] = final[0]

    G = torch.randn(T, D, dtype=torch.float64)
    G2 = torch.randn(T, R, D, dtype=torch.float64)
    xl = x0[0].clone().requires_grad_(True)
    lv = [[v.clone().requires_grad_(True) for v in p] for p in pres]
    hp = hpre.detach()[0].clone().requires_grad_(True)
    s = xl
    for pre, post, comb in lv:
        y = torch.tanh((pre.unsqueeze(-1) * s).sum(1))
        s = post.unsqueeze(-1) * y.unsqueeze(-2) + torch.matmul(comb.transpose(-1, -2), s)
    o = (hp.unsqueeze(-1) * s).sum(1)
    assert torch.allclose(o, final[0], atol=1e-12)
    ((G * o).sum() + (G2 * s).sum()).backward()
    out["G"] = G
    out["G2"] = G2
    out["dx0"] = xl.grad
    for k in range(2):
        out[f"dpre{k}"] = lv[k][0].grad
        out[f"dpost{k}"] = lv[k][1].grad
        out[f"dcomb{k}"] = lv[k][2].grad
    out["dpre_head"] = hp.grad
    return out


def qwen4_ngram_ids(torch) -> dict:
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding

    # Real Qwen4-35B-A3B hashing parameters: vocab 248320, n-gram 3, 8 heads per n-gram,
    # base 20M, seed 1234; eos = 248044 is irrelevant to the hash rule, use 7 for a
    # readable fixture.
    eos = 7
    cfg = Qwen4MoeTextConfig(
        vocab_size=248320,
        hidden_size=64,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=20_000_000,
        seed=1234,
        eos_token_id=eos,
        ple_layer_ids=[],
        ple_embed_dim=16 * 8,
    )

    class Capture(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def forward(self, ids):
            return ids.unsqueeze(-1).double()

    g = torch.Generator().manual_seed(3)
    lengths = [1, 2, 3, 4, 5, 63, 64, 65, 9]
    docs = []
    for n in lengths:
        d = torch.randint(0, 248320, (n,), generator=g)
        d[d == eos] = eos + 1
        d[-1] = eos  # eos closes each document
        docs.append(d)
    # Repeat one document to create duplicate n-grams.
    docs.append(docs[6].clone())
    tokens = torch.cat(docs).unsqueeze(0)
    out = {"tokens": tokens[0], "lengths": torch.tensor([len(d) for d in docs])}
    for ple_index in (0, 1):
        m = Qwen4MoeTextNGramEmbedding(cfg, 16 * 8, layer_idx=0, ple_layer_index=ple_index)
        m.ngram_embedding = Capture()
        ids = m(tokens, None)[0]  # [S, 16]
        out[f"ids{ple_index}"] = ids
        out[f"mult{ple_index}"] = m.layer_multipliers.double()
        out[f"mod{ple_index}"] = m.ngram_heads_vocab_sizes.double()
        out[f"off{ple_index}"] = m.ngram_heads_offsets.double()
    return out


def main() -> int:
    import torch

    torch.set_default_dtype(torch.float64)
    _write(KERNELS / "residual" / "streams" / "hf_qwen4.txt", qwen4(torch))
    _write(KERNELS / "residual" / "streams" / "hf_deepseek.txt", deepseek(torch))
    _write(KERNELS / "embedding" / "ngram" / "hf_qwen4_ids.txt", qwen4_ngram_ids(torch))
    return 0


if __name__ == "__main__":
    sys.exit(main())

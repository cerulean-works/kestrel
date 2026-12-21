"""The qwen35 HF reference resets GDN state and conv inputs at every packed document
(C154): packed = per-document, stock transformers is not, and an earlier document does not
change later ones. Needs torch + transformers (skipped in the local dev environment; run with
the main checkout's venv: `PYTHONPATH=src /home/nathan/kestrel/.venv/bin/python -m pytest
tests/test_reference_qwen35.py`)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

DESC = dict(
    vocab_size=97,
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=4,
    layer_types=["linear_attention"] * 3 + ["full_attention"],
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    linear_num_key_heads=2,
    linear_num_value_heads=2,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
    rms_norm_eps=1e-6,
    rope_theta=1e7,
    partial_rotary_factor=0.25,
    max_position_embeddings=256,
    tie_word_embeddings=True,
)


def test_per_document_state_reset():
    from kestrel.reference import qwen35

    torch.manual_seed(0)
    m = qwen35.build(DESC).double()
    stock = qwen35.build(DESC, per_document=False).double()
    stock.load_state_dict(m.state_dict())
    lens = [5, 70, 1, 52]  # one document crosses the 64-token chunk
    ids = torch.randint(0, 97, (1, sum(lens)))
    pos = torch.cat([torch.arange(n) for n in lens])[None]
    packed = m(input_ids=ids, position_ids=pos).logits
    sep, o = [], 0
    for n in lens:
        sep.append(m(input_ids=ids[:, o : o + n], position_ids=torch.arange(n)[None]).logits)
        o += n
    sep = torch.cat(sep, 1)
    assert (packed - sep).abs().max() < 1e-12
    assert (stock(input_ids=ids, position_ids=pos).logits - sep).abs().max() > 1e-3
    ids2 = ids.clone()
    ids2[0, :5] = (ids2[0, :5] + 1) % 97
    later = m(input_ids=ids2, position_ids=pos).logits[:, 5:]
    assert torch.equal(later, packed[:, 5:])


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_packed_attention_isolated(attn):
    """Both attention paths the parity task uses (sdpa; eager for calibration) keep packed
    documents apart through `position_ids` alone."""
    from kestrel.reference import qwen35

    torch.manual_seed(1)
    m = qwen35.build(DESC, attn_implementation=attn).double()
    lens = [9, 33, 2, 20]
    ids = torch.randint(0, 97, (1, sum(lens)))
    pos = torch.cat([torch.arange(n) for n in lens])[None]
    packed = m(input_ids=ids, position_ids=pos).logits
    sep, o = [], 0
    for n in lens:
        sep.append(m(input_ids=ids[:, o : o + n], position_ids=torch.arange(n)[None]).logits)
        o += n
    # HF eager attention takes its softmax in float32 (~3e-8 here even in float64); a
    # leak across documents would be ~1e-2.
    tol = 1e-12 if attn == "sdpa" else 1e-6
    assert (packed - torch.cat(sep, 1)).abs().max() < tol


def _write_tokens(d, toks):
    import numpy as np

    d.mkdir(parents=True)
    np.ascontiguousarray(toks, dtype="<i4").tofile(d / "tokens.bin")
    (d / "meta.yaml").write_text(f"rows: {toks.shape[0]}\nseq_len: {toks.shape[1]}\nvocab: 97\n")


def test_hf_trainer_cpu_documents(tmp_path):
    """The HF Trainer path of the parity task, on CPU: initial weights load by the Rust
    names (tied head = one tensor), packed rows get per-document position_ids and
    document-boundary labels, and the step-1 loss equals the mean token loss of every
    document run on its own."""
    import numpy as np

    from kestrel import tensors
    from kestrel.hf_trainer import run_hf
    from kestrel.reference import qwen35

    eos, b, s = 3, 2, 96
    rng = np.random.default_rng(0)
    toks = rng.integers(4, 97, size=(2 * b, s))
    for r in range(toks.shape[0]):  # documents end at (and include) eos
        for e in rng.choice(np.arange(5, s - 1), size=4, replace=False):
            toks[r, e] = eos
    _write_tokens(tmp_path / "data", toks)
    torch.manual_seed(2)
    ref = qwen35.build(DESC)
    w0 = {n: p.detach().numpy().copy() for n, p in ref.named_parameters()}
    assert "lm_head.weight" not in w0  # tied: Rust stores only the embedding
    tensors.save(tmp_path / "w0", w0)

    train = dict(
        batch_size=b,
        seq_len=s,
        lr=1e-3,
        weight_decay=0.1,
        beta1=0.9,
        beta2=0.95,
        eps=1e-8,
        grad_clip=1.0,
        warmup_steps=0,
        total_steps=2,
        schedule="cosine",
    )
    res = run_hf(
        "qwen35",
        DESC,
        str(tmp_path / "w0"),
        str(tmp_path / "data"),
        train,
        2,
        "fp32",
        str(tmp_path / "hf"),
        eos=eos,
        doc_masking=True,
        label_boundary="document",
        device="cpu",
    )
    assert res["steps"] == 2 and all(np.isfinite(res["loss"]))
    for k in ("grad1", "w_final", "adam_m", "adam_v"):
        assert set(tensors.load(tmp_path / "hf" / k)) == set(w0)

    # Step 1 by hand: every document alone, labels = its own next tokens.
    ce = torch.nn.functional.cross_entropy
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for row in torch.from_numpy(toks[:b]):
            ends = [i + 1 for i, t in enumerate(row.tolist()) if t == eos and i + 1 < s]
            for lo, hi in zip([0, *ends], [*ends, s], strict=True):
                doc = row[lo:hi][None]
                if doc.shape[1] < 2:
                    continue
                lg = ref(input_ids=doc, position_ids=torch.arange(doc.shape[1])[None]).logits
                tot += float(ce(lg[0, :-1], doc[0, 1:], reduction="sum"))
                cnt += doc.shape[1] - 1
    assert abs(res["loss"][0] - tot / cnt) < 1e-4, (res["loss"][0], tot / cnt)

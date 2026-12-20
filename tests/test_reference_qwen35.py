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

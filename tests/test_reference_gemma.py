import pytest

torch = pytest.importorskip("torch", reason="needs torch + transformers (train group)")
pytest.importorskip("transformers")

from kestrel.reference import gemma  # noqa: E402

# A small slice-shaped config: [S, F, S, S, S, S, F], last 5 layers reuse layer 0/1's K/V.
DESCRIBE = {
    "vocab_size": 512,
    "hidden_size": 64,
    "hidden_size_per_layer_input": 16,
    "intermediate_size": 96,
    "use_double_wide_mlp": True,
    "num_hidden_layers": 7,
    "layer_types": ["sliding_attention", "full_attention"]
    + ["sliding_attention"] * 4
    + ["full_attention"],
    "num_kv_shared_layers": 5,
    "num_attention_heads": 8,
    "num_key_value_heads": 1,
    "head_dim": 64,
    "global_head_dim": 128,
    "sliding_window": 4,
    "rope_local_theta": 1e4,
    "rope_global_theta": 1e6,
    "rope_global_partial_rotary_factor": 0.25,
    "final_logit_softcapping": 30.0,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": True,
    "max_position_embeddings": 64,
    "pad_token_id": 0,
}


def test_names_shapes_and_sharing():
    m = gemma.build(DESCRIBE, attn_implementation="eager")
    names = dict(m.named_parameters())
    # Only parameters (and the tied head) in the state dict: hf_trainer's strict check.
    assert set(m.state_dict()) - set(names) == {"lm_head.weight"}
    assert m.config.kv_sharing_modes == ["store", "store"] + ["reuse"] * 5
    assert "model.layers.1.self_attn.k_proj.weight" in names
    assert not any(f"layers.{i}.self_attn.k_" in n for n in names for i in range(2, 7))
    assert names["model.layers.1.self_attn.q_proj.weight"].shape == (8 * 128, 64)
    assert names["model.layers.1.mlp.gate_proj.weight"].shape == (96, 64)
    assert names["model.layers.2.mlp.gate_proj.weight"].shape == (192, 64)
    assert names["model.embed_tokens_per_layer.weight"].shape == (512, 7 * 16)
    assert m.model.embed_tokens.padding_idx == 0
    assert m.model.embed_tokens_per_layer.padding_idx == 0


def test_padding_row_gets_only_the_head_gradient():
    """Gemma 4 pad id 0: the lookups give row 0 no gradient (Rust: `backward_padded`,
    `SortedIds.padding_idx`); the tied head still does."""
    torch.manual_seed(0)
    m = gemma.build(DESCRIBE, attn_implementation="eager")
    ids = torch.tensor([[0, 5, 0, 7, 9, 0, 3, 4]])
    m(input_ids=ids, labels=ids).loss.backward()
    assert m.model.embed_tokens_per_layer.weight.grad[0].abs().max() == 0
    head_only = m.model.embed_tokens.weight.grad[0].clone()
    assert head_only.abs().max() > 0
    m.zero_grad()
    m.model.embed_tokens.padding_idx = None
    m(input_ids=ids, labels=ids).loss.backward()
    assert not torch.allclose(m.model.embed_tokens.weight.grad[0], head_only)


@pytest.mark.parametrize("attn", ["eager", "sdpa"])
def test_packed_documents_are_independent(attn):
    """With position_ids restarting per document and no mask, HF masks attention per
    document in sliding and full layers (needs use_cache=False)."""
    torch.manual_seed(0)
    m = gemma.build(DESCRIBE, attn_implementation=attn).eval()
    a, b = torch.randint(0, 512, (1, 11)), torch.randint(0, 512, (1, 9))
    pos = torch.cat([torch.arange(11), torch.arange(9)]).unsqueeze(0)
    with torch.no_grad():
        packed = m(input_ids=torch.cat([a, b], 1), position_ids=pos).logits
        alone = torch.cat([m(input_ids=a).logits, m(input_ids=b).logits], 1)
    assert torch.allclose(packed, alone, atol=1e-5, rtol=1e-5)

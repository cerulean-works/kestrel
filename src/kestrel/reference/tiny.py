"""HF reference of `tiny`: `transformers.LlamaForCausalLM` with the same shapes."""

from __future__ import annotations


def build(describe: dict, attn_implementation: str = "sdpa"):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=describe["vocab_size"],
        hidden_size=describe["hidden_size"],
        intermediate_size=describe["intermediate_size"],
        num_hidden_layers=describe["num_hidden_layers"],
        num_attention_heads=describe["num_attention_heads"],
        num_key_value_heads=describe["num_key_value_heads"],
        head_dim=describe["head_dim"],
        rms_norm_eps=describe["rms_norm_eps"],
        rope_parameters={"rope_type": "default", "rope_theta": describe["rope_theta"]},
        max_position_embeddings=describe["max_position_embeddings"],
        tie_word_embeddings=bool(describe.get("tie_word_embeddings", False)),
        attention_bias=False,
        mlp_bias=False,
        hidden_act="silu",
        attention_dropout=0.0,
        use_cache=False,
    )
    cfg._attn_implementation = attn_implementation
    return LlamaForCausalLM(cfg)

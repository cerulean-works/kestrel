"""
HF reference of `gemma`: text-only `transformers.Gemma4ForCausalLM` with the shapes and
parameter names of the Rust model (built from its `describe()`).

Choices that keep HF Trainer equivalent to the Rust step (docs/03-gemma-model.md §3):
- `use_cache=False`: with a cache, `masking_utils` skips packed-sequence detection from
  `position_ids`, so packed documents would attend across boundaries (and the shared-KV
  layers would go through `DynamicCache`).
- `pad_token_id` from `describe` (Gemma 4: 0): both embeddings are
  `nn.Embedding(padding_idx=0)`, so row 0 gets no lookup gradient; Rust skips it too.
- `layer_scalar` (a constant-1 buffer, not trained) is made non-persistent so the strict
  name check of `hf_trainer` sees parameters only.
"""

from __future__ import annotations


def config(describe: dict, attn_implementation: str = "sdpa"):
    from transformers import Gemma4TextConfig

    cap = describe.get("final_logit_softcapping")
    cfg = Gemma4TextConfig(
        vocab_size=describe["vocab_size"],
        vocab_size_per_layer_input=describe.get(
            "vocab_size_per_layer_input", describe["vocab_size"]
        ),
        hidden_size=describe["hidden_size"],
        hidden_size_per_layer_input=describe["hidden_size_per_layer_input"],
        intermediate_size=describe["intermediate_size"],
        use_double_wide_mlp=bool(describe["use_double_wide_mlp"]),
        num_hidden_layers=describe["num_hidden_layers"],
        layer_types=list(describe["layer_types"]),
        num_kv_shared_layers=describe["num_kv_shared_layers"],
        num_attention_heads=describe["num_attention_heads"],
        num_key_value_heads=describe["num_key_value_heads"],
        head_dim=describe["head_dim"],
        global_head_dim=describe["global_head_dim"],
        sliding_window=describe["sliding_window"],
        rope_parameters={
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": describe["rope_local_theta"],
            },
            "full_attention": {
                "rope_type": "proportional",
                "partial_rotary_factor": describe["rope_global_partial_rotary_factor"],
                "rope_theta": describe["rope_global_theta"],
            },
        },
        hidden_activation=describe.get("hidden_activation", "gelu_pytorch_tanh"),
        final_logit_softcapping=cap if cap else None,
        rms_norm_eps=describe["rms_norm_eps"],
        tie_word_embeddings=bool(describe["tie_word_embeddings"]),
        max_position_embeddings=describe["max_position_embeddings"],
        initializer_range=describe.get("initializer_range", 0.02),
        attention_bias=False,
        attention_dropout=0.0,
        attention_k_eq_v=False,
        enable_moe_block=False,
        pad_token_id=describe.get("pad_token_id"),
        use_cache=False,
    )
    cfg._attn_implementation = attn_implementation
    return cfg


def build(describe: dict, attn_implementation: str = "sdpa"):
    from transformers import Gemma4ForCausalLM

    model = Gemma4ForCausalLM(config(describe, attn_implementation))
    for layer in model.model.layers:
        layer._non_persistent_buffers_set.add("layer_scalar")
    return model

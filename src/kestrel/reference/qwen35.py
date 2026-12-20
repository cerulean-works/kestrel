"""HF reference of `qwen35`: `transformers.Qwen3_5ForCausalLM` with the Rust model's shapes.

One difference from stock transformers, for packed documents (C154): the torch paths of
`torch_chunk_gated_delta_rule` and `causal_conv1d_fn` ignore `cu_seqlens`, so a packed row
would carry the GDN state and the short convolution across documents. Here every
`Qwen3_5GatedDeltaNet` runs each document of a row separately (documents are the runs of
`position_ids` that restart at 0, as `kestrel.hf_trainer.doc_positions` builds them), which
is what FLA's `cu_seqlens` path computes: state and conv inputs start from zero at every
document. Attention needs nothing extra: transformers detects the packed sequences from
`position_ids` and masks per document.
"""

from __future__ import annotations


def _doc_spans(pos_row):
    """[(start, end)] of the documents in one row of position ids."""
    starts = (pos_row == 0).nonzero().flatten().tolist()
    if not starts or starts[0] != 0:
        starts = [0, *starts]
    ends = [*starts[1:], int(pos_row.shape[0])]
    return list(zip(starts, ends, strict=True))


def build(describe: dict, attn_implementation: str = "sdpa", per_document: bool = True):
    import torch
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    cfg = Qwen3_5TextConfig(
        vocab_size=describe["vocab_size"],
        hidden_size=describe["hidden_size"],
        intermediate_size=describe["intermediate_size"],
        num_hidden_layers=describe["num_hidden_layers"],
        layer_types=list(describe["layer_types"]),
        num_attention_heads=describe["num_attention_heads"],
        num_key_value_heads=describe["num_key_value_heads"],
        head_dim=describe["head_dim"],
        linear_num_key_heads=describe["linear_num_key_heads"],
        linear_num_value_heads=describe["linear_num_value_heads"],
        linear_key_head_dim=describe["linear_key_head_dim"],
        linear_value_head_dim=describe["linear_value_head_dim"],
        linear_conv_kernel_dim=describe["linear_conv_kernel_dim"],
        rms_norm_eps=describe["rms_norm_eps"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": describe["rope_theta"],
            "partial_rotary_factor": describe["partial_rotary_factor"],
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
        max_position_embeddings=describe["max_position_embeddings"],
        tie_word_embeddings=bool(describe.get("tie_word_embeddings", True)),
        attention_bias=False,
        attention_dropout=0.0,
        hidden_act="silu",
        use_cache=False,
    )
    cfg._attn_implementation = attn_implementation
    model = Qwen3_5ForCausalLM(cfg)
    if not per_document:
        return model

    # The current batch's position ids, captured before the decoder runs.
    state: dict = {"pos": None}

    def grab(_module, args, kwargs):
        state["pos"] = kwargs.get("position_ids")

    model.model.register_forward_pre_hook(grab, with_kwargs=True)
    stock = mq.Qwen3_5GatedDeltaNet.forward

    def per_doc_forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        pos = state["pos"]
        if pos is None or cache is not None:
            return stock(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
        if pos.ndim == 3:  # [4, B, S] (text row first)
            pos = pos[0]
        rows = []
        for b in range(hidden_states.shape[0]):
            parts = [
                stock(self, hidden_states[b : b + 1, s0:s1], cache=None, attention_mask=None)
                for s0, s1 in _doc_spans(pos[b])
            ]
            rows.append(torch.cat(parts, dim=1))
        return torch.cat(rows, dim=0)

    for layer in model.model.layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.forward = per_doc_forward.__get__(layer.linear_attn)
    return model

"""
Hugging Face reference models, one module per Kestrel model key
(`kestrel.reference.<key>`), each with

    def build(describe: dict) -> torch.nn.Module

building the equivalent `transformers` model from the Rust model's `describe()`
(as written by `kestrel init` to `model.json`). Parameter names must match the Rust
model's, so one weight directory loads into both.
"""

from __future__ import annotations

import importlib


def build(key: str, describe: dict, **kwargs):
    try:
        mod = importlib.import_module(f"{__name__}.{key}")
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"no HF reference for model {key!r} (add src/kestrel/reference/{key}.py)"
        ) from exc
    return mod.build(describe, **kwargs)

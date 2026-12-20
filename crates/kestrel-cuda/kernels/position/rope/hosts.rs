//! RoPE configuration of each host model, from its HF modeling code (transformers 5.27.1;
//! Huginn: `raven_modeling_minimal.py`) and published `config.json`. Model groups can
//! use these directly or copy the two lines (layout + frequencies) into their model.
//!
//! | host | heads [Hq, Hkv, Dh] | layout | frequencies |
//! |---|---|---|---|
//! | gemma local (sliding) | [8, 1, 256] | rotate_half, all 256 | default θ 1e4 |
//! | gemma global (full) | [8, 1, 512] | rotate_half over 512, 64 pairs (proportional) | θ 1e6, exponent over 512 |
//! | qwen35 | [8, 2, 256] | rotate_half, first 64 (factor 0.25) | default θ 1e7 over 64 |
//! | qwen4 | [16, 2, 256] | rotate_half, first 64 (factor 0.25) | default θ 1e7 over 64 |
//! | deepseek main (sliding layers) | [64, 1, 512] | interleaved, last 64 | default θ 1e4 over 64 |
//! | deepseek compress (CSA/HCA layers) | [64, 1, 512] | interleaved, last 64 | yarn θ 160000, factor 16, orig 65536, β 32/1, scaling 1 |
//! | huginn | [55, 55, 96] | interleaved, all 96 | default θ 50000 |
//! | maverick (RoPE layers) | [40, 8, 128] | interleaved, all 128 | default θ 5e5 (`rope_scaling: null`) |
//! | maverick NoPE (every 4th layer) | [40, 8, 128] | none | none |
//!
//! Text-only Qwen M-RoPE (`mrope_section`) gives every section the same position, so it is
//! plain RoPE here; the multimodal sections belong to the Qwen groups.

use super::freqs::{Llama3, RopeFreqs, Yarn};
use super::RopeLayout;

/// One host configuration: native head geometry, layout and frequencies.
#[derive(Clone, Debug)]
pub struct HostRope {
    pub name: &'static str,
    pub hq: usize,
    pub hkv: usize,
    pub dh: usize,
    pub layout: RopeLayout,
    pub freqs: RopeFreqs,
}

pub fn gemma_local() -> HostRope {
    HostRope { name: "gemma_local", hq: 8, hkv: 1, dh: 256, layout: RopeLayout::half(256), freqs: RopeFreqs::default(10_000.0, 256) }
}

pub fn gemma_global() -> HostRope {
    let freqs = RopeFreqs::proportional(1_000_000.0, 512, 0.25, 1.0);
    HostRope { name: "gemma_global", hq: 8, hkv: 1, dh: 512, layout: RopeLayout::proportional(512, freqs.pairs()), freqs }
}

pub fn qwen35() -> HostRope {
    HostRope { name: "qwen35", hq: 8, hkv: 2, dh: 256, layout: RopeLayout::half(64), freqs: RopeFreqs::default(10_000_000.0, 64) }
}

pub fn qwen4() -> HostRope {
    HostRope { name: "qwen4", hq: 16, hkv: 2, dh: 256, layout: RopeLayout::half(64), freqs: RopeFreqs::default(10_000_000.0, 64) }
}

pub fn deepseek_main() -> HostRope {
    HostRope {
        name: "deepseek_main",
        hq: 64,
        hkv: 1,
        dh: 512,
        layout: RopeLayout::interleaved_tail(512, 64),
        freqs: RopeFreqs::default(10_000.0, 64),
    }
}

/// DeepSeek V4 yarn parameters of the compress (CSA/HCA) layers.
pub const DEEPSEEK_YARN: Yarn = Yarn {
    factor: 16.0,
    original_max_position_embeddings: 65536,
    beta_fast: 32.0,
    beta_slow: 1.0,
    attention_factor: Some(1.0),
    mscale: None,
    mscale_all_dim: None,
    truncate: true,
};

pub fn deepseek_compress() -> HostRope {
    HostRope {
        name: "deepseek_compress",
        hq: 64,
        hkv: 1,
        dh: 512,
        layout: RopeLayout::interleaved_tail(512, 64),
        freqs: RopeFreqs::yarn(160_000.0, 64, DEEPSEEK_YARN),
    }
}

pub fn huginn() -> HostRope {
    HostRope { name: "huginn", hq: 55, hkv: 55, dh: 96, layout: RopeLayout::interleaved(96), freqs: RopeFreqs::default(50_000.0, 96) }
}

pub fn maverick() -> HostRope {
    HostRope { name: "maverick", hq: 40, hkv: 8, dh: 128, layout: RopeLayout::interleaved(128), freqs: RopeFreqs::default(500_000.0, 128) }
}

pub fn maverick_nope() -> HostRope {
    HostRope { name: "maverick_nope", hq: 40, hkv: 8, dh: 128, layout: RopeLayout::NONE, freqs: RopeFreqs::none() }
}

/// Llama 4 Scout's published `rope_scaling` (llama3, factor 16, low = high = 1), on the
/// Maverick geometry: for a Maverick configuration that turns llama3 scaling on.
pub fn llama4_scout_llama3() -> HostRope {
    let p = Llama3 { factor: 16.0, low_freq_factor: 1.0, high_freq_factor: 1.0, original_max_position_embeddings: 8192 };
    HostRope { name: "llama4_scout_llama3", hq: 40, hkv: 8, dh: 128, layout: RopeLayout::interleaved(128), freqs: RopeFreqs::llama3(500_000.0, 128, p) }
}

/// Llama 3.1 parameters (factor 8, low 1, high 4): exercises llama3's smoothed band.
pub fn llama31_llama3() -> HostRope {
    let p = Llama3 { factor: 8.0, low_freq_factor: 1.0, high_freq_factor: 4.0, original_max_position_embeddings: 8192 };
    HostRope { name: "llama31_llama3", hq: 40, hkv: 8, dh: 128, layout: RopeLayout::interleaved(128), freqs: RopeFreqs::llama3(500_000.0, 128, p) }
}

/// The host configurations checked and benchmarked (in `HOST=i` order).
pub fn all() -> Vec<HostRope> {
    vec![gemma_local(), gemma_global(), qwen35(), qwen4(), deepseek_main(), deepseek_compress(), huginn(), maverick(), maverick_nope()]
}

/// [`all`] plus the llama3-scaling variants (fixture comparisons).
pub fn with_variants() -> Vec<HostRope> {
    let mut v = all();
    v.push(llama4_scout_llama3());
    v.push(llama31_llama3());
    v
}

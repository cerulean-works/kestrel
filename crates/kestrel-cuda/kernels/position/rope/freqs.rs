//! Host-side RoPE frequencies: `inv_freq` and the cos/sin scaling factor, transcribed from
//! `transformers/modeling_rope_utils.py` (5.27.1) and the model files operation by
//! operation in FP32, as PyTorch evaluates them (`a / t` with a Python scalar `a` is
//! `t.reciprocal() * a`; `1 - t` is `rsub`; Python scalars enter FP32 ops as FP32).
//! `hf_fixture.txt` (written by `src/kestrel/reference/rope_fixture.py` from the real
//! `transformers` modules) is the proof: the unit tests compare these builders with it.
//!
//! The model passes the result to [`super::RopeTable::from_freqs`]. Per-layer frequencies
//! (Gemma 4 local/global, DeepSeek V4 main/compress) are separate tables.

/// Inverse frequencies of the rotated pairs, in pair order, and the factor HF multiplies
/// cos and sin by (`attention_scaling`; 1 for every host model's configuration).
#[derive(Clone, Debug, PartialEq)]
pub struct RopeFreqs {
    pub inv_freq: Vec<f32>,
    pub attention_scaling: f32,
}

/// YaRN parameters (`rope_type: yarn`), as in `rope_parameters`.
#[derive(Clone, Copy, Debug)]
pub struct Yarn {
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    /// `beta_fast` (HF default 32).
    pub beta_fast: f64,
    /// `beta_slow` (HF default 1).
    pub beta_slow: f64,
    /// `attention_factor`; `None` derives it from `factor` (and `mscale`s) as HF does.
    /// DeepSeek V4's config forces 1.0.
    pub attention_factor: Option<f64>,
    pub mscale: Option<f64>,
    pub mscale_all_dim: Option<f64>,
    /// `truncate` (HF default true).
    pub truncate: bool,
}

/// Llama 3.1 scaling parameters (`rope_type: llama3`).
#[derive(Clone, Copy, Debug)]
pub struct Llama3 {
    pub factor: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    pub original_max_position_embeddings: usize,
}

/// `base ** e` for an FP32 exponent `e`, correctly rounded to FP32 (via f64). PyTorch's
/// CPU `pow` agrees except in a few entries where it is 1 ulp off (see
/// `docs/common/position.md`); f64 keeps the table independent of the math library.
pub fn pow_f32(base: f64, e: f32) -> f32 {
    (base as f32 as f64).powf(e as f64) as f32
}

/// `base ** (torch.arange(0, 2*n, 2).float() / denom)` then `reciprocal`.
fn default_inv(theta: f64, n: usize, denom: usize) -> Vec<f32> {
    (0..n)
        .map(|j| 1.0f32 / pow_f32(theta, (2 * j) as f32 / denom as f32))
        .collect()
}

impl RopeFreqs {
    /// NoPE: no rotated pair (Maverick's every fourth layer); the op only re-lays out.
    pub fn none() -> RopeFreqs {
        RopeFreqs { inv_freq: Vec::new(), attention_scaling: 1.0 }
    }

    /// `rope_type: default`: `inv_freq[j] = 1 / theta^(2j/dim)`, `j < dim/2`, where `dim`
    /// is the rotary dimension `int(head_dim * partial_rotary_factor)` (Qwen3.5/Qwen4:
    /// 64 of 256; Gemma 4 local: 256; DeepSeek V4 main: 64; Llama 4: 128; Huginn: 96).
    pub fn default(theta: f64, dim: usize) -> RopeFreqs {
        assert!(dim.is_multiple_of(2), "rotary dim must be even");
        RopeFreqs { inv_freq: default_inv(theta, dim / 2, dim), attention_scaling: 1.0 }
    }

    /// `rope_type: proportional` (Gemma 4 global layers): `rope_angles =
    /// int(partial_rotary_factor * head_dim // 2)` frequencies `1 / theta^(2j/head_dim)`
    /// (exponent over the *full* head dim), divided by `factor`. HF appends
    /// `head_dim/2 - rope_angles` zero frequencies (cos 1, sin 0: identity); they are left
    /// out here and the layout [`super::RopeLayout::proportional`] passes those dims through.
    pub fn proportional(theta: f64, head_dim: usize, partial_rotary_factor: f64, factor: f64) -> RopeFreqs {
        let angles = ((partial_rotary_factor * head_dim as f64) / 2.0).floor() as usize;
        let inv = default_inv(theta, angles, head_dim)
            .into_iter()
            .map(|f| f / factor as f32)
            .collect();
        RopeFreqs { inv_freq: inv, attention_scaling: 1.0 }
    }

    /// `rope_type: llama3` (`_compute_llama3_parameters`).
    pub fn llama3(theta: f64, dim: usize, p: Llama3) -> RopeFreqs {
        let inv = default_inv(theta, dim / 2, dim);
        let factor = p.factor as f32;
        let old = p.original_max_position_embeddings as f64;
        let low_wl = (old / p.low_freq_factor) as f32;
        let high_wl = (old / p.high_freq_factor) as f32;
        let two_pi = (2.0 * std::f64::consts::PI) as f32;
        let out = inv
            .iter()
            .map(|&f| {
                let wavelen = (1.0f32 / f) * two_pi;
                let llama = if wavelen > low_wl { f / factor } else { f };
                let medium = wavelen >= high_wl && wavelen <= low_wl; // ~(w < high) * ~(w > low); w is never NaN
                if medium {
                    let smooth = ((1.0f32 / wavelen) * old as f32 - p.low_freq_factor as f32)
                        / (p.high_freq_factor - p.low_freq_factor) as f32;
                    (1.0f32 - smooth) * llama / factor + smooth * llama
                } else {
                    llama
                }
            })
            .collect();
        RopeFreqs { inv_freq: out, attention_scaling: 1.0 }
    }

    /// `rope_type: yarn` (`_compute_yarn_parameters`) over rotary dim `dim`
    /// (DeepSeek V4 compress layers: theta 160000, dim 64, factor 16, original 65536,
    /// beta 32/1, attention factor forced to 1).
    pub fn yarn(theta: f64, dim: usize, p: Yarn) -> RopeFreqs {
        let attention_factor = p.attention_factor.unwrap_or_else(|| {
            let mscale = |scale: f64, m: f64| if scale <= 1.0 { 1.0 } else { 0.1 * m * scale.ln() + 1.0 };
            match (p.mscale, p.mscale_all_dim) {
                (Some(m), Some(a)) if m != 0.0 && a != 0.0 => mscale(p.factor, m) / mscale(p.factor, a),
                _ => mscale(p.factor, 1.0),
            }
        });
        let corr = |rot: f64| {
            (dim as f64 * (p.original_max_position_embeddings as f64 / (rot * 2.0 * std::f64::consts::PI)).ln())
                / (2.0 * theta.ln())
        };
        let (mut low, mut high) = (corr(p.beta_fast), corr(p.beta_slow));
        if p.truncate {
            low = low.floor();
            high = high.ceil();
        }
        let (low, mut high) = (low.max(0.0), high.min((dim - 1) as f64));
        if low == high {
            high += 0.001;
        }
        let factor = p.factor as f32;
        let out = (0..dim / 2)
            .map(|j| {
                let pos_freq = pow_f32(theta, (2 * j) as f32 / dim as f32);
                let extrap = 1.0f32 / pos_freq;
                let interp = 1.0f32 / (factor * pos_freq);
                let ramp = ((j as f32 - low as f32) / (high - low) as f32).clamp(0.0, 1.0);
                let ef = 1.0f32 - ramp;
                interp * (1.0f32 - ef) + extrap * ef
            })
            .collect();
        RopeFreqs { inv_freq: out, attention_scaling: attention_factor as f32 }
    }

    pub fn pairs(&self) -> usize {
        self.inv_freq.len()
    }

    /// `(cos, sin)`, each `[max_pos, pairs]`: `angle = float(pos) * inv_freq` in FP32
    /// (as HF), cos/sin of that FP32 angle correctly rounded to FP32, times
    /// `attention_scaling` in FP32 when it is not 1.
    pub fn table(&self, max_pos: usize) -> (Vec<f32>, Vec<f32>) {
        let n = self.pairs();
        let mut c = Vec::with_capacity(max_pos * n);
        let mut s = Vec::with_capacity(max_pos * n);
        for p in 0..max_pos {
            for &f in &self.inv_freq {
                let a = (p as f32 * f) as f64;
                let (mut cv, mut sv) = (a.cos() as f32, a.sin() as f32);
                if self.attention_scaling != 1.0 {
                    cv *= self.attention_scaling;
                    sv *= self.attention_scaling;
                }
                c.push(cv);
                s.push(sv);
            }
        }
        (c, s)
    }
}

//! HF golden outputs (`testdata/hf_norm_golden.bin`, written by `testdata/hf_norm_golden.py`
//! from the Hugging Face modules of every host model). Inputs are regenerated from the seeds
//! in the header with [`crate::registry::rand_vec`]; the file holds `y` (module run in BF16)
//! and `dx`, `dw` (FP32 autograd of `sum(y * dy)`).

use crate::gpu::round_bf16;
use crate::registry::rand_vec;

static BYTES: &[u8] = include_bytes!("../../../testdata/hf_norm_golden.bin");

#[derive(Clone, Debug)]
pub struct Case {
    meta: Vec<(String, String)>,
    /// Module output in BF16 (as f32 values).
    pub y: Vec<f32>,
    /// FP32 autograd gradient of the input at the indices [`Case::dx_idx`].
    pub dx: Vec<f32>,
    /// FP32 autograd gradient of the weight at [`Case::dw_idx`], when the module has one.
    pub dw: Option<Vec<f32>>,
}

/// Indices `k * len / n` of `n` samples of a tensor of `len` elements.
fn sample_idx(n: usize, len: usize) -> Vec<usize> {
    (0..n).map(|k| k * len / n).collect()
}

impl Case {
    pub fn get(&self, key: &str) -> &str {
        self.meta
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
            .unwrap_or_else(|| panic!("golden case has no {key}"))
    }
    pub fn num(&self, key: &str) -> usize {
        self.get(key).parse().unwrap()
    }

    /// Indices of the full `dx` that [`Case::dx`] holds.
    pub fn dx_idx(&self) -> Vec<usize> {
        sample_idx(self.num("n_dx"), self.num("len_dx"))
    }
    /// Indices of the full `dw` that [`Case::dw`] holds.
    pub fn dw_idx(&self) -> Vec<usize> {
        sample_idx(self.num("n_dw"), self.num("len_dw"))
    }

    /// Norm inputs as the generator made them: `(x, dy, w)`, BF16-representable.
    pub fn norm_inputs(&self) -> (Vec<f32>, Vec<f32>, Option<Vec<f32>>) {
        let (rows, heads, group, seed) = (self.num("rows"), self.num("heads"), self.num("group"), self.num("seed") as u64);
        let n = rows * heads * group;
        let q = |v: Vec<f32>| v.into_iter().map(round_bf16).collect::<Vec<_>>();
        let x = q(rand_vec(n, seed, 2.0));
        let dy = q(rand_vec(n, seed + 1, 1.0));
        let p = match self.get("weight") {
            "none" => 0,
            "wfull" => heads * group,
            _ => group,
        };
        let w = (p > 0).then(|| {
            let v = rand_vec(p, seed + 2, 1.0);
            let zero_centered = matches!(self.get("model"), "qwen35" | "qwen4");
            q(v.into_iter().map(|v| if zero_centered { 0.5 * v } else { 1.0 + 0.5 * v }).collect())
        });
        (x, dy, w)
    }

    /// SwiGLU inputs: `(gu [rows, 2F] halves, dh [rows, F])`.
    pub fn swiglu_inputs(&self) -> (Vec<f32>, Vec<f32>) {
        let (rows, f, seed) = (self.num("rows"), self.num("f"), self.num("seed") as u64);
        let q = |v: Vec<f32>| v.into_iter().map(round_bf16).collect::<Vec<_>>();
        (q(rand_vec(rows * 2 * f, seed, 4.0)), q(rand_vec(rows * f, seed + 1, 1.0)))
    }
}

/// `v[idx]`.
pub fn pick(v: &[f32], idx: &[usize]) -> Vec<f32> {
    idx.iter().map(|&i| v[i]).collect()
}

/// All cases of the given kind (`norm` or `swiglu`).
pub fn cases(kind: &str) -> Vec<Case> {
    let hlen = u32::from_le_bytes(BYTES[..4].try_into().unwrap()) as usize;
    let text = std::str::from_utf8(&BYTES[4..4 + hlen]).expect("golden header");
    let mut off = 4 + hlen;
    let mut out = Vec::new();
    for line in text.lines() {
        let Some(rest) = line.strip_prefix("case ") else { continue };
        let meta: Vec<(String, String)> = rest
            .split_whitespace()
            .map(|kv| {
                let (k, v) = kv.split_once('=').unwrap();
                (k.to_string(), v.to_string())
            })
            .collect();
        let size = |k: &str| meta.iter().find(|(m, _)| m == k).map(|(_, v)| v.parse::<usize>().unwrap());
        let mut take_bf16 = |n: usize| -> Vec<f32> {
            let v = BYTES[off..off + 2 * n]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16))
                .collect();
            off += 2 * n;
            v
        };
        let y = take_bf16(size("n_y").unwrap());
        let mut take_f32 = |n: usize| -> Vec<f32> {
            let v = BYTES[off..off + 4 * n]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            off += 4 * n;
            v
        };
        let dx = take_f32(size("n_dx").unwrap());
        let dw = size("n_dw").map(&mut take_f32);
        let case = Case { meta, y, dx, dw };
        if case.get("kind") == kind {
            out.push(case);
        }
    }
    assert_eq!(off, BYTES.len(), "golden file has trailing bytes");
    out
}

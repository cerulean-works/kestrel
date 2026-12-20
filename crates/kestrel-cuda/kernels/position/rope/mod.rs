//! `position/rope`: rotary position embedding (C003 RoPE, C039 partial RoPE) for every
//! host model (Gemma 4, Qwen3.5, Qwen4, DeepSeek V4, Llama 4 Maverick, Huginn).
//! The rotation is shared; frequencies and positions come from the model.
//!
//! **Legacy fused form** (used by `tiny`; unchanged): [`forward`]/[`backward`] with
//! [`RopeTable::new`], rotate_half on the first `rot` dims.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `q` | `[B*S, Hq*Dh]` | T |
//! | in | `k`, `v` | `[B*S, Hkv*Dh]` | T |
//! | in | `pos` (position of each token, reset per document) | `[B*S]` | I32 |
//! | in | [`RopeTable`] cos/sin | `[max_pos, rot/2]` | F32 |
//! | out | `Q` | `[B, Hq, S, Dh]` | T |
//! | out | `K`, `V` | `[B, Hkv, S, Dh]` | T |
//!
//! **General form** ([`Rope`] = table + [`RopeLayout`]):
//! - [`forward_qkv`]/[`backward_qkv`]: same tensors as above, any layout (one launch).
//! - [`apply`]: one tensor with arbitrary (batch, position, head) strides into another
//!   ([`HeadView`]), e.g. rope + head split of a single q or k, or the inverse.
//! - [`apply_inplace`]: rotate the pairs of a strided tensor in place, leaving every other
//!   dim untouched (DeepSeek V4 q/kv tails, de-rotation of the attention output).
//!
//! [`RopeLayout`] says which dims pair up: rotate_half (pair `j` = `(off+j, off+span/2+j)`)
//! or interleaved (pair `j` = `(off+2j, off+2j+1)`), for `j < pairs`. Unpaired dims pass
//! through bit-exactly. [`RopeFreqs`] builds HF's `inv_freq` (default, proportional,
//! llama3, yarn; per-layer theta = one table per layer type); [`hosts`] has each host
//! model's configuration. Pairs: `y_a = a*c - b*s`, `y_b = b*c + a*s`, FP32 products and
//! sum (no FMA), one rounding to T. Backward = inverse = the same with `-sin`. No saved
//! state: backward needs only `pos` and the table. Positions index the table directly, so
//! `max_pos` must exceed every position (documents reset to 0; 32768 covers `stress`).

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::registry::{BenchArgs, BenchReport, OpEntry, rand_vec, time_iters};

mod check;
pub mod fixture;
mod freqs;
pub mod hosts;

pub use freqs::{Llama3, RopeFreqs, Yarn};
pub use hosts::HostRope;

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "rope.cu",
    source: include_str!("rope.cu"),
};

pub const GENERAL: KernelModule = KernelModule {
    dir: super::DIR,
    file: "rope_general.cu",
    source: include_str!("rope_general.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "RoPE (C003/C039): rotate_half or interleaved pairs at any offset/span, model inv_freq \
              (default/proportional/llama3/yarn), pos I32 [B*S]; fused q,k,v head split \
              [B*S,H*Dh]->[B,H,S,Dh] and back, strided out-of-place or in-place; cos/sin F32 [max_pos,pairs]",
    modules: &[&MODULE, &GENERAL],
    check: Some(check::check),
    bench: Some(bench),
};

/// Precomputed cos/sin of `pos * inv_freq[j]`, `[max_pos, rot/2]` F32, evaluated as
/// Hugging Face does (FP32 inverse frequencies and products). `rot/2` is the number of
/// rotated pairs.
pub struct RopeTable {
    pub cos: Tensor,
    pub sin: Tensor,
    pub rot: usize,
    pub max_pos: usize,
}

/// Host values of the table, `(cos, sin)`, each `[max_pos, rot/2]`.
pub fn table_values(theta: f64, rot: usize, max_pos: usize) -> (Vec<f32>, Vec<f32>) {
    let half = rot / 2;
    let inv: Vec<f32> = (0..half)
        .map(|j| 1.0f32 / (theta as f32).powf((2 * j) as f32 / rot as f32))
        .collect();
    let mut c = Vec::with_capacity(max_pos * half);
    let mut s = Vec::with_capacity(max_pos * half);
    for p in 0..max_pos {
        for &f in &inv {
            let a = (p as f32 * f) as f64;
            c.push(a.cos() as f32);
            s.push(a.sin() as f32);
        }
    }
    (c, s)
}

impl RopeTable {
    pub fn new(gpu: &Gpu, theta: f64, rot: usize, max_pos: usize) -> Result<RopeTable> {
        assert!(rot.is_multiple_of(2), "rot must be even");
        let (c, s) = table_values(theta, rot, max_pos);
        Ok(RopeTable {
            cos: gpu.upload_f32(&c, &[max_pos, rot / 2])?,
            sin: gpu.upload_f32(&s, &[max_pos, rot / 2])?,
            rot,
            max_pos,
        })
    }

    /// Table of model-provided frequencies ([`RopeFreqs`]); `rot = 2 * pairs`.
    pub fn from_freqs(gpu: &Gpu, freqs: &RopeFreqs, max_pos: usize) -> Result<RopeTable> {
        let n = freqs.pairs();
        assert!(n > 0, "RopeTable::from_freqs: no pairs (NoPE needs no table)");
        let (c, s) = freqs.table(max_pos);
        Ok(RopeTable {
            cos: gpu.upload_f32(&c, &[max_pos, n])?,
            sin: gpu.upload_f32(&s, &[max_pos, n])?,
            rot: 2 * n,
            max_pos,
        })
    }

    /// Number of rotated pairs (`rot / 2`).
    pub fn pairs(&self) -> usize {
        self.rot / 2
    }
}

fn name(fwd: bool, dt: DType) -> &'static str {
    match (fwd, dt) {
        (true, DType::F32) => "rope_qkv_fwd_f32",
        (true, DType::BF16) => "rope_qkv_fwd_bf16",
        (false, DType::F32) => "rope_qkv_bwd_f32",
        (false, DType::BF16) => "rope_qkv_bwd_bf16",
        _ => panic!("rope: unsupported dtype {dt}"),
    }
}

/// Head geometry: `(batch, seq, q heads, kv heads, head dim)`.
#[derive(Clone, Copy, Debug)]
pub struct Heads {
    pub b: usize,
    pub s: usize,
    pub hq: usize,
    pub hkv: usize,
    pub dh: usize,
}

#[allow(clippy::too_many_arguments)]
fn run(gpu: &Gpu, fwd: bool, g: Heads, table: &RopeTable, pos: &Tensor, ins: [&Tensor; 3], outs: [&Tensor; 3]) -> Result<()> {
    let dt = ins[0].dtype();
    assert_eq!(ins[0].numel(), g.b * g.s * g.hq * g.dh);
    assert_eq!(ins[1].numel(), g.b * g.s * g.hkv * g.dh);
    assert_eq!(pos.numel(), g.b * g.s);
    assert!(table.rot <= g.dh);
    let f = gpu.function(&MODULE, name(fwd, dt))?;
    let threads = ((g.hq * g.dh).div_ceil(32) * 32).clamp(64, 256) as u32;
    gpu.launch(
        &f,
        ((g.b * g.s) as u32, 1, 1),
        (threads, 1, 1),
        0,
        &Args::new()
            .ptr(ins[0])
            .ptr(ins[1])
            .ptr(ins[2])
            .ptr(&table.cos)
            .ptr(&table.sin)
            .ptr(pos)
            .ptr(outs[0])
            .ptr(outs[1])
            .ptr(outs[2])
            .i32(g.s as i32)
            .i32(g.hq as i32)
            .i32(g.hkv as i32)
            .i32(g.dh as i32)
            .i32(table.rot as i32),
    )
}

/// Returns `(Q, K, V)` in `[B, H, S, Dh]`.
pub fn forward(gpu: &Gpu, g: Heads, table: &RopeTable, pos: &Tensor, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
    let dt = q.dtype();
    let qq = gpu.empty(&[g.b, g.hq, g.s, g.dh], dt)?;
    let kk = gpu.empty(&[g.b, g.hkv, g.s, g.dh], dt)?;
    let vv = gpu.empty(&[g.b, g.hkv, g.s, g.dh], dt)?;
    run(gpu, true, g, table, pos, [q, k, v], [&qq, &kk, &vv])?;
    Ok((qq, kk, vv))
}

/// Returns `(dq, dk, dv)` in `[B*S, H*Dh]` from gradients in `[B, H, S, Dh]`.
pub fn backward(gpu: &Gpu, g: Heads, table: &RopeTable, pos: &Tensor, dq_h: &Tensor, dk_h: &Tensor, dv_h: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
    let dt = dq_h.dtype();
    let dq = gpu.empty(&[g.b * g.s, g.hq * g.dh], dt)?;
    let dk = gpu.empty(&[g.b * g.s, g.hkv * g.dh], dt)?;
    let dv = gpu.empty(&[g.b * g.s, g.hkv * g.dh], dt)?;
    run(gpu, false, g, table, pos, [dq_h, dk_h, dv_h], [&dq, &dk, &dv])?;
    Ok((dq, dk, dv))
}

/// CPU reference of the rotation of one head vector at position `p`.
pub fn cpu_rotate(x: &[f32], c: &[f32], s: &[f32], rot: usize, inverse: bool) -> Vec<f32> {
    let half = rot / 2;
    (0..x.len())
        .map(|i| {
            if i >= rot {
                x[i]
            } else if i < half {
                if inverse { x[i] * c[i] + x[i + half] * s[i] } else { x[i] * c[i] - x[i + half] * s[i] }
            } else if inverse {
                x[i] * c[i - half] - x[i - half] * s[i - half]
            } else {
                x[i] * c[i - half] + x[i - half] * s[i - half]
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------------------
// General form.

/// Which two dims of a head form rotated pair `j`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pairing {
    /// HF `rotate_half`: `(offset + j, offset + span/2 + j)`.
    Half,
    /// Adjacent dims `(offset + 2j, offset + 2j + 1)`: Llama 4 `view_as_complex`, Huginn
    /// `unflatten(-1, (-1, 2))`, DeepSeek V4 `x[..., 0::2]`/`x[..., 1::2]`.
    Interleaved,
}

/// Rotated pairs inside a head: pair `j < pairs` per [`Pairing`]; every other dim passes
/// through. `pairs == 0` is NoPE (pure re-layout or no-op).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RopeLayout {
    pub pairing: Pairing,
    pub offset: usize,
    /// Width of the rotary slice (`2 * pairs`, except Gemma 4 proportional: the head dim).
    pub span: usize,
    pub pairs: usize,
}

impl RopeLayout {
    /// NoPE (Maverick global layers).
    pub const NONE: RopeLayout = RopeLayout { pairing: Pairing::Half, offset: 0, span: 0, pairs: 0 };

    /// rotate_half on the first `rot` dims: full RoPE (`rot = Dh`: Gemma 4 local, `tiny`)
    /// or partial (Qwen3.5/Qwen4 `rot = int(256 * 0.25) = 64`).
    pub fn half(rot: usize) -> RopeLayout {
        assert!(rot.is_multiple_of(2));
        RopeLayout { pairing: Pairing::Half, offset: 0, span: rot, pairs: rot / 2 }
    }

    /// Gemma 4 proportional RoPE: rotate_half over the whole head (`span = head_dim`)
    /// with only the first `pairs` frequencies non-zero (`int(0.25 * 512 // 2) = 64`).
    pub fn proportional(head_dim: usize, pairs: usize) -> RopeLayout {
        assert!(head_dim.is_multiple_of(2) && pairs <= head_dim / 2);
        RopeLayout { pairing: Pairing::Half, offset: 0, span: head_dim, pairs }
    }

    /// Interleaved pairs on the first `rot` dims (Llama 4, Huginn: `rot = Dh`).
    pub fn interleaved(rot: usize) -> RopeLayout {
        assert!(rot.is_multiple_of(2));
        RopeLayout { pairing: Pairing::Interleaved, offset: 0, span: rot, pairs: rot / 2 }
    }

    /// Interleaved pairs on the last `rot` dims (DeepSeek V4: 64 of 512).
    pub fn interleaved_tail(head_dim: usize, rot: usize) -> RopeLayout {
        assert!(rot.is_multiple_of(2) && rot <= head_dim);
        RopeLayout { pairing: Pairing::Interleaved, offset: head_dim - rot, span: rot, pairs: rot / 2 }
    }

    /// Panics unless the layout fits a head of `dh`.
    pub fn validate(&self, dh: usize) {
        if self.pairs == 0 {
            return;
        }
        match self.pairing {
            Pairing::Half => assert!(
                self.span.is_multiple_of(2) && self.pairs <= self.span / 2 && self.offset + self.span <= dh,
                "rope layout {self:?} does not fit Dh={dh}"
            ),
            Pairing::Interleaved => assert!(
                self.span == 2 * self.pairs && self.offset.is_multiple_of(2) && self.offset + self.span <= dh,
                "rope layout {self:?} does not fit Dh={dh}"
            ),
        }
    }

    fn kind(&self) -> i32 {
        match self.pairing {
            Pairing::Half => 0,
            Pairing::Interleaved => 1,
        }
    }

    fn h2(&self) -> usize {
        self.span / 2
    }

    /// Dim `i`'s `(partner, pair index, first of the pair)`, or `None` when `i` passes
    /// through.
    pub fn pair_of(&self, i: usize) -> Option<(usize, usize, bool)> {
        let q = i.checked_sub(self.offset)?;
        match self.pairing {
            Pairing::Half => {
                let h2 = self.h2();
                if q < self.pairs {
                    Some((i + h2, q, true))
                } else if q >= h2 && q < h2 + self.pairs {
                    Some((i - h2, q - h2, false))
                } else {
                    None
                }
            }
            Pairing::Interleaved => {
                if q < 2 * self.pairs {
                    if q % 2 == 0 { Some((i + 1, q / 2, true)) } else { Some((i - 1, q / 2, false)) }
                } else {
                    None
                }
            }
        }
    }

    /// Widest vector width (elements) whose chunks never straddle a rotated/pass-through
    /// boundary and stay aligned, given every other element offset that must be a multiple.
    fn vec_width(&self, dh: usize, dt: DType, multiples: &[usize]) -> usize {
        let cands: &[usize] = if dt == DType::BF16 { &[8, 4, 2, 1] } else { &[4, 2, 1] };
        for &v in cands {
            let mut ok = dh.is_multiple_of(v) && multiples.iter().all(|m| m.is_multiple_of(v));
            if self.pairs > 0 {
                ok &= self.offset.is_multiple_of(v);
                ok &= match self.pairing {
                    Pairing::Half => self.pairs.is_multiple_of(v) && self.h2().is_multiple_of(v),
                    Pairing::Interleaved => v >= 2 && (2 * self.pairs).is_multiple_of(v),
                };
            }
            if ok {
                return v;
            }
        }
        panic!("rope layout {self:?}: no vector width fits Dh={dh} and offsets {multiples:?}");
    }
}

/// A rotation: its cos/sin table (none for NoPE) and pairing layout.
pub struct Rope {
    pub table: Option<RopeTable>,
    pub layout: RopeLayout,
}

impl Rope {
    /// Table of `freqs` up to position `max_pos - 1`; `freqs.pairs()` must equal
    /// `layout.pairs`.
    pub fn new(gpu: &Gpu, freqs: &RopeFreqs, layout: RopeLayout, max_pos: usize) -> Result<Rope> {
        assert_eq!(freqs.pairs(), layout.pairs, "rope: {} frequencies for {} pairs", freqs.pairs(), layout.pairs);
        let table = if layout.pairs == 0 { None } else { Some(RopeTable::from_freqs(gpu, freqs, max_pos)?) };
        Ok(Rope { table, layout })
    }

    /// NoPE: re-layout only.
    pub fn nope() -> Rope {
        Rope { table: None, layout: RopeLayout::NONE }
    }

    /// The legacy table with its layout (rotate_half on the first `table.rot` dims).
    pub fn from_table(table: RopeTable) -> Rope {
        let layout = RopeLayout::half(table.rot);
        Rope { table: Some(table), layout }
    }

    fn ptrs(&self) -> (u64, u64) {
        self.table.as_ref().map_or((0, 0), |t| (t.cos.ptr(), t.sin.ptr()))
    }

    fn check(&self, dh: usize) {
        self.layout.validate(dh);
        if self.layout.pairs > 0 {
            let t = self.table.as_ref().expect("rope: layout has pairs but no table");
            assert_eq!(t.pairs(), self.layout.pairs, "rope: table has {} pairs, layout {}", t.pairs(), self.layout.pairs);
        }
    }
}

const THREADS: u32 = 256;

/// Launch shape for `tokens` tokens of `items` work items each: blocks of (X, Y) threads,
/// X threads on one token's items, Y tokens per block (X*Y <= 256).
fn launch_dims(tokens: usize, items: usize) -> ((u32, u32, u32), (u32, u32, u32)) {
    let t = THREADS as usize;
    // More items than threads: split them evenly over the fewest passes (no ragged last pass).
    let x = if items <= t { items.max(1) } else { items.div_ceil(items.div_ceil(t)).next_multiple_of(32).min(t) };
    let y = (t / x).max(1);
    let blocks = tokens.div_ceil(y).clamp(1, 1 << 24);
    ((blocks as u32, 1, 1), (x as u32, y as u32, 1))
}

fn gen_name(qkv: bool, dt: DType, v: usize) -> &'static str {
    match (qkv, dt, v) {
        (false, DType::F32, 1) => "rope_strided_f32_v1",
        (false, DType::F32, 2) => "rope_strided_f32_v2",
        (false, DType::F32, 4) => "rope_strided_f32_v4",
        (false, DType::BF16, 1) => "rope_strided_bf16_v1",
        (false, DType::BF16, 2) => "rope_strided_bf16_v2",
        (false, DType::BF16, 4) => "rope_strided_bf16_v4",
        (false, DType::BF16, 8) => "rope_strided_bf16_v8",
        (true, DType::F32, 1) => "rope_qkv_gen_f32_v1",
        (true, DType::F32, 2) => "rope_qkv_gen_f32_v2",
        (true, DType::F32, 4) => "rope_qkv_gen_f32_v4",
        (true, DType::BF16, 1) => "rope_qkv_gen_bf16_v1",
        (true, DType::BF16, 2) => "rope_qkv_gen_bf16_v2",
        (true, DType::BF16, 4) => "rope_qkv_gen_bf16_v4",
        (true, DType::BF16, 8) => "rope_qkv_gen_bf16_v8",
        _ => panic!("rope: unsupported dtype {dt} / width {v}"),
    }
}

fn rot_items(l: &RopeLayout, v: usize) -> usize {
    match l.pairing {
        Pairing::Half => l.pairs / v,
        Pairing::Interleaved => 2 * l.pairs / v,
    }
}

/// Pass-through chunks of `v` elements per head (chunks not holding a rotated dim).
fn pass_chunks(l: &RopeLayout, dh: usize, v: usize) -> usize {
    dh / v - 2 * l.pairs / v
}

/// Alignment of a device address, in elements of `dt` (capped at 16 bytes).
fn align_elems(ptr: u64, dt: DType) -> usize {
    let a = if ptr == 0 { 16 } else { ptr.isolate_lowest_one().min(16) as usize };
    (a / dt.size()).max(1)
}

#[allow(clippy::too_many_arguments)]
fn run_qkv(gpu: &Gpu, bwd: bool, g: Heads, rope: &Rope, pos: &Tensor, ins: [&Tensor; 3], outs: [&Tensor; 3]) -> Result<()> {
    let dt = ins[0].dtype();
    assert_eq!(ins[0].numel(), g.b * g.s * g.hq * g.dh);
    assert_eq!(ins[1].numel(), g.b * g.s * g.hkv * g.dh);
    assert_eq!(ins[2].numel(), g.b * g.s * g.hkv * g.dh);
    assert_eq!(outs[0].numel(), ins[0].numel());
    assert_eq!(outs[1].numel(), ins[1].numel());
    assert_eq!(outs[2].numel(), ins[2].numel());
    assert_eq!(pos.numel(), g.b * g.s);
    assert!(ins.iter().chain(outs.iter()).all(|t| t.dtype() == dt));
    rope.check(g.dh);
    let l = &rope.layout;
    let aligns: Vec<usize> = ins.iter().chain(outs.iter()).map(|t| align_elems(t.ptr(), dt)).collect();
    let v = l.vec_width(g.dh, dt, &aligns);
    let r = rot_items(l, v);
    let items = (g.hq + g.hkv) * (r + pass_chunks(l, g.dh, v)) + g.hkv * (g.dh / v);
    let (grid, block) = launch_dims(g.b * g.s, items);
    let f = gpu.function(&GENERAL, gen_name(true, dt, v))?;
    let (c, s) = rope.ptrs();
    gpu.launch(
        &f,
        grid,
        block,
        0,
        &Args::new()
            .ptr(ins[0])
            .ptr(ins[1])
            .ptr(ins[2])
            .raw_ptr(c)
            .raw_ptr(s)
            .ptr(pos)
            .ptr(outs[0])
            .ptr(outs[1])
            .ptr(outs[2])
            .i32(g.b as i32)
            .i32(g.s as i32)
            .i32(g.hq as i32)
            .i32(g.hkv as i32)
            .i32(g.dh as i32)
            .i32(l.kind())
            .i32(l.offset as i32)
            .i32(l.h2() as i32)
            .i32(l.pairs as i32)
            .i32(bwd as i32),
    )
}

/// `(Q, K, V)` in `[B, H, S, Dh]` from `q`, `k`, `v` in `[B*S, H*Dh]`: q and k rotated by
/// `rope`, v re-laid out. One launch.
pub fn forward_qkv(gpu: &Gpu, g: Heads, rope: &Rope, pos: &Tensor, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
    let dt = q.dtype();
    let qq = gpu.empty(&[g.b, g.hq, g.s, g.dh], dt)?;
    let kk = gpu.empty(&[g.b, g.hkv, g.s, g.dh], dt)?;
    let vv = gpu.empty(&[g.b, g.hkv, g.s, g.dh], dt)?;
    run_qkv(gpu, false, g, rope, pos, [q, k, v], [&qq, &kk, &vv])?;
    Ok((qq, kk, vv))
}

/// [`forward_qkv`] into existing `[B, H, S, Dh]` outputs.
#[allow(clippy::too_many_arguments)]
pub fn forward_qkv_into(gpu: &Gpu, g: Heads, rope: &Rope, pos: &Tensor, q: &Tensor, k: &Tensor, v: &Tensor, out: [&Tensor; 3]) -> Result<()> {
    run_qkv(gpu, false, g, rope, pos, [q, k, v], out)
}

/// `(dq, dk, dv)` in `[B*S, H*Dh]` from gradients in `[B, H, S, Dh]` (transposed rotation).
pub fn backward_qkv(gpu: &Gpu, g: Heads, rope: &Rope, pos: &Tensor, dq_h: &Tensor, dk_h: &Tensor, dv_h: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
    let dt = dq_h.dtype();
    let dq = gpu.empty(&[g.b * g.s, g.hq * g.dh], dt)?;
    let dk = gpu.empty(&[g.b * g.s, g.hkv * g.dh], dt)?;
    let dv = gpu.empty(&[g.b * g.s, g.hkv * g.dh], dt)?;
    run_qkv(gpu, true, g, rope, pos, [dq_h, dk_h, dv_h], [&dq, &dk, &dv])?;
    Ok((dq, dk, dv))
}

/// [`backward_qkv`] into existing `[B*S, H*Dh]` gradients.
#[allow(clippy::too_many_arguments)]
pub fn backward_qkv_into(gpu: &Gpu, g: Heads, rope: &Rope, pos: &Tensor, dq_h: &Tensor, dk_h: &Tensor, dv_h: &Tensor, out: [&Tensor; 3]) -> Result<()> {
    run_qkv(gpu, true, g, rope, pos, [dq_h, dk_h, dv_h], out)
}

/// Shape of a strided rotation: `b` rows of `s` tokens (`pos` is `[b*s]`, token
/// `t = row*s + i`), `heads` head vectors of `dh` per token.
#[derive(Clone, Copy, Debug)]
pub struct Geom {
    pub b: usize,
    pub s: usize,
    pub heads: usize,
    pub dh: usize,
}

/// Where head vector `(row, i, h)` starts in a tensor, in elements:
/// `offset + row*b + i*s + h*h`; its `dh` elements are contiguous.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadView {
    pub offset: usize,
    pub b: usize,
    pub s: usize,
    pub h: usize,
}

impl HeadView {
    /// Token-major `[B*S, heads*dh]` (projection output), contiguous.
    pub fn tokens(g: Geom) -> HeadView {
        HeadView { offset: 0, b: g.s * g.heads * g.dh, s: g.heads * g.dh, h: g.dh }
    }

    /// Token-major rows of `row_stride` elements with heads every `head_stride` from
    /// `offset`: a column slice of a wider projection (e.g. q inside a fused q|gate or
    /// q|k|v output).
    pub fn rows(g: Geom, row_stride: usize, head_stride: usize, offset: usize) -> HeadView {
        HeadView { offset, b: g.s * row_stride, s: row_stride, h: head_stride }
    }

    /// Head-major `[B, heads, S, dh]` (attention input).
    pub fn split(g: Geom) -> HeadView {
        HeadView { offset: 0, b: g.heads * g.s * g.dh, s: g.dh, h: g.s * g.dh }
    }

    fn last(&self, g: Geom) -> usize {
        self.offset + (g.b - 1) * self.b + (g.s - 1) * self.s + (g.heads - 1) * self.h + g.dh - 1
    }
}

#[allow(clippy::too_many_arguments)]
fn run_strided(gpu: &Gpu, g: Geom, rope: &Rope, pos: &Tensor, x: &Tensor, xv: HeadView, y: &Tensor, yv: HeadView, inverse: bool, copy_pass: bool) -> Result<()> {
    let dt = x.dtype();
    assert_eq!(y.dtype(), dt);
    assert_eq!(pos.numel(), g.b * g.s);
    assert!(xv.last(g) < x.numel(), "rope: input view {xv:?} exceeds {:?}", x.shape());
    assert!(yv.last(g) < y.numel(), "rope: output view {yv:?} exceeds {:?}", y.shape());
    rope.check(g.dh);
    let l = &rope.layout;
    if l.pairs == 0 && !copy_pass {
        return Ok(());
    }
    let es = dt.size() as u64;
    let (xp, yp) = (x.ptr() + xv.offset as u64 * es, y.ptr() + yv.offset as u64 * es);
    let mults = [xv.b, xv.s, xv.h, yv.b, yv.s, yv.h, align_elems(xp, dt), align_elems(yp, dt)];
    let v = l.vec_width(g.dh, dt, &mults);
    let r = rot_items(l, v);
    let p = if copy_pass { pass_chunks(l, g.dh, v) } else { 0 };
    let (grid, block) = launch_dims(g.b * g.s, g.heads * (r + p));
    let f = gpu.function(&GENERAL, gen_name(false, dt, v))?;
    let (c, s) = rope.ptrs();
    gpu.launch(
        &f,
        grid,
        block,
        0,
        &Args::new()
            .raw_ptr(xp)
            .raw_ptr(yp)
            .raw_ptr(c)
            .raw_ptr(s)
            .ptr(pos)
            .i32(g.b as i32)
            .i32(g.s as i32)
            .i32(g.heads as i32)
            .i32(g.dh as i32)
            .i64(xv.b as i64)
            .i64(xv.s as i64)
            .i64(xv.h as i64)
            .i64(yv.b as i64)
            .i64(yv.s as i64)
            .i64(yv.h as i64)
            .i32(l.kind())
            .i32(l.offset as i32)
            .i32(l.h2() as i32)
            .i32(l.pairs as i32)
            .i32(copy_pass as i32)
            .f32(if inverse { -1.0 } else { 1.0 }),
    )
}

/// `y[view yv] = R(pos) x[view xv]` (or `R^T` when `inverse`) for every head vector of `g`;
/// unpaired dims copied. `x` and `y` must not overlap (use [`apply_inplace`]).
/// The backward of a forward `apply` is `apply` with the views swapped and `!inverse`.
#[allow(clippy::too_many_arguments)]
pub fn apply(gpu: &Gpu, g: Geom, rope: &Rope, pos: &Tensor, x: &Tensor, xv: HeadView, y: &Tensor, yv: HeadView, inverse: bool) -> Result<()> {
    assert!(!x.same_storage(y), "rope::apply: x and y share storage; use apply_inplace");
    run_strided(gpu, g, rope, pos, x, xv, y, yv, inverse, true)
}

/// Rotates the pairs of every head vector of `x[view xv]` in place; other dims untouched.
/// NoPE is a no-op. DeepSeek V4: `q` `[B*S, 64*512]` with
/// [`RopeLayout::interleaved_tail`]`(512, 64)`; the attention-output de-rotation is the
/// same call with `inverse = true`; the backward of either is the call with `!inverse`.
pub fn apply_inplace(gpu: &Gpu, g: Geom, rope: &Rope, pos: &Tensor, x: &Tensor, xv: HeadView, inverse: bool) -> Result<()> {
    run_strided(gpu, g, rope, pos, x, xv, x, xv, inverse, false)
}

/// Rope + head split of one tensor: `[B*S, H*Dh]` -> new `[B, H, S, Dh]`.
pub fn forward_split(gpu: &Gpu, g: Geom, rope: &Rope, pos: &Tensor, x: &Tensor) -> Result<Tensor> {
    let y = gpu.empty(&[g.b, g.heads, g.s, g.dh], x.dtype())?;
    apply(gpu, g, rope, pos, x, HeadView::tokens(g), &y, HeadView::split(g), false)?;
    Ok(y)
}

/// Backward of [`forward_split`]: `[B, H, S, Dh]` gradient -> new `[B*S, H*Dh]`.
pub fn backward_split(gpu: &Gpu, g: Geom, rope: &Rope, pos: &Tensor, dy: &Tensor) -> Result<Tensor> {
    let dx = gpu.empty(&[g.b * g.s, g.heads * g.dh], dy.dtype())?;
    apply(gpu, g, rope, pos, dy, HeadView::split(g), &dx, HeadView::tokens(g), true)?;
    Ok(dx)
}

// ---------------------------------------------------------------------------------------
// Benchmarks: every host geometry at `B` x `S` (defaults: base 4 x 2048); `HOST=i` picks
// one entry of `hosts::all()`.

fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let (b, s) = (args.get("B", 4), args.get("S", 2048));
    let only = args.get("HOST", usize::MAX);
    let dt = args.dtype;
    let max_pos = s.max(2);
    let pos_v: Vec<i32> = (0..b * s).map(|i| (i % s) as i32).collect();
    let pos = gpu.upload_i32(&pos_v, &[b * s])?;
    let mut out = Vec::new();
    let es = dt.size() as f64;
    for (hi, h) in hosts::all().into_iter().enumerate() {
        if only != usize::MAX && only != hi {
            continue;
        }
        let rope = Rope::new(gpu, &h.freqs, h.layout, max_pos)?;
        let g = Heads { b, s, hq: h.hq, hkv: h.hkv, dh: h.dh };
        let t = b * s;
        let q = gpu.upload(&rand_vec(t * h.hq * h.dh, 1, 1.0), &[t, h.hq * h.dh], dt)?;
        let k = gpu.upload(&rand_vec(t * h.hkv * h.dh, 2, 1.0), &[t, h.hkv * h.dh], dt)?;
        let v = gpu.upload(&rand_vec(t * h.hkv * h.dh, 3, 1.0), &[t, h.hkv * h.dh], dt)?;
        let (qq, kk, vv) = forward_qkv(gpu, g, &rope, &pos, &q, &k, &v)?;
        let elems = (t * (h.hq + 2 * h.hkv) * h.dh) as f64;
        let shape = format!("{} B={b} S={s} Hq={} Hkv={} Dh={} pairs={} {dt}", h.name, h.hq, h.hkv, h.dh, h.layout.pairs);
        let bytes = 2.0 * elems * es + (t * 4) as f64;
        let fwd = time_iters(gpu, args.warmup, args.iters, || run_qkv(gpu, false, g, &rope, &pos, [&q, &k, &v], [&qq, &kk, &vv]))?;
        let bwd = time_iters(gpu, args.warmup, args.iters, || run_qkv(gpu, true, g, &rope, &pos, [&qq, &kk, &vv], [&q, &k, &v]))?;
        out.push(BenchReport { name: "qkv_forward".into(), shape: shape.clone(), samples_ms: fwd, flops: 0.0, bytes });
        out.push(BenchReport { name: "qkv_backward".into(), shape: shape.clone(), samples_ms: bwd, flops: 0.0, bytes });
        if h.layout.pairs > 0 {
            // In place on q and k (only the rotated dims move): DeepSeek V4's form.
            let gq = Geom { b, s, heads: h.hq, dh: h.dh };
            let gk = Geom { b, s, heads: h.hkv, dh: h.dh };
            let rot_bytes = 2.0 * (t * (h.hq + h.hkv) * 2 * h.layout.pairs) as f64 * es + (t * 4) as f64;
            let inpl = time_iters(gpu, args.warmup, args.iters, || {
                apply_inplace(gpu, gq, &rope, &pos, &q, HeadView::tokens(gq), false)?;
                apply_inplace(gpu, gk, &rope, &pos, &k, HeadView::tokens(gk), false)
            })?;
            out.push(BenchReport { name: "qk_inplace".into(), shape: shape.clone(), samples_ms: inpl, flops: 0.0, bytes: rot_bytes });
        }
        if h.name == "gemma_local" {
            // Legacy kernel on the same full rotate_half geometry, for comparison.
            let table = RopeTable::from_freqs(gpu, &h.freqs, max_pos)?;
            let leg = time_iters(gpu, args.warmup, args.iters, || run(gpu, true, g, &table, &pos, [&q, &k, &v], [&qq, &kk, &vv]))?;
            out.push(BenchReport { name: "legacy_forward".into(), shape, samples_ms: leg, flops: 0.0, bytes });
        }
    }
    Ok(out)
}

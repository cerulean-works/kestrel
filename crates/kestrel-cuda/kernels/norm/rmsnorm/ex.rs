//! General RMSNorm for the host models (00.5 C004 RMSNorm, C002 QK-Norm): weight `w` or
//! zero-centered `(1 + w)` or none, per-model eps, F32 or BF16 input/output/gradient, the
//! BF16 cast order of each HF implementation, grouped rows (per-head norms, Qwen4 `hc_norm`)
//! with strided views, optional fused residual add.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `x` | `[rows, heads, G]` (strided view) | F32 or BF16 |
//! | in | `w` (optional) | `[G]` shared by heads, or `[heads*G]` full width | F32 |
//! | out | `y` | `[rows, heads, G]` (strided view) | F32 or BF16 |
//! | saved | `rstd` | `[rows*heads]` | F32 |
//! | in (fused add) | `r` | `[rows, heads*G]` | dtype of `y` |
//! | out (fused add) | `h_out` = `x + r` (may alias `x`; the norm input saved for backward) | `[rows, heads*G]` | F32 |
//!
//! Backward reads `dy` (F32 or BF16), `x`, `w`, `rstd`; writes or accumulates `dx` (F32 or
//! BF16, strided view) and `dw` (F32, `[G]` or `[heads*G]`). Saved state: `x` and `rstd`.
//!
//! Requirements: `G % 4 == 0`, view offsets and strides multiples of 4 elements.

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor, round_bf16};
use crate::registry::{BenchArgs, BenchReport, CheckReport, rand_vec, time_iters};

pub const MODULE_EX: KernelModule = KernelModule {
    dir: super::super::DIR,
    file: "rmsnorm_ex.cu",
    source: include_str!("rmsnorm_ex.cu"),
};

/// Where the BF16 rounding sits relative to the weight multiply (HF behaviour per model).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cast {
    /// `y = T(x·rstd·w)`: math in FP32, one rounding at the end. Gemma 4, Qwen3.5, Qwen4,
    /// DeepSeek V4, Nemotron-H.
    AfterWeight,
    /// `y = T(bf16(x·rstd)·w)`: HF casts the normalized x to the (BF16) input dtype, then
    /// multiplies by the weight. Llama 4 (Maverick), Huginn.
    BeforeWeight,
    /// `y = T(x·T_x(rstd)·w)`: rstd is cast to the input dtype first (DeepSeek V4
    /// `UnweightedRMSNorm`, used without weight). Same as `AfterWeight` for F32 input.
    RstdToInput,
}

/// Model options of one RMSNorm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormSpec {
    pub eps: f32,
    /// Added to the stored weight: 0 for `w`, 1 for zero-centered `(1 + w)` (HF inits w to 0).
    pub offset: f32,
    pub cast: Cast,
}

impl NormSpec {
    /// `Gemma4RMSNorm`: plain `w` (ones init; Gemma 4 dropped the `1 + w` of Gemma 1–3),
    /// FP32 math, cast at the end. Also q_norm/k_norm, and v_norm without weight.
    pub const GEMMA4: NormSpec = NormSpec { eps: 1e-6, offset: 0.0, cast: Cast::AfterWeight };
    /// `Qwen3_5RMSNorm` (`RMSNormZeroCentered`): `(1 + w)`, cast at the end. Also q_norm/k_norm.
    pub const QWEN35: NormSpec = NormSpec { eps: 1e-6, offset: 1.0, cast: Cast::AfterWeight };
    /// `Qwen4TextRMSNorm`: as Qwen3.5; `hc_norm` is the grouped form (group = hidden size).
    pub const QWEN4: NormSpec = NormSpec { eps: 1e-6, offset: 1.0, cast: Cast::AfterWeight };
    /// `DeepseekV4RMSNorm` (FP32 weight): `w`, cast at the end.
    pub const DEEPSEEK_V4: NormSpec = NormSpec { eps: 1e-6, offset: 0.0, cast: Cast::AfterWeight };
    /// `DeepseekV4UnweightedRMSNorm` (q_b_norm per head, mHC input norm): no weight, rstd cast first.
    pub const DEEPSEEK_V4_UNWEIGHTED: NormSpec = NormSpec { eps: 1e-6, offset: 0.0, cast: Cast::RstdToInput };
    /// `Llama4TextRMSNorm` (Maverick): `w`, eps 1e-5, cast before the weight.
    pub const LLAMA4: NormSpec = NormSpec { eps: 1e-5, offset: 0.0, cast: Cast::BeforeWeight };
    /// Huginn `RMSNorm` (`RMSNorm_llama`): `w`, eps 1e-6, cast before the weight.
    pub const HUGINN: NormSpec = NormSpec { eps: 1e-6, offset: 0.0, cast: Cast::BeforeWeight };
    /// `NemotronHRMSNorm`: `w`, eps 1e-5 (`layer_norm_epsilon`), cast at the end.
    pub const NEMOTRON_H: NormSpec = NormSpec { eps: 1e-5, offset: 0.0, cast: Cast::AfterWeight };

    /// Preset by model key (`gemma4`, `qwen35`, `qwen4`, `deepseek_v4`,
    /// `deepseek_v4_unweighted`, `llama4`/`maverick`, `huginn`, `nemotron_h`).
    pub fn preset(model: &str) -> Option<NormSpec> {
        Some(match model {
            "gemma4" | "gemma" => Self::GEMMA4,
            "qwen35" => Self::QWEN35,
            "qwen4" => Self::QWEN4,
            "deepseek_v4" | "deepseek" => Self::DEEPSEEK_V4,
            "deepseek_v4_unweighted" => Self::DEEPSEEK_V4_UNWEIGHTED,
            "llama4" | "maverick" => Self::LLAMA4,
            "huginn" => Self::HUGINN,
            "nemotron_h" | "nemotron" => Self::NEMOTRON_H,
            _ => return None,
        })
    }

    /// Kernel cast code for input dtype `x`.
    fn code(&self, x: DType) -> i32 {
        match self.cast {
            Cast::AfterWeight => 0,
            Cast::BeforeWeight => 1,
            Cast::RstdToInput if x == DType::BF16 => 2,
            Cast::RstdToInput => 0,
        }
    }
}

/// `rows` rows of `heads` groups of `group` elements (plain RMSNorm: `heads = 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Groups {
    pub rows: usize,
    pub heads: usize,
    pub group: usize,
}

impl Groups {
    pub fn plain(rows: usize, d: usize) -> Groups {
        Groups { rows, heads: 1, group: d }
    }
    pub fn count(&self) -> usize {
        self.rows * self.heads
    }
}

/// A view of a tensor: element `(t, h, i)` is at `offset + t*row_stride + h*head_stride + i`.
#[derive(Clone, Copy, Debug)]
pub struct Strided<'a> {
    pub t: &'a Tensor,
    pub offset: usize,
    pub row_stride: usize,
    pub head_stride: usize,
}

impl<'a> Strided<'a> {
    /// Contiguous `[rows, heads*group]`.
    pub fn dense(t: &'a Tensor, g: Groups) -> Strided<'a> {
        Strided { t, offset: 0, row_stride: g.heads * g.group, head_stride: g.group }
    }
    fn ptr(&self) -> u64 {
        self.t.ptr() + (self.offset * self.t.dtype().size()) as u64
    }
    fn validate(&self, g: Groups, what: &str) {
        assert!(
            self.offset.is_multiple_of(4) && self.row_stride.is_multiple_of(4) && self.head_stride.is_multiple_of(4),
            "{what}: offset and strides must be multiples of 4 elements"
        );
        let last = self.offset + (g.rows - 1) * self.row_stride + (g.heads - 1) * self.head_stride + g.group;
        assert!(last <= self.t.numel(), "{what}: view {self:?} with {g:?} exceeds {} elements", self.t.numel());
    }
    fn is_dense(&self, g: Groups) -> bool {
        self.offset == 0 && self.row_stride == g.heads * g.group && self.head_stride == g.group
    }
}

/// The norm weight, if any.
#[derive(Clone, Copy, Debug)]
pub enum Weight<'a> {
    None,
    /// `[group]`, shared by every head (QK-norm, plain RMSNorm).
    Shared(&'a Tensor),
    /// `[heads*group]` (Qwen4 `hc_norm`: rstd per group, weight over the full row).
    Full(&'a Tensor),
}

impl<'a> Weight<'a> {
    fn tensor(&self) -> Option<&'a Tensor> {
        match *self {
            Weight::None => None,
            Weight::Shared(t) | Weight::Full(t) => Some(t),
        }
    }
    fn full(&self) -> bool {
        matches!(self, Weight::Full(_))
    }
    fn len(&self, g: Groups) -> usize {
        match self {
            Weight::None => 0,
            Weight::Shared(_) => g.group,
            Weight::Full(_) => g.heads * g.group,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Warp,
    Block,
    Big,
}

/// Largest group of the warp kernel and of the register-cached block kernel.
pub const WARP_MAX_G: usize = 512;
pub const BLOCK_MAX_G: usize = 8192;
const NX_WARPS: usize = 8;
/// Row groups of the dw column-sum kernel (`NX_CS_ROWS`).
const NX_CS_ROWS: u32 = 16;

/// Kernel for a group size, and its chunks per thread `v` (1, 2 or 4 four-element chunks:
/// the fewest that cover the group with 32 lanes or <= 512 threads).
fn kind(group: usize) -> (Kind, usize) {
    let chunks = group / 4;
    let v = |n: usize| match n {
        0 | 1 => 1,
        2 => 2,
        _ => 4,
    };
    if group <= WARP_MAX_G {
        (Kind::Warp, v(chunks.div_ceil(32)))
    } else if group <= BLOCK_MAX_G {
        (Kind::Block, v(chunks.div_ceil(512)))
    } else {
        (Kind::Big, 0)
    }
}

fn vi(v: usize) -> usize {
    match v {
        1 => 0,
        2 => 1,
        _ => 2,
    }
}

/// Threads of the block kernel: `v` chunks each.
fn block_threads(group: usize, v: usize) -> u32 {
    (group / 4).div_ceil(v).div_ceil(32).saturating_mul(32).clamp(64, 512) as u32
}

/// Forward block-kernel shape `(v, threads)`. Measured on H200 (Nest a0f1e4cc vs eaec5812):
/// the forward is fastest with ~2 chunks per thread and few registers, so `v = 2` up to
/// G = 4096 and `v = 4` with 512 threads (~2.5 chunks used) above; the backward keeps the
/// fewest chunks per thread ([`kind`], [`block_threads`]).
fn fwd_block(group: usize) -> (usize, u32) {
    let chunks = group / 4;
    if chunks <= 1024 { (2, block_threads(group, 2)) } else { (4, 512) }
}

fn di(t: DType) -> usize {
    match t {
        DType::F32 => 0,
        DType::BF16 => 1,
        t => panic!("rmsnorm_ex: unsupported dtype {t}"),
    }
}

macro_rules! names2 {
    ($p:literal) => {
        [[concat!($p, "f32_f32"), concat!($p, "f32_bf16")], [concat!($p, "bf16_f32"), concat!($p, "bf16_bf16")]]
    };
}
/// `[warp|block][v 1,2,4][x][y]`.
const FWD: [[[[&str; 2]; 2]; 3]; 2] = [
    [names2!("nx_fwd_warp_v1_"), names2!("nx_fwd_warp_v2_"), names2!("nx_fwd_warp_v4_")],
    [names2!("nx_fwd_block_v1_"), names2!("nx_fwd_block_v2_"), names2!("nx_fwd_block_v4_")],
];
const FWD_BIG: [[&str; 2]; 2] = names2!("nx_fwd_big_");
/// `[warp|block][v 1,2,4][x][dy][dx]`.
const BWD: [[[[[&str; 2]; 2]; 2]; 3]; 2] = [
    [
        [names2!("nx_bwd_warp_v1_f32_"), names2!("nx_bwd_warp_v1_bf16_")],
        [names2!("nx_bwd_warp_v2_f32_"), names2!("nx_bwd_warp_v2_bf16_")],
        [names2!("nx_bwd_warp_v4_f32_"), names2!("nx_bwd_warp_v4_bf16_")],
    ],
    [
        [names2!("nx_bwd_block_v1_f32_"), names2!("nx_bwd_block_v1_bf16_")],
        [names2!("nx_bwd_block_v2_f32_"), names2!("nx_bwd_block_v2_bf16_")],
        [names2!("nx_bwd_block_v4_f32_"), names2!("nx_bwd_block_v4_bf16_")],
    ],
];
const BWD_BIG: [[[&str; 2]; 2]; 2] = [names2!("nx_bwd_big_f32_"), names2!("nx_bwd_big_bf16_")];

/// General forward. `residual = Some((r, h_out))` first computes `h_out = x + r` (dense
/// layouts, F32 `x`/`h_out`, `r` in the dtype of `y`) and normalizes that; `h_out` may be `x`.
#[allow(clippy::too_many_arguments)]
pub fn forward_general(
    gpu: &Gpu,
    g: Groups,
    spec: &NormSpec,
    x: Strided,
    w: Weight,
    y: Strided,
    rstd: &Tensor,
    residual: Option<(&Tensor, &Tensor)>,
) -> Result<()> {
    assert!(g.group.is_multiple_of(4) && g.group > 0 && g.rows > 0 && g.heads > 0, "rmsnorm_ex: {g:?}");
    x.validate(g, "x");
    y.validate(g, "y");
    assert_eq!(rstd.numel(), g.count(), "rstd");
    assert_eq!(rstd.dtype(), DType::F32);
    if let Some(wt) = w.tensor() {
        assert_eq!(wt.dtype(), DType::F32, "weight is F32");
        assert_eq!(wt.numel(), w.len(g), "weight length");
    }
    let (r_ptr, h_ptr) = match residual {
        Some((r, h_out)) => {
            assert!(x.is_dense(g), "fused residual needs a dense x");
            assert_eq!(x.t.dtype(), DType::F32);
            assert_eq!(h_out.dtype(), DType::F32);
            assert_eq!(r.dtype(), y.t.dtype(), "residual r has the dtype of y");
            assert_eq!(r.numel(), g.count() * g.group);
            assert_eq!(h_out.numel(), g.count() * g.group);
            (r.ptr(), h_out.ptr())
        }
        None => (0, 0),
    };
    let (k, mut v) = kind(g.group);
    let mut block = 0u32;
    if k == Kind::Block {
        (v, block) = fwd_block(g.group);
    }
    let (xi, yi) = (di(x.t.dtype()), di(y.t.dtype()));
    let name = match k {
        Kind::Big => FWD_BIG[xi][yi],
        _ => FWD[(k == Kind::Block) as usize][vi(v)][xi][yi],
    };
    let f = gpu.function(&MODULE_EX, name)?;
    let groups = g.count();
    let (blocks, threads) = match k {
        Kind::Warp => (groups.div_ceil(NX_WARPS), (32 * NX_WARPS) as u32),
        Kind::Block => (groups, block),
        Kind::Big => (groups, 1024),
    };
    gpu.launch(
        &f,
        (blocks as u32, 1, 1),
        (threads, 1, 1),
        0,
        &Args::new()
            .raw_ptr(x.ptr())
            .i64(x.row_stride as i64)
            .i64(x.head_stride as i64)
            .raw_ptr(r_ptr)
            .raw_ptr(h_ptr)
            .ptr_opt(w.tensor())
            .i32(w.full() as i32)
            .f32(spec.offset)
            .raw_ptr(y.ptr())
            .i64(y.row_stride as i64)
            .i64(y.head_stride as i64)
            .ptr(rstd)
            .i64(groups as i64)
            .i32(g.heads as i32)
            .i32(g.group as i32)
            .f32(spec.eps)
            .i32(spec.code(x.t.dtype())),
    )
}

/// General backward: `dx` (+)= ∂L/∂x through the norm, `dw` (+)= ∂L/∂w (F32, length of `w`;
/// `None` skips the weight gradient).
#[allow(clippy::too_many_arguments)]
pub fn backward_general(
    gpu: &Gpu,
    g: Groups,
    spec: &NormSpec,
    dy: Strided,
    x: Strided,
    w: Weight,
    rstd: &Tensor,
    dx: Strided,
    accumulate_dx: bool,
    dw: Option<&Tensor>,
    accumulate_dw: bool,
) -> Result<()> {
    assert!(g.group.is_multiple_of(4) && g.group > 0 && g.rows > 0 && g.heads > 0, "rmsnorm_ex: {g:?}");
    dy.validate(g, "dy");
    x.validate(g, "x");
    dx.validate(g, "dx");
    assert_eq!(rstd.numel(), g.count());
    if let Some(d) = dw {
        let wt = w.tensor().expect("dw without a weight");
        assert_eq!(d.dtype(), DType::F32);
        assert_eq!(d.numel(), wt.numel());
    }
    let full = w.full() && g.heads > 1;
    let count = if full { g.rows } else { g.count() };
    let sms = gpu.info().multiprocessors.max(1) as usize;
    let (k, v) = kind(g.group);
    let (blocks, threads) = match k {
        // Resident blocks: the 1–2-chunk variants use <= ~60 registers, so an SM holds up to
        // 2048 of their threads; the 4-chunk ones (~96 registers) about 640. More blocks than
        // fit only lengthen the dw partial buffer. (Nest 5316a0c5: with 1024 threads/SM the
        // BF16 backward was latency-bound, same time as the F32 one with 1.7x the bytes.)
        Kind::Warp => {
            let per_sm = if v <= 2 { 8 } else { 4 };
            (count.div_ceil(NX_WARPS).clamp(1, sms * per_sm), (32 * NX_WARPS) as u32)
        }
        Kind::Block => {
            let t = block_threads(g.group, v);
            let threads_per_sm = if v == 1 { 2048 } else { 1024 };
            (count.clamp(1, sms * (threads_per_sm / t as usize).max(1)), t)
        }
        Kind::Big => (count.clamp(1, sms * 2), 1024),
    };
    let p = w.len(g);
    let partial = match dw {
        Some(_) => Some(gpu.empty(&[blocks, p], DType::F32)?),
        None => None,
    };
    let (xi, yi, di_) = (di(x.t.dtype()), di(dy.t.dtype()), di(dx.t.dtype()));
    let name = match k {
        Kind::Big => BWD_BIG[xi][yi][di_],
        _ => BWD[(k == Kind::Block) as usize][vi(v)][xi][yi][di_],
    };
    let f = gpu.function(&MODULE_EX, name)?;
    gpu.launch(
        &f,
        (blocks as u32, if full { g.heads as u32 } else { 1 }, 1),
        (threads, 1, 1),
        0,
        &Args::new()
            .raw_ptr(dy.ptr())
            .i64(dy.row_stride as i64)
            .i64(dy.head_stride as i64)
            .raw_ptr(x.ptr())
            .i64(x.row_stride as i64)
            .i64(x.head_stride as i64)
            .ptr_opt(w.tensor())
            .i32(w.full() as i32)
            .f32(spec.offset)
            .ptr(rstd)
            .raw_ptr(dx.ptr())
            .i64(dx.row_stride as i64)
            .i64(dx.head_stride as i64)
            .i32(accumulate_dx as i32)
            .ptr_opt(partial.as_ref())
            .i32(g.rows as i32)
            .i32(g.heads as i32)
            .i32(g.group as i32)
            .i32(spec.code(x.t.dtype())),
    )?;
    if let (Some(d), Some(part)) = (dw, partial.as_ref()) {
        let f = gpu.function(&MODULE_EX, "nx_colsum")?;
        gpu.launch(
            &f,
            (p.div_ceil(32) as u32, 1, 1),
            (32, NX_CS_ROWS, 1),
            0,
            &Args::new().ptr(part).ptr(d).i32(blocks as i32).i32(p as i32).i32(accumulate_dw as i32),
        )?;
    }
    Ok(())
}

/// RMSNorm over the last dimension with model options: `x` `[rows, D]` F32 or BF16, `w`
/// `[D]` F32 or none, `y` `[rows, D]` F32 or BF16, `rstd` `[rows]`.
pub fn forward_ex(gpu: &Gpu, x: &Tensor, w: Option<&Tensor>, spec: &NormSpec, y: &Tensor, rstd: &Tensor) -> Result<()> {
    let g = Groups::plain(x.rows(), x.dim(-1));
    let wt = w.map_or(Weight::None, Weight::Shared);
    forward_general(gpu, g, spec, Strided::dense(x, g), wt, Strided::dense(y, g), rstd, None)
}

/// Fused `h_out = h + r; y = rmsnorm(h_out)` with model options (`h`, `h_out` F32, may alias;
/// `r` in the dtype of `y`). Bit-identical to `elementwise/residual_add` + [`forward_ex`].
#[allow(clippy::too_many_arguments)]
pub fn add_forward_ex(
    gpu: &Gpu,
    h: &Tensor,
    r: &Tensor,
    h_out: &Tensor,
    w: Option<&Tensor>,
    spec: &NormSpec,
    y: &Tensor,
    rstd: &Tensor,
) -> Result<()> {
    let g = Groups::plain(h.rows(), h.dim(-1));
    let wt = w.map_or(Weight::None, Weight::Shared);
    forward_general(gpu, g, spec, Strided::dense(h, g), wt, Strided::dense(y, g), rstd, Some((r, h_out)))
}

/// Backward of [`forward_ex`] / [`add_forward_ex`] (`x` is the normalized input, `h_out` for
/// the fused form): `dx` F32 or BF16 `[rows, D]`, `dw` F32 `[D]`.
#[allow(clippy::too_many_arguments)]
pub fn backward_ex(
    gpu: &Gpu,
    dy: &Tensor,
    x: &Tensor,
    w: Option<&Tensor>,
    spec: &NormSpec,
    rstd: &Tensor,
    dx: &Tensor,
    accumulate_dx: bool,
    dw: Option<&Tensor>,
    accumulate_dw: bool,
) -> Result<()> {
    let g = Groups::plain(x.rows(), x.dim(-1));
    let wt = w.map_or(Weight::None, Weight::Shared);
    backward_general(
        gpu,
        g,
        spec,
        Strided::dense(dy, g),
        Strided::dense(x, g),
        wt,
        rstd,
        Strided::dense(dx, g),
        accumulate_dx,
        dw,
        accumulate_dw,
    )
}

// ------------------------------------------------------------------------- CPU reference

fn rnd(v: f64, bf16: bool) -> f32 {
    if bf16 { round_bf16(v as f32) } else { v as f32 }
}

/// CPU reference (f64 math, the kernel's roundings): `(y, rstd)` for dense `x`
/// `[rows, heads*group]` holding values of `x_dtype`; `y` rounded to BF16 when `y_bf16`.
pub fn cpu_forward_general(
    x: &[f32],
    w: Option<&[f32]>,
    w_full: bool,
    g: Groups,
    spec: &NormSpec,
    x_bf16: bool,
    y_bf16: bool,
) -> (Vec<f32>, Vec<f32>) {
    cpu_forward_hint(x, w, w_full, g, spec, x_bf16, y_bf16, None)
}

/// [`cpu_forward_general`] where the BF16 roundings that depend on rstd (`x̂` of
/// `BeforeWeight`, rstd of `RstdToInput`) use the given FP32 rstd (the kernel's, verified
/// separately to 2e-6) with FP32 products like the kernel. Otherwise an f64-vs-f32 difference
/// of one FP32 ulp can flip a BF16 rounding and look like a 2^-8 error.
#[allow(clippy::too_many_arguments)]
pub fn cpu_forward_hint(
    x: &[f32],
    w: Option<&[f32]>,
    w_full: bool,
    g: Groups,
    spec: &NormSpec,
    x_bf16: bool,
    y_bf16: bool,
    hint: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    let mut y = vec![0f32; x.len()];
    let mut rstd = Vec::with_capacity(g.count());
    for gi in 0..g.count() {
        let h = gi % g.heads;
        let xs = &x[gi * g.group..(gi + 1) * g.group];
        let ms = xs.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / g.group as f64;
        let r = 1.0 / (ms + spec.eps as f64).sqrt();
        rstd.push(r as f32);
        let r32 = hint.map(|h| h[gi]);
        let rs = if spec.cast == Cast::RstdToInput && x_bf16 { round_bf16(r32.unwrap_or(r as f32)) as f64 } else { r };
        for i in 0..g.group {
            let weff = w.map_or(1.0, |w| spec.offset as f64 + w[if w_full { h * g.group + i } else { i }] as f64);
            let mut xh = xs[i] as f64 * rs;
            if spec.cast == Cast::BeforeWeight {
                xh = round_bf16(r32.map_or(xh as f32, |r| xs[i] * r)) as f64;
            }
            y[gi * g.group + i] = rnd(xh * weff, y_bf16);
        }
    }
    (y, rstd)
}

/// CPU reference backward: `(dx, dw)` (f64 math), `dw` when `w` is given. `bf16_xhat`: the
/// `dw` of `BeforeWeight` uses the BF16-rounded x̂ as the kernel (and HF BF16) does; `false`
/// gives the FP32-model gradient.
#[allow(clippy::too_many_arguments)]
pub fn cpu_backward_general(
    dy: &[f32],
    x: &[f32],
    w: Option<&[f32]>,
    w_full: bool,
    g: Groups,
    spec: &NormSpec,
    x_bf16: bool,
    bf16_xhat: bool,
) -> (Vec<f32>, Option<Vec<f32>>) {
    cpu_backward_hint(dy, x, w, w_full, g, spec, x_bf16, bf16_xhat, None)
}

/// [`cpu_backward_general`] with the kernel's rstd for the rstd-dependent roundings (see
/// [`cpu_forward_hint`]).
#[allow(clippy::too_many_arguments)]
pub fn cpu_backward_hint(
    dy: &[f32],
    x: &[f32],
    w: Option<&[f32]>,
    w_full: bool,
    g: Groups,
    spec: &NormSpec,
    x_bf16: bool,
    bf16_xhat: bool,
    hint: Option<&[f32]>,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let p = w.map_or(0, |w| w.len());
    let mut dx = vec![0f32; x.len()];
    let mut dw = vec![0f64; p];
    for gi in 0..g.count() {
        let h = gi % g.heads;
        let o = gi * g.group;
        let xs = &x[o..o + g.group];
        let ds = &dy[o..o + g.group];
        let ms = xs.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / g.group as f64;
        let r = 1.0 / (ms + spec.eps as f64).sqrt();
        let r32 = hint.map(|h| h[gi]);
        let rs = if spec.cast == Cast::RstdToInput && x_bf16 { round_bf16(r32.unwrap_or(r as f32)) as f64 } else { r };
        let col = |i: usize| if w_full { h * g.group + i } else { i };
        let weff = |i: usize| w.map_or(1.0, |w| spec.offset as f64 + w[col(i)] as f64);
        let dot = (0..g.group).map(|i| ds[i] as f64 * weff(i) * xs[i] as f64 * r).sum::<f64>() / g.group as f64;
        for i in 0..g.group {
            let xh = xs[i] as f64 * r;
            dx[o + i] = (r * (ds[i] as f64 * weff(i) - xh * dot)) as f32;
            if p > 0 {
                let mut xq = xs[i] as f64 * rs;
                if spec.cast == Cast::BeforeWeight && bf16_xhat {
                    xq = round_bf16(r32.map_or(xq as f32, |r| xs[i] * r)) as f64;
                }
                dw[col(i)] += ds[i] as f64 * xq;
            }
        }
    }
    (dx, (p > 0).then(|| dw.into_iter().map(|v| v as f32).collect()))
}

/// Values as a tensor of `dtype` would hold them.
pub fn quantize(v: &[f32], dtype: DType) -> Vec<f32> {
    match dtype {
        DType::BF16 => v.iter().map(|&a| round_bf16(a)).collect(),
        _ => v.to_vec(),
    }
}

/// BF16 output tolerance: one BF16 rounding of the result plus FP32 math (≤ 2^-8 relative,
/// doubled for the extra rounding of `BeforeWeight`), F32: a few ulps of the f64 result.
pub fn y_tol(y: DType) -> (f64, f64) {
    if y == DType::BF16 { (1e-6, 8e-3) } else { (1e-6, 4e-6) }
}

/// `dx` tolerance: FP32 math with a `mean_j(g·x̂)` reduction of G terms (error ≲ G·2^-24
/// relative to the terms, ~|r·g| ≈ 1), or one BF16 rounding of the result.
pub fn dx_tol(dx: DType) -> (f64, f64) {
    if dx == DType::BF16 { (2e-5, 8e-3) } else { (2e-5, 1e-4) }
}

/// `dw` tolerance for a sum of `n` terms of magnitude ≲ 2 in FP32 (sequential partials):
/// worst case ≈ n·2^-24·2, so atol = 2e-7·n (`n` ≤ ~10^4 in the checks), rtol 1e-4.
pub fn dw_tol(n: usize) -> (f64, f64) {
    (2e-7 * n as f64 + 1e-6, 1e-4)
}

// ------------------------------------------------------------------------- checks

/// One RMSNorm check case.
struct Case {
    label: &'static str,
    spec: NormSpec,
    g: Groups,
    weight: u8, // 0 none, 1 shared, 2 full
    x: DType,
    y: DType,
    dy: DType,
    dx: DType,
}

fn run_case(gpu: &Gpu, c: &Case, seed: u64) -> Result<CheckReport> {
    let g = c.g;
    let n = g.count() * g.group;
    let p = match c.weight {
        0 => 0,
        1 => g.group,
        _ => g.heads * g.group,
    };
    let x = quantize(&rand_vec(n, seed, 2.0), c.x);
    let dy = quantize(&rand_vec(n, seed + 1, 1.0), c.dy);
    let wv: Vec<f32> = rand_vec(p, seed + 2, 1.0)
        .iter()
        .map(|v| if c.spec.offset != 0.0 { 0.5 * v } else { 1.0 + 0.5 * v })
        .collect();
    let w = (p > 0).then_some(wv.as_slice());
    let xb = c.x == DType::BF16;

    let gx = gpu.upload(&x, &[g.rows, g.heads * g.group], c.x)?;
    let gw = if p > 0 { Some(gpu.upload_f32(&wv, &[p])?) } else { None };
    let wt = match (c.weight, gw.as_ref()) {
        (1, Some(t)) => Weight::Shared(t),
        (2, Some(t)) => Weight::Full(t),
        _ => Weight::None,
    };
    let gy = gpu.empty(&[g.rows, g.heads * g.group], c.y)?;
    let grstd = gpu.empty(&[g.count()], DType::F32)?;
    forward_general(gpu, g, &c.spec, Strided::dense(&gx, g), wt, Strided::dense(&gy, g), &grstd, None)?;
    let hint = gpu.to_vec_f32(&grstd)?;
    let (y_ref, rstd_ref) = cpu_forward_hint(&x, w, c.weight == 2, g, &c.spec, xb, c.y == DType::BF16, Some(&hint));
    let (dx_ref, dw_ref) = cpu_backward_hint(&dy, &x, w, c.weight == 2, g, &c.spec, xb, true, Some(&hint));
    let gdy = gpu.upload(&dy, &[g.rows, g.heads * g.group], c.dy)?;
    // Accumulate into a non-zero dx and dw to test the gradient-accumulation paths.
    let base = quantize(&rand_vec(n, seed + 3, 0.5), c.dx);
    let gdx = gpu.upload(&base, &[g.rows, g.heads * g.group], c.dx)?;
    let wbase = rand_vec(p, seed + 4, 0.5);
    let gdw = if p > 0 { Some(gpu.upload_f32(&wbase, &[p])?) } else { None };
    backward_general(
        gpu,
        g,
        &c.spec,
        Strided::dense(&gdy, g),
        Strided::dense(&gx, g),
        wt,
        &grstd,
        Strided::dense(&gdx, g),
        true,
        gdw.as_ref(),
        true,
    )?;
    let mut r = CheckReport::new(format!(
        "{} rows={} heads={} G={} x={} y={} dy={} dx={} offset={} eps={} {:?}",
        c.label, g.rows, g.heads, g.group, c.x, c.y, c.dy, c.dx, c.spec.offset, c.spec.eps, c.spec.cast
    ));
    let (a, rt) = y_tol(c.y);
    r.compare("y", &gpu.to_vec_f32(&gy)?, &y_ref, a, rt);
    r.compare("rstd", &gpu.to_vec_f32(&grstd)?, &rstd_ref, 0.0, 2e-6);
    let dx_want: Vec<f32> = dx_ref.iter().zip(&base).map(|(a, b)| a + b).collect();
    let (a, rt) = dx_tol(c.dx);
    r.compare("dx(+=)", &gpu.to_vec_f32(&gdx)?, &dx_want, a, rt);
    if let (Some(gdw), Some(dw_ref)) = (gdw.as_ref(), dw_ref) {
        let want: Vec<f32> = dw_ref.iter().zip(&wbase).map(|(a, b)| a + b).collect();
        let terms = if c.weight == 2 { g.rows } else { g.count() };
        let (a, rt) = dw_tol(terms);
        r.compare("dw(+=)", &gpu.to_vec_f32(gdw)?, &want, a, rt);
    }
    Ok(r)
}

const F: DType = DType::F32;
const B: DType = DType::BF16;

fn c004_cases() -> Vec<Case> {
    let pl = |rows, d| Groups::plain(rows, d);
    let case = |label, spec, g, weight, x, y, dx| Case { label, spec, g, weight, x, y, dy: y, dx };
    vec![
        // gemma (D 1536): pre-norms on the F32 stream, post-norms on BF16 branch outputs, PLE norm (256).
        case("gemma pre-norm", NormSpec::GEMMA4, pl(300, 1536), 1, F, B, F),
        case("gemma post-norm", NormSpec::GEMMA4, pl(300, 1536), 1, B, B, B),
        case("gemma ple-norm", NormSpec::GEMMA4, pl(300, 256), 1, B, B, B),
        case("gemma final norm F32 out", NormSpec::GEMMA4, pl(130, 1536), 1, F, F, F),
        // qwen35 (D 2048, zero-centered).
        case("qwen35 norm", NormSpec::QWEN35, pl(300, 2048), 1, F, B, F),
        // qwen4 (D 2048, zero-centered) and hc_norm over R = 4 streams (group 2048, full weight).
        case("qwen4 norm", NormSpec::QWEN4, pl(300, 2048), 1, F, B, F),
        case("qwen4 hc_norm R=4", NormSpec::QWEN4, Groups { rows: 150, heads: 4, group: 2048 }, 2, F, F, F),
        // deepseek (D 5120, q_a 1280, kv 512, mHC input norm over 4x5120 without weight).
        case("deepseek norm", NormSpec::DEEPSEEK_V4, pl(300, 5120), 1, F, B, F),
        case("deepseek q_a_norm", NormSpec::DEEPSEEK_V4, pl(300, 1280), 1, B, B, B),
        case("deepseek kv_norm", NormSpec::DEEPSEEK_V4, pl(300, 512), 1, B, B, B),
        case("deepseek mHC input norm", NormSpec::DEEPSEEK_V4_UNWEIGHTED, pl(40, 20480), 0, F, F, F),
        // maverick (D 5120, eps 1e-5, cast before weight).
        case("maverick norm", NormSpec::LLAMA4, pl(300, 5120), 1, F, B, F),
        case("maverick norm BF16 in", NormSpec::LLAMA4, pl(130, 5120), 1, B, B, B),
        // huginn (D 5280, cast before weight; sandwich norm_2/norm_4 outputs become the F32 stream).
        case("huginn norm", NormSpec::HUGINN, pl(300, 5280), 1, F, B, F),
        case("huginn sandwich F32 out", NormSpec::HUGINN, pl(130, 5280), 1, F, F, F),
        // nemotron (D 4096), not a C004 host but a native width of the replay.
        case("nemotron norm", NormSpec::NEMOTRON_H, pl(300, 4096), 1, F, B, F),
        // dx F32 accumulate from BF16 input; T=128 probe width.
        case("qwen35 norm BF16 in, F32 dx", NormSpec::QWEN35, pl(128, 2048), 1, B, B, F),
    ]
}

/// Fused residual add vs `elementwise/residual_add` + `forward_ex`: bit-identical.
fn check_fused(gpu: &Gpu, label: &str, spec: NormSpec, rows: usize, d: usize, yd: DType) -> Result<CheckReport> {
    use crate::ops::elementwise::residual_add;
    let h = rand_vec(rows * d, 91, 1.5);
    let rv = quantize(&rand_vec(rows * d, 92, 1.0), yd);
    let wv: Vec<f32> =
        rand_vec(d, 93, 1.0).iter().map(|v| if spec.offset != 0.0 { 0.5 * v } else { 1.0 + 0.5 * v }).collect();
    let gw = gpu.upload_f32(&wv, &[d])?;
    let gr = gpu.upload(&rv, &[rows, d], yd)?;
    let h1 = gpu.upload_f32(&h, &[rows, d])?;
    let (y1, s1) = (gpu.empty(&[rows, d], yd)?, gpu.empty(&[rows], F)?);
    add_forward_ex(gpu, &h1, &gr, &h1, Some(&gw), &spec, &y1, &s1)?;
    let h2 = gpu.upload_f32(&h, &[rows, d])?;
    residual_add::forward(gpu, &h2, &gr)?;
    let (y2, s2) = (gpu.empty(&[rows, d], yd)?, gpu.empty(&[rows], F)?);
    forward_ex(gpu, &h2, Some(&gw), &spec, &y2, &s2)?;
    let mut r = CheckReport::new(format!("fused add {label} rows={rows} D={d} y={yd} (bit-exact vs unfused)"));
    r.compare("h_out", &gpu.to_vec_f32(&h1)?, &gpu.to_vec_f32(&h2)?, 0.0, 0.0);
    r.compare("y", &gpu.to_vec_f32(&y1)?, &gpu.to_vec_f32(&y2)?, 0.0, 0.0);
    r.compare("rstd", &gpu.to_vec_f32(&s1)?, &gpu.to_vec_f32(&s2)?, 0.0, 0.0);
    Ok(r)
}

/// Finite differences of `L = Σ dy·y` in the weight, through the GPU forward (F32 output).
/// `y` is linear in `w`, so a large step is exact up to FP32 rounding of `y`.
fn check_fd_dw(gpu: &Gpu, label: &str, spec: NormSpec, g: Groups, w_full: bool) -> Result<CheckReport> {
    let n = g.count() * g.group;
    let p = if w_full { g.heads * g.group } else { g.group };
    let x = quantize(&rand_vec(n, 71, 2.0), B);
    let dy = rand_vec(n, 72, 1.0);
    let wv: Vec<f32> = rand_vec(p, 73, 1.0).iter().map(|v| if spec.offset != 0.0 { 0.5 * v } else { 1.0 + v * 0.5 }).collect();
    let gx = gpu.upload(&x, &[g.rows, g.heads * g.group], B)?;
    let gdy = gpu.upload_f32(&dy, &[g.rows, g.heads * g.group])?;
    let gy = gpu.empty(&[g.rows, g.heads * g.group], F)?;
    let grstd = gpu.empty(&[g.count()], F)?;
    let mk = |t| if w_full { Weight::Full(t) } else { Weight::Shared(t) };
    let gw = gpu.upload_f32(&wv, &[p])?;
    forward_general(gpu, g, &spec, Strided::dense(&gx, g), mk(&gw), Strided::dense(&gy, g), &grstd, None)?;
    let gdx = gpu.empty(&[g.rows, g.heads * g.group], F)?;
    let gdw = gpu.empty(&[p], F)?;
    backward_general(
        gpu,
        g,
        &spec,
        Strided::dense(&gdy, g),
        Strided::dense(&gx, g),
        mk(&gw),
        &grstd,
        Strided::dense(&gdx, g),
        false,
        Some(&gdw),
        false,
    )?;
    let dw = gpu.to_vec_f32(&gdw)?;
    let step = 0.25f32;
    let cols: Vec<usize> = [0, 1, p / 3, p / 2 + 1, p - 1].to_vec();
    let mut fd = Vec::new();
    let mut got = Vec::new();
    for &j in &cols {
        let mut l = [0f64; 2];
        for (s, sign) in [1f32, -1f32].iter().enumerate() {
            let mut wp = wv.clone();
            wp[j] += sign * step;
            gpu.write_f32(&gw, &wp)?;
            forward_general(gpu, g, &spec, Strided::dense(&gx, g), mk(&gw), Strided::dense(&gy, g), &grstd, None)?;
            let y = gpu.to_vec_f32(&gy)?;
            // Only column j changes; sum dy·y over the elements that use weight column j.
            for gi in 0..g.count() {
                let h = gi % g.heads;
                let i = if w_full {
                    if j / g.group != h {
                        continue;
                    }
                    j % g.group
                } else {
                    j
                };
                let e = gi * g.group + i;
                l[s] += dy[e] as f64 * y[e] as f64;
            }
        }
        fd.push(((l[0] - l[1]) / (2.0 * step as f64)) as f32);
        got.push(dw[j]);
    }
    gpu.write_f32(&gw, &wv)?;
    let mut r = CheckReport::new(format!("finite-difference dw {label} {g:?} cols {cols:?}"));
    let terms = if w_full { g.rows } else { g.count() };
    let (a, rt) = dw_tol(terms);
    r.compare("dw vs FD", &got, &fd, a * 4.0, rt * 4.0);
    Ok(r)
}

/// GPU outputs vs the HF modules themselves (`testdata/hf_norm_golden.bin`).
pub fn check_hf_golden(gpu: &Gpu, filter: impl Fn(&super::golden::Case) -> bool) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    for c in super::golden::cases("norm").into_iter().filter(|c| filter(c)) {
        let spec = NormSpec::preset(c.get("model")).expect("preset");
        let g = Groups { rows: c.num("rows"), heads: c.num("heads"), group: c.num("group") };
        let (x, dy, w) = c.norm_inputs();
        let full = c.get("weight") == "wfull";
        let shape = [g.rows, g.heads * g.group];
        let gx = gpu.upload(&x, &shape, B)?;
        let gw = match &w {
            Some(w) => Some(gpu.upload_f32(w, &[w.len()])?),
            None => None,
        };
        let wt = match gw.as_ref() {
            Some(t) if full => Weight::Full(t),
            Some(t) => Weight::Shared(t),
            None => Weight::None,
        };
        let gy = gpu.empty(&shape, B)?;
        let grstd = gpu.empty(&[g.count()], F)?;
        forward_general(gpu, g, &spec, Strided::dense(&gx, g), wt, Strided::dense(&gy, g), &grstd, None)?;
        // FP32 path for the gradients (HF autograd ran in FP32).
        let gx32 = gpu.upload_f32(&x, &shape)?;
        let gdy = gpu.upload_f32(&dy, &shape)?;
        let gy32 = gpu.empty(&shape, F)?;
        forward_general(gpu, g, &spec, Strided::dense(&gx32, g), wt, Strided::dense(&gy32, g), &grstd, None)?;
        let gdx = gpu.empty(&shape, F)?;
        let gdw = match &w {
            Some(w) => Some(gpu.zeros(&[w.len()], F)?),
            None => None,
        };
        backward_general(
            gpu,
            g,
            &spec,
            Strided::dense(&gdy, g),
            Strided::dense(&gx32, g),
            wt,
            &grstd,
            Strided::dense(&gdx, g),
            false,
            gdw.as_ref(),
            false,
        )?;
        let y = gpu.to_vec_f32(&gy)?;
        let same = y.iter().zip(&c.y).filter(|(a, b)| a == b).count();
        let mut r = CheckReport::new(format!(
            "HF golden {} ({:?}) {g:?}: y BF16 bit-equal {same}/{}",
            c.get("name"),
            spec.cast,
            y.len()
        ));
        r.compare("y vs HF BF16", &y, &c.y, 1e-6, 8e-3);
        let pick = super::golden::pick;
        r.compare("dx vs HF FP32 autograd", &pick(&gpu.to_vec_f32(&gdx)?, &c.dx_idx()), &c.dx, 2e-5, 1e-4);
        if let (Some(gdw), Some(want)) = (gdw.as_ref(), c.dw.as_ref()) {
            let terms = if full { g.rows } else { g.count() };
            let (a, rt) = dw_tol(terms);
            let got = pick(&gpu.to_vec_f32(gdw)?, &c.dw_idx());
            if spec.cast == Cast::BeforeWeight {
                // The kernel's dw uses bf16(x̂) like HF BF16; HF FP32 autograd has no rounding, so
                // compare with the CPU reference and allow the BF16 x̂ error against HF FP32
                // (|Σ dy·(bf16(x̂)-x̂)| <= terms · 2^-9 · max|dy·x̂|).
                let hint = gpu.to_vec_f32(&grstd)?;
                let (_, cpu) = cpu_backward_hint(&dy, &x, w.as_deref(), full, g, &spec, false, true, Some(&hint));
                r.compare("dw vs CPU (bf16 x̂)", &got, &pick(&cpu.unwrap(), &c.dw_idx()), a, rt);
                r.compare("dw vs HF FP32 autograd", &got, want, terms as f64 * 2f64.powi(-9) * 4.0, 0.0);
            } else {
                r.compare("dw vs HF FP32 autograd", &got, want, a, rt);
            }
        }
        out.push(r);
    }
    Ok(out)
}

/// C004 checks: every host model's settings at its native widths, fused add, FD, HF golden.
pub fn check_ex(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    for (i, c) in c004_cases().iter().enumerate() {
        out.push(run_case(gpu, c, 1000 + 10 * i as u64)?);
    }
    out.push(check_fused(gpu, "gemma", NormSpec::GEMMA4, 130, 1536, B)?);
    out.push(check_fused(gpu, "qwen35", NormSpec::QWEN35, 130, 2048, B)?);
    out.push(check_fused(gpu, "huginn", NormSpec::HUGINN, 67, 5280, B)?);
    out.push(check_fused(gpu, "maverick F32 y", NormSpec::LLAMA4, 67, 5120, F)?);
    out.push(check_fd_dw(gpu, "qwen35", NormSpec::QWEN35, Groups::plain(64, 2048), false)?);
    out.push(check_fd_dw(gpu, "qwen4 hc_norm", NormSpec::QWEN4, Groups { rows: 16, heads: 4, group: 2048 }, true)?);
    out.extend(check_hf_golden(gpu, |c| c.num("heads") == 1 || c.get("weight") == "wfull")?);
    Ok(out)
}

// ------------------------------------------------------------------------- bench

/// Native sweep (no `--dims`): T ∈ {128, 2048, 8192} × D ∈ {1536, 2048, 4096, 5120, 5280},
/// F32 residual in → BF16 out, BF16 dy → F32 dx (+ F32 dw). With `T=..,D=..` one shape;
/// `X=bf16` for BF16 input, `CAST=1` for the cast-before-weight mode, `ADD=1` for the fused add.
pub fn bench_ex(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let shapes: Vec<(usize, usize)> = if args.dims.iter().any(|(k, _)| k == "T" || k == "D") {
        vec![(args.get("T", 8192), args.get("D", 4096))]
    } else {
        [128usize, 2048, 8192].iter().flat_map(|&t| [1536usize, 2048, 4096, 5120, 5280].map(|d| (t, d))).collect()
    };
    let xd = if args.get("X", 32) == 16 { B } else { F };
    let spec = if args.get("CAST", 0) == 1 { NormSpec::HUGINN } else { NormSpec::QWEN35 };
    let fused = args.get("ADD", 0) == 1;
    let yd = args.dtype;
    let mut out = Vec::new();
    for (t, d) in shapes {
        let n = t * d;
        let x = gpu.upload(&rand_vec(n, 1, 1.0), &[t, d], xd)?;
        let w = gpu.upload_f32(&rand_vec(d, 2, 0.5), &[d])?;
        let y = gpu.empty(&[t, d], yd)?;
        let r = gpu.upload(&rand_vec(n, 4, 1.0), &[t, d], yd)?;
        let rstd = gpu.empty(&[t], F)?;
        let dy = gpu.upload(&rand_vec(n, 3, 1.0), &[t, d], yd)?;
        let dx = gpu.empty(&[t, d], xd)?;
        let dw = gpu.zeros(&[d], F)?;
        let shape = format!("T={t} D={d} x={xd} y={yd} {:?}", spec.cast);
        let nf = n as f64;
        let fwd = if fused {
            time_iters(gpu, args.warmup, args.iters, || add_forward_ex(gpu, &x, &r, &x, Some(&w), &spec, &y, &rstd))?
        } else {
            time_iters(gpu, args.warmup, args.iters, || forward_ex(gpu, &x, Some(&w), &spec, &y, &rstd))?
        };
        let bwd = time_iters(gpu, args.warmup, args.iters, || {
            backward_ex(gpu, &dy, &x, Some(&w), &spec, &rstd, &dx, false, Some(&dw), true)
        })?;
        let fwd_bytes = if fused {
            nf * (2.0 * xd.size() as f64 + 2.0 * yd.size() as f64)
        } else {
            nf * (xd.size() + yd.size()) as f64
        };
        out.push(BenchReport {
            name: if fused { "ex fused add forward".into() } else { "ex forward".into() },
            shape: shape.clone(),
            samples_ms: fwd,
            flops: 0.0,
            bytes: fwd_bytes,
        });
        out.push(BenchReport {
            name: "ex backward (dx, dw)".into(),
            shape: shape.clone(),
            samples_ms: bwd,
            flops: 0.0,
            bytes: nf * (2.0 * xd.size() as f64 + yd.size() as f64),
        });
        if xd == F && !fused {
            // 00 kernel at the same shape, for comparison.
            let fwd = time_iters(gpu, args.warmup, args.iters, || super::forward_into(gpu, &x, &w, 1e-6, &y, &rstd))?;
            let dxf = gpu.empty(&[t, d], F)?;
            let bwd = time_iters(gpu, args.warmup, args.iters, || {
                super::backward(gpu, &dy, &x, &w, &rstd, &dxf, false, &dw, true)
            })?;
            out.push(BenchReport {
                name: "00 forward".into(),
                shape: shape.clone(),
                samples_ms: fwd,
                flops: 0.0,
                bytes: fwd_bytes,
            });
            out.push(BenchReport {
                name: "00 backward".into(),
                shape,
                samples_ms: bwd,
                flops: 0.0,
                bytes: nf * (8.0 + yd.size() as f64),
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loss(y: &[f32], dy: &[f32]) -> f64 {
        y.iter().zip(dy).map(|(a, b)| *a as f64 * *b as f64).sum()
    }

    /// The CPU reference backward matches finite differences of the CPU forward (F32 out) for
    /// offset 0/1, grouped heads with shared and full weights.
    #[test]
    fn cpu_backward_matches_finite_differences() {
        for (spec, g, full) in [
            (NormSpec::GEMMA4, Groups::plain(3, 8), false),
            (NormSpec::QWEN35, Groups { rows: 2, heads: 3, group: 8 }, false),
            (NormSpec::QWEN4, Groups { rows: 2, heads: 2, group: 8 }, true),
        ] {
            let n = g.count() * g.group;
            let p = if full { g.heads * g.group } else { g.group };
            let x = rand_vec(n, 11, 1.0);
            let w = rand_vec(p, 12, 1.0);
            let dy = rand_vec(n, 13, 1.0);
            let (dx, dw) = cpu_backward_general(&dy, &x, Some(&w), full, g, &spec, false, true);
            let dw = dw.unwrap();
            let f = |x: &[f32], w: &[f32]| loss(&cpu_forward_general(x, Some(w), full, g, &spec, false, false).0, &dy);
            let h = 1e-3f32;
            for i in 0..n {
                let (mut xp, mut xm) = (x.clone(), x.clone());
                xp[i] += h;
                xm[i] -= h;
                let fd = (f(&xp, &w) - f(&xm, &w)) / (2.0 * h as f64);
                assert!((fd - dx[i] as f64).abs() < 2e-3, "dx[{i}] {fd} vs {}", dx[i]);
            }
            for i in 0..p {
                let (mut wp, mut wm) = (w.clone(), w.clone());
                wp[i] += h;
                wm[i] -= h;
                let fd = (f(&x, &wp) - f(&x, &wm)) / (2.0 * h as f64);
                assert!((fd - dw[i] as f64).abs() < 2e-3, "dw[{i}] {fd} vs {}", dw[i]);
            }
        }
    }

    /// The CPU reference with each model's preset reproduces the HF modules (BF16 forward to
    /// the bit for nearly every element, FP32 gradients), and the cast order is identifiable:
    /// the other cast order disagrees with HF on many more elements.
    #[test]
    fn cpu_reference_matches_hf_modules() {
        let cases = super::super::golden::cases("norm");
        assert!(cases.len() >= 14);
        for c in &cases {
            let spec = NormSpec::preset(c.get("model")).unwrap();
            let g = Groups { rows: c.num("rows"), heads: c.num("heads"), group: c.num("group") };
            let full = c.get("weight") == "wfull";
            let (x, dy, w) = c.norm_inputs();
            let (y, _) = cpu_forward_general(&x, w.as_deref(), full, g, &spec, true, true);
            let diff = |a: &[f32]| a.iter().zip(&c.y).filter(|(p, q)| p != q).count();
            let bad = diff(&y);
            let ulp1 = y.iter().zip(&c.y).all(|(p, q)| (p - q).abs() <= q.abs() * 2f32.powi(-7) + 1e-30);
            assert!(ulp1, "{}: y differs from HF by more than one BF16 ulp", c.get("name"));
            assert!(bad * 200 <= y.len(), "{}: {bad}/{} y elements differ from HF", c.get("name"), y.len());
            if w.is_some() {
                let other = NormSpec {
                    cast: if spec.cast == Cast::BeforeWeight { Cast::AfterWeight } else { Cast::BeforeWeight },
                    ..spec
                };
                let (y2, _) = cpu_forward_general(&x, w.as_deref(), full, g, &other, true, true);
                eprintln!(
                    "{}: y elements != HF BF16: {bad}/{} with {:?}, {} with {:?}",
                    c.get("name"),
                    y.len(),
                    spec.cast,
                    diff(&y2),
                    other.cast
                );
                assert!(diff(&y2) > 4 * bad + 10, "{}: cast order not identifiable ({} vs {bad})", c.get("name"), diff(&y2));
                // And the zero-centered offset is identifiable.
                let off = NormSpec { offset: 1.0 - spec.offset, ..spec };
                let (y3, _) = cpu_forward_general(&x, w.as_deref(), full, g, &off, true, true);
                assert!(diff(&y3) > y.len() / 2, "{}: offset not identifiable", c.get("name"));
            }
            let (dx, dw) = cpu_backward_general(&dy, &x, w.as_deref(), full, g, &spec, false, false);
            let dx = super::super::golden::pick(&dx, &c.dx_idx());
            for (i, (a, b)) in dx.iter().zip(&c.dx).enumerate() {
                assert!((a - b).abs() <= 2e-5 + 1e-4 * b.abs(), "{} dx[{i}] {a} vs HF {b}", c.get("name"));
            }
            if let (Some(dw), Some(want)) = (dw, c.dw.as_ref()) {
                let dw = super::super::golden::pick(&dw, &c.dw_idx());
                for (i, (a, b)) in dw.iter().zip(want).enumerate() {
                    assert!((a - b).abs() <= 1e-4 + 1e-4 * b.abs(), "{} dw[{i}] {a} vs HF {b}", c.get("name"));
                }
            }
        }
    }

    #[test]
    fn kernel_names_cover_dtypes() {
        assert_eq!(FWD[0][1][1][0], "nx_fwd_warp_v2_bf16_f32");
        assert_eq!(BWD[1][2][0][1][1], "nx_bwd_block_v4_f32_bf16_bf16");
        assert_eq!(BWD_BIG[0][1][1], "nx_bwd_big_f32_bf16_bf16");
        for g in [96, 128, 256, 512, 516, 1280, 1536, 2048, 2052, 4096, 5120, 5280, 8192] {
            let (k, v) = kind(g);
            let cover = match k {
                Kind::Warp => 32 * 4 * v,
                _ => block_threads(g, v) as usize * 4 * v,
            };
            assert!(cover >= g, "G={g} {k:?} v={v}");
        }
        for g in [516, 1280, 1536, 2048, 4096, 4100, 5120, 5280, 8192] {
            let (v, t) = fwd_block(g);
            assert!(t as usize * 4 * v >= g && t <= 512, "fwd G={g}");
        }
        assert_eq!(kind(256), (Kind::Warp, 2));
        assert_eq!(kind(1536), (Kind::Block, 1));
        assert_eq!(kind(5280), (Kind::Block, 4));
        assert_eq!(kind(20480).0, Kind::Big);
    }
}

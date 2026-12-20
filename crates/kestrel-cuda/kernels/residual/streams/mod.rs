//! `residual/streams`: data operations on a multi-stream residual state (C016), shared by
//! Qwen4's gated residual (`hc_count` 4) and DeepSeek-V4's mHC (`hc_mult` 4).
//!
//! The two models compute their coefficients differently (Qwen4: grouped RMSNorm, low-rank
//! sigmoid gates, injection weights; DeepSeek: flat RMSNorm, projection, Sinkhorn); that
//! stays in the model groups. What they share is moving `[T, R, D]` data:
//!
//! | op | computes | Qwen4 | DeepSeek |
//! |---|---|---|---|
//! | [`expand`] | `x[t,r] = e[t]` | `hidden.repeat(1,1,R)` | `embeds.unsqueeze(2).expand` |
//! | [`read`] | `h[t] = scale Σ_r A[t,r,(d)] x[t,r]` | `mean_r(a ⊙ xn)`: elementwise A, `scale = 1/R` | `Σ_r pre[t,r] x[t,r]` (block input, `HyperHead`) |
//! | [`write`] | `out[t,r] = (Σ_s M[t,s,r] x[t,s] or x[t,r]) + b[t,r] y[t]` | `hyper + inj ⊗ y` (no M) | `post ⊗ y + combᵀ x` (M = comb) |
//!
//! Engram (DeepSeek) and Qwen4's PLE inject `x + gate[t,r] value[t]` with [`write`] (no M).
//! [`write`] can also emit `ss[t,r] = Σ_d out²` and a BF16 copy of `out`: the next
//! sublayer's norm statistics (Qwen4's per-stream `hc_norm`, DeepSeek's flat `input_norm`
//! = `Σ_r ss`) and GEMM input, without another pass over the state.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | state | `x`, `out` | `[T, R, D]`, R ≤ 4, D % 4 = 0 | F32 or BF16 (same for `x` and `out`) |
//! | in | `e` (expand) | `[T, D]` | F32 or BF16 |
//! | in | `A` per stream / `b` / `M` | `[T, R]` / `[T, R]` / `[T, R_in, R_out]` | F32 |
//! | in | `A` elementwise | `[T, R, D]` | F32 or BF16 |
//! | in | `y` (branch output) | `[T, D]` | F32 or BF16 |
//! | out | `h` | `[T, D]` | F32 or BF16 |
//! | out | `ss`, `copy` | `[T, R]`, `[T, R, D]` | F32, BF16 |
//! | grads | `dh`, `g = d out`, `dx`, `dy`, `dM`, `db`, `dA` per stream, `dss` | as above | F32 |
//! | grads | `dA` elementwise | `[T, R, D]` | dtype of `A` |
//!
//! Saved state: nothing beyond the inputs; backward needs the pre-update `x` (for `dM`,
//! `dA`, `dss`), the coefficients and `y`. `dx` may alias `g` in [`write_backward`];
//! `out` may alias `x` in [`write`]. Every kernel is deterministic (one block per token
//! for reductions, fixed order). Expand's backward is [`read_backward`] with [`Coef::One`].

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "streams.cu",
    source: include_str!("streams.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "multi-stream residual [T,R<=4,D] F32|BF16: expand, read h=scale*sum_r A*x (A none|[T,R]|[T,R,D]), write out=M^T x + b*y (+ss, bf16 copy); fwd+bwd, deterministic",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

/// Most streams a state may have (`SR_MAXR`).
pub const MAX_STREAMS: usize = 4;

/// Coefficients of [`read`].
#[derive(Clone, Copy)]
pub enum Coef<'a> {
    /// All ones (sum of the streams; expand's backward).
    One,
    /// `[T, R]` F32: one scalar per token and stream (DeepSeek `pre`).
    PerStream(&'a Tensor),
    /// `[T, R, D]` F32 or BF16: one gate per element (Qwen4 `input_mix_weight`).
    Elementwise(&'a Tensor),
}

/// The update [`write`] applies: `out[t,r] = (Σ_s mix[t,s,r] x[t,s] or x[t,r]) + gate[t,r] y[t]`.
#[derive(Clone, Copy, Default)]
pub struct Update<'a> {
    /// `[T, R_in, R_out]` F32 (DeepSeek's `comb`); `None` keeps each stream (identity).
    pub mix: Option<&'a Tensor>,
    /// `[T, R]` F32 (Qwen4 `injection_weights`, DeepSeek `post`, Engram gate).
    pub gate: Option<&'a Tensor>,
    /// `[T, D]` F32 or BF16: the sublayer output added to every stream; `None` adds nothing.
    pub branch: Option<&'a Tensor>,
}

/// Gradients [`write_backward`] produces; `None` skips one.
#[derive(Clone, Copy, Default)]
pub struct UpdateGrads<'a> {
    /// `[T, R, D]` F32 gradient of `x` (may be `g` itself). With no `mix` and no `dss` it
    /// equals `g`: pass `None` and use `g`.
    pub dx: Option<&'a Tensor>,
    pub accumulate_dx: bool,
    /// `[T, R_in, R_out]` F32, overwritten.
    pub dmix: Option<&'a Tensor>,
    /// `[T, R]` F32, overwritten.
    pub dgate: Option<&'a Tensor>,
    /// `[T, D]` F32.
    pub dbranch: Option<&'a Tensor>,
    pub accumulate_dbranch: bool,
}

/// `(T, R, D)` of a `[T, R, D]` state.
pub fn dims(x: &Tensor) -> (usize, usize, usize) {
    assert_eq!(x.shape().len(), 3, "stream state must be [T, R, D], got {:?}", x.shape());
    let (t, r, d) = (x.dim(0), x.dim(1), x.dim(2));
    assert!((1..=MAX_STREAMS).contains(&r), "streams: R={r} must be 1..={MAX_STREAMS}");
    assert!(d.is_multiple_of(4), "streams: D={d} must be a multiple of 4");
    (t, r, d)
}

fn float(t: &Tensor, what: &str) -> &'static str {
    match t.dtype() {
        DType::F32 => "f32",
        DType::BF16 => "bf16",
        d => panic!("streams: {what} has unsupported dtype {d}"),
    }
}

fn aligned(t: &Tensor, what: &str) {
    let need = 4 * t.dtype().size() as u64;
    assert!(t.ptr().is_multiple_of(need), "streams: {what} must be {need}-byte aligned");
}

fn shape_is(t: &Tensor, numel: usize, dtype: Option<DType>, what: &str) {
    assert_eq!(t.numel(), numel, "streams: {what} has {} elements, want {numel}", t.numel());
    if let Some(dt) = dtype {
        assert_eq!(t.dtype(), dt, "streams: {what} must be {dt}");
    }
}

fn grid(gpu: &Gpu, n: usize) -> u32 {
    let cap = gpu.info().multiprocessors.max(1) as usize * 16;
    n.div_ceil(256).clamp(1, cap) as u32
}

/// Threads of the block-per-token kernels: one 4-element column group each, ≤ 256.
fn token_threads(d: usize) -> u32 {
    ((d / 4).div_ceil(32) * 32).clamp(32, 256) as u32
}

/// `x[t, r, :] = e[t, :]` for every stream.
pub fn expand(gpu: &Gpu, e: &Tensor, x: &Tensor) -> Result<()> {
    let (t, r, d) = dims(x);
    shape_is(e, t * d, None, "e");
    aligned(e, "e");
    aligned(x, "x");
    let name = match (float(e, "e"), float(x, "x")) {
        ("f32", "f32") => "stream_expand_f32_f32",
        ("f32", _) => "stream_expand_f32_bf16",
        (_, "f32") => "stream_expand_bf16_f32",
        _ => "stream_expand_bf16_bf16",
    };
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(
        &f,
        (grid(gpu, t * d / 4), 1, 1),
        (256, 1, 1),
        0,
        &Args::new().ptr(e).ptr(x).i64(t as i64).i32(r as i32).i32(d as i32),
    )
}

fn coef_parts<'a>(coef: Coef<'a>, t: usize, r: usize, d: usize) -> (i32, Option<&'a Tensor>, Option<&'a Tensor>, &'static str) {
    match coef {
        Coef::One => (0, None, None, "f32"),
        Coef::PerStream(a) => {
            shape_is(a, t * r, Some(DType::F32), "per-stream coefficient");
            (1, Some(a), None, "f32")
        }
        Coef::Elementwise(a) => {
            shape_is(a, t * r * d, None, "elementwise coefficient");
            aligned(a, "elementwise coefficient");
            (2, None, Some(a), float(a, "elementwise coefficient"))
        }
    }
}

/// `h[t, :] = scale * Σ_r A[t, r, (:)] * x[t, r, :]` into `h` (`[T, D]`, F32 or BF16).
pub fn read(gpu: &Gpu, x: &Tensor, coef: Coef, scale: f32, h: &Tensor) -> Result<()> {
    let (t, r, d) = dims(x);
    shape_is(h, t * d, None, "h");
    aligned(x, "x");
    aligned(h, "h");
    let (kind, ap, ae, an) = coef_parts(coef, t, r, d);
    let name = match (float(x, "x"), an, float(h, "h")) {
        ("f32", "f32", "f32") => "stream_read_fwd_f32_f32_f32",
        ("f32", "f32", _) => "stream_read_fwd_f32_f32_bf16",
        ("f32", _, "f32") => "stream_read_fwd_f32_bf16_f32",
        ("f32", _, _) => "stream_read_fwd_f32_bf16_bf16",
        (_, "f32", "f32") => "stream_read_fwd_bf16_f32_f32",
        (_, "f32", _) => "stream_read_fwd_bf16_f32_bf16",
        (_, _, "f32") => "stream_read_fwd_bf16_bf16_f32",
        _ => "stream_read_fwd_bf16_bf16_bf16",
    };
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(
        &f,
        (grid(gpu, t * d / 4), 1, 1),
        (256, 1, 1),
        0,
        &Args::new()
            .ptr(x)
            .ptr_opt(ap)
            .ptr_opt(ae)
            .ptr(h)
            .i64(t as i64)
            .i32(r as i32)
            .i32(d as i32)
            .i32(kind)
            .f32(scale),
    )
}

/// Backward of [`read`] given `dh` (`[T, D]` F32): `dx (+)= scale * A * dh` (F32
/// `[T, R, D]`, optional) and the coefficient gradient `dcoef` (optional; `[T, R]` F32
/// for [`Coef::PerStream`], `[T, R, D]` in A's dtype for [`Coef::Elementwise`]).
#[allow(clippy::too_many_arguments)]
pub fn read_backward(
    gpu: &Gpu,
    dh: &Tensor,
    x: &Tensor,
    coef: Coef,
    scale: f32,
    dx: Option<&Tensor>,
    accumulate_dx: bool,
    dcoef: Option<&Tensor>,
) -> Result<()> {
    let (t, r, d) = dims(x);
    shape_is(dh, t * d, Some(DType::F32), "dh");
    aligned(dh, "dh");
    aligned(x, "x");
    if let Some(dx) = dx {
        shape_is(dx, t * r * d, Some(DType::F32), "dx");
        aligned(dx, "dx");
    }
    let (kind, ap, ae, an) = coef_parts(coef, t, r, d);
    let (dap, dae) = match (coef, dcoef) {
        (Coef::PerStream(_), Some(g)) => {
            shape_is(g, t * r, Some(DType::F32), "dcoef");
            (Some(g), None)
        }
        (Coef::Elementwise(a), Some(g)) => {
            shape_is(g, t * r * d, Some(a.dtype()), "dcoef");
            aligned(g, "dcoef");
            (None, Some(g))
        }
        (Coef::One, Some(_)) => panic!("streams: Coef::One has no gradient"),
        (_, None) => (None, None),
    };
    let name = match (float(x, "x"), an) {
        ("f32", "f32") => "stream_read_bwd_f32_f32",
        ("f32", _) => "stream_read_bwd_f32_bf16",
        (_, "f32") => "stream_read_bwd_bf16_f32",
        _ => "stream_read_bwd_bf16_bf16",
    };
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(
        &f,
        (t as u32, 1, 1),
        (token_threads(d), 1, 1),
        0,
        &Args::new()
            .ptr(dh)
            .ptr(x)
            .ptr_opt(ap)
            .ptr_opt(ae)
            .ptr_opt(dx)
            .i32(accumulate_dx as i32)
            .ptr_opt(dap)
            .ptr_opt(dae)
            .i32(r as i32)
            .i32(d as i32)
            .i32(kind)
            .f32(scale),
    )
}

fn check_update(u: &Update, t: usize, r: usize, d: usize) -> &'static str {
    if let Some(m) = u.mix {
        shape_is(m, t * r * r, Some(DType::F32), "mix");
    }
    if let Some(b) = u.gate {
        shape_is(b, t * r, Some(DType::F32), "gate");
    }
    match u.branch {
        Some(y) => {
            shape_is(y, t * d, None, "branch");
            aligned(y, "branch");
            float(y, "branch")
        }
        None => "f32",
    }
}

fn write_name(x: &Tensor, yn: &str, bwd: bool) -> &'static str {
    match (float(x, "x"), yn, bwd) {
        ("f32", "f32", false) => "stream_write_fwd_f32_f32",
        ("f32", _, false) => "stream_write_fwd_f32_bf16",
        (_, "f32", false) => "stream_write_fwd_bf16_f32",
        (_, _, false) => "stream_write_fwd_bf16_bf16",
        ("f32", "f32", true) => "stream_write_bwd_f32_f32",
        ("f32", _, true) => "stream_write_bwd_f32_bf16",
        (_, "f32", true) => "stream_write_bwd_bf16_f32",
        (_, _, true) => "stream_write_bwd_bf16_bf16",
    }
}

/// Applies `u` to `x` into `out` (same shape and dtype; may be `x` itself). Optional
/// `stats` (`[T, R]` F32) receives `Σ_d out²` of the stored values; optional `copy`
/// (`[T, R, D]` BF16) a BF16 copy of `out`.
pub fn write(gpu: &Gpu, x: &Tensor, u: &Update, out: &Tensor, stats: Option<&Tensor>, copy: Option<&Tensor>) -> Result<()> {
    let (t, r, d) = dims(x);
    shape_is(out, t * r * d, Some(x.dtype()), "out");
    aligned(x, "x");
    aligned(out, "out");
    let yn = check_update(u, t, r, d);
    if let Some(s) = stats {
        shape_is(s, t * r, Some(DType::F32), "stats");
    }
    if let Some(c) = copy {
        shape_is(c, t * r * d, Some(DType::BF16), "copy");
        aligned(c, "copy");
    }
    let f = gpu.function(&MODULE, write_name(x, yn, false))?;
    gpu.launch(
        &f,
        (t as u32, 1, 1),
        (token_threads(d), 1, 1),
        0,
        &Args::new()
            .ptr(x)
            .ptr_opt(u.mix)
            .ptr_opt(u.gate)
            .ptr_opt(u.branch)
            .ptr(out)
            .ptr_opt(stats)
            .ptr_opt(copy)
            .i32(r as i32)
            .i32(d as i32),
    )
}

/// Backward of [`write`] given `g = d out` (`[T, R, D]` F32) and, when [`write`]'s
/// `stats` fed a norm, their gradient `dstats` (`[T, R]` F32). `x` is the pre-update
/// state.
pub fn write_backward(gpu: &Gpu, g: &Tensor, x: &Tensor, u: &Update, dstats: Option<&Tensor>, grads: &UpdateGrads) -> Result<()> {
    let (t, r, d) = dims(x);
    shape_is(g, t * r * d, Some(DType::F32), "g");
    aligned(g, "g");
    aligned(x, "x");
    let yn = check_update(u, t, r, d);
    if let Some(s) = dstats {
        shape_is(s, t * r, Some(DType::F32), "dstats");
    }
    if let Some(dx) = grads.dx {
        shape_is(dx, t * r * d, Some(DType::F32), "dx");
        aligned(dx, "dx");
    }
    if let Some(dm) = grads.dmix {
        assert!(u.mix.is_some(), "streams: dmix without mix");
        shape_is(dm, t * r * r, Some(DType::F32), "dmix");
    }
    if let Some(db) = grads.dgate {
        shape_is(db, t * r, Some(DType::F32), "dgate");
    }
    if let Some(dy) = grads.dbranch {
        shape_is(dy, t * d, Some(DType::F32), "dbranch");
        aligned(dy, "dbranch");
    }
    let f = gpu.function(&MODULE, write_name(x, yn, true))?;
    gpu.launch(
        &f,
        (t as u32, 1, 1),
        (token_threads(d), 1, 1),
        0,
        &Args::new()
            .ptr(g)
            .ptr(x)
            .ptr_opt(u.mix)
            .ptr_opt(u.gate)
            .ptr_opt(u.branch)
            .ptr_opt(dstats)
            .ptr_opt(grads.dx)
            .i32(grads.accumulate_dx as i32)
            .ptr_opt(grads.dmix)
            .ptr_opt(grads.dgate)
            .ptr_opt(grads.dbranch)
            .i32(grads.accumulate_dbranch as i32)
            .i32(r as i32)
            .i32(d as i32),
    )
}

// ------------------------------------------------------------------ CPU references (f64)

/// CPU reference of [`read`] (A: `None`, `[T,R]` or `[T,R,D]`, by length).
pub fn cpu_read(x: &[f32], a: Option<&[f32]>, scale: f64, t: usize, r: usize, d: usize) -> Vec<f64> {
    let mut h = vec![0f64; t * d];
    for ti in 0..t {
        for ri in 0..r {
            for di in 0..d {
                let i = (ti * r + ri) * d + di;
                let c = match a {
                    None => 1.0,
                    Some(a) if a.len() == t * r => a[ti * r + ri] as f64,
                    Some(a) => a[i] as f64,
                };
                h[ti * d + di] += scale * c * x[i] as f64;
            }
        }
    }
    h
}

/// CPU reference of [`read_backward`]: `(dx, dA)` (dA empty for `None`).
pub fn cpu_read_backward(dh: &[f32], x: &[f32], a: Option<&[f32]>, scale: f64, t: usize, r: usize, d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut dx = vec![0f64; t * r * d];
    let mut da = vec![0f64; a.map_or(0, |a| a.len())];
    for ti in 0..t {
        for ri in 0..r {
            for di in 0..d {
                let i = (ti * r + ri) * d + di;
                let g = dh[ti * d + di] as f64;
                let c = match a {
                    None => 1.0,
                    Some(a) if a.len() == t * r => {
                        da[ti * r + ri] += scale * g * x[i] as f64;
                        a[ti * r + ri] as f64
                    }
                    Some(a) => {
                        da[i] = scale * g * x[i] as f64;
                        a[i] as f64
                    }
                };
                dx[i] = scale * c * g;
            }
        }
    }
    (dx, da)
}

/// Host values of an [`Update`] for the CPU references.
#[derive(Clone, Default)]
pub struct HostUpdate {
    pub mix: Option<Vec<f32>>,
    pub gate: Option<Vec<f32>>,
    pub branch: Option<Vec<f32>>,
}

/// CPU reference of [`write`]: `(out, Σ_d out²)` (stats of `out` as computed in f64).
pub fn cpu_write(x: &[f32], u: &HostUpdate, t: usize, r: usize, d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut out = vec![0f64; t * r * d];
    let mut ss = vec![0f64; t * r];
    for ti in 0..t {
        for ro in 0..r {
            let b = match (&u.gate, &u.branch) {
                (Some(g), Some(_)) => g[ti * r + ro] as f64,
                _ => 0.0,
            };
            for di in 0..d {
                let mut v = match &u.mix {
                    Some(m) => (0..r)
                        .map(|s| m[(ti * r + s) * r + ro] as f64 * x[(ti * r + s) * d + di] as f64)
                        .sum(),
                    None => x[(ti * r + ro) * d + di] as f64,
                };
                if let Some(y) = &u.branch {
                    v += b * y[ti * d + di] as f64;
                }
                out[(ti * r + ro) * d + di] = v;
                ss[ti * r + ro] += v * v;
            }
        }
    }
    (out, ss)
}

/// Gradients from [`cpu_write_backward`].
pub struct HostUpdateGrads {
    pub dx: Vec<f64>,
    pub dmix: Vec<f64>,
    pub dgate: Vec<f64>,
    pub dbranch: Vec<f64>,
}

/// CPU reference of [`write_backward`]. `out_stored` is the forward output as stored
/// (needed only with `dss`).
#[allow(clippy::too_many_arguments)]
pub fn cpu_write_backward(g: &[f32], x: &[f32], u: &HostUpdate, dss: Option<&[f32]>, out_stored: Option<&[f32]>, t: usize, r: usize, d: usize) -> HostUpdateGrads {
    let mut gg: Vec<f64> = g.iter().map(|&v| v as f64).collect();
    if let (Some(dss), Some(o)) = (dss, out_stored) {
        for (i, v) in gg.iter_mut().enumerate() {
            *v += 2.0 * dss[i / d] as f64 * o[i] as f64;
        }
    }
    let mut res = HostUpdateGrads {
        dx: vec![0.0; t * r * d],
        dmix: vec![0.0; if u.mix.is_some() { t * r * r } else { 0 }],
        dgate: vec![0.0; t * r],
        dbranch: vec![0.0; t * d],
    };
    for ti in 0..t {
        for di in 0..d {
            for s in 0..r {
                let i = (ti * r + s) * d + di;
                res.dx[i] = match &u.mix {
                    Some(m) => (0..r).map(|ro| m[(ti * r + s) * r + ro] as f64 * gg[(ti * r + ro) * d + di]).sum(),
                    None => gg[i],
                };
                if u.mix.is_some() {
                    for ro in 0..r {
                        res.dmix[(ti * r + s) * r + ro] += gg[(ti * r + ro) * d + di] * x[i] as f64;
                    }
                }
            }
            if let (Some(b), Some(y)) = (&u.gate, &u.branch) {
                for ro in 0..r {
                    let gv = gg[(ti * r + ro) * d + di];
                    res.dgate[ti * r + ro] += gv * y[ti * d + di] as f64;
                    res.dbranch[ti * d + di] += b[ti * r + ro] as f64 * gv;
                }
            }
        }
    }
    res
}

// ------------------------------------------------------------------ checks

fn q(v: &[f32], dt: DType) -> Vec<f32> {
    match dt {
        DType::BF16 => v.iter().map(|&x| crate::gpu::round_bf16(x)).collect(),
        _ => v.to_vec(),
    }
}

fn f32s(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

/// Tolerance `(atol, rtol)` of a value stored in `dt` after F32 math on `n` terms.
fn tol(dt: DType) -> (f64, f64) {
    match dt {
        DType::BF16 => (1e-5, 8e-3),
        _ => (1e-5, 1e-5),
    }
}

/// Plain-text fixture (`name dims v0 v1 ...` per line) written by
/// `src/kestrel/fixtures/streams_docs.py` from the HF modules.
pub mod fixture {
    use std::collections::HashMap;

    pub struct Fixture(HashMap<String, (Vec<usize>, Vec<f64>)>);

    impl Fixture {
        pub fn parse(text: &str) -> Fixture {
            let mut m = HashMap::new();
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                let mut it = line.split_whitespace();
                let name = it.next().unwrap().to_string();
                let dims = it.next().unwrap().split(',').map(|d| d.parse().unwrap()).collect();
                let vals = it.map(|v| v.parse::<f64>().unwrap()).collect();
                m.insert(name, (dims, vals));
            }
            Fixture(m)
        }
        pub fn get(&self, name: &str) -> &[f64] {
            &self.0.get(name).unwrap_or_else(|| panic!("fixture has no {name}")).1
        }
        pub fn dims(&self, name: &str) -> &[usize] {
            &self.0[name].0
        }
        pub fn f32(&self, name: &str) -> Vec<f32> {
            self.get(name).iter().map(|&v| v as f32).collect()
        }
        pub fn i32(&self, name: &str) -> Vec<i32> {
            self.get(name).iter().map(|&v| v as i32).collect()
        }
        pub fn u64(&self, name: &str) -> Vec<u64> {
            self.get(name).iter().map(|&v| v as u64).collect()
        }
    }
}

/// One op-level case: forward and every gradient of read and write vs CPU f64. Every op
/// is per token, so for large `t` the CPU reference covers a strided sample of tokens.
#[allow(clippy::too_many_arguments)]
fn case(gpu: &Gpu, label: &str, t: usize, r: usize, d: usize, xs: DType, cdt: DType, yt: DType, mix: bool, seed: u64) -> Result<CheckReport> {
    let toks: Vec<usize> = if t <= 512 { (0..t).collect() } else { (0..t).step_by(61).chain([t - 1]).collect() };
    let ts = toks.len();
    let sel = |v: &[f32], w: usize| -> Vec<f32> { toks.iter().flat_map(|&i| v[i * w..(i + 1) * w].iter().copied()).collect() };
    let mut rep = CheckReport::new(format!("{label} T={t} (ref on {ts} tokens) R={r} D={d} state={xs} coef={cdt} branch={yt} mix={mix}"));
    let x = q(&rand_vec(t * r * d, seed, 1.0), xs);
    let gx = gpu.upload(&x, &[t, r, d], xs)?;
    let xsub = sel(&x, r * d);
    let (st_a, st_r) = tol(xs);

    // read: per-stream, elementwise, none; h F32 and BF16.
    let ap = rand_vec(t * r, seed + 1, 1.0);
    let ae = q(&rand_vec(t * r * d, seed + 2, 1.0), cdt);
    let gap = gpu.upload_f32(&ap, &[t, r])?;
    let gae = gpu.upload(&ae, &[t, r, d], cdt)?;
    let (apsub, aesub) = (sel(&ap, r), sel(&ae, r * d));
    let dh = rand_vec(t * d, seed + 3, 1.0);
    let gdh = gpu.upload_f32(&dh, &[t, d])?;
    let dhsub = sel(&dh, d);
    let base = rand_vec(t * r * d, seed + 4, 0.5);
    let basesub = sel(&base, r * d);
    for (cname, coef, host, cw) in [
        ("one", Coef::One, None, 0),
        ("per-stream", Coef::PerStream(&gap), Some(&apsub[..]), r),
        ("elementwise", Coef::Elementwise(&gae), Some(&aesub[..]), r * d),
    ] {
        let scale = 0.25f32;
        let want = cpu_read(&xsub, host, scale as f64, ts, r, d);
        for hd in [DType::F32, DType::BF16] {
            let h = gpu.empty(&[t, d], hd)?;
            read(gpu, &gx, coef, scale, &h)?;
            let (a, rr) = tol(hd);
            rep.compare(&format!("read[{cname}] h {hd}"), &sel(&gpu.to_vec_f32(&h)?, d), &f32s(&want), a, rr.max(1e-5));
        }
        let (dxw, daw) = cpu_read_backward(&dhsub, &xsub, host, scale as f64, ts, r, d);
        let gdx = gpu.upload_f32(&base, &[t, r, d])?;
        let dcoef = match coef {
            Coef::One => None,
            Coef::PerStream(_) => Some(gpu.empty(&[t, r], DType::F32)?),
            Coef::Elementwise(_) => Some(gpu.empty(&[t, r, d], cdt)?),
        };
        read_backward(gpu, &gdh, &gx, coef, scale, Some(&gdx), true, dcoef.as_ref())?;
        let dxw: Vec<f32> = dxw.iter().zip(&basesub).map(|(a, b)| (a + *b as f64) as f32).collect();
        rep.compare(&format!("read[{cname}] dx(+=)"), &sel(&gpu.to_vec_f32(&gdx)?, r * d), &dxw, 1e-5, 1e-5);
        if let Some(dc) = dcoef {
            let (a, rr) = if matches!(coef, Coef::Elementwise(_)) { tol(cdt) } else { (1e-4, 1e-4) };
            rep.compare(&format!("read[{cname}] dA"), &sel(&gpu.to_vec_f32(&dc)?, cw), &f32s(&daw), a, rr);
        }
    }

    // write: optional mix, gate + branch, stats + copy; in place must match.
    let hu = HostUpdate {
        mix: mix.then(|| rand_vec(t * r * r, seed + 5, 0.6)),
        gate: Some(rand_vec(t * r, seed + 6, 1.5)),
        branch: Some(q(&rand_vec(t * d, seed + 7, 1.0), yt)),
    };
    let husub = HostUpdate {
        mix: hu.mix.as_ref().map(|m| sel(m, r * r)),
        gate: hu.gate.as_ref().map(|g| sel(g, r)),
        branch: hu.branch.as_ref().map(|y| sel(y, d)),
    };
    let gm = hu.mix.as_ref().map(|m| gpu.upload_f32(m, &[t, r, r])).transpose()?;
    let gb = gpu.upload_f32(hu.gate.as_ref().unwrap(), &[t, r])?;
    let gy = gpu.upload(hu.branch.as_ref().unwrap(), &[t, d], yt)?;
    let u = Update { mix: gm.as_ref(), gate: Some(&gb), branch: Some(&gy) };
    let (ow, _) = cpu_write(&xsub, &husub, ts, r, d);
    let out = gpu.empty(&[t, r, d], xs)?;
    let ss = gpu.empty(&[t, r], DType::F32)?;
    let copy = gpu.empty(&[t, r, d], DType::BF16)?;
    write(gpu, &gx, &u, &out, Some(&ss), Some(&copy))?;
    let full = gpu.to_vec_f32(&out)?;
    let got = sel(&full, r * d);
    rep.compare("write out", &got, &f32s(&ow), st_a, st_r);
    let ssw: Vec<f32> = got.chunks(d).map(|c| c.iter().map(|&v| v as f64 * v as f64).sum::<f64>() as f32).collect();
    rep.compare("write stats (of stored out)", &sel(&gpu.to_vec_f32(&ss)?, r), &ssw, 1e-4, 1e-5);
    rep.compare("write bf16 copy", &gpu.to_vec_f32(&copy)?, &q(&full, DType::BF16), 0.0, 0.0);
    let inplace = gpu.upload(&x, &[t, r, d], xs)?;
    write(gpu, &inplace, &u, &inplace, None, None)?;
    rep.compare("write in place = out of place", &gpu.to_vec_f32(&inplace)?, &full, 0.0, 0.0);
    drop(full);

    // write backward with dss, accumulate dx / dbranch; then dx aliasing g.
    let g = rand_vec(t * r * d, seed + 8, 1.0);
    let dss = rand_vec(t * r, seed + 9, 0.1);
    let (gsub, dsssub) = (sel(&g, r * d), sel(&dss, r));
    let gg = gpu.upload_f32(&g, &[t, r, d])?;
    let gdss = gpu.upload_f32(&dss, &[t, r])?;
    let want = cpu_write_backward(&gsub, &xsub, &husub, Some(&dsssub), Some(&got), ts, r, d);
    let dx = gpu.upload_f32(&base, &[t, r, d])?;
    let dybase = rand_vec(t * d, seed + 10, 0.5);
    let dy = gpu.upload_f32(&dybase, &[t, d])?;
    let dm = gpu.empty(&[t, r, r], DType::F32)?;
    let db = gpu.empty(&[t, r], DType::F32)?;
    let grads = UpdateGrads {
        dx: Some(&dx),
        accumulate_dx: true,
        dmix: gm.as_ref().map(|_| &dm),
        dgate: Some(&db),
        dbranch: Some(&dy),
        accumulate_dbranch: true,
    };
    write_backward(gpu, &gg, &gx, &u, Some(&gdss), &grads)?;
    let plus = |a: &[f64], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(a, b)| (a + *b as f64) as f32).collect() };
    let dxg = gpu.to_vec_f32(&dx)?;
    rep.compare("write dx(+=, with dss)", &sel(&dxg, r * d), &plus(&want.dx, &basesub), 1e-4, 1e-4);
    rep.compare("write dbranch(+=)", &sel(&gpu.to_vec_f32(&dy)?, d), &plus(&want.dbranch, &sel(&dybase, d)), 1e-4, 1e-4);
    rep.compare("write dgate", &sel(&gpu.to_vec_f32(&db)?, r), &f32s(&want.dgate), 1e-3, 1e-4);
    if gm.is_some() {
        rep.compare("write dmix", &sel(&gpu.to_vec_f32(&dm)?, r * r), &f32s(&want.dmix), 1e-3, 1e-4);
    }
    // dx overwriting g, no dss: equals the plain gradient.
    let want = cpu_write_backward(&gsub, &xsub, &husub, None, None, ts, r, d);
    let alias = gpu.upload_f32(&g, &[t, r, d])?;
    let grads = UpdateGrads { dx: Some(&alias), ..Default::default() };
    write_backward(gpu, &alias, &gx, &u, None, &grads)?;
    rep.compare("write dx aliasing g", &sel(&gpu.to_vec_f32(&alias)?, r * d), &f32s(&want.dx), 1e-5, 1e-5);
    // Deterministic: a second run is bitwise identical.
    let dm2 = gpu.empty(&[t, r, r], DType::F32)?;
    let db2 = gpu.empty(&[t, r], DType::F32)?;
    let dy2 = gpu.upload_f32(&dybase, &[t, d])?;
    let dx2 = gpu.upload_f32(&base, &[t, r, d])?;
    let grads = UpdateGrads {
        dx: Some(&dx2),
        accumulate_dx: true,
        dmix: gm.as_ref().map(|_| &dm2),
        dgate: Some(&db2),
        dbranch: Some(&dy2),
        accumulate_dbranch: true,
    };
    write_backward(gpu, &gg, &gx, &u, Some(&gdss), &grads)?;
    rep.compare("write bwd run-to-run", &gpu.to_vec_f32(&dx2)?, &dxg, 0.0, 0.0);
    rep.compare("write dgate run-to-run", &gpu.to_vec_f32(&db2)?, &gpu.to_vec_f32(&db)?, 0.0, 0.0);
    Ok(rep)
}

/// Expand and its backward (read with `Coef::One`).
fn expand_case(gpu: &Gpu, t: usize, r: usize, d: usize, et: DType, xs: DType) -> Result<CheckReport> {
    let mut rep = CheckReport::new(format!("expand T={t} R={r} D={d} e={et} state={xs}"));
    let e = q(&rand_vec(t * d, 11, 1.0), et);
    let ge = gpu.upload(&e, &[t, d], et)?;
    let x = gpu.empty(&[t, r, d], xs)?;
    expand(gpu, &ge, &x)?;
    let want: Vec<f32> = (0..t * r * d).map(|i| e[(i / (r * d)) * d + i % d]).collect();
    rep.compare("x", &gpu.to_vec_f32(&x)?, &q(&want, xs), 0.0, 0.0);
    let dx = rand_vec(t * r * d, 12, 1.0);
    let gdx = gpu.upload_f32(&dx, &[t, r, d])?;
    let de = gpu.empty(&[t, d], DType::F32)?;
    read(gpu, &gdx, Coef::One, 1.0, &de)?;
    let want: Vec<f32> = (0..t * d).map(|i| (0..r).map(|ri| dx[((i / d) * r + ri) * d + i % d] as f64).sum::<f64>() as f32).collect();
    rep.compare("de = sum_r dx", &gpu.to_vec_f32(&de)?, &want, 1e-6, 1e-6);
    Ok(rep)
}

fn hf_qwen4(gpu: &Gpu) -> Result<CheckReport> {
    let f = fixture::Fixture::parse(include_str!("hf_qwen4.txt"));
    let [t, r, d] = f.dims("x0") else { panic!("x0 dims") };
    let (t, r, d) = (*t, *r, *d);
    let mut rep = CheckReport::new(format!("HF Qwen4 gated residual (attn, mlp, mixer) T={t} R={r} D={d} F32 state"));
    let scale = 1.0 / r as f32;
    let x0 = gpu.upload_f32(&f.f32("x0"), &[t, r, d])?;
    let mut states = vec![x0];
    let mut hs = Vec::new();
    let mut ys = Vec::new();
    // Forward: h = read(xn, a, 1/R); y = tanh(h) (stand-in sublayer); x' = write(x, inj, y).
    for k in 0..2 {
        let xn = gpu.upload_f32(&f.f32(&format!("xn{k}")), &[t, r, d])?;
        let a = gpu.upload_f32(&f.f32(&format!("a{k}")), &[t, r, d])?;
        let b = gpu.upload_f32(&f.f32(&format!("b{k}")), &[t, r])?;
        let h = gpu.empty(&[t, d], DType::F32)?;
        read(gpu, &xn, Coef::Elementwise(&a), scale, &h)?;
        let hv = gpu.to_vec_f32(&h)?;
        rep.compare(&format!("sublayer {k} input h"), &hv, &f.f32(&format!("h{k}")), 2e-5, 1e-5);
        let y = gpu.upload_f32(&hv.iter().map(|v| v.tanh()).collect::<Vec<_>>(), &[t, d])?;
        let out = gpu.empty(&[t, r, d], DType::F32)?;
        let ss = gpu.empty(&[t, r], DType::F32)?;
        write(gpu, states.last().unwrap(), &Update { mix: None, gate: Some(&b), branch: Some(&y) }, &out, Some(&ss), None)?;
        let ov = gpu.to_vec_f32(&out)?;
        rep.compare(&format!("state x{}", k + 1), &ov, &f.f32(&format!("x{}", k + 1)), 2e-5, 1e-5);
        if k == 0 {
            // The fused stats give the next hc_norm: xn = x * rsqrt(ss/D + eps) * (1 + w).
            let ssv = gpu.to_vec_f32(&ss)?;
            let w = f.get("hc_norm_w1");
            let xn1: Vec<f32> = (0..t * r * d)
                .map(|i| {
                    let rs = 1.0 / (ssv[i / d] as f64 / d as f64 + 1e-6).sqrt();
                    (ov[i] as f64 * rs * (1.0 + w[i % (r * d)])) as f32
                })
                .collect();
            rep.compare("hc_norm of x1 from write stats", &xn1, &f.f32("xn1"), 1e-5, 1e-4);
        }
        hs.push((xn, a, b));
        ys.push(y);
        states.push(out);
    }
    let xn2 = gpu.upload_f32(&f.f32("xn2"), &[t, r, d])?;
    let a2 = gpu.upload_f32(&f.f32("a2"), &[t, r, d])?;
    let o = gpu.empty(&[t, d], DType::F32)?;
    read(gpu, &xn2, Coef::Elementwise(&a2), scale, &o)?;
    rep.compare("final mixer out", &gpu.to_vec_f32(&o)?, &f.f32("out"), 2e-5, 1e-5);

    // Backward of <G, out> + <G2, x2>, coefficients as leaves (torch autograd reference).
    let gout = gpu.upload_f32(&f.f32("G"), &[t, d])?;
    let dxn2 = gpu.empty(&[t, r, d], DType::F32)?;
    let da2 = gpu.empty(&[t, r, d], DType::F32)?;
    read_backward(gpu, &gout, &xn2, Coef::Elementwise(&a2), scale, Some(&dxn2), false, Some(&da2))?;
    rep.compare("dxn2", &gpu.to_vec_f32(&dxn2)?, &f.f32("dxn2"), 2e-5, 1e-5);
    rep.compare("da2", &gpu.to_vec_f32(&da2)?, &f.f32("da2"), 2e-5, 1e-5);
    let g = gpu.upload_f32(&f.f32("G2"), &[t, r, d])?; // d x2
    for k in (0..2).rev() {
        let (xn, a, b) = &hs[k];
        let dy = gpu.empty(&[t, d], DType::F32)?;
        let db = gpu.empty(&[t, r], DType::F32)?;
        // No mix: d x_k = g (identity), so dx is skipped and g carries on.
        let u = Update { mix: None, gate: Some(b), branch: Some(&ys[k]) };
        write_backward(gpu, &g, &states[k], &u, None, &UpdateGrads { dgate: Some(&db), dbranch: Some(&dy), ..Default::default() })?;
        rep.compare(&format!("db{k}"), &gpu.to_vec_f32(&db)?, &f.f32(&format!("db{k}")), 2e-5, 1e-5);
        let yv = gpu.to_vec_f32(&ys[k])?;
        let dh: Vec<f32> = gpu.to_vec_f32(&dy)?.iter().zip(&yv).map(|(g, y)| g * (1.0 - y * y)).collect();
        let dh = gpu.upload_f32(&dh, &[t, d])?;
        let dxn = gpu.empty(&[t, r, d], DType::F32)?;
        let da = gpu.empty(&[t, r, d], DType::F32)?;
        read_backward(gpu, &dh, xn, Coef::Elementwise(a), scale, Some(&dxn), false, Some(&da))?;
        rep.compare(&format!("dxn{k}"), &gpu.to_vec_f32(&dxn)?, &f.f32(&format!("dxn{k}")), 2e-5, 1e-5);
        rep.compare(&format!("da{k}"), &gpu.to_vec_f32(&da)?, &f.f32(&format!("da{k}")), 2e-5, 1e-5);
    }
    rep.compare("dx0", &gpu.to_vec_f32(&g)?, &f.f32("dx0"), 2e-5, 1e-5);
    Ok(rep)
}

fn hf_deepseek(gpu: &Gpu) -> Result<CheckReport> {
    let f = fixture::Fixture::parse(include_str!("hf_deepseek.txt"));
    let [t, r, d] = f.dims("x0") else { panic!("x0 dims") };
    let (t, r, d) = (*t, *r, *d);
    let mut rep = CheckReport::new(format!("HF DeepSeek-V4 mHC (attn, ffn, head; Sinkhorn 20) T={t} R={r} D={d} F32 state"));
    let mut states = vec![gpu.upload_f32(&f.f32("x0"), &[t, r, d])?];
    let mut coefs = Vec::new();
    let mut ys = Vec::new();
    for k in 0..2 {
        let pre = gpu.upload_f32(&f.f32(&format!("pre{k}")), &[t, r])?;
        let post = gpu.upload_f32(&f.f32(&format!("post{k}")), &[t, r])?;
        let comb = gpu.upload_f32(&f.f32(&format!("comb{k}")), &[t, r, r])?;
        let h = gpu.empty(&[t, d], DType::F32)?;
        read(gpu, states.last().unwrap(), Coef::PerStream(&pre), 1.0, &h)?;
        let hv = gpu.to_vec_f32(&h)?;
        rep.compare(&format!("collapsed h{k}"), &hv, &f.f32(&format!("h{k}")), 2e-5, 1e-5);
        let y = gpu.upload_f32(&hv.iter().map(|v| v.tanh()).collect::<Vec<_>>(), &[t, d])?;
        let out = gpu.empty(&[t, r, d], DType::F32)?;
        let ss = gpu.empty(&[t, r], DType::F32)?;
        write(gpu, states.last().unwrap(), &Update { mix: Some(&comb), gate: Some(&post), branch: Some(&y) }, &out, Some(&ss), None)?;
        let ov = gpu.to_vec_f32(&out)?;
        rep.compare(&format!("state x{}", k + 1), &ov, &f.f32(&format!("x{}", k + 1)), 2e-5, 1e-5);
        if k == 0 {
            // ffn_hc mixes = F.linear(input_norm(flat x1), fn) = rsqrt(Σ_r ss/(R D) + eps) * (x1 @ fnᵀ).
            let ssv = gpu.to_vec_f32(&ss)?;
            let fnw = f.get("fn1");
            let nmix = f.dims("fn1")[0];
            let mut mix = vec![0f32; t * nmix];
            for ti in 0..t {
                let tot: f64 = ssv[ti * r..(ti + 1) * r].iter().map(|&v| v as f64).sum();
                let rs = 1.0 / (tot / (r * d) as f64 + 1e-6).sqrt();
                for j in 0..nmix {
                    let dot: f64 = (0..r * d).map(|i| ov[ti * r * d + i] as f64 * fnw[j * r * d + i]).sum();
                    mix[ti * nmix + j] = (rs * dot) as f32;
                }
            }
            rep.compare("ffn_hc mixes from write stats", &mix, &f.f32("mix1"), 1e-5, 1e-4);
        }
        coefs.push((pre, post, comb));
        ys.push(y);
        states.push(out);
    }
    let hp = gpu.upload_f32(&f.f32("pre_head"), &[t, r])?;
    let o = gpu.empty(&[t, d], DType::F32)?;
    read(gpu, &states[2], Coef::PerStream(&hp), 1.0, &o)?;
    rep.compare("HyperHead out", &gpu.to_vec_f32(&o)?, &f.f32("out"), 2e-5, 1e-5);

    let gout = gpu.upload_f32(&f.f32("G"), &[t, d])?;
    let g = gpu.upload_f32(&f.f32("G2"), &[t, r, d])?;
    let dhp = gpu.empty(&[t, r], DType::F32)?;
    read_backward(gpu, &gout, &states[2], Coef::PerStream(&hp), 1.0, Some(&g), true, Some(&dhp))?;
    rep.compare("dpre_head", &gpu.to_vec_f32(&dhp)?, &f.f32("dpre_head"), 2e-5, 1e-5);
    for k in (0..2).rev() {
        let (pre, post, comb) = &coefs[k];
        let u = Update { mix: Some(comb), gate: Some(post), branch: Some(&ys[k]) };
        let dy = gpu.empty(&[t, d], DType::F32)?;
        let dpost = gpu.empty(&[t, r], DType::F32)?;
        let dcomb = gpu.empty(&[t, r, r], DType::F32)?;
        // dx overwrites g in place.
        let grads = UpdateGrads { dx: Some(&g), dmix: Some(&dcomb), dgate: Some(&dpost), dbranch: Some(&dy), ..Default::default() };
        write_backward(gpu, &g, &states[k], &u, None, &grads)?;
        rep.compare(&format!("dpost{k}"), &gpu.to_vec_f32(&dpost)?, &f.f32(&format!("dpost{k}")), 2e-5, 1e-5);
        rep.compare(&format!("dcomb{k}"), &gpu.to_vec_f32(&dcomb)?, &f.f32(&format!("dcomb{k}")), 2e-5, 1e-5);
        let yv = gpu.to_vec_f32(&ys[k])?;
        let dh: Vec<f32> = gpu.to_vec_f32(&dy)?.iter().zip(&yv).map(|(g, y)| g * (1.0 - y * y)).collect();
        let dh = gpu.upload_f32(&dh, &[t, d])?;
        let dpre = gpu.empty(&[t, r], DType::F32)?;
        read_backward(gpu, &dh, &states[k], Coef::PerStream(pre), 1.0, Some(&g), true, Some(&dpre))?;
        rep.compare(&format!("dpre{k}"), &gpu.to_vec_f32(&dpre)?, &f.f32(&format!("dpre{k}")), 2e-5, 1e-5);
    }
    rep.compare("dx0", &gpu.to_vec_f32(&g)?, &f.f32("dx0"), 2e-5, 1e-5);
    Ok(rep)
}

/// C154 for a per-token op: packed YAML documents vs each document alone, and
/// replacing a document. Streams never mix tokens, so this must hold bitwise.
fn isolation_case(gpu: &Gpu) -> Result<CheckReport> {
    use crate::registry::packed::{DocLayout, YAML_DOC_LENGTHS, isolation};
    let layout = DocLayout::single_row(&YAML_DOC_LENGTHS);
    let (r, d) = (4usize, 64usize);
    let n = layout.b * layout.s;
    let xa = rand_vec(n * r * d, 21, 1.0);
    let xb = rand_vec(n * r * d, 22, 1.0);
    let coef = rand_vec(n * r, 23, 1.0);
    let mix = rand_vec(n * r * r, 24, 0.5);
    let gate = rand_vec(n * r, 25, 1.0);
    let rep = isolation::check("isolation: read + write fwd/bwd, YAML packed docs (T=8192, R=4, D=64)", &layout, isolation::Tolerance::exact(1e-3, 1e-4), None, |run| {
        let m = run.tokens.len();
        let pick = |v: &[f32], w: usize, alt: Option<&[f32]>| -> Vec<f32> {
            let mut o = Vec::with_capacity(m * w);
            for (&t, &a) in run.tokens.iter().zip(&run.alt) {
                let src = if a { alt.unwrap_or(v) } else { v };
                o.extend_from_slice(&src[t * w..(t + 1) * w]);
            }
            o
        };
        let x = gpu.upload_f32(&pick(&xa, r * d, Some(&xb)), &[m, r, d])?;
        let c = gpu.upload_f32(&pick(&coef, r, None), &[m, r])?;
        let mm = gpu.upload_f32(&pick(&mix, r * r, None), &[m, r, r])?;
        let b = gpu.upload_f32(&pick(&gate, r, None), &[m, r])?;
        let h = gpu.empty(&[m, d], DType::F32)?;
        read(gpu, &x, Coef::PerStream(&c), 1.0, &h)?;
        let out = gpu.empty(&[m, r, d], DType::F32)?;
        let u = Update { mix: Some(&mm), gate: Some(&b), branch: Some(&h) };
        write(gpu, &x, &u, &out, None, None)?;
        let dx = gpu.empty(&[m, r, d], DType::F32)?;
        let dm = gpu.empty(&[m, r, r], DType::F32)?;
        write_backward(gpu, &out, &x, &u, None, &UpdateGrads { dx: Some(&dx), dmix: Some(&dm), ..Default::default() })?;
        let dmv = gpu.to_vec_f32(&dm)?;
        Ok(vec![
            isolation::Output::per_token("h", gpu.to_vec_f32(&h)?),
            isolation::Output::per_token("out", gpu.to_vec_f32(&out)?),
            isolation::Output::per_token("dx", gpu.to_vec_f32(&dx)?),
            isolation::Output::per_token("dmix", dmv.clone()),
            isolation::Output::summed(
                "sum_t dmix",
                dmv.chunks(r * r)
                    .fold(vec![0f64; r * r], |mut a, c| {
                        a.iter_mut().zip(c).for_each(|(a, b)| *a += *b as f64);
                        a
                    })
                    .into_iter()
                    .map(|v| v as f32)
                    .collect(),
            ),
        ])
    })?;
    Ok(rep)
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut reps = Vec::new();
    use DType::{BF16, F32};
    // Native geometries (Qwen4 D=2048, DeepSeek D=5120, R=4), odd widths and fewer streams.
    for &(label, t, r, d, xs, cdt, yt, mix) in &[
        ("qwen4", 64usize, 4usize, 2048usize, F32, BF16, BF16, false),
        ("qwen4", 64, 4, 2048, BF16, BF16, BF16, false),
        ("deepseek", 32, 4, 5120, F32, F32, BF16, true),
        ("deepseek", 32, 4, 5120, BF16, F32, BF16, true),
        ("deepseek", 8192, 4, 5120, F32, F32, BF16, true),
        ("qwen4", 8192, 4, 2048, F32, BF16, BF16, false),
        ("odd", 7, 3, 100, F32, F32, F32, true),
        ("odd", 5, 2, 1028, BF16, BF16, F32, true),
        ("odd", 3, 1, 12, F32, BF16, F32, false),
    ] {
        reps.push(case(gpu, label, t, r, d, xs, cdt, yt, mix, 100 + d as u64 + t as u64)?);
    }
    for (et, xs) in [(F32, F32), (BF16, F32), (F32, BF16), (BF16, BF16)] {
        reps.push(expand_case(gpu, 9, 4, 2048, et, xs)?);
    }
    reps.push(hf_qwen4(gpu)?);
    reps.push(hf_deepseek(gpu)?);
    reps.push(isolation_case(gpu)?);
    Ok(reps)
}

// ------------------------------------------------------------------ bench

/// Times read / write forward and backward at `T` (default 8192), `R` (4), and `D`
/// (default: 2048 Qwen4, 5120 DeepSeek and 4096 to separate width effects), state F32
/// and BF16 (`BF16=0` or `BF16=1` for one). Bytes count every tensor read or written once.
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let t = args.get("T", 8192);
    let r = args.get("R", 4);
    let widths: Vec<usize> = match args.get("D", 0) {
        0 => vec![2048, 4096, 5120],
        d => vec![d],
    };
    let states = match args.get("BF16", 2) {
        0 => vec![DType::F32],
        1 => vec![DType::BF16],
        _ => vec![DType::F32, DType::BF16],
    };
    let mut out = Vec::new();
    for (d, xs) in widths.iter().flat_map(|&d| states.iter().map(move |&s| (d, s))) {
        let n = t * r * d;
        let x = gpu.upload(&rand_vec(n, 1, 1.0), &[t, r, d], xs)?;
        let o = gpu.empty(&[t, r, d], xs)?;
        let ap = gpu.upload_f32(&rand_vec(t * r, 2, 1.0), &[t, r])?;
        let ae = gpu.upload(&rand_vec(n, 3, 1.0), &[t, r, d], DType::BF16)?;
        let m = gpu.upload_f32(&rand_vec(t * r * r, 4, 0.5), &[t, r, r])?;
        let b = gpu.upload_f32(&rand_vec(t * r, 5, 1.0), &[t, r])?;
        let y = gpu.upload(&rand_vec(t * d, 6, 1.0), &[t, d], DType::BF16)?;
        let h = gpu.empty(&[t, d], DType::BF16)?;
        let hf = gpu.empty(&[t, d], DType::F32)?;
        let g = gpu.upload_f32(&rand_vec(n, 7, 1.0), &[t, r, d])?;
        let dx = gpu.empty(&[t, r, d], DType::F32)?;
        let dae = gpu.empty(&[t, r, d], DType::BF16)?;
        let dy = gpu.empty(&[t, d], DType::F32)?;
        let dm = gpu.empty(&[t, r, r], DType::F32)?;
        let db = gpu.empty(&[t, r], DType::F32)?;
        let ss = gpu.empty(&[t, r], DType::F32)?;
        let copy = gpu.empty(&[t, r, d], DType::BF16)?;
        let (sx, sy) = (xs.size() as f64, 2.0);
        let td = (t * d) as f64;
        let nn = n as f64;
        let shape = format!("T={t} R={r} D={d} state={xs}");
        let mut push = |name: &str, bytes: f64, samples: Vec<f64>| {
            out.push(BenchReport { name: name.into(), shape: shape.clone(), samples_ms: samples, flops: 0.0, bytes });
        };
        let (w, it) = (args.warmup, args.iters);
        push("read per-stream (deepseek pre)", nn * sx + td * 2.0, time_iters(gpu, w, it, || read(gpu, &x, Coef::PerStream(&ap), 1.0, &h))?);
        push("read elementwise bf16 (qwen4 mix)", nn * (sx + 2.0) + td * 2.0, time_iters(gpu, w, it, || read(gpu, &x, Coef::Elementwise(&ae), 0.25, &h))?);
        push("read bwd per-stream (dx=, dpre)", td * 4.0 + nn * (sx + 4.0), time_iters(gpu, w, it, || read_backward(gpu, &hf, &x, Coef::PerStream(&ap), 1.0, Some(&dx), false, Some(&db)))?);
        push("read bwd elementwise (dx=, da bf16)", td * 4.0 + nn * (sx + 2.0 + 4.0 + 2.0), time_iters(gpu, w, it, || read_backward(gpu, &hf, &x, Coef::Elementwise(&ae), 0.25, Some(&dx), false, Some(&dae)))?);
        let um = Update { mix: Some(&m), gate: Some(&b), branch: Some(&y) };
        let un = Update { mix: None, gate: Some(&b), branch: Some(&y) };
        push("write mix (deepseek post/comb)", nn * 2.0 * sx + td * sy, time_iters(gpu, w, it, || write(gpu, &x, &um, &o, None, None))?);
        push("write mix + stats + bf16 copy", nn * (2.0 * sx + 2.0) + td * sy, time_iters(gpu, w, it, || write(gpu, &x, &um, &o, Some(&ss), Some(&copy)))?);
        push("write inject (qwen4 / engram)", nn * 2.0 * sx + td * sy, time_iters(gpu, w, it, || write(gpu, &x, &un, &o, None, None))?);
        push("write inject in place", nn * 2.0 * sx + td * sy, time_iters(gpu, w, it, || write(gpu, &o, &un, &o, None, None))?);
        let gm = UpdateGrads { dx: Some(&dx), dmix: Some(&dm), dgate: Some(&db), dbranch: Some(&dy), ..Default::default() };
        push("write bwd mix (dx, dcomb, dpost, dy)", nn * (4.0 + sx + 4.0) + td * (sy + 4.0), time_iters(gpu, w, it, || write_backward(gpu, &g, &x, &um, None, &gm))?);
        let gn = UpdateGrads { dgate: Some(&db), dbranch: Some(&dy), ..Default::default() };
        push("write bwd inject (dinj, dy; dx = g)", nn * 4.0 + td * (sy + 4.0), time_iters(gpu, w, it, || write_backward(gpu, &g, &x, &un, None, &gn))?);
        push("expand", td * sy + nn * sx, time_iters(gpu, w, it, || expand(gpu, &y, &o))?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The analytic CPU backward matches central differences of the CPU forward.
    #[test]
    fn cpu_backward_matches_finite_differences() {
        let (t, r, d) = (2usize, 3usize, 8usize);
        let x = rand_vec(t * r * d, 1, 1.0);
        let hu = HostUpdate {
            mix: Some(rand_vec(t * r * r, 2, 0.7)),
            gate: Some(rand_vec(t * r, 3, 1.0)),
            branch: Some(rand_vec(t * d, 4, 1.0)),
        };
        let g = rand_vec(t * r * d, 5, 1.0);
        let dss = rand_vec(t * r, 6, 0.3);
        // L = <g, out> + <dss, ss(out)>
        let loss = |x: &[f32], u: &HostUpdate| -> f64 {
            let (o, ss) = cpu_write(x, u, t, r, d);
            o.iter().zip(&g).map(|(a, b)| a * *b as f64).sum::<f64>() + ss.iter().zip(&dss).map(|(a, b)| a * *b as f64).sum::<f64>()
        };
        let (o, _) = cpu_write(&x, &hu, t, r, d);
        let o32: Vec<f32> = o.iter().map(|&v| v as f32).collect();
        let an = cpu_write_backward(&g, &x, &hu, Some(&dss), Some(&o32), t, r, d);
        let eps = 1e-3f32;
        let fd = |f: &dyn Fn(f32) -> f64| (f(eps) - f(-eps)) / (2.0 * eps as f64);
        for i in [0usize, 7, 13, 40] {
            let num = fd(&|e| {
                let mut xx = x.clone();
                xx[i] += e;
                loss(&xx, &hu)
            });
            assert!((num - an.dx[i]).abs() < 2e-2 * (1.0 + num.abs()), "dx[{i}] {num} vs {}", an.dx[i]);
        }
        for i in [0usize, 5, 17] {
            let num = fd(&|e| {
                let mut u = hu.clone();
                u.mix.as_mut().unwrap()[i] += e;
                loss(&x, &u)
            });
            assert!((num - an.dmix[i]).abs() < 2e-2 * (1.0 + num.abs()), "dmix[{i}] {num} vs {}", an.dmix[i]);
        }
        for i in [0usize, 4] {
            let num = fd(&|e| {
                let mut u = hu.clone();
                u.gate.as_mut().unwrap()[i] += e;
                loss(&x, &u)
            });
            assert!((num - an.dgate[i]).abs() < 2e-2 * (1.0 + num.abs()), "dgate[{i}]");
            let num = fd(&|e| {
                let mut u = hu.clone();
                u.branch.as_mut().unwrap()[i] += e;
                loss(&x, &u)
            });
            assert!((num - an.dbranch[i]).abs() < 2e-2 * (1.0 + num.abs()), "dbranch[{i}]");
        }
        // read: L = <dh, h>
        let a = rand_vec(t * r, 7, 1.0);
        let dh = rand_vec(t * d, 8, 1.0);
        let (dx, da) = cpu_read_backward(&dh, &x, Some(&a), 0.5, t, r, d);
        let lr = |x: &[f32], a: &[f32]| cpu_read(x, Some(a), 0.5, t, r, d).iter().zip(&dh).map(|(h, g)| h * *g as f64).sum::<f64>();
        for i in [1usize, 30] {
            let num = fd(&|e| {
                let mut xx = x.clone();
                xx[i] += e;
                lr(&xx, &a)
            });
            assert!((num - dx[i]).abs() < 1e-2 * (1.0 + num.abs()));
        }
        for i in [0usize, 5] {
            let num = fd(&|e| {
                let mut aa = a.clone();
                aa[i] += e;
                lr(&x, &aa)
            });
            assert!((num - da[i]).abs() < 1e-2 * (1.0 + num.abs()));
        }
    }

    #[test]
    fn fixtures_parse() {
        let f = fixture::Fixture::parse(include_str!("hf_deepseek.txt"));
        assert_eq!(f.dims("comb0"), &[5, 4, 4]);
        let f = fixture::Fixture::parse(include_str!("hf_qwen4.txt"));
        assert_eq!(f.dims("x0"), &[5, 4, 64]);
    }

    /// The CPU references reproduce the HF fixtures (so a GPU mismatch is the kernel's).
    #[test]
    fn cpu_reference_reproduces_hf() {
        let f = fixture::Fixture::parse(include_str!("hf_deepseek.txt"));
        let (t, r, d) = (5, 4, 64);
        let h = cpu_read(&f.f32("x0"), Some(&f.f32("pre0")), 1.0, t, r, d);
        for (a, b) in h.iter().zip(f.get("h0")) {
            assert!((a - b).abs() < 1e-5);
        }
        let y: Vec<f32> = h.iter().map(|v| v.tanh() as f32).collect();
        let u = HostUpdate { mix: Some(f.f32("comb0")), gate: Some(f.f32("post0")), branch: Some(y) };
        let (o, _) = cpu_write(&f.f32("x0"), &u, t, r, d);
        for (a, b) in o.iter().zip(f.get("x1")) {
            assert!((a - b).abs() < 1e-5, "{a} {b}");
        }
    }
}

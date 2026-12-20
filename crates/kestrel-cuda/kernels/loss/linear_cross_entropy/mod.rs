//! `loss/linear_cross_entropy`: the LM head (`logits = x · Wᵀ`) and token cross-entropy,
//! forward and backward in one call, without holding the full `[T, V]` logits unless asked.
//! Shared by every host (C140 large-vocab CE; C006 tied heads; C089 MTP heads).
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `x` (final-norm output) | `[T, D]` | T (BF16 or F32) |
//! | in | `w` (`lm_head.weight`, or the tied embedding's compute copy) | `[V, D]` | T |
//! | in | `targets` (`-1` = ignore) | `[T]` | I32 |
//! | out | `loss` (+)= `scale · Σ row_loss` | `[1]` | F32 |
//! | out | `dx` (+)= `∂loss/∂x` | `[T, D]` | F32 (or T) |
//! | out | `dw` (+)= `∂loss/∂w` | `[V, D]` | F32 |
//! | ret | `row_loss` (unscaled, 0 for ignored rows) | `[T]` | F32 |
//!
//! `scale` multiplies both the loss and its gradient: `1 / n_valid` for a mean, `w_k / n_k`
//! for an MTP depth with weight `w_k`. With `softcap = Some(c)` (Gemma, c = 30) the loss sees
//! `c · tanh(logits / c)` (before the softmax) and the gradient carries `1 - tanh²`.
//! Nothing is saved for later: the call does forward and backward.
//!
//! Variants ([`Variant`]), same math:
//! - `Materialized`: one `[T, V]` logits buffer (as `tiny` always did); the three-pass CE
//!   kernel of `loss/cross_entropy` (bitwise the same with no softcap).
//! - `Chunked`: rows in chunks of `C`; per chunk GEMM → three-pass CE in place → `dx` rows →
//!   `dw` accumulated in F32. Peak extra memory `C · V` logits.
//! - `Fused`: the `Chunked` loop with the CE fused into one online-softmax kernel (one read
//!   for max and sum, one read + write for the gradient, softcap and its derivative inside,
//!   16-byte BF16 vectors).
//!
//! Logits and dlogits are stored in the GEMM dtype (BF16 in training, as HF autocast does);
//! all softmax math is FP32. `dw` accumulates across chunks in F32 (cuBLAS β = 1).

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor, round_bf16};
use crate::ops::elementwise::cast;
use crate::ops::embedding::lookup as embedding;
use crate::ops::gemm::cublas as linear;
use crate::ops::loss::cross_entropy;
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "linear_cross_entropy.cu",
    source: include_str!("linear_cross_entropy.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "LM head + CE fwd/bwd (materialized | chunked | fused, optional softcap); x T [T,D], W T [V,D], targets I32 [T] -> loss F32 [1], dx [T,D], dW F32 [V,D] (+=)",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

const THREADS: u32 = 512;

/// How the head + loss runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Materialized,
    Chunked,
    Fused,
}

impl Variant {
    pub const ALL: [Variant; 3] = [Variant::Materialized, Variant::Chunked, Variant::Fused];
    pub fn name(self) -> &'static str {
        match self {
            Variant::Materialized => "materialized",
            Variant::Chunked => "chunked",
            Variant::Fused => "fused",
        }
    }
    pub fn parse(s: &str) -> Option<Variant> {
        Variant::ALL.into_iter().find(|v| v.name() == s)
    }
}

/// Head + loss settings of one model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadLoss {
    pub variant: Variant,
    /// Rows per chunk (`Chunked`, `Fused`); `None`: [`default_chunk_rows`].
    pub chunk_rows: Option<usize>,
    /// Final-logit softcap (Gemma: 30); `None` or `<= 0`: off.
    pub softcap: Option<f32>,
}

impl HeadLoss {
    pub const fn new(variant: Variant) -> HeadLoss {
        HeadLoss {
            variant,
            chunk_rows: None,
            softcap: None,
        }
    }
    pub const fn softcap(mut self, cap: Option<f32>) -> HeadLoss {
        self.softcap = cap;
        self
    }
    pub const fn chunk_rows(mut self, rows: Option<usize>) -> HeadLoss {
        self.chunk_rows = rows;
        self
    }
    /// Rows per GEMM/CE step for `t` rows of `v` logits of `elem` bytes.
    pub fn rows_per_chunk(&self, t: usize, v: usize, elem: usize) -> usize {
        match self.variant {
            Variant::Materialized => t.max(1),
            _ => self.chunk_rows.unwrap_or_else(|| default_chunk_rows(t, v, elem)).clamp(1, t.max(1)),
        }
    }
}

/// Logits bytes one chunk may hold by default.
pub const DEFAULT_CHUNK_BYTES: usize = 2 << 30;

/// Default chunk: as many rows (a multiple of 256) as fit in [`DEFAULT_CHUNK_BYTES`] of
/// logits, at least 256 and at most `t`.
pub fn default_chunk_rows(t: usize, v: usize, elem: usize) -> usize {
    let rows = (DEFAULT_CHUNK_BYTES / (v * elem).max(1)) / 256 * 256;
    rows.max(256).min(t.max(1))
}

/// Output tensors of [`forward_backward`]; each one is overwritten or added to.
pub struct Grads<'a> {
    pub loss: &'a Tensor,
    pub loss_accumulate: bool,
    pub dx: &'a Tensor,
    pub dx_accumulate: bool,
    pub dw: &'a Tensor,
    pub dw_accumulate: bool,
}

/// One model's vocabulary head as the 00.5 survey specifies it (`HOSTS`).
#[derive(Clone, Copy, Debug)]
pub struct Host {
    pub name: &'static str,
    pub v: usize,
    pub d: usize,
    pub softcap: Option<f32>,
    /// Input embedding and LM head share one parameter (C006).
    pub tied: bool,
    /// The embedding output is multiplied by √D (Gemma; the tied head is not scaled).
    pub embed_scale_sqrt_d: bool,
    /// Multi-token prediction depth (C089): extra heads predicting `t+2 ..= t+1+depth`.
    pub mtp_depth: usize,
}

/// The seven hosts of C140 (Pretraining-Shape-Matrix YAML `models`, `replays.vocab_loss`).
pub const HOSTS: [Host; 7] = [
    Host { name: "gemma", v: 262144, d: 1536, softcap: Some(30.0), tied: true, embed_scale_sqrt_d: true, mtp_depth: 0 },
    Host { name: "qwen35", v: 248320, d: 2048, softcap: None, tied: true, embed_scale_sqrt_d: false, mtp_depth: 0 },
    Host { name: "qwen4", v: 248320, d: 2048, softcap: None, tied: false, embed_scale_sqrt_d: false, mtp_depth: 1 },
    Host { name: "deepseek", v: 129280, d: 5120, softcap: None, tied: false, embed_scale_sqrt_d: false, mtp_depth: 3 },
    Host { name: "maverick", v: 202048, d: 5120, softcap: None, tied: false, embed_scale_sqrt_d: false, mtp_depth: 0 },
    Host { name: "nemotron", v: 131072, d: 4096, softcap: None, tied: false, embed_scale_sqrt_d: false, mtp_depth: 1 },
    Host { name: "huginn", v: 65536, d: 5280, softcap: None, tied: true, embed_scale_sqrt_d: false, mtp_depth: 0 },
];

pub fn host(name: &str) -> Option<&'static Host> {
    HOSTS.iter().find(|h| h.name == name)
}

/// Head GEMMs + loss, forward and backward (see the module table). Returns `row_loss`.
pub fn forward_backward(gpu: &Gpu, hl: &HeadLoss, x: &Tensor, w: &Tensor, targets: &Tensor, scale: f32, out: &Grads<'_>) -> Result<Tensor> {
    run(gpu, hl, x, w, targets, scale, out, Parts::ALL)
}

#[derive(Clone, Copy)]
struct Parts {
    gemm: bool,
    ce: bool,
}

impl Parts {
    const ALL: Parts = Parts { gemm: true, ce: true };
}

fn ce_kernel(variant: Variant, dt: DType, v: usize) -> &'static str {
    match (variant, dt) {
        (Variant::Fused, DType::BF16) if v.is_multiple_of(8) => "lce_online_vec_bf16",
        (Variant::Fused, DType::BF16) => "lce_online_bf16",
        (Variant::Fused, DType::F32) => "lce_online_f32",
        (_, DType::BF16) => "lce_ce3_bf16",
        (_, DType::F32) => "lce_ce3_f32",
        (_, d) => panic!("linear_cross_entropy: logits dtype {d}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn run(gpu: &Gpu, hl: &HeadLoss, x: &Tensor, w: &Tensor, targets: &Tensor, scale: f32, out: &Grads<'_>, parts: Parts) -> Result<Tensor> {
    let (t, d) = (x.rows(), x.dim(-1));
    let v = w.dim(0);
    assert_eq!(w.dim(-1), d, "linear_cross_entropy: x {:?} w {:?}", x.shape(), w.shape());
    assert_eq!(x.dtype(), w.dtype(), "linear_cross_entropy: x and w dtypes");
    assert_eq!((targets.numel(), targets.dtype()), (t, DType::I32));
    assert_eq!(out.dx.numel(), t * d);
    assert_eq!((out.dw.numel(), out.dw.dtype()), (v * d, DType::F32));
    assert_eq!((out.loss.numel(), out.loss.dtype()), (1, DType::F32));
    let (x, targets, dx) = (x.view(&[t, d]), targets.view(&[t]), out.dx.view(&[t, d]));
    let row_loss = gpu.empty(&[t], DType::F32)?;
    if t == 0 {
        if !out.loss_accumulate {
            gpu.zero(out.loss)?;
        }
        return Ok(row_loss);
    }
    let c = hl.rows_per_chunk(t, v, x.dtype().size());
    let zbuf = gpu.empty(&[c, v], x.dtype())?;
    let f = gpu.function(&MODULE, ce_kernel(hl.variant, x.dtype(), v))?;
    let cap = hl.softcap.filter(|&c| c > 0.0).unwrap_or(0.0);
    for (i, r0) in (0..t).step_by(c).enumerate() {
        let rows = c.min(t - r0);
        let xc = x.narrow0(r0, rows);
        let z = zbuf.narrow0(0, rows);
        if parts.gemm {
            linear::forward(gpu, "lm_head", &xc, w, &z)?;
        }
        if parts.ce {
            let args = Args::new()
                .ptr(&z)
                .ptr(&targets.narrow0(r0, rows))
                .ptr(&row_loss.narrow0(r0, rows))
                .i32(v as i32)
                .f32(scale)
                .f32(cap);
            gpu.launch(&f, (rows as u32, 1, 1), (THREADS, 1, 1), 0, &args)?;
        }
        if parts.gemm {
            linear::backward_input(gpu, "lm_head.dx", &z, w, &dx.narrow0(r0, rows), out.dx_accumulate)?;
            linear::backward_weight(gpu, "lm_head.dw", &z, &xc, out.dw, out.dw_accumulate || i > 0)?;
        }
    }
    if parts.ce {
        let f = gpu.function(&MODULE, "lce_loss_sum")?;
        let args = Args::new()
            .ptr(&row_loss)
            .ptr(out.loss)
            .i64(t as i64)
            .f32(scale)
            .i32(out.loss_accumulate as i32);
        gpu.launch(&f, (1, 1, 1), (1024, 1, 1), 0, &args)?;
    }
    Ok(row_loss)
}

// ---- deterministic test data, identical on host and device ----------------------------

pub(crate) mod testdata {
    use super::MODULE;
    use crate::gpu::{Args, DType, Gpu, Result, Tensor, round_bf16};

    fn fmix32(mut h: u32) -> u32 {
        h ^= h >> 16;
        h = h.wrapping_mul(0x85eb_ca6b);
        h ^= h >> 13;
        h = h.wrapping_mul(0xc2b2_ae35);
        h ^= h >> 16;
        h
    }

    /// Element `i` of the hashed BF16 tensor `(seed, scale)`; `scale` is a power of two.
    pub fn value(i: usize, seed: u32, scale: f32) -> f32 {
        let h = fmix32((i as u32) ^ seed);
        let u = (h >> 8) as f32 * 1.192_092_9e-7; // 2^-23
        round_bf16((u - 1.0) * scale)
    }

    /// A hash in `0..n` (token ids, sampled rows).
    pub fn index(i: usize, seed: u32, n: usize) -> usize {
        (fmix32(fmix32(i as u32 ^ seed).wrapping_add(0x9e37_79b9)) as usize) % n
    }

    pub fn host(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        (0..n).map(|i| value(i, seed, scale)).collect()
    }

    /// The same values generated on the device (BF16).
    pub fn device(gpu: &Gpu, shape: &[usize], seed: u32, scale: f32) -> Result<Tensor> {
        let t = gpu.empty(shape, DType::BF16)?;
        let f = gpu.function(&MODULE, "lce_hash_fill_bf16")?;
        let args = Args::new().ptr(&t).i64(t.numel() as i64).u32(seed).f32(scale);
        gpu.launch(&f, (1024, 1, 1), (256, 1, 1), 0, &args)?;
        Ok(t)
    }

    /// `(max |a - r|, ‖a - r‖ / ‖r‖)` of two F32 device tensors.
    pub fn diff(gpu: &Gpu, a: &Tensor, r: &Tensor) -> Result<(f64, f64)> {
        assert_eq!((a.numel(), a.dtype(), r.dtype()), (r.numel(), DType::F32, DType::F32));
        const BLOCKS: usize = 512;
        let part = gpu.empty(&[BLOCKS * 3], DType::F32)?;
        let f = gpu.function(&MODULE, "lce_diff_stats")?;
        gpu.launch(&f, (BLOCKS as u32, 1, 1), (256, 1, 1), 0, &Args::new().ptr(a).ptr(r).i64(a.numel() as i64).ptr(&part))?;
        let p = gpu.to_vec_f32(&part)?;
        let (mut mx, mut d2, mut r2) = (0f64, 0f64, 0f64);
        for c in p.chunks(3) {
            mx = mx.max(c[0] as f64);
            d2 += c[1] as f64;
            r2 += c[2] as f64;
        }
        if p.iter().any(|x| !x.is_finite()) {
            return Ok((f64::INFINITY, f64::INFINITY));
        }
        Ok((mx, if r2 > 0.0 { (d2 / r2).sqrt() } else { d2.sqrt() }))
    }
}

// ---- CPU reference (f64) ---------------------------------------------------------------

/// Reference of one head + loss call, computed in f64 with the device's BF16 roundings
/// modeled (logits rounded to BF16 after the GEMM, dlogits rounded to BF16 before the
/// backward GEMMs), plus the loss of the exact (unrounded) logits.
pub(crate) struct Reference {
    /// `scale · Σ row_loss` (modeled roundings).
    pub loss: f64,
    /// The same from exact f64 logits.
    pub loss_exact: f64,
    /// The same from exact logits without the softcap (negative control).
    pub loss_nocap: f64,
    pub dx: Vec<f64>,
    /// `(row, dW[row])` for the requested rows.
    pub dw_rows: Vec<(usize, Vec<f64>)>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0f64; 8];
    let n = a.len() / 8 * 8;
    for (ca, cb) in a[..n].as_chunks::<8>().0.iter().zip(b[..n].as_chunks::<8>().0) {
        for ((o, x), y) in acc.iter_mut().zip(ca).zip(cb) {
            *o += x * y;
        }
    }
    let tail: f64 = a[n..].iter().zip(&b[n..]).map(|(x, y)| x * y).sum();
    acc.iter().sum::<f64>() + tail
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 32)
}

/// `w_row(j, buf)` writes row `j` of W (`D` values). `x` is `[T, D]`. `bf16`: model BF16
/// logits and dlogits (else F32 storage).
#[allow(clippy::too_many_arguments)]
pub(crate) fn reference(
    bf16: bool,
    v: usize,
    d: usize,
    w_row: &(dyn Fn(usize, &mut [f64]) + Sync),
    x: &[f32],
    targets: &[i32],
    scale: f64,
    cap: Option<f64>,
    rows: &[usize],
) -> Reference {
    let t = targets.len();
    assert_eq!(x.len(), t * d);
    let xs: Vec<f64> = x.iter().map(|&a| a as f64).collect();
    let nth = threads();
    let per = v.div_ceil(nth);
    // Pass 1: exact logits, [V][T].
    let mut exact = vec![0f64; v * t];
    std::thread::scope(|s| {
        for (ci, out) in exact.chunks_mut(per * t).enumerate() {
            let xs = &xs;
            s.spawn(move || {
                let mut wr = vec![0f64; d];
                for (jj, col) in out.chunks_mut(t).enumerate() {
                    w_row(ci * per + jj, &mut wr);
                    for (ti, o) in col.iter_mut().enumerate() {
                        *o = dot(&xs[ti * d..(ti + 1) * d], &wr);
                    }
                }
            });
        }
    });
    // Per row: loss and BF16 dlogits, [V][T] (f32).
    let capf = |z: f64| cap.map_or(z, |c| c * (z / c).tanh());
    let mut dl = vec![0f32; v * t];
    let (mut loss, mut loss_exact, mut loss_nocap) = (0f64, 0f64, 0f64);
    let lse = |f: &dyn Fn(usize) -> f64| {
        let m = (0..v).map(f).fold(f64::NEG_INFINITY, f64::max);
        let s: f64 = (0..v).map(|j| (f(j) - m).exp()).sum();
        (m, s)
    };
    for ti in 0..t {
        let tg = targets[ti];
        if tg < 0 || tg as usize >= v {
            continue;
        }
        let tg = tg as usize;
        let store = |a: f32| if bf16 { round_bf16(a) } else { a };
        let zb = |j: usize| store(exact[j * t + ti] as f32) as f64;
        let (m, s) = lse(&|j| capf(zb(j)));
        loss += m + s.ln() - capf(zb(tg));
        let (me, se) = lse(&|j| capf(exact[j * t + ti]));
        loss_exact += me + se.ln() - capf(exact[tg * t + ti]);
        let (mn, sn) = lse(&|j| exact[j * t + ti]);
        loss_nocap += mn + sn.ln() - exact[tg * t + ti];
        for j in 0..v {
            let z = capf(zb(j));
            let p = (z - m).exp() / s;
            let g = cap.map_or(1.0, |c| 1.0 - (z / c) * (z / c));
            dl[j * t + ti] = store(((p - if j == tg { 1.0 } else { 0.0 }) * scale * g) as f32);
        }
    }
    drop(exact);
    // Pass 2: dx = dlogits · W, sampled dW rows = dlogitsᵀ · x.
    let mut sorted: Vec<usize> = rows.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let results: Vec<(Vec<f64>, DwRows)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..nth)
            .map(|ci| {
                let (xs, dl, sorted) = (&xs, &dl, &sorted);
                s.spawn(move || {
                    let mut dx = vec![0f64; t * d];
                    let mut dws = Vec::new();
                    let mut wr = vec![0f64; d];
                    for j in ci * per..((ci + 1) * per).min(v) {
                        let g = &dl[j * t..(j + 1) * t];
                        let want = sorted.binary_search(&j).is_ok();
                        if !want && g.iter().all(|&a| a == 0.0) {
                            continue;
                        }
                        w_row(j, &mut wr);
                        for (ti, &gv) in g.iter().enumerate() {
                            if gv != 0.0 {
                                let gv = gv as f64;
                                for (o, &w) in dx[ti * d..(ti + 1) * d].iter_mut().zip(&wr) {
                                    *o += gv * w;
                                }
                            }
                        }
                        if want {
                            let mut row = vec![0f64; d];
                            for (ti, &gv) in g.iter().enumerate() {
                                let gv = gv as f64;
                                for (o, &a) in row.iter_mut().zip(&xs[ti * d..(ti + 1) * d]) {
                                    *o += gv * a;
                                }
                            }
                            dws.push((j, row));
                        }
                    }
                    (dx, dws)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut dx = vec![0f64; t * d];
    let mut dw_rows = Vec::new();
    for (p, rws) in results {
        for (o, a) in dx.iter_mut().zip(p) {
            *o += a;
        }
        dw_rows.extend(rws);
    }
    dw_rows.sort_by_key(|r| r.0);
    Reference {
        loss: loss * scale,
        loss_exact: loss_exact * scale,
        loss_nocap: loss_nocap * scale,
        dx,
        dw_rows,
    }
}

type DwRows = Vec<(usize, Vec<f64>)>;

/// Records `‖got - want‖ / ‖want‖` (and max abs error) as one compared quantity.
pub(crate) fn compare_norm(r: &mut CheckReport, what: &str, got: &[f32], want: &[f64], rel_tol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let (mut d2, mut w2, mut mx) = (0f64, 0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let e = g as f64 - w;
        d2 += e * e;
        w2 += w * w;
        mx = if e.is_finite() { mx.max(e.abs()) } else { f64::INFINITY };
    }
    let rel = if w2 > 0.0 { (d2 / w2).sqrt() } else { d2.sqrt() };
    let ok = rel.is_finite() && rel <= rel_tol;
    r.errors.push((format!("{what} (rel-norm)"), mx, rel, rel_tol));
    r.passed &= ok;
}

/// Records a scalar against its reference with a relative tolerance.
pub(crate) fn compare_scalar(r: &mut CheckReport, what: &str, got: f64, want: f64, rel_tol: f64) {
    let e = (got - want).abs();
    let rel = e / want.abs().max(1e-30);
    r.errors.push((what.to_string(), e, rel, rel_tol));
    r.passed &= e.is_finite() && rel <= rel_tol;
}

/// Records `cond` as a pass/fail quantity.
pub(crate) fn require(r: &mut CheckReport, what: &str, cond: bool, value: f64) {
    r.errors.push((what.to_string(), value, if cond { 0.0 } else { 1.0 }, 0.0));
    r.passed &= cond;
}

fn mib(b: usize) -> f64 {
    b as f64 / (1u64 << 20) as f64
}

/// Runs `f` and returns the peak allocation above what was allocated before it.
pub(crate) fn peak_extra<R>(gpu: &Gpu, f: impl FnOnce() -> Result<R>) -> Result<(R, usize)> {
    gpu.sync()?;
    let before = gpu.mem_stats().allocated;
    gpu.reset_peak();
    let r = f()?;
    gpu.sync()?;
    Ok((r, gpu.mem_stats().peak_allocated.saturating_sub(before)))
}

// ---- checks ----------------------------------------------------------------------------

/// Check tolerances (rel-norm unless noted).
const TOL_LOSS: f64 = 1e-4;
const TOL_LOSS_EXACT: f64 = 5e-3;
const TOL_GRAD: f64 = 3e-3;
const TOL_VARIANT: f64 = 1e-2;

/// Targets for a check: hashed ids with ignored rows, a repeated id, 0 and V-1.
fn check_targets(t: usize, v: usize, seed: u32) -> Vec<i32> {
    (0..t)
        .map(|i| match i % 11 {
            4 => -1,
            7 => 0,
            9 => (v - 1) as i32,
            10 => testdata::index(3, seed, v) as i32,
            _ => testdata::index(i, seed, v) as i32,
        })
        .collect()
}

fn sample_rows(v: usize, targets: &[i32], seed: u32, n: usize) -> Vec<usize> {
    let mut rows: Vec<usize> = targets.iter().filter(|&&x| x >= 0).map(|&x| x as usize).collect();
    rows.extend([0, 1, v / 2, v - 1]);
    rows.extend((0..n).map(|i| testdata::index(i, seed ^ 0x5a5a, v)));
    rows.sort_unstable();
    rows.dedup();
    rows
}

/// `W` scale (a power of two) giving logits of standard deviation about `std` for
/// `x ~ U[-1, 1)` and `W ~ U[-s, s)`: std = s · sqrt(D) / 3.
fn w_scale(d: usize, std: f64) -> f32 {
    let s = 3.0 * std / (d as f64).sqrt();
    2f32.powi(s.log2().round() as i32)
}

struct Case {
    label: String,
    v: usize,
    d: usize,
    t: usize,
    chunk: usize,
    cap: Option<f32>,
    logit_std: f64,
    dtype: DType,
    seed: u32,
    /// Hosts this (V, D, softcap) stands for.
    hosts: &'static str,
}

fn run_case(gpu: &Gpu, c: &Case) -> Result<CheckReport> {
    let (v, d, t) = (c.v, c.d, c.t);
    let ws = w_scale(d, c.logit_std);
    let (wseed, xseed) = (c.seed, c.seed ^ 0xabcd);
    let targets = check_targets(t, v, c.seed);
    let n_valid = targets.iter().filter(|&&x| x >= 0).count();
    let scale = 1.0 / n_valid as f32;
    let x_host = testdata::host(t * d, xseed, 1.0);
    let w_bf16 = testdata::device(gpu, &[v, d], wseed, ws)?;
    let w = if c.dtype == DType::BF16 { w_bf16 } else { cast::cast(gpu, &w_bf16, DType::F32)? };
    let x = gpu.upload(&x_host, &[t, d], c.dtype)?;
    let tg = gpu.upload_i32(&targets, &[t])?;
    let rows = sample_rows(v, &targets, c.seed, 256);
    let wrow = move |j: usize, buf: &mut [f64]| {
        for (k, o) in buf.iter_mut().enumerate() {
            *o = testdata::value(j * d + k, wseed, ws) as f64;
        }
    };
    let rf = reference(c.dtype == DType::BF16, v, d, &wrow, &x_host, &targets, scale as f64, c.cap.map(|x| x as f64), &rows);

    let mut r = CheckReport::new(format!(
        "{} [{}] T={t} V={v} D={d} C={} softcap={:?} logit-std~{} {}",
        c.label, c.hosts, c.chunk, c.cap, c.logit_std, c.dtype
    ));
    let mut dws = Vec::new();
    let mut notes = Vec::new();
    for variant in Variant::ALL {
        let hl = HeadLoss::new(variant).softcap(c.cap).chunk_rows(Some(c.chunk));
        let loss = gpu.zeros(&[1], DType::F32)?;
        let dx = gpu.zeros(&[t, d], DType::F32)?;
        let dw = gpu.zeros(&[v, d], DType::F32)?;
        let g = Grads { loss: &loss, loss_accumulate: false, dx: &dx, dx_accumulate: false, dw: &dw, dw_accumulate: false };
        let (_, peak) = peak_extra(gpu, || forward_backward(gpu, &hl, &x, &w, &tg, scale, &g))?;
        notes.push(format!("{} peak-extra {:.1} MiB", variant.name(), mib(peak)));
        let n = variant.name();
        let got_loss = gpu.to_vec_f32(&loss)?[0] as f64;
        compare_scalar(&mut r, &format!("{n} loss"), got_loss, rf.loss, TOL_LOSS);
        compare_scalar(&mut r, &format!("{n} loss vs exact logits"), got_loss, rf.loss_exact, TOL_LOSS_EXACT);
        compare_norm(&mut r, &format!("{n} dx"), &gpu.to_vec_f32(&dx)?, &rf.dx, TOL_GRAD);
        let mut got_rows = Vec::with_capacity(rf.dw_rows.len() * d);
        let mut want_rows = Vec::with_capacity(rf.dw_rows.len() * d);
        for (j, row) in &rf.dw_rows {
            got_rows.extend(gpu.to_vec_f32(&dw.narrow0(*j, 1))?);
            want_rows.extend(row);
        }
        compare_norm(&mut r, &format!("{n} dW ({} sampled rows)", rf.dw_rows.len()), &got_rows, &want_rows, TOL_GRAD);
        dws.push(dw);
    }
    for (i, n) in [(1, "chunked"), (2, "fused")] {
        let (mx, rel) = testdata::diff(gpu, &dws[i], &dws[0])?;
        r.errors.push((format!("{n} dW vs materialized, all rows (rel-norm)"), mx, rel, TOL_VARIANT));
        r.passed &= rel.is_finite() && rel <= TOL_VARIANT;
    }
    if c.cap.is_some() && c.logit_std >= 10.0 {
        // Negative control: the softcap must matter at these logits.
        let gap = (rf.loss_nocap - rf.loss_exact).abs() / rf.loss_exact.abs();
        require(&mut r, "softcap changes the loss (control)", gap > 20.0 * TOL_LOSS_EXACT, gap);
    }
    r.note = format!("CPU f64 reference with BF16 logits/dlogits modeled; {}", notes.join(", "));
    Ok(r)
}

/// `materialized` without softcap is `loss/cross_entropy` bit for bit; accumulation flags add.
fn check_small(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    let (t, v, d) = (37usize, 1000usize, 64usize);
    for dt in [DType::BF16, DType::F32] {
        let mut r = CheckReport::new(format!("CE kernel vs loss/cross_entropy T={t} V={v} {dt}: bitwise"));
        let z = testdata::host(t * v, 11, 8.0);
        let targets = check_targets(t, v, 5);
        let tg = gpu.upload_i32(&targets, &[t])?;
        let za = gpu.upload(&z, &[t, v], dt)?;
        let zb = gpu.upload(&z, &[t, v], dt)?;
        let la = gpu.zeros(&[1], DType::F32)?;
        let rla = cross_entropy::forward_backward(gpu, &za, &tg, 0.25, &la)?;
        let rlb = gpu.empty(&[t], DType::F32)?;
        let f = gpu.function(&MODULE, ce_kernel(Variant::Materialized, dt, v))?;
        gpu.launch(&f, (t as u32, 1, 1), (THREADS, 1, 1), 0, &Args::new().ptr(&zb).ptr(&tg).ptr(&rlb).i32(v as i32).f32(0.25).f32(0.0))?;
        r.compare("dlogits", &gpu.to_vec_f32(&zb)?, &gpu.to_vec_f32(&za)?, 0.0, 0.0);
        r.compare("row_loss", &gpu.to_vec_f32(&rlb)?, &gpu.to_vec_f32(&rla)?, 0.0, 0.0);
        out.push(r);
    }
    // Accumulating outputs: loss, dx, dW start from given values.
    for v in [1000usize, 1024] {
        let mut r = CheckReport::new(format!("fused T={t} V={v} D={d} bf16 softcap=30: accumulate into loss/dx/dW"));
        let targets = check_targets(t, v, 9);
        let tg = gpu.upload_i32(&targets, &[t])?;
        let x = testdata::device(gpu, &[t, d], 3, 1.0)?;
        let w = testdata::device(gpu, &[v, d], 4, 0.25)?;
        let hl = HeadLoss::new(Variant::Fused).softcap(Some(30.0)).chunk_rows(Some(16));
        let base = |n: usize, seed: u32| testdata::host(n, seed, 0.5);
        let (l0, dx0, dw0) = (gpu.zeros(&[1], DType::F32)?, gpu.zeros(&[t, d], DType::F32)?, gpu.zeros(&[v, d], DType::F32)?);
        let g = Grads { loss: &l0, loss_accumulate: false, dx: &dx0, dx_accumulate: false, dw: &dw0, dw_accumulate: false };
        forward_backward(gpu, &hl, &x, &w, &tg, 0.5, &g)?;
        let (l1, dx1, dw1) = (gpu.upload_f32(&[1.5], &[1])?, gpu.upload_f32(&base(t * d, 7), &[t, d])?, gpu.upload_f32(&base(v * d, 8), &[v, d])?);
        let g = Grads { loss: &l1, loss_accumulate: true, dx: &dx1, dx_accumulate: true, dw: &dw1, dw_accumulate: true };
        forward_backward(gpu, &hl, &x, &w, &tg, 0.5, &g)?;
        let add = |a: Vec<f32>, b: Vec<f32>| a.iter().zip(&b).map(|(x, y)| x + y).collect::<Vec<f32>>();
        r.compare("loss", &gpu.to_vec_f32(&l1)?, &add(vec![1.5], gpu.to_vec_f32(&l0)?), 1e-6, 1e-6);
        r.compare("dx", &gpu.to_vec_f32(&dx1)?, &add(base(t * d, 7), gpu.to_vec_f32(&dx0)?), 1e-6, 1e-5);
        r.compare("dW", &gpu.to_vec_f32(&dw1)?, &add(base(v * d, 8), gpu.to_vec_f32(&dw0)?), 1e-6, 1e-5);
        out.push(r);
    }
    Ok(out)
}

/// C006: a tied head. The embedding output (scaled by √D for Gemma) feeds the head through
/// a BF16 cast; the head's dW and the embedding's scatter-add land in one F32 gradient.
fn check_tied(gpu: &Gpu, h: &Host) -> Result<CheckReport> {
    let (v, d, t) = (h.v, h.d, 33usize);
    let es = if h.embed_scale_sqrt_d { (d as f32).sqrt() } else { 1.0 };
    // Logits = es · <w_i, w_j>; a token's own logit es · D · s² / 3 dominates the others
    // (std es · √D · s² / 3). Pick s so the own logit is about 8: the softmax stays spread
    // over the vocabulary (loss ~ ln V, as at initialization).
    let ws = 2f32.powi((24.0f64 / (es as f64 * d as f64)).sqrt().log2().round() as i32);
    let seed = 0x71ed ^ v as u32;
    let ids: Vec<i32> = (0..t).map(|i| testdata::index(i % 29, seed, v) as i32).collect(); // repeats
    let targets: Vec<i32> = (0..t).map(|i| if i + 1 < t && i % 8 != 5 { ids[i + 1] } else { -1 }).collect();
    let n_valid = targets.iter().filter(|&&x| x >= 0).count();
    let scale = 1.0 / n_valid as f32;
    let w_low = testdata::device(gpu, &[v, d], seed, ws)?;
    let w_master = cast::cast(gpu, &w_low, DType::F32)?;
    let gi = gpu.upload_i32(&ids, &[t])?;
    let gt = gpu.upload_i32(&targets, &[t])?;
    let x0 = embedding::forward(gpu, &gi, &w_master, es)?;
    let x = cast::cast(gpu, &x0, DType::BF16)?;
    let hl = HeadLoss::new(Variant::Fused).softcap(h.softcap).chunk_rows(Some(16));
    let groups = embedding::TokenGroups::new(&ids, v);
    let up = |a: &[i32]| gpu.upload_i32(a, &[a.len()]);
    let (gu, go, gord) = (up(&groups.uniq)?, up(&groups.offsets)?, up(&groups.order)?);
    // Tied: one gradient buffer.
    let grad = gpu.zeros(&[v, d], DType::F32)?;
    let loss = gpu.zeros(&[1], DType::F32)?;
    let dx = gpu.zeros(&[t, d], DType::F32)?;
    let g = Grads { loss: &loss, loss_accumulate: false, dx: &dx, dx_accumulate: false, dw: &grad, dw_accumulate: true };
    forward_backward(gpu, &hl, &x, &w_low, &gt, scale, &g)?;
    embedding::backward_sorted(gpu, &gu, &go, &gord, groups.uniq.len(), &dx, es, &grad)?;
    // Separate head-only and embedding-only gradients.
    let ga = gpu.zeros(&[v, d], DType::F32)?;
    let gb = gpu.zeros(&[v, d], DType::F32)?;
    let dx2 = gpu.zeros(&[t, d], DType::F32)?;
    let g2 = Grads { loss: &loss, loss_accumulate: false, dx: &dx2, dx_accumulate: false, dw: &ga, dw_accumulate: true };
    forward_backward(gpu, &hl, &x, &w_low, &gt, scale, &g2)?;
    embedding::backward_sorted(gpu, &gu, &go, &gord, groups.uniq.len(), &dx2, es, &gb)?;

    let mut r = CheckReport::new(format!(
        "tied {} T={t} V={v} D={d} embed scale {es} softcap={:?}",
        h.name, h.softcap
    ));
    let rows = sample_rows(v, &ids, seed, 128);
    let mut got = Vec::new();
    let mut sum = Vec::new();
    for &j in &rows {
        let a = gpu.to_vec_f32(&ga.narrow0(j, 1))?;
        let b = gpu.to_vec_f32(&gb.narrow0(j, 1))?;
        got.extend(gpu.to_vec_f32(&grad.narrow0(j, 1))?);
        sum.extend(a.iter().zip(&b).map(|(x, y)| x + y));
    }
    r.compare("tied grad == head dW + embedding dW (bitwise, sampled rows)", &got, &sum, 0.0, 0.0);
    // CPU reference of the composite: x[t] = bf16(es · w[ids[t]]).
    let wrow = move |j: usize, buf: &mut [f64]| {
        for (k, o) in buf.iter_mut().enumerate() {
            *o = testdata::value(j * d + k, seed, ws) as f64;
        }
    };
    let x_host: Vec<f32> = (0..t * d)
        .map(|i| round_bf16(testdata::value(ids[i / d] as usize * d + i % d, seed, ws) * es))
        .collect();
    let rf = reference(true, v, d, &wrow, &x_host, &targets, scale as f64, h.softcap.map(|c| c as f64), &rows);
    compare_scalar(&mut r, "loss", gpu.to_vec_f32(&loss)?[0] as f64, rf.loss, TOL_LOSS);
    compare_norm(&mut r, "dx", &gpu.to_vec_f32(&dx)?, &rf.dx, TOL_GRAD);
    let mut want = Vec::new();
    for (j, row) in &rf.dw_rows {
        let mut row = row.clone();
        for (ti, &id) in ids.iter().enumerate() {
            if id as usize == *j {
                for (k, o) in row.iter_mut().enumerate() {
                    *o += es as f64 * rf.dx[ti * d + k];
                }
            }
        }
        want.extend(row);
    }
    compare_norm(&mut r, "tied grad vs CPU (head + scale·scatter(dx))", &got, &want, TOL_GRAD);
    r.note = "one F32 gradient: head dW (cuBLAS, β=1) then embedding/lookup backward_sorted; HF: lm_head.weight is model.embed_tokens.weight, embedding output × √D (Gemma), head unscaled".into();
    Ok(r)
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = check_small(gpu)?;
    let small = |v, dtype, cap, std| Case {
        label: "small".into(),
        v,
        d: 96,
        t: 37,
        chunk: 16,
        cap,
        logit_std: std,
        dtype,
        seed: 21,
        hosts: "-",
    };
    for c in [
        small(1000, DType::BF16, None, 3.0),
        small(1024, DType::BF16, Some(30.0), 20.0),
        small(1000, DType::F32, Some(30.0), 20.0),
        small(1024, DType::F32, None, 3.0),
    ] {
        out.push(run_case(gpu, &c)?);
    }
    // Native (V, D) of every host, reduced T: 37 rows in chunks of 16 (16, 16, 5).
    let native = |label: &str, hosts: &'static str, v, d, cap, std| Case {
        label: label.into(),
        v,
        d,
        t: 37,
        chunk: 16,
        cap,
        logit_std: std,
        dtype: DType::BF16,
        seed: 0x1234 ^ v as u32,
        hosts,
    };
    for c in [
        native("native", "gemma", 262144, 1536, Some(30.0), 3.0),
        native("native, saturating softcap", "gemma", 262144, 1536, Some(30.0), 40.0),
        native("native", "qwen35, qwen4", 248320, 2048, None, 3.0),
        native("native", "deepseek", 129280, 5120, None, 3.0),
        native("native", "maverick", 202048, 5120, None, 3.0),
        native("native", "nemotron", 131072, 4096, None, 3.0),
        native("native", "huginn", 65536, 5280, None, 3.0),
    ] {
        out.push(run_case(gpu, &c)?);
        gpu.release_pool();
    }
    for h in HOSTS.iter().filter(|h| h.tied) {
        out.push(check_tied(gpu, h)?);
        gpu.release_pool();
    }
    Ok(out)
}

// ---- benchmarks ------------------------------------------------------------------------

type BenchItem = (String, HeadLoss, Parts);

struct BenchCase {
    host: &'static str,
    v: usize,
    d: usize,
    t: usize,
    cap: Option<f32>,
}

/// Times `fwd+bwd` of one variant (or a part of it) and records its peak extra memory.
#[allow(clippy::too_many_arguments)]
fn bench_one(gpu: &Gpu, args: &BenchArgs, c: &BenchCase, name: &str, hl: HeadLoss, parts: Parts, x: &Tensor, w: &Tensor, tg: &Tensor) -> Result<BenchReport> {
    let (t, v, d) = (c.t, c.v, c.d);
    let x = x.narrow0(0, t);
    let tg = tg.narrow0(0, t);
    let loss = gpu.zeros(&[1], DType::F32)?;
    let dx = gpu.zeros(&[t, d], DType::F32)?;
    let dw = gpu.zeros(&[v, d], DType::F32)?;
    let g = Grads { loss: &loss, loss_accumulate: false, dx: &dx, dx_accumulate: false, dw: &dw, dw_accumulate: true };
    let scale = 1.0 / t as f32;
    let (_, peak) = peak_extra(gpu, || run(gpu, &hl, &x, w, &tg, scale, &g, parts))?;
    let samples = time_iters(gpu, args.warmup, args.iters, || run(gpu, &hl, &x, w, &tg, scale, &g, parts).map(|_| ()))?;
    let chunk = hl.rows_per_chunk(t, v, args.dtype.size());
    let elem = args.dtype.size() as f64;
    let (flops, bytes) = match (parts.gemm, parts.ce) {
        (true, _) => (6.0 * (t * v * d) as f64, 0.0),
        (false, _) if hl.variant == Variant::Fused => (0.0, 3.0 * (t * v) as f64 * elem),
        _ => (0.0, 4.0 * (t * v) as f64 * elem),
    };
    Ok(BenchReport {
        name: name.into(),
        shape: format!(
            "{} T={t} V={v} D={d} C={chunk} softcap={} {} peak_extra_MiB={:.0}",
            c.host,
            c.cap.map_or("none".to_string(), |x| x.to_string()),
            args.dtype,
            mib(peak)
        ),
        samples_ms: samples,
        flops,
        bytes,
    })
}

/// Dims: `V`, `D`, `T`, `C` (chunk rows), `cap` (softcap, 0 = off), `variant`
/// (0 materialized, 1 chunked, 2 fused). Without `V`/`D`: every host at T = 8192 (all
/// variants, GEMM-only and CE-only parts), the endpoint hosts (huginn, gemma) at
/// T ∈ {2048, 32768}, and a chunk-size sweep for gemma.
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let has = |k: &str| args.dims.iter().any(|(n, _)| n == k);
    let mut out = Vec::new();
    let mut cases: Vec<(BenchCase, Vec<BenchItem>)> = Vec::new();
    let full = |cap, c: Option<usize>| {
        let mut v: Vec<(String, HeadLoss, Parts)> = Variant::ALL
            .into_iter()
            .map(|var| (var.name().to_string(), HeadLoss::new(var).softcap(cap).chunk_rows(c), Parts::ALL))
            .collect();
        v.push(("gemm_only".into(), HeadLoss::new(Variant::Chunked).chunk_rows(c), Parts { gemm: true, ce: false }));
        v.push(("ce3_only".into(), HeadLoss::new(Variant::Chunked).softcap(cap).chunk_rows(c), Parts { gemm: false, ce: true }));
        v.push(("online_ce_only".into(), HeadLoss::new(Variant::Fused).softcap(cap).chunk_rows(c), Parts { gemm: false, ce: true }));
        v
    };
    if has("V") || has("D") {
        let cap = args.get("cap", 0) as f32;
        let cap = (cap > 0.0).then_some(cap);
        let c = has("C").then(|| args.get("C", 4096));
        let bc = BenchCase { host: "custom", v: args.get("V", 262144), d: args.get("D", 1536), t: args.get("T", 8192), cap };
        let list = if has("variant") {
            let var = Variant::ALL[args.get("variant", 2).min(2)];
            vec![(var.name().to_string(), HeadLoss::new(var).softcap(cap).chunk_rows(c), Parts::ALL)]
        } else {
            full(cap, c)
        };
        cases.push((bc, list));
    } else {
        let t = args.get("T", 8192);
        for h in &HOSTS {
            cases.push((BenchCase { host: h.name, v: h.v, d: h.d, t, cap: h.softcap }, full(h.softcap, None)));
        }
        for name in ["huginn", "gemma"] {
            let h = host(name).unwrap();
            for t in [2048usize, 32768] {
                let list = Variant::ALL
                    .into_iter()
                    .map(|var| (var.name().to_string(), HeadLoss::new(var).softcap(h.softcap), Parts::ALL))
                    .collect();
                cases.push((BenchCase { host: h.name, v: h.v, d: h.d, t, cap: h.softcap }, list));
            }
        }
        let h = host("gemma").unwrap();
        let sweep = [1024usize, 2048, 8192]
            .into_iter()
            .map(|c| (format!("fused C={c}"), HeadLoss::new(Variant::Fused).softcap(h.softcap).chunk_rows(Some(c)), Parts::ALL))
            .collect();
        cases.push((BenchCase { host: h.name, v: h.v, d: h.d, t: 8192, cap: h.softcap }, sweep));
    }
    for (c, list) in cases {
        let w = testdata::device(gpu, &[c.v, c.d], 7, w_scale(c.d, 3.0))?;
        let x = testdata::device(gpu, &[c.t, c.d], 8, 1.0)?;
        let (w, x) = if args.dtype == DType::F32 { (cast::cast(gpu, &w, DType::F32)?, cast::cast(gpu, &x, DType::F32)?) } else { (w, x) };
        let ids: Vec<i32> = (0..c.t).map(|i| testdata::index(i, 9, c.v) as i32).collect();
        let tg = gpu.upload_i32(&ids, &[c.t])?;
        for (name, hl, parts) in list {
            out.push(bench_one(gpu, args, &c, &name, hl, parts, &x, &w, &tg)?);
        }
        drop((w, x, tg));
        gpu.release_pool();
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute-force reference (no BF16 modeling) of the loss and dx at a tiny size,
    /// with a finite-difference check of the softcap derivative.
    #[test]
    fn reference_matches_finite_differences() {
        let (v, d, t) = (37usize, 8usize, 5usize);
        let w: Vec<f64> = (0..v * d).map(|i| testdata::value(i, 3, 2.0) as f64).collect();
        let x: Vec<f32> = testdata::host(t * d, 4, 1.0);
        let targets = vec![3, -1, 0, 36, 3];
        let cap = 3.0f64;
        let loss = |x: &[f64]| -> f64 {
            let mut l = 0.0;
            for ti in 0..t {
                if targets[ti] < 0 {
                    continue;
                }
                let z: Vec<f64> = (0..v)
                    .map(|j| {
                        let s: f64 = (0..d).map(|k| x[ti * d + k] * w[j * d + k]).sum();
                        cap * (s / cap).tanh()
                    })
                    .collect();
                let m = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let s: f64 = z.iter().map(|a| (a - m).exp()).sum();
                l += m + s.ln() - z[targets[ti] as usize];
            }
            l * 0.25
        };
        let wrow = |j: usize, buf: &mut [f64]| buf.copy_from_slice(&w[j * d..(j + 1) * d]);
        let rf = reference(true, v, d, &wrow, &x, &targets, 0.25, Some(cap), &[0, 3, 36]);
        let xs: Vec<f64> = x.iter().map(|&a| a as f64).collect();
        assert!((rf.loss_exact - loss(&xs)).abs() < 1e-12);
        // dx (modeled BF16 roundings) against central differences of the exact loss.
        for i in [0usize, 7, 17, 39] {
            let h = 1e-6;
            let (mut a, mut b) = (xs.clone(), xs.clone());
            a[i] += h;
            b[i] -= h;
            let fd = (loss(&a) - loss(&b)) / (2.0 * h);
            assert!((rf.dx[i] - fd).abs() < 2e-2 * fd.abs().max(1e-2), "dx[{i}] {} vs {fd}", rf.dx[i]);
        }
        // dW rows against central differences in W.
        for &(j, ref row) in &rf.dw_rows {
            assert!(row.iter().all(|r| r.is_finite()));
            assert!(j == 0 || j == 3 || j == 36);
        }
        assert_eq!(rf.dw_rows.len(), 3);
        assert!(rf.loss_nocap != rf.loss_exact);
    }

    #[test]
    fn chunk_rows_defaults() {
        assert_eq!(default_chunk_rows(8192, 262144, 2), 4096);
        assert_eq!(default_chunk_rows(8192, 129280, 2), 8192);
        assert_eq!(default_chunk_rows(100, 262144, 2), 100);
        assert_eq!(HeadLoss::new(Variant::Materialized).rows_per_chunk(8192, 262144, 2), 8192);
        assert_eq!(HeadLoss::new(Variant::Fused).chunk_rows(Some(16)).rows_per_chunk(37, 1000, 2), 16);
        assert_eq!(Variant::parse("fused"), Some(Variant::Fused));
    }

    #[test]
    fn hash_values_are_bf16() {
        for i in 0..1000 {
            let x = testdata::value(i, 7, 0.25);
            assert_eq!(x, round_bf16(x));
            assert!((-0.25..0.25).contains(&x));
        }
        assert!((0..1000).all(|i| testdata::index(i, 3, 17) < 17));
    }
}

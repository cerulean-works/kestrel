//! `moe/grouped_gemm`: per-expert GEMMs over expert-contiguous rows (after
//! `moe/dispatch`), forward and both gradients, on cuBLAS.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `x` (rows of expert `e` are `offsets[e]..offsets[e+1]`) | `[R, K]` | T |
//! | in | `w`, [`Layout::OutIn`] (HF Qwen/DeepSeek/Nemotron `experts.*_proj`) | `[E, N, K]` | T |
//! | in | `w`, [`Layout::InOut`] (HF Llama 4 `experts.*_proj`) | `[E, K, N]` | T |
//! | out | `y` | `[R, N]` | T or F32 |
//!
//! Backward: `dx_e (+)= dy_e · W_e` (as `[m_e, K]`), `dW_e (+)= dy_eᵀ · x_e` (OutIn) or
//! `x_eᵀ · dy_e` (InOut), FP32 accumulation, output dtype free (F32 `dW` accumulates
//! straight into the engine's gradients). Empty experts are skipped; their `dW` is zeroed
//! when not accumulating. Saved state: `x` (for `dW`) and `w` (for `dx`).
//!
//! The group sizes live on the host ([`Groups`], filled from `moe/dispatch`'s counts, one
//! device-to-host copy per routing): `cublasGemmGroupedBatchedEx` takes host shape
//! arrays. Each call is one grouped cuBLAS call ([`GroupedPath::Grouped`]) or, when the
//! library lacks it / rejects the dtype combination / the caller forces it, one
//! `cublasGemmEx` per non-empty expert ([`GroupedPath::Loop`]).

use crate::blas::{GroupedPath, GroupedProblem};
use crate::gpu::{DType, Gpu, Result, Tensor};
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "per-expert GEMM over expert-contiguous rows (fwd, dX, dW) on cublasGemmGroupedBatchedEx or a per-expert loop; x T [R,K], W T [E,N,K]|[E,K,N]",
    modules: &[],
    check: Some(check),
    bench: Some(bench),
};

/// Expert weight layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// `[E, N, K]`: each expert is an `nn.Linear` weight (`y = x · W_eᵀ`).
    OutIn,
    /// `[E, K, N]`: `y = x · W_e` (Llama 4 `gate_up_proj`, `down_proj`).
    InOut,
}

/// Host-side row ranges of the experts plus device scratch for cuBLAS pointer arrays.
pub struct Groups {
    /// `offsets[e]..offsets[e+1]` are expert `e`'s rows; `E + 1` entries.
    pub offsets: Vec<usize>,
    ptrs: Tensor,
    /// Use one `cublasGemmEx` per expert instead of the grouped call.
    pub force_loop: bool,
}

impl Groups {
    pub fn from_offsets(gpu: &Gpu, offsets: Vec<usize>) -> Result<Groups> {
        assert!(offsets.len() >= 2 && offsets.windows(2).all(|w| w[0] <= w[1]));
        let e = offsets.len() - 1;
        Ok(Groups { ptrs: gpu.empty(&[6 * e], DType::I32)?, offsets, force_loop: false })
    }
    pub fn from_counts(gpu: &Gpu, counts: &[i32]) -> Result<Groups> {
        let mut off = vec![0usize];
        for &c in counts {
            off.push(off.last().unwrap() + c as usize);
        }
        Self::from_offsets(gpu, off)
    }
    pub fn experts(&self) -> usize {
        self.offsets.len() - 1
    }
    pub fn rows(&self) -> usize {
        *self.offsets.last().unwrap()
    }
    pub fn count(&self, e: usize) -> usize {
        self.offsets[e + 1] - self.offsets[e]
    }
}

fn expert_dims(w: &Tensor, layout: Layout) -> (usize, usize, usize) {
    assert_eq!(w.shape().len(), 3, "expert weights are [E, ., .], got {:?}", w.shape());
    let (e, a, b) = (w.dim(0), w.dim(1), w.dim(2));
    match layout {
        Layout::OutIn => (e, a, b), // (E, N, K)
        Layout::InOut => (e, b, a),
    }
}

#[allow(clippy::too_many_arguments)]
fn run(
    gpu: &Gpu,
    label: &'static str,
    g: &Groups,
    ta: bool,
    tb: bool,
    ab: DType,
    c: DType,
    beta: f32,
    probs: Vec<GroupedProblem>,
) -> Result<GroupedPath> {
    gpu.blas()?.gemm_grouped(gpu, label, ta, tb, ab, c, 1.0, beta, &probs, &g.ptrs, g.force_loop)
}

/// `y[rows_e] = x[rows_e] · W_eᵀ` (OutIn) or `· W_e` (InOut) for every expert.
pub fn forward(gpu: &Gpu, label: &'static str, g: &Groups, x: &Tensor, w: &Tensor, layout: Layout, y: &Tensor) -> Result<GroupedPath> {
    let (e, n, k) = expert_dims(w, layout);
    assert_eq!(g.experts(), e, "{label}: {} groups for {e} experts", g.experts());
    let r = g.rows();
    assert!(x.numel() == r * k && y.numel() == r * n, "{label}: x {:?} y {:?} R={r} K={k} N={n}", x.shape(), y.shape());
    assert_eq!(x.dtype(), w.dtype());
    let (xs, ws, ys) = (x.dtype().size() as u64, w.dtype().size() as u64, y.dtype().size() as u64);
    let probs = (0..e)
        .filter(|&i| g.count(i) > 0)
        .map(|i| {
            let o = g.offsets[i] as u64;
            GroupedProblem {
                m: g.count(i),
                n,
                k,
                a: x.ptr() + o * k as u64 * xs,
                lda: k,
                b: w.ptr() + (i * n * k) as u64 * ws,
                ldb: if layout == Layout::OutIn { k } else { n },
                c: y.ptr() + o * n as u64 * ys,
                ldc: n,
            }
        })
        .collect();
    run(gpu, label, g, false, layout == Layout::OutIn, x.dtype(), y.dtype(), 0.0, probs)
}

/// `dx[rows_e] (+)= dy[rows_e] · W_e` (OutIn) or `· W_eᵀ` (InOut).
#[allow(clippy::too_many_arguments)]
pub fn backward_input(gpu: &Gpu, label: &'static str, g: &Groups, dy: &Tensor, w: &Tensor, layout: Layout, dx: &Tensor, accumulate: bool) -> Result<GroupedPath> {
    let (e, n, k) = expert_dims(w, layout);
    assert_eq!(g.experts(), e);
    let r = g.rows();
    assert!(dy.numel() == r * n && dx.numel() == r * k, "{label}: dy {:?} dx {:?}", dy.shape(), dx.shape());
    assert_eq!(dy.dtype(), w.dtype());
    let (ds, ws, xs) = (dy.dtype().size() as u64, w.dtype().size() as u64, dx.dtype().size() as u64);
    let probs = (0..e)
        .filter(|&i| g.count(i) > 0)
        .map(|i| {
            let o = g.offsets[i] as u64;
            GroupedProblem {
                m: g.count(i),
                n: k,
                k: n,
                a: dy.ptr() + o * n as u64 * ds,
                lda: n,
                b: w.ptr() + (i * n * k) as u64 * ws,
                ldb: if layout == Layout::OutIn { k } else { n },
                c: dx.ptr() + o * k as u64 * xs,
                ldc: k,
            }
        })
        .collect();
    let beta = if accumulate { 1.0 } else { 0.0 };
    run(gpu, label, g, false, layout == Layout::InOut, dy.dtype(), dx.dtype(), beta, probs)
}

/// `dW_e (+)= dy_eᵀ · x_e` (OutIn, `[N,K]`) or `x_eᵀ · dy_e` (InOut, `[K,N]`).
#[allow(clippy::too_many_arguments)]
pub fn backward_weight(gpu: &Gpu, label: &'static str, g: &Groups, dy: &Tensor, x: &Tensor, layout: Layout, dw: &Tensor, accumulate: bool) -> Result<GroupedPath> {
    let (e, n, k) = expert_dims(dw, layout);
    assert_eq!(g.experts(), e);
    let r = g.rows();
    assert!(dy.numel() == r * n && x.numel() == r * k, "{label}: dy {:?} x {:?}", dy.shape(), x.shape());
    assert_eq!(dy.dtype(), x.dtype());
    if !accumulate {
        for i in (0..e).filter(|&i| g.count(i) == 0) {
            gpu.zero(&dw.narrow0(i, 1))?;
        }
    }
    let (ds, xs, ws) = (dy.dtype().size() as u64, x.dtype().size() as u64, dw.dtype().size() as u64);
    let probs = (0..e)
        .filter(|&i| g.count(i) > 0)
        .map(|i| {
            let o = g.offsets[i] as u64;
            let (dyp, xp, cp) = (dy.ptr() + o * n as u64 * ds, x.ptr() + o * k as u64 * xs, dw.ptr() + (i * n * k) as u64 * ws);
            match layout {
                Layout::OutIn => GroupedProblem { m: n, n: k, k: g.count(i), a: dyp, lda: n, b: xp, ldb: k, c: cp, ldc: k },
                Layout::InOut => GroupedProblem { m: k, n, k: g.count(i), a: xp, lda: k, b: dyp, ldb: n, c: cp, ldc: n },
            }
        })
        .collect();
    let beta = if accumulate { 1.0 } else { 0.0 };
    run(gpu, label, g, true, false, dy.dtype(), dw.dtype(), beta, probs)
}

// ----- checks -------------------------------------------------------------------------

fn round(v: Vec<f32>, dt: DType) -> Vec<f32> {
    if dt == DType::BF16 { v.into_iter().map(crate::gpu::round_bf16).collect() } else { v }
}

/// `W_e` as a row-major `[N, K]` f64 accessor.
fn w_at(w: &[f32], layout: Layout, e: usize, n: usize, k: usize, i: usize, j: usize) -> f64 {
    (match layout {
        Layout::OutIn => w[e * n * k + i * k + j],
        Layout::InOut => w[e * n * k + j * n + i],
    }) as f64
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    // Includes empty experts (first, middle, last), a hot expert and a single-row expert.
    let counts = [0i32, 37, 1, 0, 130, 5, 0];
    let e = counts.len();
    let (n, k) = (72usize, 136usize);
    for layout in [Layout::OutIn, Layout::InOut] {
        for force_loop in [false, true] {
            for (dt, ct) in [(DType::BF16, DType::BF16), (DType::BF16, DType::F32), (DType::F32, DType::F32)] {
                let mut g = Groups::from_counts(gpu, &counts)?;
                g.force_loop = force_loop;
                let r = g.rows();
                let x = round(rand_vec(r * k, 1, 1.0), dt);
                let w = round(rand_vec(e * n * k, 2, 0.5), dt);
                let dy = round(rand_vec(r * n, 3, 1.0), dt);
                let wshape = if layout == Layout::OutIn { [e, n, k] } else { [e, k, n] };
                let (gx, gw, gdy) = (gpu.upload(&x, &[r, k], dt)?, gpu.upload(&w, &wshape, dt)?, gpu.upload(&dy, &[r, n], dt)?);
                let y = gpu.empty(&[r, n], ct)?;
                let p_f = forward(gpu, "check.fwd", &g, &gx, &gw, layout, &y)?;
                let base_dx = round(rand_vec(r * k, 4, 1.0), ct);
                let dx = gpu.upload(&base_dx, &[r, k], ct)?;
                backward_input(gpu, "check.dx", &g, &gdy, &gw, layout, &dx, true)?;
                let dw0 = round(rand_vec(e * n * k, 5, 1.0), ct);
                let dw = gpu.upload(&dw0, &wshape, ct)?;
                backward_weight(gpu, "check.dw", &g, &gdy, &gx, layout, &dw, false)?;
                let dwa = gpu.upload(&dw0, &wshape, ct)?;
                backward_weight(gpu, "check.dw+", &g, &gdy, &gx, layout, &dwa, true)?;

                let mut wy = vec![0f32; r * n];
                let mut wdx = vec![0f32; r * k];
                let mut wdw = vec![0f32; e * n * k];
                let mut wdwa = dw0.clone();
                for ex in 0..e {
                    for row in g.offsets[ex]..g.offsets[ex + 1] {
                        for i in 0..n {
                            let s: f64 = (0..k).map(|j| x[row * k + j] as f64 * w_at(&w, layout, ex, n, k, i, j)).sum();
                            wy[row * n + i] = s as f32;
                        }
                        for j in 0..k {
                            let s: f64 = (0..n).map(|i| dy[row * n + i] as f64 * w_at(&w, layout, ex, n, k, i, j)).sum();
                            wdx[row * k + j] = (s + base_dx[row * k + j] as f64) as f32;
                        }
                    }
                    for i in 0..n {
                        for j in 0..k {
                            let s: f64 = (g.offsets[ex]..g.offsets[ex + 1]).map(|row| dy[row * n + i] as f64 * x[row * k + j] as f64).sum();
                            let at = match layout {
                                Layout::OutIn => ex * n * k + i * k + j,
                                Layout::InOut => ex * n * k + j * n + i,
                            };
                            wdw[at] = s as f32;
                            wdwa[at] = (s + dw0[at] as f64) as f32;
                        }
                    }
                }
                let (atol, rtol) = if ct == DType::BF16 { (2e-2, 8e-3) } else if dt == DType::BF16 { (1e-4, 1e-5) } else { (2e-4, 2e-5) };
                let mut rep = CheckReport::new(format!("{layout:?} {dt}->{ct} E={e} counts={counts:?} N={n} K={k} path={p_f:?}"));
                rep.compare("y", &gpu.to_vec_f32(&y)?, &wy, atol, rtol);
                rep.compare("dx(+=)", &gpu.to_vec_f32(&dx)?, &wdx, atol, rtol);
                rep.compare("dW (empty experts zeroed)", &gpu.to_vec_f32(&dw)?, &wdw, atol, rtol);
                rep.compare("dW(+=, empty experts untouched)", &gpu.to_vec_f32(&dwa)?, &wdwa, atol, rtol);
                if force_loop && p_f != GroupedPath::Loop {
                    rep.passed = false;
                    rep.note = "force_loop ignored".into();
                }
                out.push(rep);
            }
        }
    }
    Ok(out)
}

/// Dims: `E`, `M` (rows per expert, balanced), `N`, `K`, `LOOP=1` for the per-expert loop.
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let (e, m, n, k) = (args.get("E", 256), args.get("M", 256), args.get("N", 1024), args.get("K", 2048));
    let dt = args.dtype;
    let mut g = Groups::from_counts(gpu, &vec![m as i32; e])?;
    g.force_loop = args.get("LOOP", 0) == 1;
    let r = g.rows();
    let x = gpu.upload(&rand_vec(r * k, 1, 1.0), &[r, k], dt)?;
    let w = gpu.upload(&rand_vec(e * n * k, 2, 0.1), &[e, n, k], dt)?;
    let y = gpu.empty(&[r, n], dt)?;
    let dx = gpu.empty(&[r, k], DType::F32)?;
    let dw = gpu.empty(&[e, n, k], DType::F32)?;
    let mut path = GroupedPath::Grouped;
    let f = time_iters(gpu, args.warmup, args.iters, || {
        path = forward(gpu, "bench.fwd", &g, &x, &w, Layout::OutIn, &y)?;
        Ok(())
    })?;
    let bi = time_iters(gpu, args.warmup, args.iters, || backward_input(gpu, "bench.dx", &g, &y, &w, Layout::OutIn, &dx, false).map(|_| ()))?;
    let bw = time_iters(gpu, args.warmup, args.iters, || backward_weight(gpu, "bench.dw", &g, &y, &x, Layout::OutIn, &dw, true).map(|_| ()))?;
    let flops = 2.0 * (r * n * k) as f64;
    let shape = format!("E={e} M={m} N={n} K={k} {dt} path={path:?}");
    let es = dt.size() as f64;
    Ok(vec![
        BenchReport { name: "forward".into(), shape: shape.clone(), samples_ms: f, flops, bytes: es * (r * k + e * n * k + r * n) as f64 },
        BenchReport { name: "dX(f32 out)".into(), shape: shape.clone(), samples_ms: bi, flops, bytes: es * (r * n + e * n * k) as f64 + 4.0 * (r * k) as f64 },
        BenchReport { name: "dW(f32 +=)".into(), shape, samples_ms: bw, flops, bytes: es * (r * n + r * k) as f64 + 8.0 * (e * n * k) as f64 },
    ])
}

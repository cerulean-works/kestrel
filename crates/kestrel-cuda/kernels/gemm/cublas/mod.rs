//! `gemm/cublas`: the linear layer (`y = x · Wᵀ`) and its two gradients on cuBLAS.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `x` | `[M, K]` | T |
//! | in | `w` (`nn.Linear` layout) | `[N, K]` | T |
//! | out | `y` | `[M, N]` | T or F32 |
//!
//! Backward: `dx[M,K] (+)= dy · w`, `dw[N,K] (+)= dyᵀ · x` (output dtype free; F32 `dw`
//! accumulates without an intermediate BF16 rounding). FP32 accumulation throughout.
//! Saved state: `x` (for `dw`) and `w` (for `dx`).

use crate::blas::Operand;
use crate::gpu::{DType, Gpu, Result, Tensor};
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "linear y = x W^T and its gradients on cuBLAS (FP32 accumulate); x T [M,K], W T [N,K]",
    modules: &[],
    check: Some(check),
    bench: Some(bench),
};

/// `y[M,N] = x[M,K] · w[N,K]ᵀ`.
pub fn forward(gpu: &Gpu, label: &'static str, x: &Tensor, w: &Tensor, y: &Tensor) -> Result<()> {
    let (m, k) = (x.rows(), x.dim(-1));
    let n = w.dim(0);
    assert_eq!(w.dim(-1), k, "{label}: x {:?} w {:?}", x.shape(), w.shape());
    assert_eq!(y.numel(), m * n);
    gpu.blas()?.gemm(gpu, label, m, n, k, 1.0, Operand::n(x, k), Operand::t(w, k), 0.0, y, n)
}

/// `dx[M,K] (+)= dy[M,N] · w[N,K]`.
pub fn backward_input(gpu: &Gpu, label: &'static str, dy: &Tensor, w: &Tensor, dx: &Tensor, accumulate: bool) -> Result<()> {
    let (m, n) = (dy.rows(), dy.dim(-1));
    let k = w.dim(-1);
    assert_eq!(w.dim(0), n);
    assert_eq!(dx.numel(), m * k);
    let beta = if accumulate { 1.0 } else { 0.0 };
    gpu.blas()?.gemm(gpu, label, m, k, n, 1.0, Operand::n(dy, n), Operand::n(w, k), beta, dx, k)
}

/// `dw[N,K] (+)= dy[M,N]ᵀ · x[M,K]`.
pub fn backward_weight(gpu: &Gpu, label: &'static str, dy: &Tensor, x: &Tensor, dw: &Tensor, accumulate: bool) -> Result<()> {
    let (m, n) = (dy.rows(), dy.dim(-1));
    let k = x.dim(-1);
    assert_eq!(x.rows(), m);
    assert_eq!(dw.numel(), n * k);
    let beta = if accumulate { 1.0 } else { 0.0 };
    gpu.blas()?.gemm(gpu, label, n, k, m, 1.0, Operand::t(dy, n), Operand::n(x, k), beta, dw, k)
}

fn cpu_mm(a: &[f32], b: &[f32], m: usize, n: usize, k: usize, ta: bool, tb: bool) -> Vec<f32> {
    let mut c = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0f64;
            for l in 0..k {
                let av = if ta { a[l * m + i] } else { a[i * k + l] };
                let bv = if tb { b[j * k + l] } else { b[l * n + j] };
                s += av as f64 * bv as f64;
            }
            c[i * n + j] = s as f32;
        }
    }
    c
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    for dt in [DType::F32, DType::BF16] {
        let (m, n, k) = (67usize, 45usize, 129usize);
        let rnd = |x: Vec<f32>| -> Vec<f32> {
            if dt == DType::BF16 { x.iter().map(|&v| crate::gpu::round_bf16(v)).collect() } else { x }
        };
        let x = rnd(rand_vec(m * k, 1, 1.0));
        let w = rnd(rand_vec(n * k, 2, 1.0));
        let dy = rnd(rand_vec(m * n, 3, 1.0));
        let (gx, gw, gdy) = (gpu.upload(&x, &[m, k], dt)?, gpu.upload(&w, &[n, k], dt)?, gpu.upload(&dy, &[m, n], dt)?);
        let y = gpu.empty(&[m, n], DType::F32)?;
        forward(gpu, "check.fwd", &gx, &gw, &y)?;
        let base = rand_vec(m * k, 4, 1.0);
        let dx = gpu.upload_f32(&base, &[m, k])?;
        backward_input(gpu, "check.dx", &gdy, &gw, &dx, true)?;
        let dw = gpu.empty(&[n, k], DType::F32)?;
        backward_weight(gpu, "check.dw", &gdy, &gx, &dw, false)?;
        let mut r = CheckReport::new(format!("M={m} N={n} K={k} {dt} in, F32 out"));
        let tol = 2e-5;
        r.compare("y", &gpu.to_vec_f32(&y)?, &cpu_mm(&x, &w, m, n, k, false, true), tol, tol);
        let dx_want: Vec<f32> = cpu_mm(&dy, &w, m, k, n, false, false).iter().zip(&base).map(|(a, b)| a + b).collect();
        r.compare("dx(+=)", &gpu.to_vec_f32(&dx)?, &dx_want, tol, tol);
        r.compare("dw", &gpu.to_vec_f32(&dw)?, &cpu_mm(&dy, &x, n, k, m, true, false), tol, tol);
        out.push(r);
    }
    Ok(out)
}

fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let (m, n, k) = (args.get("M", 8192), args.get("N", 8192), args.get("K", 8192));
    let dt = args.dtype;
    let x = gpu.upload(&rand_vec(m * k, 1, 1.0), &[m, k], dt)?;
    let w = gpu.upload(&rand_vec(n * k, 2, 1.0), &[n, k], dt)?;
    let y = gpu.empty(&[m, n], dt)?;
    let s = time_iters(gpu, args.warmup, args.iters, || forward(gpu, "bench.fwd", &x, &w, &y))?;
    Ok(vec![BenchReport {
        name: "forward".into(),
        shape: format!("M={m} N={n} K={k} {dt}"),
        samples_ms: s,
        flops: 2.0 * (m * n * k) as f64,
        bytes: ((m * k + n * k + m * n) * dt.size()) as f64,
    }])
}

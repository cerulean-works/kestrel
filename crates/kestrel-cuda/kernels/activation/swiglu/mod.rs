//! `activation/swiglu`: `h = silu(g) * u` (Llama / Qwen FFN gate).
//!
//! In `g` (gate projection), `u` (up projection): `[T, F]` T. Out `h` `[T, F]` T.
//! Saved for backward: `g` and `u` (the inputs). Backward writes `dg`, `du` `[T, F]` T.
//!
//! 00.5 (C005): [`rows`] adds the fused gate_up layout `[T, 2F]` (one GEMM; gate = first
//! half, as Huginn and Llama 4 experts chunk it) and row-strided views, vectorized, bit-identical
//! to this kernel: [`fused_forward`], [`fused_backward`], [`forward_rows`], [`backward_rows`].

mod rows;
pub use rows::*;

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::ops::elementwise::residual_add::grid_for;
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "swiglu.cu",
    source: include_str!("swiglu.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "h = silu(g)*u; g,u T [T,F] -> h T [T,F]; saves g,u; fused_*: gate_up [T,2F] halves -> h [T,F], dgu [T,2F]",
    modules: &[&MODULE, &MODULE_ROWS],
    check: Some(check),
    bench: Some(bench),
};

pub fn forward_into(gpu: &Gpu, g: &Tensor, u: &Tensor, h: &Tensor) -> Result<()> {
    assert_eq!(g.numel(), u.numel());
    let name = match g.dtype() {
        DType::F32 => "swiglu_fwd_f32",
        DType::BF16 => "swiglu_fwd_bf16",
        d => panic!("swiglu: {d}"),
    };
    let f = gpu.function(&MODULE, name)?;
    let n = g.numel();
    gpu.launch(&f, (grid_for(gpu, n), 1, 1), (256, 1, 1), 0, &Args::new().ptr(g).ptr(u).ptr(h).i64(n as i64))
}

pub fn forward(gpu: &Gpu, g: &Tensor, u: &Tensor) -> Result<Tensor> {
    let h = gpu.empty(g.shape(), g.dtype())?;
    forward_into(gpu, g, u, &h)?;
    Ok(h)
}

pub fn backward_into(gpu: &Gpu, g: &Tensor, u: &Tensor, dh: &Tensor, dg: &Tensor, du: &Tensor) -> Result<()> {
    let name = match g.dtype() {
        DType::F32 => "swiglu_bwd_f32",
        DType::BF16 => "swiglu_bwd_bf16",
        d => panic!("swiglu: {d}"),
    };
    let f = gpu.function(&MODULE, name)?;
    let n = g.numel();
    gpu.launch(
        &f,
        (grid_for(gpu, n), 1, 1),
        (256, 1, 1),
        0,
        &Args::new().ptr(g).ptr(u).ptr(dh).ptr(dg).ptr(du).i64(n as i64),
    )
}

/// Returns `(dg, du)`.
pub fn backward(gpu: &Gpu, g: &Tensor, u: &Tensor, dh: &Tensor) -> Result<(Tensor, Tensor)> {
    let dg = gpu.empty(g.shape(), g.dtype())?;
    let du = gpu.empty(u.shape(), u.dtype())?;
    backward_into(gpu, g, u, dh, &dg, &du)?;
    Ok((dg, du))
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    for dt in [DType::F32, DType::BF16] {
        let n = 50_001;
        let rnd = |x: Vec<f32>| -> Vec<f32> {
            if dt == DType::BF16 { x.iter().map(|&v| crate::gpu::round_bf16(v)).collect() } else { x }
        };
        let g = rnd(rand_vec(n, 1, 6.0));
        let u = rnd(rand_vec(n, 2, 2.0));
        let dh = rnd(rand_vec(n, 3, 1.0));
        let (gg, gu, gdh) = (gpu.upload(&g, &[n], dt)?, gpu.upload(&u, &[n], dt)?, gpu.upload(&dh, &[n], dt)?);
        let h = forward(gpu, &gg, &gu)?;
        let (dg, du) = backward(gpu, &gg, &gu, &gdh)?;
        let mut wh = Vec::with_capacity(n);
        let mut wdg = Vec::with_capacity(n);
        let mut wdu = Vec::with_capacity(n);
        for i in 0..n {
            let (x, uu, d) = (g[i] as f64, u[i] as f64, dh[i] as f64);
            let sig = 1.0 / (1.0 + (-x).exp());
            wh.push((x * sig * uu) as f32);
            wdu.push((d * x * sig) as f32);
            wdg.push((d * uu * sig * (1.0 + x * (1.0 - sig))) as f32);
        }
        let (atol, rtol) = if dt == DType::BF16 { (1e-5, 8e-3) } else { (1e-6, 2e-5) };
        let mut r = CheckReport::new(format!("n={n} {dt}"));
        r.compare("h", &gpu.to_vec_f32(&h)?, &wh, atol, rtol);
        r.compare("dg", &gpu.to_vec_f32(&dg)?, &wdg, atol, rtol);
        r.compare("du", &gpu.to_vec_f32(&du)?, &wdu, atol, rtol);
        out.push(r);
    }
    out.extend(check_rows(gpu)?);
    Ok(out)
}

/// Default: the 00.5 native sweep ([`bench_rows`]); `LEGACY=1` times only this kernel on
/// `T*F` elements.
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    if args.get("LEGACY", 0) == 1 { bench_legacy(gpu, args) } else { bench_rows(gpu, args) }
}

fn bench_legacy(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let n = args.get("T", 8192) * args.get("F", 6144);
    let dt = args.dtype;
    let g = gpu.upload(&rand_vec(n, 1, 2.0), &[n], dt)?;
    let u = gpu.upload(&rand_vec(n, 2, 2.0), &[n], dt)?;
    let h = gpu.empty(&[n], dt)?;
    let fwd = time_iters(gpu, args.warmup, args.iters, || forward_into(gpu, &g, &u, &h))?;
    let (dg, du) = (gpu.empty(&[n], dt)?, gpu.empty(&[n], dt)?);
    let bwd = time_iters(gpu, args.warmup, args.iters, || backward_into(gpu, &g, &u, &h, &dg, &du))?;
    let es = dt.size() as f64 * n as f64;
    Ok(vec![
        BenchReport { name: "forward".into(), shape: format!("n={n} {dt}"), samples_ms: fwd, flops: 0.0, bytes: 3.0 * es },
        BenchReport { name: "backward".into(), shape: format!("n={n} {dt}"), samples_ms: bwd, flops: 0.0, bytes: 5.0 * es },
    ])
}

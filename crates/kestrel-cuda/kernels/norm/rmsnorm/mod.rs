//! `norm/rmsnorm`: RMSNorm over the last dimension, forward and backward.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `x` (residual stream) | `[rows, D]` | F32 |
//! | in | `w` | `[D]` | F32 |
//! | out | `y` | `[rows, D]` | F32 or BF16 |
//! | saved | `rstd` | `[rows]` | F32 |
//!
//! Backward reads `dy` (dtype of `y`), `x`, `w`, `rstd` and writes or accumulates `dx`
//! (F32) and `dw` (F32). No other state. The residual add before the norm is a separate
//! op (`elementwise/residual_add`); `norm/add_rmsnorm` is the fused form.
//!
//! The 00.5 general form (every host model's weight semantics, eps, dtypes, BF16 cast order,
//! grouped/strided rows, fused residual add) is in [`ex`] and re-exported here:
//! [`forward_ex`], [`add_forward_ex`], [`backward_ex`], [`forward_general`],
//! [`backward_general`], [`NormSpec`] presets. See `docs/common/dense-norm.md`.

mod ex;
pub mod golden;
pub use ex::*;

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "rmsnorm.cu",
    source: include_str!("rmsnorm.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "RMSNorm y = w * x * rsqrt(mean(x^2)+eps); x F32 [rows,D], w F32 [D] -> y F32|BF16, saves rstd F32 [rows]; \
              _ex: per-model (1+w)/w/none, eps, cast order, F32|BF16 x/y/dx, grouped+strided rows, fused add",
    modules: &[&MODULE, &MODULE_EX],
    check: Some(check),
    bench: Some(bench),
};

const MAXK: usize = 16;

/// Threads per block for rows of width `d` (each thread covers at most 16 columns).
pub fn threads_for(d: usize) -> u32 {
    assert!(d <= MAXK * 1024, "RMSNorm supports D <= {}", MAXK * 1024);
    let t = d.div_ceil(MAXK).div_ceil(32) * 32;
    t.clamp(64, 1024) as u32
}

fn kernel_name(prefix: &'static str, dtype: DType) -> &'static str {
    match (prefix, dtype) {
        ("fwd", DType::F32) => "rmsnorm_fwd_f32",
        ("fwd", DType::BF16) => "rmsnorm_fwd_bf16",
        ("bwd", DType::F32) => "rmsnorm_bwd_f32",
        ("bwd", DType::BF16) => "rmsnorm_bwd_bf16",
        _ => panic!("rmsnorm: unsupported dtype {dtype}"),
    }
}

/// `y = rmsnorm(x) * w` into existing `y` (`[rows, D]`, F32 or BF16) and `rstd` (`[rows]`).
pub fn forward_into(gpu: &Gpu, x: &Tensor, w: &Tensor, eps: f32, y: &Tensor, rstd: &Tensor) -> Result<()> {
    let d = x.dim(-1);
    let rows = x.rows();
    assert_eq!(x.dtype(), DType::F32);
    assert_eq!(w.numel(), d);
    assert_eq!(y.numel(), x.numel());
    assert_eq!(rstd.numel(), rows);
    let f = gpu.function(&MODULE, kernel_name("fwd", y.dtype()))?;
    let threads = (d.div_ceil(4).div_ceil(32) * 32).clamp(64, 1024) as u32;
    gpu.launch(
        &f,
        (rows as u32, 1, 1),
        (threads, 1, 1),
        0,
        &Args::new().ptr(x).ptr(w).ptr(y).ptr(rstd).i32(d as i32).f32(eps),
    )
}

/// Allocating form of [`forward_into`]: returns `(y, rstd)`.
pub fn forward(gpu: &Gpu, x: &Tensor, w: &Tensor, eps: f32, out: DType) -> Result<(Tensor, Tensor)> {
    let y = gpu.empty(x.shape(), out)?;
    let rstd = gpu.empty(&[x.rows()], DType::F32)?;
    forward_into(gpu, x, w, eps, &y, &rstd)?;
    Ok((y, rstd))
}

/// Number of blocks the backward pass uses (and rows of its dw partial buffer).
pub fn backward_blocks(gpu: &Gpu, rows: usize) -> usize {
    rows.min(gpu.info().multiprocessors.max(1) as usize * 2)
}

/// Widest row the warp-per-row backward handles (`32 * RMSNORM_WARP_MAXK`).
pub const WARP_MAX_D: usize = 512;
/// Rows a block of the warp-per-row backward works on at once (`RMSNORM_WARPS`).
const WARP_ROWS: usize = 8;

/// Blocks of the warp-per-row backward: enough warps to fill the GPU, each looping
/// over a few rows so the `dw` partials stay small.
fn warp_backward_blocks(gpu: &Gpu, rows: usize) -> usize {
    rows.div_ceil(WARP_ROWS).clamp(1, gpu.info().multiprocessors.max(1) as usize * 4)
}

/// Backward: `dx` (F32 `[rows, D]`) is overwritten, or accumulated into when
/// `accumulate_dx`; `dw` (F32 `[D]`) likewise with `accumulate_dw`.
#[allow(clippy::too_many_arguments)]
pub fn backward(
    gpu: &Gpu,
    dy: &Tensor,
    x: &Tensor,
    w: &Tensor,
    rstd: &Tensor,
    dx: &Tensor,
    accumulate_dx: bool,
    dw: &Tensor,
    accumulate_dw: bool,
) -> Result<()> {
    let d = x.dim(-1);
    let rows = x.rows();
    assert_eq!(dy.numel(), x.numel());
    assert_eq!(dx.dtype(), DType::F32);
    assert_eq!(dw.dtype(), DType::F32);
    let warp = d <= WARP_MAX_D;
    let (blocks, threads, name) = if warp {
        let name = match dy.dtype() {
            DType::F32 => "rmsnorm_bwd_warp_f32",
            DType::BF16 => "rmsnorm_bwd_warp_bf16",
            t => panic!("rmsnorm: unsupported dtype {t}"),
        };
        (warp_backward_blocks(gpu, rows), (32 * WARP_ROWS) as u32, name)
    } else {
        (backward_blocks(gpu, rows), threads_for(d), kernel_name("bwd", dy.dtype()))
    };
    let partial = gpu.empty(&[blocks, d], DType::F32)?;
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(
        &f,
        (blocks as u32, 1, 1),
        (threads, 1, 1),
        0,
        &Args::new()
            .ptr(dy)
            .ptr(x)
            .ptr(w)
            .ptr(rstd)
            .ptr(dx)
            .ptr(&partial)
            .i32(rows as i32)
            .i32(d as i32)
            .i32(accumulate_dx as i32),
    )?;
    let f = gpu.function(&MODULE, "rmsnorm_colsum")?;
    gpu.launch(
        &f,
        (d.div_ceil(256) as u32, 1, 1),
        (256, 1, 1),
        0,
        &Args::new()
            .ptr(&partial)
            .ptr(dw)
            .i32(blocks as i32)
            .i32(d as i32)
            .i32(accumulate_dw as i32),
    )
}

/// CPU reference (f64 accumulation): `(y, rstd)`.
pub fn cpu_forward(x: &[f32], w: &[f32], d: usize, eps: f32) -> (Vec<f32>, Vec<f32>) {
    let mut y = vec![0f32; x.len()];
    let mut rstd = Vec::with_capacity(x.len() / d);
    for (row, yr) in x.chunks_exact(d).zip(y.chunks_exact_mut(d)) {
        let ms = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / d as f64;
        let r = 1.0 / (ms + eps as f64).sqrt();
        rstd.push(r as f32);
        for i in 0..d {
            yr[i] = (w[i] as f64 * row[i] as f64 * r) as f32;
        }
    }
    (y, rstd)
}

/// CPU reference backward: `(dx, dw)`.
pub fn cpu_backward(dy: &[f32], x: &[f32], w: &[f32], d: usize, eps: f32) -> (Vec<f32>, Vec<f32>) {
    let mut dx = vec![0f32; x.len()];
    let mut dw = vec![0f64; d];
    for ((xr, dyr), dxr) in x.chunks_exact(d).zip(dy.chunks_exact(d)).zip(dx.chunks_exact_mut(d)) {
        let ms = xr.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / d as f64;
        let r = 1.0 / (ms + eps as f64).sqrt();
        let dot: f64 = (0..d)
            .map(|i| dyr[i] as f64 * w[i] as f64 * xr[i] as f64 * r)
            .sum::<f64>()
            / d as f64;
        for i in 0..d {
            let xhat = xr[i] as f64 * r;
            dxr[i] = (r * (dyr[i] as f64 * w[i] as f64 - xhat * dot)) as f32;
            dw[i] += dyr[i] as f64 * xhat;
        }
    }
    (dx, dw.into_iter().map(|v| v as f32).collect())
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut reports = Vec::new();
    // Widths of the target models plus odd sizes that exercise the tails.
    for &(rows, d, dtype) in &[
        (67usize, 256usize, DType::F32),
        (8192, 256, DType::BF16),
        (1000, 512, DType::F32),
        (77, 100, DType::BF16),
        (130, 2048, DType::F32),
        (130, 2048, DType::BF16),
        (33, 5280, DType::BF16),
        (9, 1536, DType::F32),
        (5, 16384, DType::F32),
    ] {
        let eps = 1e-6f32;
        let x = rand_vec(rows * d, 1 + d as u64, 2.0);
        let w = rand_vec(d, 2 + d as u64, 1.0).iter().map(|v| 1.0 + 0.5 * v).collect::<Vec<_>>();
        let dy = rand_vec(rows * d, 3 + d as u64, 1.0);
        let (y_ref, rstd_ref) = cpu_forward(&x, &w, d, eps);
        // BF16 dy as the kernel sees it.
        let dy_q: Vec<f32> = match dtype {
            DType::BF16 => dy.iter().map(|&v| crate::gpu::round_bf16(v)).collect(),
            _ => dy.clone(),
        };
        let (dx_ref, dw_ref) = cpu_backward(&dy_q, &x, &w, d, eps);

        let gx = gpu.upload_f32(&x, &[rows, d])?;
        let gw = gpu.upload_f32(&w, &[d])?;
        let (gy, grstd) = forward(gpu, &gx, &gw, eps, dtype)?;
        let gdy = gpu.upload(&dy, &[rows, d], dtype)?;
        // Accumulate into a non-zero dx to test the residual-gradient path.
        let base = rand_vec(rows * d, 4, 0.5);
        let gdx = gpu.upload_f32(&base, &[rows, d])?;
        let gdw = gpu.zeros(&[d], DType::F32)?;
        backward(gpu, &gdy, &gx, &gw, &grstd, &gdx, true, &gdw, false)?;

        let mut r = CheckReport::new(format!("rows={rows} D={d} {dtype}"));
        let y_tol = if dtype == DType::BF16 { 8e-3 } else { 2e-6 };
        r.compare("y", &gpu.to_vec_f32(&gy)?, &y_ref, 1e-6, y_tol);
        r.compare("rstd", &gpu.to_vec_f32(&grstd)?, &rstd_ref, 0.0, 2e-6);
        let dx_want: Vec<f32> = dx_ref.iter().zip(&base).map(|(a, b)| a + b).collect();
        r.compare("dx(+=)", &gpu.to_vec_f32(&gdx)?, &dx_want, 1e-5, 1e-4);
        r.compare("dw", &gpu.to_vec_f32(&gdw)?, &dw_ref, 1e-4, 1e-4);
        reports.push(r);
    }
    reports.extend(ex::check_ex(gpu)?);
    Ok(reports)
}

/// Default: the 00.5 native sweep of the general kernel next to this kernel ([`bench_ex`]);
/// `LEGACY=1` benchmarks only this kernel at `T`, `D`.
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    if args.get("LEGACY", 0) == 1 {
        bench_legacy(gpu, args)
    } else {
        bench_ex(gpu, args)
    }
}

fn bench_legacy(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let rows = args.get("T", 8192);
    let d = args.get("D", 2048);
    let dtype = args.dtype;
    let x = gpu.upload_f32(&rand_vec(rows * d, 1, 1.0), &[rows, d])?;
    let w = gpu.upload_f32(&rand_vec(d, 2, 1.0), &[d])?;
    let y = gpu.empty(&[rows, d], dtype)?;
    let rstd = gpu.empty(&[rows], DType::F32)?;
    let dy = gpu.upload(&rand_vec(rows * d, 3, 1.0), &[rows, d], dtype)?;
    let dx = gpu.empty(&[rows, d], DType::F32)?;
    let dw = gpu.empty(&[d], DType::F32)?;
    let shape = format!("T={rows} D={d} {dtype}");
    let n = (rows * d) as f64;
    let fwd = time_iters(gpu, args.warmup, args.iters, || forward_into(gpu, &x, &w, 1e-6, &y, &rstd))?;
    let bwd = time_iters(gpu, args.warmup, args.iters, || {
        backward(gpu, &dy, &x, &w, &rstd, &dx, false, &dw, false)
    })?;
    Ok(vec![
        BenchReport {
            name: "forward".into(),
            shape: shape.clone(),
            samples_ms: fwd,
            flops: 0.0,
            bytes: n * 4.0 + n * dtype.size() as f64,
        },
        BenchReport {
            name: "backward".into(),
            shape,
            samples_ms: bwd,
            flops: 0.0,
            bytes: n * (4.0 + 4.0 + dtype.size() as f64),
        },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_backward_matches_finite_differences() {
        let d = 8;
        let x = rand_vec(2 * d, 11, 1.0);
        let w = rand_vec(d, 12, 1.0);
        let dy = rand_vec(2 * d, 13, 1.0);
        let (dx, dw) = cpu_backward(&dy, &x, &w, d, 1e-6);
        let loss = |x: &[f32], w: &[f32]| -> f64 {
            let (y, _) = cpu_forward(x, w, d, 1e-6);
            y.iter().zip(&dy).map(|(a, b)| *a as f64 * *b as f64).sum()
        };
        let h = 1e-3f32;
        for i in 0..x.len() {
            let (mut xp, mut xm) = (x.clone(), x.clone());
            xp[i] += h;
            xm[i] -= h;
            let fd = (loss(&xp, &w) - loss(&xm, &w)) / (2.0 * h as f64);
            assert!((fd - dx[i] as f64).abs() < 1e-2, "dx[{i}] {fd} vs {}", dx[i]);
        }
        for i in 0..d {
            let (mut wp, mut wm) = (w.clone(), w.clone());
            wp[i] += h;
            wm[i] -= h;
            let fd = (loss(&x, &wp) - loss(&x, &wm)) / (2.0 * h as f64);
            assert!((fd - dw[i] as f64).abs() < 1e-2, "dw[{i}] {fd} vs {}", dw[i]);
        }
    }

    #[test]
    fn threads_cover_width() {
        for d in [1, 256, 2048, 5280, 16384] {
            assert!(threads_for(d) as usize * MAXK >= d);
        }
    }
}

//! `norm/add_rmsnorm`: fused `h_out = h + r; y = rmsnorm(h_out) * w` (the 00
//! extract-and-fuse demo).
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `h` (residual stream) | `[rows, D]` | F32 |
//! | out | `h_out` (may alias `h`; the norm input saved for backward) | `[rows, D]` | F32 |
//! | in | `r` (branch output) | `[rows, D]` | `T` = F32 or BF16 |
//! | in | `w` | `[D]` | F32 |
//! | out | `y` | `[rows, D]` | `T` |
//! | saved | `rstd` | `[rows]` | F32 |
//!
//! Replaces `elementwise/residual_add` + `norm/rmsnorm` forward (one read and one write
//! of `h` fewer) with identical results; backward is [`super::super::rmsnorm::backward`].

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::ops::elementwise::residual_add;
use crate::ops::norm::rmsnorm;
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "add_rmsnorm.cu",
    source: include_str!("add_rmsnorm.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "fused h_out = h + r; y = w*h_out*rsqrt(mean(h_out^2)+eps); h,h_out F32 [rows,D], r/y T, saves rstd",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

#[allow(clippy::too_many_arguments)]
pub fn forward_into(gpu: &Gpu, h: &Tensor, r: &Tensor, h_out: &Tensor, w: &Tensor, eps: f32, y: &Tensor, rstd: &Tensor) -> Result<()> {
    assert_eq!(h_out.numel(), h.numel());
    assert_eq!(h_out.dtype(), DType::F32);
    let d = h.dim(-1);
    let rows = h.rows();
    assert_eq!(h.dtype(), DType::F32);
    assert_eq!(r.dtype(), y.dtype(), "add_rmsnorm: r and y share a dtype");
    assert_eq!(r.numel(), h.numel());
    assert_eq!(w.numel(), d);
    let name = match y.dtype() {
        DType::F32 => "add_rmsnorm_fwd_f32",
        DType::BF16 => "add_rmsnorm_fwd_bf16",
        dt => panic!("add_rmsnorm: unsupported dtype {dt}"),
    };
    let f = gpu.function(&MODULE, name)?;
    // Same block size as rmsnorm::forward_into, so both reduce in the same order.
    let threads = (d.div_ceil(4).div_ceil(32) * 32).clamp(64, 1024) as u32;
    gpu.launch(
        &f,
        (rows as u32, 1, 1),
        (threads, 1, 1),
        0,
        &Args::new().ptr(h).ptr(r).ptr(h_out).ptr(w).ptr(y).ptr(rstd).i32(d as i32).f32(eps),
    )
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    for &(rows, d, dtype) in &[(67usize, 256usize, DType::F32), (130, 2048, DType::BF16), (17, 5280, DType::BF16)] {
        let h = rand_vec(rows * d, 5, 1.0);
        let r = rand_vec(rows * d, 6, 1.0);
        let w = rand_vec(d, 7, 1.0);
        let gw = gpu.upload_f32(&w, &[d])?;
        let gr = gpu.upload(&r, &[rows, d], dtype)?;
        // Fused.
        let h1 = gpu.upload_f32(&h, &[rows, d])?;
        let y1 = gpu.empty(&[rows, d], dtype)?;
        let s1 = gpu.empty(&[rows], DType::F32)?;
        forward_into(gpu, &h1, &gr, &h1, &gw, 1e-6, &y1, &s1)?;
        // Unfused: residual_add then rmsnorm.
        let h2 = gpu.upload_f32(&h, &[rows, d])?;
        residual_add::forward(gpu, &h2, &gr)?;
        let y2 = gpu.empty(&[rows, d], dtype)?;
        let s2 = gpu.empty(&[rows], DType::F32)?;
        rmsnorm::forward_into(gpu, &h2, &gw, 1e-6, &y2, &s2)?;
        let mut rep = CheckReport::new(format!("fused == unfused, rows={rows} D={d} {dtype}"));
        rep.compare("h", &gpu.to_vec_f32(&h1)?, &gpu.to_vec_f32(&h2)?, 0.0, 0.0);
        rep.compare("y", &gpu.to_vec_f32(&y1)?, &gpu.to_vec_f32(&y2)?, 0.0, 0.0);
        rep.compare("rstd", &gpu.to_vec_f32(&s1)?, &gpu.to_vec_f32(&s2)?, 0.0, 0.0);
        rep.note = "bitwise".into();
        out.push(rep);
    }
    Ok(out)
}

fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let rows = args.get("T", 8192);
    let d = args.get("D", 2048);
    let dt = args.dtype;
    let h = gpu.upload_f32(&rand_vec(rows * d, 1, 1.0), &[rows, d])?;
    let r = gpu.upload(&rand_vec(rows * d, 2, 1e-3), &[rows, d], dt)?;
    let w = gpu.upload_f32(&rand_vec(d, 3, 1.0), &[d])?;
    let y = gpu.empty(&[rows, d], dt)?;
    let rstd = gpu.empty(&[rows], DType::F32)?;
    let shape = format!("T={rows} D={d} {dt}");
    let n = (rows * d) as f64;
    let fused = time_iters(gpu, args.warmup, args.iters, || forward_into(gpu, &h, &r, &h, &w, 1e-6, &y, &rstd))?;
    let unfused = time_iters(gpu, args.warmup, args.iters, || {
        residual_add::forward(gpu, &h, &r)?;
        rmsnorm::forward_into(gpu, &h, &w, 1e-6, &y, &rstd)
    })?;
    let es = dt.size() as f64;
    Ok(vec![
        BenchReport {
            name: "fused".into(),
            shape: shape.clone(),
            samples_ms: fused,
            flops: 0.0,
            bytes: n * (4.0 + 4.0 + es + es),
        },
        BenchReport {
            name: "unfused(residual_add+rmsnorm)".into(),
            shape,
            samples_ms: unfused,
            flops: 0.0,
            bytes: n * (4.0 + es + 4.0 + 4.0 + es),
        },
    ])
}

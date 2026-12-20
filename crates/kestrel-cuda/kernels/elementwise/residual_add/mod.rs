//! `elementwise/residual_add`: `out = h + r`, the residual connection.
//!
//! In `h`: F32 `[n]` (residual stream). In `r`: F32 or BF16 `[n]` (branch output).
//! Out `out`: F32 `[n]` (may be `h` itself for an in-place add). No saved state; the
//! backward is the identity (the residual gradient flows to both inputs unchanged).
//! `norm/add_rmsnorm` fuses this with the next RMSNorm.

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "residual_add.cu",
    source: include_str!("residual_add.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "out = h + r; h,out F32 [n] (may alias), r F32|BF16 [n]; no saved state",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

/// Grid size for a grid-stride elementwise kernel over `n` elements.
pub fn grid_for(gpu: &Gpu, n: usize) -> u32 {
    let cap = gpu.info().multiprocessors.max(1) as usize * 16;
    n.div_ceil(256).clamp(1, cap) as u32
}

/// `h += r` in place.
pub fn forward(gpu: &Gpu, h: &Tensor, r: &Tensor) -> Result<()> {
    forward_into(gpu, h, r, h)
}

/// `out = h + r` (`out` may be `h`).
pub fn forward_into(gpu: &Gpu, h: &Tensor, r: &Tensor, out: &Tensor) -> Result<()> {
    let n = h.numel();
    assert!(
        h.dtype() == DType::F32 && out.dtype() == DType::F32 && out.numel() == n && r.numel() == n,
        "residual_add: h {h:?}, r {r:?}, out {out:?}"
    );
    let name = match r.dtype() {
        DType::F32 => "residual_add_f32",
        DType::BF16 => "residual_add_bf16",
        d => panic!("residual_add: unsupported dtype {d}"),
    };
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(
        &f,
        (grid_for(gpu, n), 1, 1),
        (256, 1, 1),
        0,
        &Args::new().ptr(h).ptr(r).ptr(out).i64(n as i64),
    )
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    for dtype in [DType::F32, DType::BF16] {
        let n = 100_003;
        let h = rand_vec(n, 1, 1.0);
        let r = rand_vec(n, 2, 1.0);
        let rq: Vec<f32> = match dtype {
            DType::BF16 => r.iter().map(|&v| crate::gpu::round_bf16(v)).collect(),
            _ => r.clone(),
        };
        let gh = gpu.upload_f32(&h, &[n])?;
        let gr = gpu.upload(&r, &[n], dtype)?;
        forward(gpu, &gh, &gr)?;
        let want: Vec<f32> = h.iter().zip(&rq).map(|(a, b)| a + b).collect();
        let mut rep = CheckReport::new(format!("n={n} {dtype}"));
        rep.compare("h", &gpu.to_vec_f32(&gh)?, &want, 0.0, 0.0);
        out.push(rep);
    }
    Ok(out)
}

fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let n = args.get("T", 8192) * args.get("D", 2048);
    let h = gpu.zeros(&[n], DType::F32)?;
    let r = gpu.zeros(&[n], args.dtype)?;
    let samples = time_iters(gpu, args.warmup, args.iters, || forward(gpu, &h, &r))?;
    Ok(vec![BenchReport {
        name: "forward".into(),
        shape: format!("n={n} {}", args.dtype),
        samples_ms: samples,
        flops: 0.0,
        bytes: n as f64 * (8.0 + args.dtype.size() as f64),
    }])
}

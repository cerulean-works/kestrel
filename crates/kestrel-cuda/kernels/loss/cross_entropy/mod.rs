//! `loss/cross_entropy`: mean token cross-entropy with its gradient, fused in one pass.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in/out | `logits` → overwritten by `dlogits` | `[T, V]` | T |
//! | in | `targets` (next token; `-1` = ignore) | `[T]` | I32 |
//! | out | `loss` = sum of row losses × `scale` | `[1]` | F32 |
//! | out | `row_loss` | `[T]` | F32 |
//!
//! `scale` is `1 / (number of non-ignored targets)` for a mean; the gradient uses the
//! same factor (loss gradient 1). No other state.

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "cross_entropy.cu",
    source: include_str!("cross_entropy.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "CE loss + in-place dlogits; logits T [T,V], targets I32 [T] (-1 ignored) -> loss F32 [1]",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

/// Computes the loss into `loss` (F32 `[1]`) and replaces `logits` with the gradient of
/// `loss` (scaled by `scale`). Returns the per-row losses.
pub fn forward_backward(gpu: &Gpu, logits: &Tensor, targets: &Tensor, scale: f32, loss: &Tensor) -> Result<Tensor> {
    let (t, v) = (logits.rows(), logits.dim(-1));
    assert_eq!(targets.numel(), t);
    assert_eq!(targets.dtype(), DType::I32);
    let row_loss = gpu.empty(&[t], DType::F32)?;
    let name = match logits.dtype() {
        DType::F32 => "ce_fwd_bwd_f32",
        DType::BF16 => "ce_fwd_bwd_bf16",
        d => panic!("cross_entropy: {d}"),
    };
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(&f, (t as u32, 1, 1), (512, 1, 1), 0, &Args::new().ptr(logits).ptr(targets).ptr(&row_loss).i32(v as i32).f32(scale))?;
    let f = gpu.function(&MODULE, "ce_loss_sum")?;
    gpu.launch(&f, (1, 1, 1), (1024, 1, 1), 0, &Args::new().ptr(&row_loss).ptr(loss).i64(t as i64).f32(scale))?;
    Ok(row_loss)
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    for dt in [DType::F32, DType::BF16] {
        let (t, v) = (37usize, 1000usize);
        let z = rand_vec(t * v, 1, 8.0);
        let z = if dt == DType::BF16 { z.iter().map(|&x| crate::gpu::round_bf16(x)).collect() } else { z };
        let tg: Vec<i32> = (0..t).map(|i| if i % 9 == 4 { -1 } else { ((i * 131) % v) as i32 }).collect();
        let n_valid = tg.iter().filter(|&&x| x >= 0).count();
        let scale = 1.0 / n_valid as f32;
        let gz = gpu.upload(&z, &[t, v], dt)?;
        let gt = gpu.upload_i32(&tg, &[t])?;
        let loss = gpu.zeros(&[1], DType::F32)?;
        forward_backward(gpu, &gz, &gt, scale, &loss)?;
        let mut want_loss = 0f64;
        let mut want_g = vec![0f32; t * v];
        for i in 0..t {
            if tg[i] < 0 {
                continue;
            }
            let row = &z[i * v..(i + 1) * v];
            let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let s: f64 = row.iter().map(|&x| (x as f64 - m).exp()).sum();
            want_loss += m + s.ln() - row[tg[i] as usize] as f64;
            for j in 0..v {
                let p = (row[j] as f64 - m).exp() / s;
                want_g[i * v + j] = ((p - if j == tg[i] as usize { 1.0 } else { 0.0 }) * scale as f64) as f32;
            }
        }
        let mut r = CheckReport::new(format!("T={t} V={v} {dt} (4 ignored rows)"));
        r.compare("loss", &gpu.to_vec_f32(&loss)?, &[(want_loss / n_valid as f64) as f32], 1e-5, 1e-5);
        let rt = if dt == DType::BF16 { 8e-3 } else { 1e-4 };
        r.compare("dlogits", &gpu.to_vec_f32(&gz)?, &want_g, 1e-8, rt);
        out.push(r);
    }
    Ok(out)
}

fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let (t, v) = (args.get("T", 8192), args.get("V", 32768));
    let dt = args.dtype;
    let z = gpu.upload(&rand_vec(t * v, 1, 4.0), &[t, v], dt)?;
    let tg = gpu.zeros(&[t], DType::I32)?;
    let loss = gpu.zeros(&[1], DType::F32)?;
    let s = time_iters(gpu, args.warmup, args.iters, || forward_backward(gpu, &z, &tg, 1.0, &loss).map(|_| ()))?;
    Ok(vec![BenchReport {
        name: "forward_backward".into(),
        shape: format!("T={t} V={v} {dt}"),
        samples_ms: s,
        flops: 0.0,
        bytes: (t * v) as f64 * dt.size() as f64 * 2.0,
    }])
}

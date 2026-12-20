//! `attention/naive`: reference causal attention with document masking, materialising
//! the `S x S` scores. Correct for any length; memory and time grow with `S^2`, so it is
//! the baseline a flash-style kernel (by 00.5) replaces, not the fast path.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `Q`, `K`, `V` | `[B, H, S, Dh]` (from `position/rope`) | T |
//! | in | `doc_start` (first key each query may see) | `[B*S]` | I32 |
//! | out | `out` | `[B*S, H*Dh]` | T |
//! | saved | `Q`, `K`, `V`, `P` (probabilities) | `P: [B*H, S, S]` | T |
//!
//! Scores and softmax are FP32; `P` is rounded to T before `P·V`, as flash attention
//! does. MHA only (`Hq == Hkv`); GQA belongs to a dedicated kernel.

use crate::blas::Operand;
use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::ops::position::rope::Heads;
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "attention.cu",
    source: include_str!("attention.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "causal+document-masked MHA via cuBLAS QK^T/PV + FP32 softmax; Q,K,V T [B,H,S,Dh] -> T [B*S,H*Dh]; saves P",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

/// What the backward pass needs.
pub struct Saved {
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub p: Tensor,
    pub g: Heads,
    pub scale: f32,
}

fn kname(base: &'static str, dt: DType) -> &'static str {
    match (base, dt) {
        ("fwd", DType::F32) => "attn_softmax_fwd_f32",
        ("fwd", DType::BF16) => "attn_softmax_fwd_bf16",
        ("bwd", DType::F32) => "attn_softmax_bwd_f32",
        ("bwd", DType::BF16) => "attn_softmax_bwd_bf16",
        ("merge", DType::F32) => "attn_merge_f32",
        ("merge", DType::BF16) => "attn_merge_bf16",
        ("split", DType::F32) => "attn_split_f32",
        ("split", DType::BF16) => "attn_split_bf16",
        _ => panic!("attention: unsupported dtype {dt}"),
    }
}

fn row_threads(s: usize) -> u32 {
    (s.div_ceil(4).div_ceil(32) * 32).clamp(64, 1024) as u32
}

fn relayout(gpu: &Gpu, which: &'static str, g: Heads, src: &Tensor, dst: &Tensor) -> Result<()> {
    let f = gpu.function(&MODULE, kname(which, src.dtype()))?;
    gpu.launch(
        &f,
        ((g.b * g.s) as u32, 1, 1),
        (((g.hq * g.dh).div_ceil(32) * 32).clamp(64, 256) as u32, 1, 1),
        0,
        &Args::new().ptr(src).ptr(dst).i32(g.hq as i32).i32(g.s as i32).i32(g.dh as i32),
    )
}

/// Attention forward. Returns `out` `[B*S, H*Dh]` and the state backward needs.
pub fn forward(gpu: &Gpu, g: Heads, q: &Tensor, k: &Tensor, v: &Tensor, doc_start: &Tensor) -> Result<(Tensor, Saved)> {
    assert_eq!(g.hq, g.hkv, "attention/naive is MHA only");
    let dt = q.dtype();
    let (bh, s, dh) = (g.b * g.hq, g.s, g.dh);
    let scale = 1.0 / (dh as f32).sqrt();
    let blas = gpu.blas()?;
    let scores = gpu.empty(&[bh, s, s], DType::F32)?;
    blas.gemm_batched(gpu, "attn.qk", s, s, dh, 1.0, Operand::n(q, dh), s * dh, Operand::t(k, dh), s * dh, 0.0, &scores, s, s * s, bh)?;
    let p = gpu.empty(&[bh, s, s], dt)?;
    let f = gpu.function(&MODULE, kname("fwd", dt))?;
    gpu.launch(
        &f,
        ((bh * s) as u32, 1, 1),
        (row_threads(s), 1, 1),
        0,
        &Args::new().ptr(&scores).ptr(&p).ptr(doc_start).i32(g.hq as i32).i32(s as i32).f32(scale),
    )?;
    drop(scores);
    let o = gpu.empty(&[bh, s, dh], dt)?;
    blas.gemm_batched(gpu, "attn.pv", s, dh, s, 1.0, Operand::n(&p, s), s * s, Operand::n(v, dh), s * dh, 0.0, &o, dh, s * dh, bh)?;
    let out = gpu.empty(&[g.b * s, g.hq * dh], dt)?;
    relayout(gpu, "merge", g, &o, &out)?;
    Ok((
        out,
        Saved {
            q: q.clone(),
            k: k.clone(),
            v: v.clone(),
            p,
            g,
            scale,
        },
    ))
}

/// Attention backward from `dout` `[B*S, H*Dh]`: returns `(dQ, dK, dV)` in `[B, H, S, Dh]`.
/// Consumes `saved` (its `P` buffer is overwritten with the score gradients).
pub fn backward(gpu: &Gpu, saved: Saved, dout: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
    let Saved { q, k, v, p, g, scale } = saved;
    let dt = q.dtype();
    let (bh, s, dh) = (g.b * g.hq, g.s, g.dh);
    let blas = gpu.blas()?;
    let d_o = gpu.empty(&[bh, s, dh], dt)?;
    relayout(gpu, "split", g, dout, &d_o)?;
    let dv = gpu.empty(&[g.b, g.hq, s, dh], dt)?;
    blas.gemm_batched(gpu, "attn.dv", s, dh, s, 1.0, Operand::t(&p, s), s * s, Operand::n(&d_o, dh), s * dh, 0.0, &dv, dh, s * dh, bh)?;
    let dp = gpu.empty(&[bh, s, s], DType::F32)?;
    blas.gemm_batched(gpu, "attn.dp", s, s, dh, 1.0, Operand::n(&d_o, dh), s * dh, Operand::t(&v, dh), s * dh, 0.0, &dp, s, s * s, bh)?;
    let f = gpu.function(&MODULE, kname("bwd", dt))?;
    gpu.launch(&f, ((bh * s) as u32, 1, 1), (row_threads(s), 1, 1), 0, &Args::new().ptr(&p).ptr(&dp).i32(s as i32).f32(scale))?;
    drop(dp);
    let ds = p;
    let dq = gpu.empty(&[g.b, g.hq, s, dh], dt)?;
    blas.gemm_batched(gpu, "attn.dq", s, dh, s, 1.0, Operand::n(&ds, s), s * s, Operand::n(&k, dh), s * dh, 0.0, &dq, dh, s * dh, bh)?;
    let dk = gpu.empty(&[g.b, g.hq, s, dh], dt)?;
    blas.gemm_batched(gpu, "attn.dk", s, dh, s, 1.0, Operand::t(&ds, s), s * s, Operand::n(&q, dh), s * dh, 0.0, &dk, dh, s * dh, bh)?;
    Ok((dq, dk, dv))
}

/// Matmul FLOPs of forward (`2 * 2 * Dh` per visible query-key pair per head, counting
/// only the causal, same-document pairs) for the given document lengths.
pub fn causal_pairs(doc_lengths: &[usize]) -> f64 {
    doc_lengths.iter().map(|&l| (l * (l + 1) / 2) as f64).sum()
}

/// CPU reference in f64 for one `(b, h)` slice: returns `(o, dq, dk, dv)`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_reference(q: &[f32], k: &[f32], v: &[f32], d_o: &[f32], ds: &[i32], s: usize, dh: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let scale = 1.0 / (dh as f64).sqrt();
    let mut p = vec![0f64; s * s];
    for i in 0..s {
        let lo = ds[i] as usize;
        let sc: Vec<f64> = (lo..=i)
            .map(|j| (0..dh).map(|d| q[i * dh + d] as f64 * k[j * dh + d] as f64).sum::<f64>() * scale)
            .collect();
        let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = sc.iter().map(|x| (x - m).exp()).sum();
        for (jj, j) in (lo..=i).enumerate() {
            p[i * s + j] = (sc[jj] - m).exp() / z;
        }
    }
    let mut o = vec![0f64; s * dh];
    let mut dv = vec![0f64; s * dh];
    let mut dq = vec![0f64; s * dh];
    let mut dk = vec![0f64; s * dh];
    for i in 0..s {
        for j in 0..s {
            for d in 0..dh {
                o[i * dh + d] += p[i * s + j] * v[j * dh + d] as f64;
                dv[j * dh + d] += p[i * s + j] * d_o[i * dh + d] as f64;
            }
        }
        let dp: Vec<f64> = (0..s)
            .map(|j| (0..dh).map(|d| d_o[i * dh + d] as f64 * v[j * dh + d] as f64).sum())
            .collect();
        let dot: f64 = (0..s).map(|j| p[i * s + j] * dp[j]).sum();
        for j in 0..s {
            let dsc = p[i * s + j] * (dp[j] - dot) * scale;
            for d in 0..dh {
                dq[i * dh + d] += dsc * k[j * dh + d] as f64;
                dk[j * dh + d] += dsc * q[i * dh + d] as f64;
            }
        }
    }
    (o, dq, dk, dv)
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    for dt in [DType::F32, DType::BF16] {
        let g = Heads { b: 2, s: 45, hq: 2, hkv: 2, dh: 16 };
        let n = g.b * g.hq * g.s * g.dh;
        let rnd = |x: Vec<f32>| -> Vec<f32> {
            if dt == DType::BF16 { x.iter().map(|&v| crate::gpu::round_bf16(v)).collect() } else { x }
        };
        let q = rnd(rand_vec(n, 1, 1.0));
        let k = rnd(rand_vec(n, 2, 1.0));
        let v = rnd(rand_vec(n, 3, 1.0));
        let dout = rnd(rand_vec(n, 4, 1.0));
        // Row 0: one document. Row 1: documents of length 20 and 25.
        let ds: Vec<i32> = (0..g.b * g.s).map(|t| if t < g.s || t - g.s < 20 { 0 } else { 20 }).collect();
        let gq = gpu.upload(&q, &[g.b, g.hq, g.s, g.dh], dt)?;
        let gk = gpu.upload(&k, &[g.b, g.hq, g.s, g.dh], dt)?;
        let gv = gpu.upload(&v, &[g.b, g.hq, g.s, g.dh], dt)?;
        let gds = gpu.upload_i32(&ds, &[g.b * g.s])?;
        let (o, saved) = forward(gpu, g, &gq, &gk, &gv, &gds)?;
        // dout is given in [B*S, H*Dh] layout.
        let gdo = gpu.upload(&dout, &[g.b * g.s, g.hq * g.dh], dt)?;
        let (dq, dk, dv) = backward(gpu, saved, &gdo)?;
        let (o, dq, dk, dv) = (gpu.to_vec_f32(&o)?, gpu.to_vec_f32(&dq)?, gpu.to_vec_f32(&dk)?, gpu.to_vec_f32(&dv)?);
        let (mut wo, mut wdq, mut wdk, mut wdv) = (vec![0f32; n], vec![0f32; n], vec![0f32; n], vec![0f32; n]);
        for b in 0..g.b {
            for h in 0..g.hq {
                let base = ((b * g.hq) + h) * g.s * g.dh;
                let sl = |x: &[f32]| x[base..base + g.s * g.dh].to_vec();
                // dout slice for (b,h) from the [B*S, H*Dh] layout.
                let d_o: Vec<f32> = (0..g.s)
                    .flat_map(|s| {
                        let row = (b * g.s + s) * g.hq * g.dh + h * g.dh;
                        dout[row..row + g.dh].to_vec()
                    })
                    .collect();
                let (ro, rdq, rdk, rdv) = cpu_reference(&sl(&q), &sl(&k), &sl(&v), &d_o, &ds[b * g.s..(b + 1) * g.s], g.s, g.dh);
                for s in 0..g.s {
                    for d in 0..g.dh {
                        wo[(b * g.s + s) * g.hq * g.dh + h * g.dh + d] = ro[s * g.dh + d] as f32;
                    }
                }
                for i in 0..g.s * g.dh {
                    wdq[base + i] = rdq[i] as f32;
                    wdk[base + i] = rdk[i] as f32;
                    wdv[base + i] = rdv[i] as f32;
                }
            }
        }
        let (atol, rtol) = if dt == DType::BF16 { (2e-2, 2e-2) } else { (2e-5, 1e-4) };
        let mut r = CheckReport::new(format!("B=2 H=2 S=45 Dh=16 docs {dt}"));
        r.compare("out", &o, &wo, atol, rtol);
        r.compare("dQ", &dq, &wdq, atol, rtol);
        r.compare("dK", &dk, &wdk, atol, rtol);
        r.compare("dV", &dv, &wdv, atol, rtol);
        out.push(r);
    }
    Ok(out)
}

fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let g = Heads {
        b: args.get("B", 4),
        s: args.get("S", 2048),
        hq: args.get("H", 4),
        hkv: args.get("H", 4),
        dh: args.get("Dh", 64),
    };
    let dt = args.dtype;
    let n = g.b * g.hq * g.s * g.dh;
    let q = gpu.upload(&rand_vec(n, 1, 1.0), &[g.b, g.hq, g.s, g.dh], dt)?;
    let k = gpu.upload(&rand_vec(n, 2, 1.0), &[g.b, g.hq, g.s, g.dh], dt)?;
    let v = gpu.upload(&rand_vec(n, 3, 1.0), &[g.b, g.hq, g.s, g.dh], dt)?;
    let ds = gpu.zeros(&[g.b * g.s], DType::I32)?;
    let dout = gpu.upload(&rand_vec(n, 4, 1.0), &[g.b * g.s, g.hq * g.dh], dt)?;
    let shape = format!("B={} H={} S={} Dh={} {dt}", g.b, g.hq, g.s, g.dh);
    let causal = causal_pairs(&vec![g.s; g.b]) * g.hq as f64 * g.dh as f64 * 4.0;
    let fwd = time_iters(gpu, args.warmup, args.iters, || forward(gpu, g, &q, &k, &v, &ds).map(|_| ()))?;
    let (_, saved0) = forward(gpu, g, &q, &k, &v, &ds)?;
    drop(saved0);
    let both = time_iters(gpu, args.warmup, args.iters, || {
        let (_, saved) = forward(gpu, g, &q, &k, &v, &ds)?;
        backward(gpu, saved, &dout).map(|_| ())
    })?;
    Ok(vec![
        BenchReport { name: "forward".into(), shape: shape.clone(), samples_ms: fwd, flops: causal, bytes: 0.0 },
        BenchReport { name: "forward+backward".into(), shape, samples_ms: both, flops: causal * 3.0, bytes: 0.0 },
    ])
}

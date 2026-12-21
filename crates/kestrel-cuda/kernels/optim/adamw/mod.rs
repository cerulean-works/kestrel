//! `optim/adamw`: gradient norm, clipping and AdamW over all parameters at once
//! (multi-tensor: one launch per phase, whatever the number of tensors).
//!
//! State per parameter (all F32, same shape): `p` (master weight), `g` (gradient),
//! `m`, `v` (moments), plus an optional BF16 working copy refreshed after each update.
//! Global state: the gradient norm and clip coefficient (`norm` F32 `[2]`), kept on the
//! device so clipping needs no host sync. Matches `torch.optim.AdamW` (foreach=False,
//! fused=False: each rounding as its per-op kernels, see `adamw.cu`) and
//! `torch.nn.utils.clip_grad_norm_`.

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "adamw.cu",
    source: include_str!("adamw.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "multi-tensor grad norm + clip + AdamW; p,g,m,v F32 per param, optional BF16 copy; norm/coef F32 [2] on device",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

const CHUNK: usize = 32 * 1024;

/// One parameter as the optimizer sees it.
pub struct ParamRef<'a> {
    pub p: &'a Tensor,
    pub g: &'a Tensor,
    pub m: &'a Tensor,
    pub v: &'a Tensor,
    pub low_precision: Option<&'a Tensor>,
    pub decay: bool,
}

/// Device tables describing a fixed set of parameters (pointers stay valid because the
/// set holds clones of the tensors).
pub struct ParamSet {
    table: Tensor,
    chunks: Tensor,
    n_chunks: usize,
    partial: Tensor,
    /// `[norm, clip coefficient]` of the last [`grad_norm`].
    pub norm: Tensor,
    _keep: Vec<Tensor>,
}

impl ParamSet {
    pub fn new(gpu: &Gpu, params: &[ParamRef<'_>]) -> Result<ParamSet> {
        let mut table: Vec<u8> = Vec::with_capacity(params.len() * 48);
        let mut chunks: Vec<u8> = Vec::new();
        let mut keep = Vec::new();
        let mut n_chunks = 0;
        for (i, prm) in params.iter().enumerate() {
            for t in [prm.p, prm.g, prm.m, prm.v] {
                assert_eq!(t.dtype(), DType::F32);
                assert_eq!(t.numel(), prm.p.numel());
                keep.push(t.clone());
            }
            if let Some(lp) = prm.low_precision {
                assert_eq!(lp.dtype(), DType::BF16);
                assert_eq!(lp.numel(), prm.p.numel());
                keep.push(lp.clone());
            }
            for ptr in [prm.p.ptr(), prm.g.ptr(), prm.m.ptr(), prm.v.ptr(), prm.low_precision.map_or(0, Tensor::ptr)] {
                table.extend_from_slice(&ptr.to_le_bytes());
            }
            let n = prm.p.numel();
            table.extend_from_slice(&(n as i64).to_le_bytes());
            table.extend_from_slice(&(prm.decay as i32).to_le_bytes());
            // 16-byte F32 arrays (and an 8-byte BF16 copy) take the float4 path.
            let vec = [prm.p, prm.g, prm.m, prm.v].iter().all(|t| t.ptr() % 16 == 0) && prm.low_precision.is_none_or(|l| l.ptr() % 8 == 0);
            table.extend_from_slice(&(vec as i32).to_le_bytes());
            let mut start = 0;
            while start < n {
                let len = CHUNK.min(n - start);
                chunks.extend_from_slice(&(i as i32).to_le_bytes());
                chunks.extend_from_slice(&0i32.to_le_bytes());
                chunks.extend_from_slice(&(start as i64).to_le_bytes());
                chunks.extend_from_slice(&(len as i64).to_le_bytes());
                start += len;
                n_chunks += 1;
            }
        }
        let as_i32 = |b: &[u8]| -> Vec<i32> { b.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect() };
        let ti = as_i32(&table);
        let ci = as_i32(&chunks);
        Ok(ParamSet {
            table: gpu.upload_i32(&ti, &[ti.len()])?,
            chunks: gpu.upload_i32(&ci, &[ci.len().max(1)])?,
            n_chunks,
            partial: gpu.zeros(&[n_chunks.max(1)], DType::F32)?,
            norm: gpu.zeros(&[2], DType::F32)?,
            _keep: keep,
        })
    }
}

/// Computes the global gradient norm and the clip coefficient into `set.norm`.
pub fn grad_norm(gpu: &Gpu, set: &ParamSet, max_norm: f32) -> Result<()> {
    let f = gpu.function(&MODULE, "mt_grad_sumsq")?;
    gpu.launch(&f, (set.n_chunks as u32, 1, 1), (256, 1, 1), 0, &Args::new().ptr(&set.table).ptr(&set.chunks).ptr(&set.partial))?;
    let f = gpu.function(&MODULE, "mt_grad_norm_finalize")?;
    gpu.launch(&f, (1, 1, 1), (1024, 1, 1), 0, &Args::new().ptr(&set.partial).i32(set.n_chunks as i32).ptr(&set.norm).f32(max_norm))
}

/// Hyperparameters of one update.
#[derive(Clone, Copy, Debug)]
pub struct Hyper {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    /// 1-based update count (for bias correction).
    pub step: u64,
    /// Apply the clip coefficient from `set.norm` (computed by [`grad_norm`]).
    pub clip: bool,
    /// Skip the update entirely (fault injection for the parity negative control).
    pub skip: bool,
}

/// One AdamW update over the whole set. Scalars are formed in f64 then rounded to f32,
/// as PyTorch does with Python-float hyperparameters.
pub fn step(gpu: &Gpu, set: &ParamSet, h: &Hyper) -> Result<()> {
    let bc1 = 1.0 - h.beta1.powi(h.step as i32);
    let bc2 = 1.0 - h.beta2.powi(h.step as i32);
    let f = gpu.function(&MODULE, "mt_adamw")?;
    gpu.launch(
        &f,
        (set.n_chunks as u32, 1, 1),
        (256, 1, 1),
        0,
        &Args::new()
            .ptr(&set.table)
            .ptr(&set.chunks)
            .ptr_opt(h.clip.then_some(&set.norm))
            .f32((1.0 - h.lr * h.weight_decay) as f32)
            .f32((1.0 - h.beta1) as f32)
            .f32(h.beta2 as f32)
            .f32((1.0 - h.beta2) as f32)
            .f32(h.eps as f32)
            .f32((h.lr / bc1) as f32)
            .f32(bc2.sqrt() as f32)
            .i32(h.skip as i32),
    )
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    // Tensors 3 and 4 start one element into their buffers: not 16-byte aligned, so
    // they take the scalar path; the others the float4 path (with tails). Tensor 4 holds
    // tensor 1's data: the two paths must agree bitwise.
    let sizes = [1000usize, 70_000, 3, 70_001, 70_000];
    let mut host: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    let mut dev = Vec::new();
    for (i, &n) in sizes.iter().enumerate() {
        let seed = if i == 4 { 1 } else { i as u64 };
        let p = rand_vec(n, 10 + seed, 1.0);
        let g = rand_vec(n, 20 + seed, 3.0);
        let o = usize::from(i >= 3);
        let up = |x: &[f32]| -> Result<Tensor> {
            let mut b = vec![0.0f32; o];
            b.extend_from_slice(x);
            Ok(gpu.upload_f32(&b, &[n + o])?.narrow0(o, n))
        };
        let zf = gpu.zeros(&[n + o], DType::F32)?;
        dev.push((
            up(&p)?,
            up(&g)?,
            zf.narrow0(o, n),
            gpu.zeros(&[n + o], DType::F32)?.narrow0(o, n),
            gpu.zeros(&[n + o], DType::BF16)?.narrow0(o, n),
        ));
        host.push((p, g));
    }
    let refs: Vec<ParamRef<'_>> = dev
        .iter()
        .enumerate()
        .map(|(i, (p, g, m, v, lp))| ParamRef { p, g, m, v, low_precision: Some(lp), decay: i != 2 })
        .collect();
    let set = ParamSet::new(gpu, &refs)?;
    let max_norm = 1.0f32;
    let hyper = |step| Hyper { lr: 1e-3, beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.1, step, clip: true, skip: false };
    // Two steps on the same gradients, against an f64 reference.
    let norm2: f64 = host.iter().flat_map(|(_, g)| g.iter()).map(|&x| x as f64 * x as f64).sum();
    let norm = norm2.sqrt();
    let coef = (max_norm as f64 / (norm + 1e-6)).min(1.0);
    let mut ref_state: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = host
        .iter()
        .map(|(p, _)| (p.iter().map(|&x| x as f64).collect(), vec![0.0; p.len()], vec![0.0; p.len()]))
        .collect();
    for t in 1..=2u64 {
        grad_norm(gpu, &set, max_norm)?;
        step(gpu, &set, &hyper(t))?;
        let h = hyper(t);
        let bc1 = 1.0 - h.beta1.powi(t as i32);
        let bc2 = 1.0 - h.beta2.powi(t as i32);
        for (i, (p, m, v)) in ref_state.iter_mut().enumerate() {
            for j in 0..p.len() {
                let g = host[i].1[j] as f64 * coef;
                if i != 2 {
                    p[j] *= 1.0 - h.lr * h.weight_decay;
                }
                m[j] = h.beta1 * m[j] + (1.0 - h.beta1) * g;
                v[j] = h.beta2 * v[j] + (1.0 - h.beta2) * g * g;
                p[j] -= h.lr / bc1 * m[j] / (v[j].sqrt() / bc2.sqrt() + h.eps);
            }
        }
    }
    let mut r = CheckReport::new("5 tensors (1000, 70000, 3 without decay, 70001 and 70000 unaligned), 2 steps, clip 1.0");
    r.compare("norm", &gpu.to_vec_f32(&set.norm)?[..1], &[norm as f32], 0.0, 1e-5);
    for (i, ((p, _g, m, v, lp), (rp, rm, rv))) in dev.iter().zip(&ref_state).enumerate() {
        let f = |x: &[f64]| x.iter().map(|&v| v as f32).collect::<Vec<f32>>();
        r.compare(&format!("p{i}"), &gpu.to_vec_f32(p)?, &f(rp), 1e-7, 1e-5);
        r.compare(&format!("m{i}"), &gpu.to_vec_f32(m)?, &f(rm), 1e-9, 1e-5);
        r.compare(&format!("v{i}"), &gpu.to_vec_f32(v)?, &f(rv), 1e-12, 1e-5);
        let lp_want: Vec<f32> = gpu.to_vec_f32(p)?.iter().map(|&x| crate::gpu::round_bf16(x)).collect();
        r.compare(&format!("bf16 copy {i}"), &gpu.to_vec_f32(lp)?, &lp_want, 0.0, 0.0);
    }
    let mut b = CheckReport::new("float4 path (tensor 1) vs scalar path (tensor 4, same data): bitwise");
    let (a, s) = (&dev[1], &dev[4]);
    for (name, x, y) in [("p", &a.0, &s.0), ("m", &a.2, &s.2), ("v", &a.3, &s.3), ("bf16 copy", &a.4, &s.4)] {
        b.compare(name, &gpu.to_vec_f32(y)?, &gpu.to_vec_f32(x)?, 0.0, 0.0);
    }
    Ok(vec![r, b])
}

/// A Gemma-4-E2B-like parameter set: `(shape, BF16 copy, decay)` per tensor. `layers`
/// decoder layers of D = 1536 (every 5th full attention with head dim 512, else 256;
/// the first 15 own K/V; FFN 6144, 12288 in the KV-sharing layers; PLE gate and
/// projection of width 256), the embedding `[vocab, 1536]` (tied head, BF16 copy), the
/// per-layer embedding table `[vocab, layers * 256]` (F32 only, gathered from the
/// master) and the norm vectors. At 35 layers and V = 262144: 4.63 B parameters.
pub fn gemma_like(layers: usize, vocab: usize) -> Vec<(Vec<usize>, bool, bool)> {
    const D: usize = 1536;
    const P: usize = 256;
    let mut out: Vec<(Vec<usize>, bool, bool)> = vec![(vec![vocab, layers * P], false, true), (vec![vocab, D], true, true)];
    let mut vecs = Vec::new();
    let owners = 15.min(layers);
    for i in 0..layers {
        let hd = if i % 5 == 4 { 512 } else { 256 };
        let f = if i < owners { 6144 } else { 12288 };
        let mut mats = vec![[8 * hd, D], [D, 8 * hd], [f, D], [f, D], [D, f], [P, D], [D, P]];
        if i < owners {
            mats.extend([[hd, D], [hd, D]]);
            vecs.push(hd);
        }
        out.extend(mats.into_iter().map(|m| (m.to_vec(), true, true)));
        vecs.extend([D, D, D, D, D, hd]);
    }
    out.push((vec![layers * P, D], true, true));
    vecs.extend([P, D]);
    out.extend(vecs.into_iter().map(|n| (vec![n], false, false)));
    out
}

/// The optimizer path of one update at Gemma 4 E2B scale ([`gemma_like`]; dims `layers`,
/// default 35, and `V`, default 262144): grad norm, AdamW step, both, and the gradient
/// memset the engine issues once per update, with bytes counted once per array pass.
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let layers = args.get("layers", 35);
    let vocab = args.get("V", 262_144);
    let spec = gemma_like(layers, vocab);
    let total: usize = spec.iter().map(|(s, ..)| s.iter().product::<usize>()).sum();
    let n_low: usize = spec.iter().filter(|(_, l, _)| *l).map(|(s, ..)| s.iter().product::<usize>()).sum();
    // Gradients live in one arena, as after `ParamStore::pack_grads`.
    let align = |n: usize| n.div_ceil(64) * 64;
    let arena = gpu.zeros(&[spec.iter().map(|(s, ..)| align(s.iter().product())).sum()], DType::F32)?;
    gpu.fill_f32(&arena, 1e-4)?;
    let mut dev = Vec::with_capacity(spec.len());
    let mut off = 0;
    for (shape, low, _) in &spec {
        let n: usize = shape.iter().product();
        let p = gpu.zeros(shape, DType::F32)?;
        gpu.fill_f32(&p, 0.02)?;
        let lp = if *low { Some(gpu.zeros(shape, DType::BF16)?) } else { None };
        dev.push((p, arena.narrow0(off, n).view(shape), gpu.zeros(shape, DType::F32)?, gpu.zeros(shape, DType::F32)?, lp));
        off += align(n);
    }
    let refs: Vec<ParamRef<'_>> = dev
        .iter()
        .zip(&spec)
        .map(|((p, g, m, v, lp), (_, _, decay))| ParamRef { p, g, m, v, low_precision: lp.as_ref(), decay: *decay })
        .collect();
    let set = ParamSet::new(gpu, &refs)?;
    let mut t = 0u64;
    let hyper = |step| Hyper { lr: 1e-4, beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.1, step, clip: true, skip: false };
    let shape = format!("gemma-like layers={layers} V={vocab} tensors={} params={total} bf16_copies={n_low}", spec.len());
    let report = |name: &str, samples_ms: Vec<f64>, bytes: usize| BenchReport { name: name.into(), shape: shape.clone(), samples_ms, flops: 0.0, bytes: bytes as f64 };
    let (w, it) = (args.warmup, args.iters);
    let norm_bytes = 4 * total;
    let step_bytes = 28 * total + 2 * n_low;
    let s_norm = time_iters(gpu, w, it, || grad_norm(gpu, &set, 1.0))?;
    let s_step = time_iters(gpu, w, it, || {
        t += 1;
        step(gpu, &set, &hyper(t))
    })?;
    let s_both = time_iters(gpu, w, it, || {
        t += 1;
        grad_norm(gpu, &set, 1.0)?;
        step(gpu, &set, &hyper(t))
    })?;
    let s_zero = time_iters(gpu, w, it, || gpu.zero(&arena))?;
    Ok(vec![
        report("grad_norm", s_norm, norm_bytes),
        report("adamw_step", s_step, step_bytes),
        report("optimizer (norm+clip+step)", s_both, norm_bytes + step_bytes),
        report("grad_zero (memset)", s_zero, 4 * arena.numel()),
    ])
}

#[cfg(test)]
mod tests {
    #[test]
    fn gemma_like_is_e2b_sized() {
        let spec = super::gemma_like(35, 262_144);
        let numel = |s: &Vec<usize>| s.iter().product::<usize>();
        let total: usize = spec.iter().map(|(s, ..)| numel(s)).sum();
        let mats: usize = spec.iter().filter(|(s, l, _)| *l && s[0] != 262_144).map(|(s, ..)| numel(s)).sum();
        assert!((4.62e9..4.64e9).contains(&(total as f64)), "{total}");
        assert!((1.85e9..1.9e9).contains(&(mats as f64)), "{mats}");
        assert_eq!(spec.iter().filter(|(s, ..)| s.len() == 1).count(), 227);
    }
}

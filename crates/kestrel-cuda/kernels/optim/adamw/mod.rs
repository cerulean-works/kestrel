//! `optim/adamw`: gradient norm, clipping and AdamW over all parameters at once
//! (multi-tensor: one launch per phase, whatever the number of tensors).
//!
//! State per parameter (all F32, same shape): `p` (master weight), `g` (gradient),
//! `m`, `v` (moments), plus an optional BF16 working copy refreshed after each update.
//! Global state: the gradient norm and clip coefficient (`norm` F32 `[2]`), kept on the
//! device so clipping needs no host sync. Matches `torch.optim.AdamW` (foreach=False,
//! fused=False) and `torch.nn.utils.clip_grad_norm_`.

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::registry::{CheckReport, OpEntry, rand_vec};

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
    bench: None,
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
            table.extend_from_slice(&0i32.to_le_bytes());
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
    let sizes = [1000usize, 70_000, 3];
    let mut host: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    let mut dev = Vec::new();
    for (i, &n) in sizes.iter().enumerate() {
        let p = rand_vec(n, 10 + i as u64, 1.0);
        let g = rand_vec(n, 20 + i as u64, 3.0);
        dev.push((
            gpu.upload_f32(&p, &[n])?,
            gpu.upload_f32(&g, &[n])?,
            gpu.zeros(&[n], DType::F32)?,
            gpu.zeros(&[n], DType::F32)?,
            gpu.zeros(&[n], DType::BF16)?,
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
    let mut r = CheckReport::new("3 tensors (1000, 70000, 3; last without decay), 2 steps, clip 1.0");
    r.compare("norm", &gpu.to_vec_f32(&set.norm)?[..1], &[norm as f32], 0.0, 1e-5);
    for (i, ((p, _g, m, v, lp), (rp, rm, rv))) in dev.iter().zip(&ref_state).enumerate() {
        let f = |x: &[f64]| x.iter().map(|&v| v as f32).collect::<Vec<f32>>();
        r.compare(&format!("p{i}"), &gpu.to_vec_f32(p)?, &f(rp), 1e-7, 1e-5);
        r.compare(&format!("m{i}"), &gpu.to_vec_f32(m)?, &f(rm), 1e-9, 1e-5);
        r.compare(&format!("v{i}"), &gpu.to_vec_f32(v)?, &f(rv), 1e-12, 1e-5);
        let lp_want: Vec<f32> = gpu.to_vec_f32(p)?.iter().map(|&x| crate::gpu::round_bf16(x)).collect();
        r.compare(&format!("bf16 copy {i}"), &gpu.to_vec_f32(lp)?, &lp_want, 0.0, 0.0);
    }
    Ok(vec![r])
}

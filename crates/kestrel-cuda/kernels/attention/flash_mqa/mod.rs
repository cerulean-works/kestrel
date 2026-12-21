//! `attention/flash_mqa`: flash attention specialized for Gemma 4's MQA layers (one K/V head
//! for 8 query heads, head dim 256 or 512), forward and backward, Hopper only (wgmma on
//! `sm_90a`). Same API, mask, softmax and numerics as [`attention/flash`](super::flash): the
//! model switches with `model_config.attention: flash | flash_mqa`. Types (`Config`, `Saved`,
//! `Targets`, `Grads`) are the ones of `attention/flash`.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `Q` | `[B, 8, S, Dh]` (from `position/rope`) | BF16 |
//! | in | `K`, `V` | `[B, 1, S, Dh]` | BF16 |
//! | in | `doc_start` (first key each query may see) | `[B*S]` | I32 |
//! | out | `out` | `[B*S, 8*Dh]` | BF16 |
//! | saved | `Q`, `K`, `V`, `out`, `lse` (natural log-sum-exp per query row) | `lse: [B, 8, S]` | F32 |
//! | grad | `dQ` | `[B, 8, S, Dh]` | BF16 |
//! | grad | `dK`, `dV` (summed over the 8 query heads) | `[B, 1, S, Dh]` | BF16 or F32 |
//!
//! Supported: `Hq = 8`, `Hkv = 1`, `Dh` in {256, 512}, BF16, any scale and window, no sinks,
//! `dK` and `dV` distinct tensors. Anything else returns an error.
//!
//! Kernels (`mqa.cuh`): rows are (head, position) pairs, so one 64-row wgmma tile is 8 heads x
//! 8 positions sharing one mask and one key range.
//! - forward: 128 rows (16 positions) per CTA, 64-key tiles from the CTA's first visible key,
//!   double-buffered.
//! - backward: `Di = rowsum(dO * out)`; a key-major kernel per 64-key tile (K, V resident;
//!   one warpgroup computes `S^T -> P^T` and `dV += P^T dO`, the other `dP^T -> dS^T` and
//!   `dK += dS^T Q`), which also stores `dS^T` (BF16) in a banded scratch; then
//!   `dQ = scale * dS K` as a GEMM over that scratch. No atomics (deterministic) and no
//!   score is computed twice.
//! - `Dh = 512` runs as 2-CTA clusters: each CTA owns 256 columns, partial scores are
//!   exchanged through distributed shared memory.

use crate::CudaError;
use crate::gpu::{Args, DType, Func, Gpu, KernelModule, Result, Tensor, round_bf16};
use crate::ops::attention::flash;
pub use crate::ops::attention::flash::{Config, Grads, Heads, Saved, Targets, forward_flops, visible_pairs};
use crate::registry::packed::{DocLayout, YAML_DOC_LENGTHS};
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const FWD: KernelModule = KernelModule {
    dir: super::DIR,
    file: "fwd.cu",
    source: include_str!("fwd.cu"),
};
pub const BWD: KernelModule = KernelModule {
    dir: super::DIR,
    file: "bwd.cu",
    source: include_str!("bwd.cu"),
};

/// Diagnostic kernel variants (bench `dbg=N` only).
pub const DIAG: KernelModule = KernelModule {
    dir: super::DIR,
    file: "diag.cu",
    source: include_str!("diag.cu"),
};

/// Frozen v1 kernels (commit dfb2301): bench baseline only (`v1=1`).
pub const V1: KernelModule = KernelModule {
    dir: super::DIR,
    file: "v1.cu",
    source: include_str!("v1.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "flash attention for Gemma 4 MQA (Hq=8, Hkv=1, D 256/512), causal + doc_start + window, scale; wgmma (sm_90a); same API as attention/flash; dK/dV accumulate",
    modules: &[&FWD, &BWD, &V1, &DIAG],
    check: Some(check),
    bench: Some(bench),
};

/// Supported head dims.
pub const HEAD_DIMS: [usize; 2] = [256, 512];
const HQ: usize = 8;

fn unsupported(msg: String) -> CudaError {
    CudaError::Runtime {
        code: -1,
        message: format!("attention/flash_mqa: {msg} (supported: Hq=8, Hkv=1, Dh in {HEAD_DIMS:?}, BF16, no sinks; use attention/flash otherwise)"),
    }
}

/// Validates a configuration against what this op implements.
pub fn supports(cfg: &Config) -> Result<()> {
    let g = cfg.g;
    if g.hq != HQ || g.hkv != 1 {
        return Err(unsupported(format!("Hq={} Hkv={}", g.hq, g.hkv)));
    }
    if !HEAD_DIMS.contains(&g.dh) {
        return Err(unsupported(format!("head dim {}", g.dh)));
    }
    if g.s == 0 || g.s >= (1 << 30) || g.b == 0 {
        return Err(unsupported(format!("B={} S={}", g.b, g.s)));
    }
    Ok(())
}

/// Columns per CTA are 256: head dim 512 is a 2-CTA cluster.
fn cluster(dh: usize) -> usize {
    dh / 256
}

fn fwd_smem(cl: usize) -> u32 {
    (1024 + 65536 + 4 * 32768 + if cl > 1 { 32768 + 32 } else { 0 }) as u32
}
/// Warp-specialized forward: Q, K ring of 3 (D=256) or 2 (D=512) slots, V ring of 2, exchange,
/// barriers.
fn fwd_ws_smem(cl: usize) -> u32 {
    let kslots = if cl > 1 { 2 } else { 3 };
    (1024 + 65536 + (kslots + 2) * 32768 + if cl > 1 { 32768 } else { 0 } + 256) as u32
}
fn dkv_smem(cl: usize) -> u32 {
    (1024 + 6 * 32768 + if cl > 1 { 32768 + 32 } else { 16384 } + 1088) as u32
}
fn dq_smem() -> u32 {
    (1024 + 3 * (32768 + 16384) + 24) as u32
}
/// Warp-specialized dK/dV: as `dkv_smem` plus the ring barriers.
fn dkv_ws_smem(cl: usize) -> u32 {
    dkv_smem(cl) + 128
}
/// Warp-specialized dQ: 4-slot ring of K tile + two dS blocks, visit bounds, barriers.
fn dq_ws_smem() -> u32 {
    (1024 + 4 * (32768 + 16384) + 128) as u32
}
/// Hopper: at most 227 KiB of dynamic shared memory per block.
pub const MAX_SMEM: u32 = 227 * 1024;

thread_local! {
    static SMEM_SET: std::cell::RefCell<Vec<(usize, u32)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Bench-only kernel variants (bits): 1 = no wgmma, 2 = no loads after the first tile,
    /// 4 = no softmax / dS arithmetic, 8 = no cluster exchange, 16 = no dS stores.
    static DBG: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Forward, dK/dV and dQ kernels: warp-specialized (`mqa_fwdws_*`, `mqa_dkvws_*`,
    /// `mqa_dqws_*`, default) or the lockstep ones (`mqa_fwd_*`, `mqa_dkv_*`, `mqa_dq_*`).
    static WS: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// Bench baseline: the frozen v1 kernels (`v1.cu`; F32 dK/dV targets only).
    static USE_V1: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Debug variants compiled into the modules (see `fwd.cu`, `bwd.cu`).
pub const DBG_VARIANTS: [usize; 9] = [1, 2, 3, 4, 7, 8, 15, 16, 31];

/// Kernel name for the current bench variant (`DBG`): `base` or `base_dbg{n}`.
fn variant(base: &'static str) -> &'static str {
    let dbg = DBG.with(|d| d.get());
    // dQ has no softmax, exchange or dS stores: only bits 1 and 2.
    // The forward has no dS stores (bit 16).
    let dbg = if base.starts_with("mqa_dq") {
        dbg & 3
    } else if base.starts_with("mqa_fwd") {
        dbg & 15
    } else {
        dbg
    };
    if dbg == 0 || !DBG_VARIANTS.contains(&dbg) {
        return base;
    }
    thread_local! {
        static NAMES: std::cell::RefCell<Vec<(String, &'static str)>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let name = format!("{base}_dbg{dbg}");
    NAMES.with(|n| {
        let mut n = n.borrow_mut();
        if let Some(&(_, s)) = n.iter().find(|(k, _)| *k == name) {
            return s;
        }
        let s: &'static str = Box::leak(name.clone().into_boxed_str());
        n.push((name, s));
        s
    })
}

/// Looks up a kernel and raises its dynamic shared memory limit once.
fn func(gpu: &Gpu, module: &KernelModule, name: &'static str, smem: u32) -> Result<Func> {
    // Diagnostic variants (`variant`) live in their own module.
    let module = if name.contains("_dbg") { &DIAG } else { module };
    let f = gpu.function(module, name)?;
    let key = f.raw() as usize;
    let done = SMEM_SET.with(|s| s.borrow().iter().any(|&(k, b)| k == key && b >= smem));
    if !done && smem > 48 * 1024 {
        gpu.set_max_dynamic_smem(&f, smem)?;
        SMEM_SET.with(|s| s.borrow_mut().push((key, smem)));
    }
    Ok(f)
}

fn check_inputs(cfg: &Config, q: &Tensor, k: &Tensor, v: &Tensor, doc_start: &Tensor, sinks: Option<&Tensor>) -> Result<()> {
    supports(cfg)?;
    let g = cfg.g;
    if sinks.is_some() {
        return Err(unsupported("sinks".into()));
    }
    if q.dtype() != DType::BF16 || k.dtype() != DType::BF16 || v.dtype() != DType::BF16 {
        return Err(unsupported("non-BF16 Q/K/V".into()));
    }
    let nq = g.b * g.hq * g.s * g.dh;
    let nk = g.b * g.s * g.dh;
    if q.numel() != nq || k.numel() != nk || v.numel() != nk || doc_start.numel() != g.b * g.s {
        return Err(unsupported(format!(
            "shapes Q {} K {} V {} doc_start {} for {g:?}",
            q.numel(),
            k.numel(),
            v.numel(),
            doc_start.numel()
        )));
    }
    Ok(())
}

/// Forward into caller buffers: `out` BF16 `[B*S, 8*Dh]`, `lse` F32 `[B, 8, S]`. `sinks`
/// must be `None` (kept for the `attention/flash` signature).
#[allow(clippy::too_many_arguments)]
pub fn forward_into(
    gpu: &Gpu,
    cfg: &Config,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    doc_start: &Tensor,
    sinks: Option<&Tensor>,
    out: &Tensor,
    lse: &Tensor,
) -> Result<()> {
    check_inputs(cfg, q, k, v, doc_start, sinks)?;
    let g = cfg.g;
    if out.numel() != g.b * g.s * g.hq * g.dh || lse.numel() != g.b * g.hq * g.s || out.dtype() != DType::BF16 || lse.dtype() != DType::F32 {
        return Err(unsupported("out/lse buffers".into()));
    }
    let cl = cluster(g.dh);
    if USE_V1.with(|v| v.get()) {
        let smem = fwd_smem(cl);
        let f = func(gpu, &V1, if cl > 1 { "mqa1_fwd_d512" } else { "mqa1_fwd_d256" }, smem)?;
        return gpu.launch(
            &f,
            ((cl * g.s.div_ceil(16)) as u32, g.b as u32, 1),
            (256, 1, 1),
            smem,
            &Args::new().ptr(q).ptr(k).ptr(v).ptr(out).ptr(lse).ptr(doc_start).i32(g.s as i32).i32(cfg.window as i32).f32(cfg.scale),
        );
    }
    let ws = WS.with(|w| w.get());
    let smem = if ws { fwd_ws_smem(cl) } else { fwd_smem(cl) };
    let name = match (ws, cl > 1) {
        (true, true) => variant("mqa_fwdws_d512"),
        (true, false) => variant("mqa_fwdws_d256"),
        (false, true) => variant("mqa_fwd_d512"),
        (false, false) => variant("mqa_fwd_d256"),
    };
    let f = func(gpu, &FWD, name, smem)?;
    gpu.launch(
        &f,
        ((cl * g.s.div_ceil(16)) as u32, g.b as u32, 1),
        (if ws { 384 } else { 256 }, 1, 1),
        smem,
        &Args::new()
            .ptr(q)
            .ptr(k)
            .ptr(v)
            .ptr(out)
            .ptr(lse)
            .ptr(doc_start)
            .i32(g.s as i32)
            .i32(cfg.window as i32)
            .f32(cfg.scale),
    )
}

/// The frozen v1 dK/dV and dQ kernels (bench baseline; F32 dK/dV only).
#[allow(clippy::too_many_arguments)]
fn backward_v1(gpu: &Gpu, saved: &Saved, dout: &Tensor, t: &Targets, di: &Tensor, ds: &Tensor, nw: usize, per_batch: usize) -> Result<()> {
    let (cfg, g) = (&saved.cfg, saved.cfg.g);
    let d512 = g.dh == 512;
    let cl = cluster(g.dh);
    if t.dk.dtype() != DType::F32 {
        return Err(unsupported("v1 baseline: F32 dK/dV only".into()));
    }
    let smem = dkv_smem(cl);
    let f = func(gpu, &V1, if d512 { "mqa1_dkv_d512_f32" } else { "mqa1_dkv_d256_f32" }, smem)?;
    gpu.launch(
        &f,
        ((cl * g.s.div_ceil(64)) as u32, g.b as u32, 1),
        (256, 1, 1),
        smem,
        &Args::new()
            .ptr(&saved.q)
            .ptr(&saved.k)
            .ptr(&saved.v)
            .ptr(dout)
            .ptr(&saved.lse)
            .ptr(di)
            .ptr(&saved.doc_start)
            .ptr(t.dk)
            .ptr(t.dv)
            .ptr(ds)
            .i32(g.s as i32)
            .i32(cfg.window as i32)
            .f32(cfg.scale)
            .i32(i32::from(t.accumulate))
            .i32(nw as i32)
            .i64(per_batch as i64),
    )?;
    let smem = (1024 + 3 * (32768 + 16384) + 24) as u32;
    let f = func(gpu, &V1, if d512 { "mqa1_dq_d512" } else { "mqa1_dq_d256" }, smem)?;
    gpu.launch(
        &f,
        (g.s.div_ceil(16) as u32, g.b as u32, cl as u32),
        (256, 1, 1),
        smem,
        &Args::new()
            .ptr(&saved.k)
            .ptr(ds)
            .ptr(&saved.doc_start)
            .ptr(t.dq)
            .i32(g.s as i32)
            .i32(cfg.window as i32)
            .f32(cfg.scale)
            .i32(nw as i32)
            .i64(per_batch as i64),
    )
}

/// Attention forward. Returns `out` `[B*S, 8*Dh]` and the state backward needs.
pub fn forward(
    gpu: &Gpu,
    cfg: &Config,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    doc_start: &Tensor,
    sinks: Option<&Tensor>,
) -> Result<(Tensor, Saved)> {
    check_inputs(cfg, q, k, v, doc_start, sinks)?;
    let g = cfg.g;
    let out = gpu.empty(&[g.b * g.s, g.hq * g.dh], DType::BF16)?;
    let lse = gpu.empty(&[g.b, g.hq, g.s], DType::F32)?;
    forward_into(gpu, cfg, q, k, v, doc_start, sinks, &out, &lse)?;
    Ok((
        out.clone(),
        Saved {
            q: q.clone(),
            k: k.clone(),
            v: v.clone(),
            out,
            lse,
            doc_start: doc_start.clone(),
            sinks: None,
            cfg: *cfg,
        },
    ))
}

/// Backward from `dout` `[B*S, 8*Dh]` into fresh BF16 buffers.
pub fn backward(gpu: &Gpu, saved: &Saved, dout: &Tensor) -> Result<Grads> {
    let g = saved.cfg.g;
    let dq = gpu.empty(&[g.b, g.hq, g.s, g.dh], DType::BF16)?;
    let dk = gpu.empty(&[g.b, g.hkv, g.s, g.dh], DType::BF16)?;
    let dv = gpu.empty(&[g.b, g.hkv, g.s, g.dh], DType::BF16)?;
    backward_into(gpu, saved, dout, &Targets { dq: &dq, dk: &dk, dv: &dv, accumulate: false, dsinks: None })?;
    Ok(Grads { dq, dk, dv, dsinks: None })
}

/// Band width (key tiles per 64-row tile) and blocks per batch row of the dS scratch (see
/// `band_offset` in `mqa.cuh`).
pub fn scratch_layout(s: usize, window: usize) -> (usize, usize) {
    let nt = s.div_ceil(64);
    let nw = if window > 0 { (window.saturating_sub(1).div_ceil(64) + 1).min(nt) } else { nt };
    (nw, band_offset(s.div_ceil(8), nw))
}

fn band_offset(rt: usize, nw: usize) -> usize {
    let r0 = 8 * (nw - 1);
    if rt <= r0 {
        let (a, c) = (rt / 8, rt % 8);
        4 * a * (a + 1) + c * (a + 1)
    } else {
        4 * (nw - 1) * nw + (rt - r0) * nw
    }
}

/// Bytes of transient scratch one backward call allocates (BF16 dS blocks, F32 Di).
pub fn backward_scratch_bytes(cfg: &Config) -> usize {
    let g = cfg.g;
    let (_, per_batch) = scratch_layout(g.s, cfg.window);
    g.b * per_batch * 8192 + g.b * g.hq * g.s * 4
}

/// Backward into caller buffers (see [`Targets`]; `dk` and `dv` must be distinct tensors;
/// `dsinks` is ignored, there are no sinks).
pub fn backward_into(gpu: &Gpu, saved: &Saved, dout: &Tensor, t: &Targets) -> Result<()> {
    let cfg = &saved.cfg;
    supports(cfg)?;
    let g = cfg.g;
    if saved.sinks.is_some() {
        return Err(unsupported("sinks".into()));
    }
    if dout.dtype() != DType::BF16 || dout.numel() != g.b * g.s * g.hq * g.dh {
        return Err(unsupported("dout".into()));
    }
    if t.dq.dtype() != DType::BF16 || t.dq.numel() != g.b * g.hq * g.s * g.dh {
        return Err(unsupported("dq buffer".into()));
    }
    let gdt = t.dk.dtype();
    if gdt != t.dv.dtype() || !matches!(gdt, DType::BF16 | DType::F32) || t.dk.numel() != g.b * g.s * g.dh || t.dv.numel() != t.dk.numel() {
        return Err(unsupported("dk/dv buffers".into()));
    }
    if t.dk.ptr() == t.dv.ptr() {
        return Err(unsupported("dk and dv as one tensor (K == V)".into()));
    }
    let cl = cluster(g.dh);
    let d512 = cl > 1;

    let di = gpu.empty(&[g.b, g.hq, g.s], DType::F32)?;
    let rows = g.b * g.s * g.hq;
    let f = gpu.function(&BWD, if d512 { "mqa_dot_d512" } else { "mqa_dot_d256" })?;
    gpu.launch(&f, (rows.div_ceil(8) as u32, 1, 1), (256, 1, 1), 0, &Args::new().ptr(&saved.out).ptr(dout).ptr(&di).i64(rows as i64).i32(g.s as i32))?;

    let (nw, per_batch) = scratch_layout(g.s, cfg.window);
    let ds = gpu.empty(&[g.b * per_batch, 4096], DType::BF16)?;
    let kqend = gpu.empty(&[g.b * g.s.div_ceil(64)], DType::I32)?;
    if USE_V1.with(|v| v.get()) {
        return backward_v1(gpu, saved, dout, t, &di, &ds, nw, per_batch);
    }
    let ws = WS.with(|w| w.get());
    let name = match (ws, d512, gdt == DType::F32) {
        (false, false, false) => "mqa_dkv_d256_bf16",
        (false, false, true) => variant("mqa_dkv_d256_f32"),
        (false, true, false) => "mqa_dkv_d512_bf16",
        (false, true, true) => variant("mqa_dkv_d512_f32"),
        (true, false, false) => "mqa_dkvws_d256_bf16",
        (true, false, true) => variant("mqa_dkvws_d256_f32"),
        (true, true, false) => "mqa_dkvws_d512_bf16",
        (true, true, true) => variant("mqa_dkvws_d512_f32"),
    };
    let smem = if ws { dkv_ws_smem(cl) } else { dkv_smem(cl) };
    let f = func(gpu, &BWD, name, smem)?;
    gpu.launch(
        &f,
        ((cl * g.s.div_ceil(64)) as u32, g.b as u32, 1),
        (if ws { 384 } else { 256 }, 1, 1),
        smem,
        &Args::new()
            .ptr(&saved.q)
            .ptr(&saved.k)
            .ptr(&saved.v)
            .ptr(dout)
            .ptr(&saved.lse)
            .ptr(&di)
            .ptr(&saved.doc_start)
            .ptr(t.dk)
            .ptr(t.dv)
            .ptr(&ds)
            .ptr(&kqend)
            .i32(g.s as i32)
            .i32(cfg.window as i32)
            .f32(cfg.scale)
            .i32(i32::from(t.accumulate))
            .i32(nw as i32)
            .i64(per_batch as i64),
    )?;

    let smem = if ws { dq_ws_smem() } else { dq_smem() };
    let name = match (ws, d512) {
        (true, true) => variant("mqa_dqws_d512"),
        (true, false) => variant("mqa_dqws_d256"),
        (false, true) => variant("mqa_dq_d512"),
        (false, false) => variant("mqa_dq_d256"),
    };
    let f = func(gpu, &BWD, name, smem)?;
    gpu.launch(
        &f,
        (g.s.div_ceil(16) as u32, g.b as u32, cl as u32),
        (if ws { 384 } else { 256 }, 1, 1),
        smem,
        &Args::new()
            .ptr(&saved.k)
            .ptr(&ds)
            .ptr(&kqend)
            .ptr(&saved.doc_start)
            .ptr(t.dq)
            .i32(g.s as i32)
            .i32(cfg.window as i32)
            .f32(cfg.scale)
            .i32(nw as i32)
            .i64(per_batch as i64),
    )
}

// ----- checks ------------------------------------------------------------------------------

fn bf16v(x: Vec<f32>) -> Vec<f32> {
    x.into_iter().map(round_bf16).collect()
}

/// Random problem with score standard deviation about 2 (as attention/flash's checks).
fn make_problem(cfg: Config, doc_start: Vec<i32>, seed: u64) -> flash::HostProblem {
    let g = cfg.g;
    let nq = g.b * g.hq * g.s * g.dh;
    let nk = g.b * g.hkv * g.s * g.dh;
    let a = (6.0 / (cfg.scale as f64 * (g.dh as f64).sqrt())) as f32;
    flash::HostProblem {
        cfg,
        q: bf16v(rand_vec(nq, seed + 1, a)),
        k: bf16v(rand_vec(nk, seed + 2, 1.0)),
        v: bf16v(rand_vec(nk, seed + 3, 1.0)),
        dout: bf16v(rand_vec(nq, seed + 4, 1.0)),
        doc_start,
        sinks: None,
    }
}

struct GpuOut {
    o: Vec<f32>,
    lse: Vec<f32>,
    dq: Vec<f32>,
    dk: Vec<f32>,
    dv: Vec<f32>,
}

fn upload_problem(gpu: &Gpu, p: &flash::HostProblem) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
    let g = p.cfg.g;
    let q = gpu.upload(&p.q, &[g.b, g.hq, g.s, g.dh], DType::BF16)?;
    let k = gpu.upload(&p.k, &[g.b, g.hkv, g.s, g.dh], DType::BF16)?;
    let v = gpu.upload(&p.v, &[g.b, g.hkv, g.s, g.dh], DType::BF16)?;
    let ds = gpu.upload_i32(&p.doc_start, &[g.b * g.s])?;
    let dout = gpu.upload(&p.dout, &[g.b * g.s, g.hq * g.dh], DType::BF16)?;
    Ok((q, k, v, ds, dout))
}

/// NaN-filled buffer: a kernel that skips an element leaves NaN, so stale pool memory can never
/// pass a comparison.
fn poisoned(gpu: &Gpu, shape: &[usize], dtype: DType) -> Result<Tensor> {
    gpu.upload(&vec![f32::NAN; shape.iter().product()], shape, dtype)
}

/// Forward + backward of `p` with this op (`mqa`) or attention/flash, gradients in `gdt`. All
/// outputs go to NaN-filled buffers.
fn run(gpu: &Gpu, p: &flash::HostProblem, mqa: bool, gdt: DType) -> Result<GpuOut> {
    let g = p.cfg.g;
    let (q, k, v, ds, dout) = upload_problem(gpu, p)?;
    let o = poisoned(gpu, &[g.b * g.s, g.hq * g.dh], DType::BF16)?;
    let lse = poisoned(gpu, &[g.b, g.hq, g.s], DType::F32)?;
    if mqa {
        forward_into(gpu, &p.cfg, &q, &k, &v, &ds, None, &o, &lse)?;
    } else {
        flash::forward_into(gpu, &p.cfg, &q, &k, &v, &ds, None, &o, &lse)?;
    }
    let saved = Saved { q, k, v, out: o, lse, doc_start: ds, sinks: None, cfg: p.cfg };
    let dq = poisoned(gpu, &[g.b, g.hq, g.s, g.dh], DType::BF16)?;
    let dk = poisoned(gpu, &[g.b, 1, g.s, g.dh], gdt)?;
    let dv = poisoned(gpu, &[g.b, 1, g.s, g.dh], gdt)?;
    let t = Targets { dq: &dq, dk: &dk, dv: &dv, accumulate: false, dsinks: None };
    if mqa {
        backward_into(gpu, &saved, &dout, &t)?;
    } else {
        flash::backward_into(gpu, &saved, &dout, &t)?;
    }
    Ok(GpuOut {
        o: gpu.to_vec_f32(&saved.out)?,
        lse: gpu.to_vec_f32(&saved.lse)?,
        dq: gpu.to_vec_f32(&dq)?,
        dk: gpu.to_vec_f32(&dk)?,
        dv: gpu.to_vec_f32(&dv)?,
    })
}

fn rel_l2<W: Copy + Into<f64>>(got: &[f32], want: &[W]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let w: f64 = w.into();
        let e = g as f64 - w;
        num += e * e;
        den += w * w;
    }
    if den == 0.0 { num.sqrt() } else { (num / den).sqrt() }
}

fn max_abs<W: Copy + Into<f64>>(x: &[W]) -> f64 {
    x.iter().map(|&v| v.into().abs()).fold(0.0, f64::max)
}

/// BF16 tolerance (as attention/flash): elementwise `|got - want| <= max(frac * max|want|,
/// 1e-5) + rtol * |want|` and relative L2 `<= l2`.
fn judge<W: Copy + Into<f64>>(r: &mut CheckReport, what: &str, got: &[f32], want: &[W], frac: f64, rtol: f64, l2: f64) {
    let mut ok = got.len() == want.len();
    let atol = (frac * max_abs(want)).max(1e-5);
    let mut worst = 0f64;
    for (&g, &w) in got.iter().zip(want) {
        let w: f64 = w.into();
        let e = (g as f64 - w).abs();
        if !e.is_finite() || e > atol + rtol * w.abs() {
            ok = false;
        }
        worst = worst.max(if e.is_finite() { e } else { f64::INFINITY });
    }
    let rl2 = rel_l2(got, want);
    ok &= rl2 <= l2;
    r.errors.push((format!("{what} (max_rel = rel L2 <= {l2:e})"), worst, rl2, atol));
    r.passed &= ok;
}

fn judge_exact(r: &mut CheckReport, what: &str, got: &[f32], want: &[f32]) {
    let mut worst = 0f64;
    let mut ok = got.len() == want.len();
    for (&g, &w) in got.iter().zip(want) {
        if g.to_bits() != w.to_bits() {
            ok = false;
            worst = worst.max((g as f64 - w as f64).abs());
        }
    }
    r.errors.push((what.to_string(), worst, 0.0, 0.0));
    r.passed &= ok;
}

const F64_FRAC: f64 = 2e-2;
const F64_RTOL: f64 = 2e-2;
const F64_L2: f64 = 1e-2;

fn heads(b: usize, s: usize, dh: usize) -> Heads {
    Heads { b, s, hq: HQ, hkv: 1, dh }
}

fn doc_start_rows(b: usize, s: usize, lengths: &[usize]) -> Vec<i32> {
    assert_eq!(lengths.iter().sum::<usize>(), s);
    let one = DocLayout::single_row(lengths).doc_start;
    (0..b).flat_map(|_| one.iter().copied()).collect()
}

/// flash_mqa vs f64, with attention/flash vs f64 recorded alongside.
fn f64_case(gpu: &Gpu, name: String, p: &flash::HostProblem) -> Result<CheckReport> {
    let want = flash::cpu_reference(p);
    let f = run(gpu, p, true, DType::BF16)?;
    let mut r = CheckReport::new(name);
    judge(&mut r, "out", &f.o, &want.o, F64_FRAC, F64_RTOL, F64_L2);
    judge(&mut r, "lse", &f.lse, &want.lse, 1e-4, 1e-4, 1e-4);
    judge(&mut r, "dQ", &f.dq, &want.dq, F64_FRAC, F64_RTOL, F64_L2);
    judge(&mut r, "dK", &f.dk, &want.dk, F64_FRAC, F64_RTOL, F64_L2);
    judge(&mut r, "dV", &f.dv, &want.dv, F64_FRAC, F64_RTOL, F64_L2);
    let fl = run(gpu, p, false, DType::BF16)?;
    for (tag, x) in [("flash_mqa", &f), ("flash", &fl)] {
        r.note.push_str(&format!(
            "{tag} relL2 out {:.2e} dQ {:.2e} dK {:.2e} dV {:.2e}; ",
            rel_l2(&x.o, &want.o),
            rel_l2(&x.dq, &want.dq),
            rel_l2(&x.dk, &want.dk),
            rel_l2(&x.dv, &want.dv)
        ));
    }
    Ok(r)
}

/// Mask probe (as attention/flash): Q = 0 makes every visible score 0, so `exp(lse)` is the
/// exact count of visible keys, and with dO = 1 (F32 dK/dV) `dV[k] = sum of bf16(1/count)`
/// over the queries that see k; one key too many or too few changes these by >= 1/W.
fn mask_probe(gpu: &Gpu, cfg: Config, doc_start: Vec<i32>) -> Result<CheckReport> {
    let g = cfg.g;
    let (s, d) = (g.s, g.dh);
    let mut p = make_problem(cfg, doc_start, 77);
    p.q.iter_mut().for_each(|x| *x = 0.0);
    p.dout.iter_mut().for_each(|x| *x = 1.0);
    let f = run(gpu, &p, true, DType::F32)?;
    let lo = |b: usize, i: usize| -> usize {
        let ds = p.doc_start[b * s + i] as usize;
        if cfg.window > 0 { ds.max((i + 1).saturating_sub(cfg.window)) } else { ds }
    };
    let mut want_n = vec![0f32; g.b * g.hq * s];
    let mut want_dv = vec![0f64; g.b * s * d];
    for b in 0..g.b {
        for h in 0..g.hq {
            for i in 0..s {
                let n = i + 1 - lo(b, i);
                want_n[(b * g.hq + h) * s + i] = n as f32;
                let w = round_bf16(1.0 / n as f32) as f64;
                for j in lo(b, i)..=i {
                    for c in 0..d {
                        want_dv[(b * s + j) * d + c] += w;
                    }
                }
            }
        }
    }
    let got_n: Vec<f32> = f.lse.iter().map(|&l| (l as f64).exp().round() as f32).collect();
    let mut r = CheckReport::new(format!("mask probe B={} S={s} D={d} W={} (exp(lse)=count, dV=sum 1/count)", g.b, cfg.window));
    judge_exact(&mut r, "visible count", &got_n, &want_n);
    let min_step = 1.0 / (if cfg.window > 0 { cfg.window.min(s) } else { s }) as f64;
    r.compare("dV", &f.dv, &want_dv.iter().map(|&x| x as f32).collect::<Vec<_>>(), 0.1 * min_step, 0.0);
    Ok(r)
}

/// wgmma layout probe: the three operand layouts the kernels use, against a CPU product.
fn layout_probe(gpu: &Gpu) -> Result<CheckReport> {
    let a = bf16v(rand_vec(64 * 256, 11, 1.0));
    let bm = bf16v(rand_vec(64 * 256, 12, 1.0));
    let p = bf16v(rand_vec(64 * 64, 13, 1.0));
    let v = bf16v(rand_vec(64 * 256, 14, 1.0));
    let tt = bf16v(rand_vec(64 * 64, 15, 1.0));
    let up = |x: &[f32], n: usize| gpu.upload(x, &[n], DType::BF16);
    let (ga, gb, gp, gv, gt) = (up(&a, a.len())?, up(&bm, bm.len())?, up(&p, p.len())?, up(&v, v.len())?, up(&tt, tt.len())?);
    let c1 = gpu.zeros(&[64 * 64], DType::F32)?;
    let c2 = gpu.zeros(&[64 * 256], DType::F32)?;
    let c3 = gpu.zeros(&[64 * 256], DType::F32)?;
    let smem = 1024 + 4 * 32768;
    let f = func(gpu, &FWD, "mqa_probe", smem)?;
    gpu.launch(&f, (1, 1, 1), (128, 1, 1), smem, &Args::new().ptr(&ga).ptr(&gb).ptr(&gp).ptr(&gv).ptr(&gt).ptr(&c1).ptr(&c2).ptr(&c3))?;
    let mut w1 = vec![0f32; 64 * 64];
    let mut w2 = vec![0f32; 64 * 256];
    let mut w3 = vec![0f32; 64 * 256];
    for i in 0..64 {
        for j in 0..64 {
            w1[i * 64 + j] = (0..256).map(|k| a[i * 256 + k] as f64 * bm[j * 256 + k] as f64).sum::<f64>() as f32;
        }
        for j in 0..256 {
            w2[i * 256 + j] = (0..64).map(|k| p[i * 64 + k] as f64 * v[k * 256 + j] as f64).sum::<f64>() as f32;
            w3[i * 256 + j] = (0..64).map(|k| tt[k * 64 + i] as f64 * v[k * 256 + j] as f64).sum::<f64>() as f32;
        }
    }
    let mut r = CheckReport::new("wgmma layout probe: SS K-major (Q K^T), RS MN-major B (P V), SS MN-major A and B (dS K)");
    r.compare("C1 = A B^T", &gpu.to_vec_f32(&c1)?, &w1, 1e-3, 1e-4);
    r.compare("C2 = P V", &gpu.to_vec_f32(&c2)?, &w2, 1e-3, 1e-4);
    r.compare("C3 = T^T V", &gpu.to_vec_f32(&c3)?, &w3, 1e-3, 1e-4);
    Ok(r)
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = vec![layout_probe(gpu)?];
    // 1. Both head dims, two scales, non-multiple-of-64 lengths, two documents in row 1, vs f64.
    for (i, &dh) in HEAD_DIMS.iter().enumerate() {
        for (j, scale) in [None, Some(1.0f32)].into_iter().enumerate() {
            let s = 150;
            let mut cfg = Config::new(heads(2, s, dh));
            if let Some(x) = scale {
                cfg = cfg.scale(x);
            }
            let mut ds = doc_start_rows(1, s, &[s]);
            ds.extend(doc_start_rows(1, s, &[67, 83]));
            let p = make_problem(cfg, ds, 100 + 10 * i as u64 + j as u64);
            out.push(f64_case(gpu, format!("f64 B=2 S=150 D={dh} scale={} docs [150 | 67+83]", cfg.scale), &p)?);
        }
    }
    let cfg = Config::new(heads(1, 300, 512)).scale(1.0);
    let p = make_problem(cfg, doc_start_rows(1, 300, &[100, 200]), 130);
    out.push(f64_case(gpu, "f64 gemma global [8,1,512] scale=1 S=300 docs 100+200".into(), &p)?);
    // 2. Small windows and tiny documents: each key carries >= 1/W of its row.
    for &(dh, w, s) in &[(256usize, 1usize, 70usize), (256, 3, 129), (256, 17, 200), (512, 64, 191), (512, 65, 160), (256, 100, 333)] {
        let cfg = Config::new(heads(1, s, dh)).window(w);
        let ds = doc_start_rows(1, s, &[1, 2, 3, 5, 9, 40, s - 60]);
        let p = make_problem(cfg, ds, 200 + w as u64);
        out.push(f64_case(gpu, format!("f64 window W={w} S={s} D={dh} docs 1,2,3,5,9,40,{}", s - 60), &p)?);
    }
    // 3. Gemma local window boundary (W=512, scale 1) and a global mask probe.
    for &s in &[511usize, 512, 513] {
        let cfg = Config::new(heads(1, s, 256)).window(512).scale(1.0);
        let p = make_problem(cfg, vec![0; s], 400 + s as u64);
        out.push(f64_case(gpu, format!("f64 gemma local [8,1,256] W=512 scale=1 S={s}"), &p)?);
        out.push(mask_probe(gpu, Config::new(heads(1, s, 256)).window(512), vec![0; s])?);
    }
    out.push(mask_probe(gpu, Config::new(heads(2, 700, 512)), doc_start_rows(2, 700, &[333, 367]))?);
    // 4. Native sizes against attention/flash; both kernel generations bitwise equal.
    out.extend(native_vs_flash(gpu)?);
    out.extend(kernel_variants(gpu)?);
    // 5. Packed documents (YAML lengths, T = 8192).
    out.extend(packed_checks(gpu)?);
    // 6. Shared KV: accumulation over 16 local / 4 global consumers.
    out.extend(shared_kv_checks(gpu)?);
    // 7. Unsupported configurations are errors, not wrong results.
    out.push(unsupported_checks(gpu)?);
    Ok(out)
}

/// Native Gemma shapes vs attention/flash (both BF16 with FP32 accumulation; bound 1% relative
/// L2, 5% of the max elementwise), F32 dK/dV, and run-to-run bitwise determinism.
fn native_vs_flash(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let cases: Vec<(&str, Config)> = vec![
        ("gemma local [8,1,256] W=512 base", Config::new(heads(4, 2048, 256)).window(512).scale(1.0)),
        ("gemma global [8,1,512] base", Config::new(heads(4, 2048, 512)).scale(1.0)),
        ("gemma local short", Config::new(heads(16, 512, 256)).window(512).scale(1.0)),
        ("gemma global short", Config::new(heads(16, 512, 512)).scale(1.0)),
        ("gemma local long", Config::new(heads(1, 8192, 256)).window(512).scale(1.0)),
        ("gemma global long", Config::new(heads(1, 8192, 512)).scale(1.0)),
    ];
    let mut out = Vec::new();
    for (i, (name, cfg)) in cases.into_iter().enumerate() {
        let g = cfg.g;
        let p = make_problem(cfg, vec![0; g.b * g.s], 600 + i as u64);
        let f = run(gpu, &p, true, DType::F32)?;
        let n = run(gpu, &p, false, DType::F32)?;
        let mut r = CheckReport::new(format!("vs attention/flash {name} B={} S={} (F32 dK/dV)", g.b, g.s));
        judge(&mut r, "out", &f.o, &n.o, 5e-2, 0.0, 1e-2);
        judge(&mut r, "lse", &f.lse, &n.lse, 1e-4, 1e-4, 1e-4);
        judge(&mut r, "dQ", &f.dq, &n.dq, 5e-2, 0.0, 1e-2);
        judge(&mut r, "dK", &f.dk, &n.dk, 5e-2, 0.0, 1e-2);
        judge(&mut r, "dV", &f.dv, &n.dv, 5e-2, 0.0, 1e-2);
        if i < 2 {
            let f2 = run(gpu, &p, true, DType::F32)?;
            judge_exact(&mut r, "rerun out", &f2.o, &f.o);
            judge_exact(&mut r, "rerun dQ", &f2.dq, &f.dq);
            judge_exact(&mut r, "rerun dK", &f2.dk, &f.dk);
            judge_exact(&mut r, "rerun dV", &f2.dv, &f.dv);
        }
        out.push(r);
    }
    Ok(out)
}

/// The warp-specialized and the lockstep forward and dK/dV kernels do the same arithmetic in the
/// same order: out, LSE, dQ, dK, dV must be bitwise equal (native shapes, a small window, packed
/// documents; F32 and BF16 gradient targets).
fn kernel_variants(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let layout = DocLayout::single_row(&YAML_DOC_LENGTHS);
    let cases: Vec<(String, Config, Vec<i32>, DType)> = vec![
        ("local base".into(), Config::new(heads(4, 2048, 256)).window(512).scale(1.0), vec![0; 4 * 2048], DType::F32),
        ("global base".into(), Config::new(heads(4, 2048, 512)).scale(1.0), vec![0; 4 * 2048], DType::F32),
        ("W=100 S=333".into(), Config::new(heads(2, 333, 256)).window(100), doc_start_rows(2, 333, &[1, 2, 3, 5, 9, 40, 273]), DType::BF16),
        ("global S=300".into(), Config::new(heads(2, 300, 512)), doc_start_rows(2, 300, &[100, 200]), DType::BF16),
        ("packed local".into(), Config::new(heads(1, layout.s, 256)).window(512).scale(1.0), layout.doc_start.clone(), DType::F32),
        ("packed global".into(), Config::new(heads(1, layout.s, 512)).scale(1.0), layout.doc_start.clone(), DType::F32),
    ];
    let mut out = Vec::new();
    for (i, (name, cfg, ds, gdt)) in cases.into_iter().enumerate() {
        let g = cfg.g;
        let p = make_problem(cfg, ds, 1500 + i as u64);
        let mut res = Vec::new();
        for ws in [true, false] {
            WS.with(|w| w.set(ws));
            let r = run(gpu, &p, true, gdt);
            WS.with(|w| w.set(true));
            res.push(r?);
        }
        let mut r = CheckReport::new(format!(
            "warp-specialized = lockstep kernels (bitwise): {name} B={} S={} D={} {gdt:?} dK/dV",
            g.b, g.s, g.dh
        ));
        judge_exact(&mut r, "out", &res[0].o, &res[1].o);
        judge_exact(&mut r, "lse", &res[0].lse, &res[1].lse);
        judge_exact(&mut r, "dQ", &res[0].dq, &res[1].dq);
        judge_exact(&mut r, "dK", &res[0].dk, &res[1].dk);
        judge_exact(&mut r, "dV", &res[0].dv, &res[1].dv);
        out.push(r);
    }
    Ok(out)
}

fn slice_tokens(x: &[f32], start: usize, len: usize, width: usize) -> Vec<f32> {
    x[start * width..(start + len) * width].to_vec()
}
fn slice_heads(x: &[f32], h: usize, s: usize, d: usize, start: usize, len: usize) -> Vec<f32> {
    (0..h).flat_map(|hh| x[(hh * s + start) * d..(hh * s + start + len) * d].to_vec()).collect()
}

/// Packed YAML documents (one row, T = 8192): packed = each document alone, and replacing every
/// even-indexed document leaves every odd-indexed one bitwise unchanged.
fn packed_checks(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let layout = DocLayout::single_row(&YAML_DOC_LENGTHS);
    let s = layout.s;
    let cases: Vec<(&str, Config)> = vec![
        ("gemma local [8,1,256] W=512 scale=1", Config::new(heads(1, s, 256)).window(512).scale(1.0)),
        ("gemma global [8,1,512] scale=1", Config::new(heads(1, s, 512)).scale(1.0)),
    ];
    let mut out = Vec::new();
    for (ci, (name, cfg)) in cases.into_iter().enumerate() {
        let g = cfg.g;
        let d = g.dh;
        let p = make_problem(cfg, layout.doc_start.clone(), 700 + ci as u64);
        let f = run(gpu, &p, true, DType::BF16)?;
        let (mut a, mut b) = ([Vec::new(), Vec::new(), Vec::new(), Vec::new()], [Vec::new(), Vec::new(), Vec::new(), Vec::new()]);
        for (start, len) in layout.docs() {
            let sub = flash::HostProblem {
                cfg: Config { g: Heads { s: len, ..g }, ..cfg },
                q: slice_heads(&p.q, g.hq, s, d, start, len),
                k: slice_heads(&p.k, 1, s, d, start, len),
                v: slice_heads(&p.v, 1, s, d, start, len),
                dout: slice_tokens(&p.dout, start, len, g.hq * d),
                doc_start: vec![0; len],
                sinks: None,
            };
            let x = run(gpu, &sub, true, DType::BF16)?;
            a[0].extend(x.o);
            a[1].extend(x.dq);
            a[2].extend(x.dk);
            a[3].extend(x.dv);
            b[0].extend(slice_tokens(&f.o, start, len, g.hq * d));
            b[1].extend(slice_heads(&f.dq, g.hq, s, d, start, len));
            b[2].extend(slice_heads(&f.dk, 1, s, d, start, len));
            b[3].extend(slice_heads(&f.dv, 1, s, d, start, len));
        }
        let mut r = CheckReport::new(format!("packed YAML docs (21, T=8192) = each doc alone: {name}"));
        for (i, what) in ["out", "dQ", "dK", "dV"].iter().enumerate() {
            judge(&mut r, what, &b[i], &a[i], 1e-2, 1e-2, 5e-3);
        }
        out.push(r);

        let mut p2 = p.clone();
        let fresh = make_problem(cfg, layout.doc_start.clone(), 900 + ci as u64);
        for (di, (start, len)) in layout.docs().enumerate() {
            if di % 2 == 1 {
                continue;
            }
            for h in 0..g.hq {
                let o = (h * s + start) * d;
                p2.q[o..o + len * d].copy_from_slice(&fresh.q[o..o + len * d]);
            }
            let o = start * d;
            p2.k[o..o + len * d].copy_from_slice(&fresh.k[o..o + len * d]);
            p2.v[o..o + len * d].copy_from_slice(&fresh.v[o..o + len * d]);
            let w = g.hq * d;
            p2.dout[start * w..(start + len) * w].copy_from_slice(&fresh.dout[start * w..(start + len) * w]);
        }
        let f2 = run(gpu, &p2, true, DType::BF16)?;
        let mut r = CheckReport::new(format!("packed: replacing even documents leaves odd documents bitwise unchanged: {name}"));
        let (mut a, mut b) = ([Vec::new(), Vec::new(), Vec::new(), Vec::new()], [Vec::new(), Vec::new(), Vec::new(), Vec::new()]);
        for (di, (start, len)) in layout.docs().enumerate() {
            if di % 2 == 0 {
                continue;
            }
            for (x, y) in [(&f, &mut a), (&f2, &mut b)] {
                y[0].extend(slice_tokens(&x.o, start, len, g.hq * d));
                y[1].extend(slice_heads(&x.dq, g.hq, s, d, start, len));
                y[2].extend(slice_heads(&x.dk, 1, s, d, start, len));
                y[3].extend(slice_heads(&x.dv, 1, s, d, start, len));
            }
        }
        for (i, what) in ["out", "dQ", "dK", "dV"].iter().enumerate() {
            judge_exact(&mut r, what, &b[i], &a[i]);
        }
        out.push(r);
    }
    // Packed against f64 (first 12 YAML documents) and the packed mask probe.
    let small = DocLayout::single_row(&YAML_DOC_LENGTHS[..12]);
    let cfg = Config::new(heads(1, small.s, 256)).window(100);
    let p = make_problem(cfg, small.doc_start.clone(), 950);
    out.push(f64_case(gpu, format!("f64 packed YAML docs 1..12 (S={}) D=256 W=100", small.s), &p)?);
    out.push(mask_probe(gpu, Config::new(heads(1, layout.s, 256)).window(512), layout.doc_start.clone())?);
    Ok(out)
}

/// Shared KV (C009): consumers accumulate into the producer's dK/dV; the accumulated buffer
/// must equal the sequential sum of each consumer's own result, bitwise (F32 and BF16).
fn shared_kv_checks(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    let cases: Vec<(&str, Config, usize)> = vec![
        ("gemma local [8,1,256] W=512, 16 consumers", Config::new(heads(2, 700, 256)).window(512).scale(1.0), 16),
        ("gemma global [8,1,512], 4 consumers", Config::new(heads(1, 600, 512)).scale(1.0), 4),
    ];
    for (ci, (name, cfg, nc)) in cases.into_iter().enumerate() {
        let g = cfg.g;
        let ds = doc_start_rows(g.b, g.s, &[g.s / 2 + 3, g.s - g.s / 2 - 3]);
        let base = make_problem(cfg, ds.clone(), 1000 + ci as u64 * 10);
        let k = gpu.upload(&base.k, &[g.b, 1, g.s, g.dh], DType::BF16)?;
        let v = gpu.upload(&base.v, &[g.b, 1, g.s, g.dh], DType::BF16)?;
        let dsg = gpu.upload_i32(&ds, &[g.b * g.s])?;
        let nkv = g.b * g.s * g.dh;
        for gdt in [DType::F32, DType::BF16] {
            let acc_k = gpu.zeros(&[g.b, 1, g.s, g.dh], gdt)?;
            let acc_v = gpu.zeros(&[g.b, 1, g.s, g.dh], gdt)?;
            let (mut want_k, mut want_v) = (vec![0f32; nkv], vec![0f32; nkv]);
            let mut note = String::new();
            for c in 0..nc {
                let pc = make_problem(cfg, ds.clone(), 1001 + ci as u64 * 10 + c as u64);
                let q = gpu.upload(&pc.q, &[g.b, g.hq, g.s, g.dh], DType::BF16)?;
                let dout = gpu.upload(&pc.dout, &[g.b * g.s, g.hq * g.dh], DType::BF16)?;
                let (_, saved) = forward(gpu, &cfg, &q, &k, &v, &dsg, None)?;
                let dq = gpu.empty(&[g.b, g.hq, g.s, g.dh], DType::BF16)?;
                let ck = gpu.empty(&[g.b, 1, g.s, g.dh], DType::F32)?;
                let cv = gpu.empty(&[g.b, 1, g.s, g.dh], DType::F32)?;
                backward_into(gpu, &saved, &dout, &Targets { dq: &dq, dk: &ck, dv: &cv, accumulate: false, dsinks: None })?;
                let (ck, cv) = (gpu.to_vec_f32(&ck)?, gpu.to_vec_f32(&cv)?);
                for i in 0..nkv {
                    if gdt == DType::F32 {
                        want_k[i] += ck[i];
                        want_v[i] += cv[i];
                    } else {
                        want_k[i] = round_bf16(want_k[i] + ck[i]);
                        want_v[i] = round_bf16(want_v[i] + cv[i]);
                    }
                }
                if gdt == DType::F32 && c == 0 {
                    let mut pr = base.clone();
                    pr.q = pc.q.clone();
                    pr.dout = pc.dout.clone();
                    let rf = flash::cpu_reference(&pr);
                    note = format!("consumer 0 vs f64 relL2 dK {:.2e} dV {:.2e}; ", rel_l2(&ck, &rf.dk), rel_l2(&cv, &rf.dv));
                }
                backward_into(gpu, &saved, &dout, &Targets { dq: &dq, dk: &acc_k, dv: &acc_v, accumulate: true, dsinks: None })?;
            }
            let mut r = CheckReport::new(format!("shared KV {name}: accumulated {gdt} dK/dV = sum of consumers"));
            judge_exact(&mut r, "dK", &gpu.to_vec_f32(&acc_k)?, &want_k);
            judge_exact(&mut r, "dV", &gpu.to_vec_f32(&acc_v)?, &want_v);
            r.note = note;
            out.push(r);
        }
    }
    Ok(out)
}

fn unsupported_checks(gpu: &Gpu) -> Result<CheckReport> {
    let mut r = CheckReport::new("unsupported configurations return errors (Hkv=2, D=128, sinks, K==V target)");
    let mut expect_err = |what: &str, res: Result<()>| {
        let ok = res.is_err();
        r.errors.push((format!("{what}: error returned = {ok}"), 0.0, 0.0, 0.0));
        r.passed &= ok;
    };
    let g = heads(1, 64, 256);
    let q = gpu.zeros(&[1, 8, 64, 256], DType::BF16)?;
    let k = gpu.zeros(&[1, 1, 64, 256], DType::BF16)?;
    let ds = gpu.zeros(&[64], DType::I32)?;
    let k2 = gpu.zeros(&[1, 2, 64, 256], DType::BF16)?;
    expect_err("Hkv=2", forward(gpu, &Config::new(Heads { hkv: 2, ..g }), &q, &k2, &k2, &ds, None).map(|_| ()));
    let q128 = gpu.zeros(&[1, 8, 64, 128], DType::BF16)?;
    let k128 = gpu.zeros(&[1, 1, 64, 128], DType::BF16)?;
    expect_err("D=128", forward(gpu, &Config::new(Heads { dh: 128, ..g }), &q128, &k128, &k128, &ds, None).map(|_| ()));
    let sinks = gpu.zeros(&[8], DType::F32)?;
    expect_err("sinks", forward(gpu, &Config::new(g), &q, &k, &k, &ds, Some(&sinks)).map(|_| ()));
    let (_, saved) = forward(gpu, &Config::new(g), &q, &k, &k, &ds, None)?;
    let dout = gpu.zeros(&[64, 8 * 256], DType::BF16)?;
    let dq = gpu.zeros(&[1, 8, 64, 256], DType::BF16)?;
    let dkv = gpu.zeros(&[1, 1, 64, 256], DType::F32)?;
    expect_err("dk == dv", backward_into(gpu, &saved, &dout, &Targets { dq: &dq, dk: &dkv, dv: &dkv, accumulate: false, dsinks: None }));
    Ok(r)
}

// ----- benchmark ---------------------------------------------------------------------------

/// Dims: `B`, `S`, `D` (256 or 512), `W` (window, 0 = none), `packed` (1 = YAML document
/// lengths, B=1 S=8192), `flash` (1 = also time attention/flash on the same inputs, default 1),
/// `v1` (1 = also time the frozen v1 kernels, default 1), `ws` (0 = lockstep kernels), `dbg` (kernel variants, bits: 1 no wgmma, 2 no loads, 4 no softmax / dS arithmetic, 8 no
/// cluster exchange, 16 no dS stores; one of `DBG_VARIANTS`; per-kernel times only, the results
/// are wrong), `wgbench` (1 = wgmma throughput of the instruction shapes used).
/// Hq = 8, Hkv = 1, scale 1 (Gemma 4). Default: local base (B=4 S=2048 D=256 W=512).
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    if args.get("wgbench", 0) == 1 {
        return wgbench(gpu, args);
    }
    DBG.with(|d| d.set(args.get("dbg", 0)));
    WS.with(|w| w.set(args.get("ws", 1) == 1));
    let r = bench_main(gpu, args);
    DBG.with(|d| d.set(0));
    WS.with(|w| w.set(true));
    r
}

/// wgmma throughput: one CTA per SM, two warpgroups, each issuing `iters` committed-and-waited
/// groups of the kernels' instruction shapes from shared memory.
fn wgbench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let sms = gpu.info().multiprocessors.max(1) as u32;
    let iters = 2000;
    let smem = 1024 + 2 * 65536;
    let f = func(gpu, &FWD, "mqa_wgbench", smem)?;
    let out = gpu.zeros(&[256], DType::F32)?;
    let mut rep = Vec::new();
    for (mode, what, per_group) in [
        (0, "16 x SS m64n64k16 (scores)", 16.0 * 64.0 * 64.0 * 16.0 * 2.0),
        (1, "4 x RS m64n256k16 (P V)", 4.0 * 64.0 * 256.0 * 16.0 * 2.0),
        (2, "4 x SS m64n256k16 MN-major (dS K)", 4.0 * 64.0 * 256.0 * 16.0 * 2.0),
        (3, "16 x SS m64n128k16", 16.0 * 64.0 * 128.0 * 16.0 * 2.0),
    ] {
        let ms = time_iters(gpu, args.warmup, args.iters.min(20), || {
            gpu.launch(&f, (sms, 1, 1), (256, 1, 1), smem, &Args::new().ptr(&out).i32(mode).i32(iters))
        })?;
        rep.push(BenchReport {
            name: format!("wgmma {what}, 2 warpgroups/SM, wait per group"),
            shape: format!("{sms} CTAs x {iters} groups"),
            samples_ms: ms,
            flops: per_group * 2.0 * iters as f64 * sms as f64,
            bytes: 0.0,
        });
    }
    Ok(rep)
}

fn bench_main(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let g = heads(args.get("B", 4), args.get("S", 2048), args.get("D", 256));
    let window = args.get("W", if g.dh == 256 { 512 } else { 0 });
    let cfg = Config::new(g).window(window).scale(1.0);
    let packed = args.get("packed", 0) == 1;
    let (ds_host, lengths) = if packed {
        let l = DocLayout::single_row(&YAML_DOC_LENGTHS);
        assert!(g.b == 1 && g.s == l.s, "packed bench needs B=1 S=8192");
        (l.doc_start.clone(), l.lengths.clone())
    } else {
        (vec![0; g.b * g.s], vec![g.s; g.b])
    };
    let nq = g.b * g.hq * g.s * g.dh;
    let nk = g.b * g.s * g.dh;
    let a = 6.0 / (cfg.scale * (g.dh as f32).sqrt());
    let q = gpu.upload(&rand_vec(nq, 1, a), &[g.b, g.hq, g.s, g.dh], DType::BF16)?;
    let k = gpu.upload(&rand_vec(nk, 2, 1.0), &[g.b, 1, g.s, g.dh], DType::BF16)?;
    let v = gpu.upload(&rand_vec(nk, 3, 1.0), &[g.b, 1, g.s, g.dh], DType::BF16)?;
    let ds = gpu.upload_i32(&ds_host, &[g.b * g.s])?;
    let dout = gpu.upload(&rand_vec(nq, 4, 1.0), &[g.b * g.s, g.hq * g.dh], DType::BF16)?;
    let shape = format!("B={} S={} Hq=8 Hkv=1 D={} W={window}{}", g.b, g.s, g.dh, if packed { " packed" } else { "" });
    let fl = forward_flops(&cfg, &lengths);
    let dq = gpu.empty(&[g.b, g.hq, g.s, g.dh], DType::BF16)?;
    let dk = gpu.empty(&[g.b, 1, g.s, g.dh], DType::F32)?;
    let dv = gpu.empty(&[g.b, 1, g.s, g.dh], DType::F32)?;
    let t = Targets { dq: &dq, dk: &dk, dv: &dv, accumulate: true, dsinks: None };
    let mut out = Vec::new();
    let dbg = DBG.with(|d| d.get());
    for (tag, mqa, v1) in [("flash_mqa", true, false), ("flash_mqa v1", true, true), ("flash", false, false)] {
        if !mqa && (args.get("flash", 1) == 0 || dbg > 0) {
            continue;
        }
        if v1 && (args.get("v1", 1) == 0 || dbg > 0) {
            continue;
        }
        USE_V1.with(|u| u.set(v1));
        let fwd_fn = |gpu: &Gpu| if mqa { forward(gpu, &cfg, &q, &k, &v, &ds, None) } else { flash::forward(gpu, &cfg, &q, &k, &v, &ds, None) };
        let bwd_fn = |gpu: &Gpu, s: &Saved| if mqa { backward_into(gpu, s, &dout, &t) } else { flash::backward_into(gpu, s, &dout, &t) };
        let fwd = time_iters(gpu, args.warmup, args.iters, || fwd_fn(gpu).map(|_| ()))?;
        let (_, saved) = fwd_fn(gpu)?;
        let bwd = time_iters(gpu, args.warmup, args.iters, || bwd_fn(gpu, &saved))?;
        let both = time_iters(gpu, args.warmup, args.iters, || {
            let (_, s) = fwd_fn(gpu)?;
            bwd_fn(gpu, &s)
        })?;
        gpu.set_profiling(true);
        let reps = 5;
        for _ in 0..reps {
            let (_, s) = fwd_fn(gpu)?;
            bwd_fn(gpu, &s)?;
        }
        gpu.profile_collect()?;
        let kernels = gpu.profile_take();
        gpu.set_profiling(false);
        USE_V1.with(|u| u.set(false));
        let mut tag = tag.to_string();
        if mqa && !v1 && !WS.with(|w| w.get()) {
            tag += " (lockstep)";
        }
        if dbg > 0 {
            tag += &format!(" dbg={dbg}");
        }
        out.push(BenchReport { name: format!("{tag} forward"), shape: shape.clone(), samples_ms: fwd, flops: fl, bytes: 0.0 });
        out.push(BenchReport { name: format!("{tag} backward (2.5x fwd FLOPs, F32 dK/dV accumulate)"), shape: shape.clone(), samples_ms: bwd, flops: fl * 2.5, bytes: 0.0 });
        out.push(BenchReport { name: format!("{tag} forward+backward"), shape: shape.clone(), samples_ms: both, flops: fl * 3.5, bytes: 0.0 });
        for (name, n, ms) in kernels {
            out.push(BenchReport {
                name: format!("{tag} kernel {name} (x{})", n / reps as u64),
                shape: shape.clone(),
                samples_ms: vec![ms / reps as f64],
                flops: 0.0,
                bytes: 0.0,
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The host band layout covers every (row tile, key tile) pair the kernels visit: for each
    /// row tile, every key tile from its first visible key to its last query is inside the band.
    /// Every kernel's dynamic shared memory fits the Hopper per-block limit.
    #[test]
    fn shared_memory_fits() {
        for cl in [1, 2] {
            for (what, b) in [("fwd", fwd_smem(cl)), ("fwd ws", fwd_ws_smem(cl)), ("dkv", dkv_smem(cl)), ("dkv ws", dkv_ws_smem(cl))] {
                assert!(b <= MAX_SMEM, "{what} cl={cl}: {b} bytes");
            }
        }
        assert!(dq_smem() <= MAX_SMEM && dq_ws_smem() <= MAX_SMEM);
    }

    #[test]
    fn scratch_band_covers_visited_tiles() {
        for &(s, w) in &[(2048usize, 512usize), (2048, 0), (513, 512), (511, 512), (150, 1), (200, 17), (8192, 512), (700, 0)] {
            let (nw, total) = scratch_layout(s, w);
            let mut expect = 0;
            for rt in 0..s.div_ceil(8) {
                assert_eq!(band_offset(rt, nw), expect, "s={s} w={w} rt={rt}");
                let q0 = rt * 8;
                let lo = if w > 0 { (q0 + 1).saturating_sub(w) } else { 0 };
                let (kt_lo, kt_hi) = (lo / 64, (q0 + 7).min(s - 1) / 64);
                assert!(kt_hi - kt_lo < nw, "s={s} w={w} rt={rt}: band {nw} too narrow");
                expect += (rt / 8).min(nw - 1) + 1;
            }
            assert_eq!(total, expect);
        }
    }
}

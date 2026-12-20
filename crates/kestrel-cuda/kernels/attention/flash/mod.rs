//! `attention/flash`: flash attention (forward and backward) on BF16 tensor cores, shared by
//! every host model: GQA/MQA/MHA (C001), sliding window (C008), shared KV with gradient
//! accumulation and K == V (C009), and the attention side of document masking (C154).
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `Q` | `[B, Hq, S, Dh]` (from `position/rope`) | BF16 |
//! | in | `K`, `V` (may be the same tensor) | `[B, Hkv, S, Dh]`, `Hkv` divides `Hq` | BF16 |
//! | in | `doc_start` (first key each query may see) | `[B*S]` | I32 |
//! | in | `sinks` (optional, per-head sink logit) | `[Hq]` | F32 |
//! | out | `out` | `[B*S, Hq*Dh]` | BF16 |
//! | saved | `Q`, `K`, `V`, `out`, `lse` (natural log-sum-exp per query row) | `lse: [B, Hq, S]` | F32 |
//! | grad | `dQ` | `[B, Hq, S, Dh]` | BF16 |
//! | grad | `dK`, `dV` (summed over each query-head group) | `[B, Hkv, S, Dh]` | BF16 or F32 |
//! | grad | `dsinks` | `[Hq]` | F32 |
//!
//! Mask: query `q` sees key `k` iff `lo(q) <= k <= q` with
//! `lo(q) = max(doc_start[q], q - window + 1)` (`window = 0`: no window). A window of `W`
//! therefore covers `W` keys including the query itself, which is Hugging Face's
//! `sliding_window_overlay` (`kv_idx > q_idx - W`) used by Gemma 4 and DeepSeek V4.
//! `doc_start` must be non-decreasing within a row with `doc_start[q] <= q` (packed
//! documents; a chunked mask such as Llama 4's is `max(doc_start, chunk start)`).
//!
//! Softmax: `P = softmax(scale * Q K^T)` in FP32 (scale is a parameter: `1/sqrt(Dh)` by
//! default, `1.0` for Gemma 4), plus an optional sink column per head whose logit is
//! `sinks[h]` (not scaled) and whose value is zero (DeepSeek V4). `P` is rounded to BF16 for
//! `P V`, as in flash attention; every accumulation is FP32.
//!
//! Backward recomputes `P` from `lse`: `Di = rowsum(dO * out)`, `dS = P (dO V^T - Di)`,
//! `dQ = scale dS K` (one kernel per query tile), `dK = scale dS^T Q`, `dV = P^T dO` (one
//! kernel per key tile that loops over the whole query-head group, so the GQA reduction is
//! in registers: no atomics, deterministic). `dK`/`dV` can be accumulated into existing
//! buffers (several consumers of one shared K/V) and, when they are the same tensor
//! (`K == V`), receive `dK + dV`. Head dims 64, 96, 128, 256, 512. Large head dims split
//! the output columns over 2 warps per 16-row group that exchange P/dS through shared
//! memory (forward and dQ at 512, dK/dV at 256 and 512); only dK/dV at 512 recomputes the
//! scores, once per 256-column half.

use crate::gpu::{Args, DType, Func, Gpu, KernelModule, Result, Tensor, round_bf16};
use crate::ops::attention::naive;
pub use crate::ops::position::rope::Heads;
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

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "flash attention, GQA/MQA/MHA, causal + doc_start + sliding window, scale, sinks; Q [B,Hq,S,D], K,V [B,Hkv,S,D] BF16 -> [B*S,Hq*D]; saves LSE F32 [B,Hq,S]; dK/dV group-reduced, accumulate / K==V",
    modules: &[&FWD, &BWD],
    check: Some(check),
    bench: Some(bench),
};

/// Supported head dims.
pub const HEAD_DIMS: [usize; 5] = [64, 96, 128, 256, 512];

/// Attention geometry and mask parameters.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub g: Heads,
    /// Sliding window in keys, including the query itself; 0 = none.
    pub window: usize,
    /// Softmax scale applied to `Q K^T`.
    pub scale: f32,
}

impl Config {
    /// Causal attention with scale `1/sqrt(Dh)` and no window.
    pub fn new(g: Heads) -> Config {
        Config {
            g,
            window: 0,
            scale: 1.0 / (g.dh as f32).sqrt(),
        }
    }
    pub fn window(mut self, w: usize) -> Config {
        self.window = w;
        self
    }
    pub fn scale(mut self, s: f32) -> Config {
        self.scale = s;
        self
    }
}

/// What the backward pass needs (all tensors are reference-counted views, no copies).
pub struct Saved {
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub out: Tensor,
    pub lse: Tensor,
    pub doc_start: Tensor,
    pub sinks: Option<Tensor>,
    pub cfg: Config,
}

/// Gradients returned by [`backward`].
pub struct Grads {
    pub dq: Tensor,
    pub dk: Tensor,
    pub dv: Tensor,
    pub dsinks: Option<Tensor>,
}

/// Where [`backward_into`] writes. `dk` and `dv` may be the same tensor (K == V: it receives
/// `dK + dV`), and BF16 or F32. With `accumulate`, `dk`/`dv` are added to (shared-KV
/// consumers) instead of overwritten. `dq` is always overwritten; `dsinks` is always added to
/// (it is a parameter gradient).
pub struct Targets<'a> {
    pub dq: &'a Tensor,
    pub dk: &'a Tensor,
    pub dv: &'a Tensor,
    pub accumulate: bool,
    pub dsinks: Option<&'a Tensor>,
}

struct Names {
    fwd: &'static str,
    dot: &'static str,
    dq: &'static str,
    dkv_bf16: &'static str,
    dkv_f32: &'static str,
}

/// Per-head-dim kernels and their tile sizes (must match `fwd.cu`/`bwd.cu`).
struct Plan {
    names: Names,
    /// Column warps (warps per 16-row group, each owning D/WC output columns) and K/V
    /// buffers of forward and dQ; key tile of dQ.
    fwd_wc: usize,
    fwd_nb: usize,
    dq_wc: usize,
    dq_nb: usize,
    dq_bn: usize,
    /// dK/dV: output columns per CTA (chunks recompute the scores), column warps, query
    /// tile, Q/dO buffers.
    dkv_dc: usize,
    dkv_wc: usize,
    dkv_bq: usize,
    dkv_nb: usize,
}

fn plan(dh: usize) -> Plan {
    macro_rules! names {
        ($d:literal) => {
            Names {
                fwd: concat!("flash_fwd_d", $d),
                dot: concat!("flash_dot_d", $d),
                dq: concat!("flash_dq_d", $d),
                dkv_bf16: concat!("flash_dkv_d", $d, "_bf16"),
                dkv_f32: concat!("flash_dkv_d", $d, "_f32"),
            }
        };
    }
    #[rustfmt::skip]
    let (names, fwd_wc, fwd_nb, dq_wc, dq_bn, dq_nb, dkv_dc, dkv_wc, dkv_bq, dkv_nb) = match dh {
        64 => (names!(64), 1, 2, 1, 64, 2, 64, 1, 64, 2),
        96 => (names!(96), 1, 2, 1, 64, 2, 96, 1, 64, 2),
        128 => (names!(128), 1, 2, 1, 64, 2, 128, 1, 64, 2),
        256 => (names!(256), 1, 1, 1, 32, 1, 256, 2, 64, 2),
        512 => (names!(512), 2, 1, 2, 32, 1, 256, 2, 32, 1),
        _ => panic!("attention/flash: head dim {dh} not supported (supported: {HEAD_DIMS:?})"),
    };
    Plan { names, fwd_wc, fwd_nb, dq_wc, dq_nb, dq_bn, dkv_dc, dkv_wc, dkv_bq, dkv_nb }
}

impl Plan {
    fn fwd_smem(&self, dh: usize) -> u32 {
        let st = dh + 8;
        let exch = if self.fwd_wc > 1 { 64 * 72 * 2 + self.fwd_wc * 64 * 4 } else { 0 };
        ((64 * st + self.fwd_nb * 2 * 64 * st) * 2 + exch) as u32
    }
    fn dq_smem(&self, dh: usize) -> u32 {
        let exch = if self.dq_wc > 1 { 64 * (self.dq_bn + 8) * 2 } else { 0 };
        ((2 * 64 + self.dq_nb * 2 * self.dq_bn) * (dh + 8) * 2 + exch) as u32
    }
    fn dkv_smem(&self, dh: usize) -> u32 {
        let (bq, nb) = (self.dkv_bq, self.dkv_nb);
        let exch = if self.dkv_wc > 1 { 2 * 64 * (bq + 8) * 2 } else { 0 };
        ((2 * 64 + 2 * nb * bq) * (dh + 8) * 2 + exch + nb * bq * 12) as u32
    }
}

thread_local! {
    static SMEM_SET: std::cell::RefCell<Vec<(usize, u32)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Forces the dK/dV head split (0 = automatic); for checks and benches.
    static HSPLIT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Query-head split of the dK/dV kernel: the smallest divisor of the group size that gives
/// about four waves of CTAs (the causal triangle makes CTA costs very uneven), so MQA/GQA
/// models with few KV heads still fill the GPU. Partials are reduced in a fixed order.
fn head_split(gpu: &Gpu, g: &Heads, p: &Plan) -> usize {
    let forced = HSPLIT.with(|h| h.get());
    let grp = g.hq / g.hkv;
    if forced > 0 {
        assert!(grp.is_multiple_of(forced), "attention/flash: head split {forced} must divide {grp}");
        return forced;
    }
    let ctas = g.s.div_ceil(64) * g.hkv * g.b * (g.dh / p.dkv_dc);
    let per_sm = ((228 * 1024) / (p.dkv_smem(g.dh) as usize + 1024)).clamp(1, 2 / p.dkv_wc.min(2));
    let slots = gpu.info().multiprocessors.max(1) as usize * per_sm;
    (1..=grp).find(|&h| grp.is_multiple_of(h) && ctas * h >= 4 * slots).unwrap_or(grp)
}

/// Looks up a kernel and raises its dynamic shared memory limit once.
fn func(gpu: &Gpu, module: &KernelModule, name: &'static str, smem: u32) -> Result<Func> {
    let f = gpu.function(module, name)?;
    let key = f.raw() as usize;
    let done = SMEM_SET.with(|s| s.borrow().iter().any(|&(k, b)| k == key && b >= smem));
    if !done && smem > 48 * 1024 {
        gpu.set_max_dynamic_smem(&f, smem)?;
        SMEM_SET.with(|s| s.borrow_mut().push((key, smem)));
    }
    Ok(f)
}

fn check_inputs(cfg: &Config, q: &Tensor, k: &Tensor, v: &Tensor, doc_start: &Tensor) {
    let g = cfg.g;
    assert!(g.hkv > 0 && g.hq.is_multiple_of(g.hkv), "attention/flash: Hkv={} must divide Hq={}", g.hkv, g.hq);
    assert!(q.dtype() == DType::BF16 && k.dtype() == DType::BF16 && v.dtype() == DType::BF16, "attention/flash: BF16 only");
    assert_eq!(q.numel(), g.b * g.hq * g.s * g.dh, "attention/flash: Q shape");
    assert_eq!(k.numel(), g.b * g.hkv * g.s * g.dh, "attention/flash: K shape");
    assert_eq!(v.numel(), g.b * g.hkv * g.s * g.dh, "attention/flash: V shape");
    assert_eq!(doc_start.numel(), g.b * g.s, "attention/flash: doc_start shape");
    assert!(g.s > 0 && g.s < (1 << 30));
}

/// Forward into caller buffers: `out` BF16 `[B*S, Hq*Dh]`, `lse` F32 `[B, Hq, S]`.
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
    check_inputs(cfg, q, k, v, doc_start);
    let g = cfg.g;
    assert_eq!(out.numel(), g.b * g.s * g.hq * g.dh);
    assert_eq!(lse.numel(), g.b * g.hq * g.s);
    if let Some(s) = sinks {
        assert!(s.dtype() == DType::F32 && s.numel() == g.hq, "attention/flash: sinks F32 [Hq]");
    }
    let p = plan(g.dh);
    let smem = p.fwd_smem(g.dh);
    let f = func(gpu, &FWD, p.names.fwd, smem)?;
    gpu.launch(
        &f,
        (g.s.div_ceil(64) as u32, g.hq as u32, g.b as u32),
        ((128 * p.fwd_wc) as u32, 1, 1),
        smem,
        &Args::new()
            .ptr(q)
            .ptr(k)
            .ptr(v)
            .ptr(out)
            .ptr(lse)
            .ptr(doc_start)
            .ptr_opt(sinks)
            .i32(g.s as i32)
            .i32(g.hq as i32)
            .i32(g.hkv as i32)
            .i32(cfg.window as i32)
            .f32(cfg.scale),
    )
}

/// Attention forward. Returns `out` `[B*S, Hq*Dh]` and the state backward needs.
pub fn forward(
    gpu: &Gpu,
    cfg: &Config,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    doc_start: &Tensor,
    sinks: Option<&Tensor>,
) -> Result<(Tensor, Saved)> {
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
            sinks: sinks.cloned(),
            cfg: *cfg,
        },
    ))
}

/// Backward from `dout` `[B*S, Hq*Dh]` into fresh buffers (BF16 `dQ`, `dK`, `dV`; F32 `dsinks`).
pub fn backward(gpu: &Gpu, saved: &Saved, dout: &Tensor) -> Result<Grads> {
    let g = saved.cfg.g;
    let dq = gpu.empty(&[g.b, g.hq, g.s, g.dh], DType::BF16)?;
    let dk = gpu.empty(&[g.b, g.hkv, g.s, g.dh], DType::BF16)?;
    let dv = gpu.empty(&[g.b, g.hkv, g.s, g.dh], DType::BF16)?;
    let dsinks = match saved.sinks {
        Some(_) => Some(gpu.zeros(&[g.hq], DType::F32)?),
        None => None,
    };
    backward_into(
        gpu,
        saved,
        dout,
        &Targets {
            dq: &dq,
            dk: &dk,
            dv: &dv,
            accumulate: false,
            dsinks: dsinks.as_ref(),
        },
    )?;
    Ok(Grads { dq, dk, dv, dsinks })
}

/// Backward into caller buffers (see [`Targets`]).
pub fn backward_into(gpu: &Gpu, saved: &Saved, dout: &Tensor, t: &Targets) -> Result<()> {
    let cfg = &saved.cfg;
    let g = cfg.g;
    assert!(dout.dtype() == DType::BF16 && dout.numel() == g.b * g.s * g.hq * g.dh, "attention/flash: dout");
    assert!(t.dq.dtype() == DType::BF16 && t.dq.numel() == g.b * g.hq * g.s * g.dh, "attention/flash: dq");
    let gdt = t.dk.dtype();
    assert!(gdt == t.dv.dtype() && matches!(gdt, DType::BF16 | DType::F32), "attention/flash: dk/dv dtype");
    assert!(t.dk.numel() == g.b * g.hkv * g.s * g.dh && t.dv.numel() == t.dk.numel(), "attention/flash: dk/dv shape");
    let same = t.dk.ptr() == t.dv.ptr();
    let p = plan(g.dh);

    let di = gpu.empty(&[g.b, g.hq, g.s], DType::F32)?;
    let rows = g.b * g.s * g.hq;
    let f = gpu.function(&BWD, p.names.dot)?;
    gpu.launch(
        &f,
        (rows.div_ceil(8) as u32, 1, 1),
        (256, 1, 1),
        0,
        &Args::new().ptr(&saved.out).ptr(dout).ptr(&di).i64(rows as i64).i32(g.s as i32).i32(g.hq as i32),
    )?;

    let smem = p.dq_smem(g.dh);
    let f = func(gpu, &BWD, p.names.dq, smem)?;
    gpu.launch(
        &f,
        (g.s.div_ceil(64) as u32, g.hq as u32, g.b as u32),
        ((128 * p.dq_wc) as u32, 1, 1),
        smem,
        &Args::new()
            .ptr(&saved.q)
            .ptr(&saved.k)
            .ptr(&saved.v)
            .ptr(dout)
            .ptr(&saved.lse)
            .ptr(&di)
            .ptr(&saved.doc_start)
            .ptr(t.dq)
            .i32(g.s as i32)
            .i32(g.hq as i32)
            .i32(g.hkv as i32)
            .i32(cfg.window as i32)
            .f32(cfg.scale),
    )?;

    let smem = p.dkv_smem(g.dh);
    let name = if gdt == DType::F32 { p.names.dkv_f32 } else { p.names.dkv_bf16 };
    let f = func(gpu, &BWD, name, smem)?;
    let flags = i32::from(t.accumulate) | (i32::from(same) << 1);
    let hs = head_split(gpu, &g, &p);
    let n = g.b * g.hkv * g.s * g.dh;
    let work = if hs > 1 {
        Some((gpu.empty(&[hs, n], DType::F32)?, gpu.empty(&[hs, n], DType::F32)?))
    } else {
        None
    };
    let f = match &work {
        Some(_) => func(gpu, &BWD, p.names.dkv_f32, smem)?,
        None => f,
    };
    let (dk_out, dv_out, kflags) = match &work {
        Some((wk, wv)) => (wk, wv, 0),
        None => (t.dk, t.dv, flags),
    };
    gpu.launch(
        &f,
        (g.s.div_ceil(64) as u32, g.hkv as u32, (g.b * (g.dh / p.dkv_dc) * hs) as u32),
        ((128 * p.dkv_wc) as u32, 1, 1),
        smem,
        &Args::new()
            .ptr(&saved.q)
            .ptr(&saved.k)
            .ptr(&saved.v)
            .ptr(dout)
            .ptr(&saved.lse)
            .ptr(&di)
            .ptr(&saved.doc_start)
            .ptr(dk_out)
            .ptr(dv_out)
            .i32(g.s as i32)
            .i32(g.hq as i32)
            .i32(g.hkv as i32)
            .i32(cfg.window as i32)
            .f32(cfg.scale)
            .i32(kflags)
            .i32(hs as i32)
            .i64(if hs > 1 { n as i64 } else { 0 }),
    )?;
    if let Some((wk, wv)) = &work {
        let name = if gdt == DType::F32 { "flash_dkv_reduce_f32" } else { "flash_dkv_reduce_bf16" };
        let f = gpu.function(&BWD, name)?;
        gpu.launch(
            &f,
            ((n / 2).div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            &Args::new().ptr(wk).ptr(wv).ptr(t.dk).ptr(t.dv).i64(n as i64).i32(hs as i32).i32(flags),
        )?;
    }

    if let (Some(sinks), Some(ds)) = (&saved.sinks, t.dsinks) {
        assert!(ds.dtype() == DType::F32 && ds.numel() == g.hq, "attention/flash: dsinks F32 [Hq]");
        let f = gpu.function(&BWD, "flash_dsink")?;
        gpu.launch(
            &f,
            (g.hq as u32, 1, 1),
            (256, 1, 1),
            0,
            &Args::new().ptr(sinks).ptr(&saved.lse).ptr(&di).ptr(ds).i32(g.b as i32).i32(g.s as i32).i32(g.hq as i32).i32(1),
        )?;
    }
    Ok(())
}

/// Visible (query, key) pairs per head for the given document lengths and window.
pub fn visible_pairs(doc_lengths: &[usize], window: usize) -> f64 {
    doc_lengths
        .iter()
        .map(|&l| {
            if window == 0 || window >= l {
                (l * (l + 1) / 2) as f64
            } else {
                (window * (window + 1) / 2) as f64 + ((l - window) * window) as f64
            }
        })
        .sum()
}

/// Forward matmul FLOPs (`4 * Dh` per visible pair per query head). Backward is counted as
/// 2.5x forward (the five matmuls of the standard flash-attention backward; this
/// implementation also recomputes `Q K^T` and `dO V^T` in its separate dQ kernel).
pub fn forward_flops(cfg: &Config, doc_lengths: &[usize]) -> f64 {
    visible_pairs(doc_lengths, cfg.window) * cfg.g.hq as f64 * cfg.g.dh as f64 * 4.0
}

// ----- CPU reference ---------------------------------------------------------------------

/// Host copy of one attention problem (values already BF16-representable).
#[derive(Clone)]
pub struct HostProblem {
    pub cfg: Config,
    /// `[B, Hq, S, D]`
    pub q: Vec<f32>,
    /// `[B, Hkv, S, D]`
    pub k: Vec<f32>,
    /// `[B, Hkv, S, D]`
    pub v: Vec<f32>,
    /// `[B*S, Hq*D]`
    pub dout: Vec<f32>,
    /// `[B*S]`
    pub doc_start: Vec<i32>,
    pub sinks: Option<Vec<f32>>,
}

/// f64 results: `o` `[B*S, Hq*D]`, `lse` `[B, Hq, S]`, `dq` `[B, Hq, S, D]`, `dk`/`dv`
/// `[B, Hkv, S, D]` (summed over the group), `dsinks` `[Hq]`.
pub struct Reference {
    pub o: Vec<f64>,
    pub lse: Vec<f64>,
    pub dq: Vec<f64>,
    pub dk: Vec<f64>,
    pub dv: Vec<f64>,
    pub dsinks: Vec<f64>,
}

struct HeadRef {
    o: Vec<f64>,
    lse: Vec<f64>,
    dq: Vec<f64>,
    dk: Vec<f64>,
    dv: Vec<f64>,
    dsink: f64,
}

fn head_reference(p: &HostProblem, b: usize, h: usize) -> HeadRef {
    let Config { g, window, scale } = p.cfg;
    let (s, d) = (g.s, g.dh);
    let hk = h / (g.hq / g.hkv);
    let scale = scale as f64;
    let qo = ((b * g.hq + h) * s) * d;
    let ko = ((b * g.hkv + hk) * s) * d;
    let q = &p.q[qo..qo + s * d];
    let k = &p.k[ko..ko + s * d];
    let v = &p.v[ko..ko + s * d];
    let dor = |i: usize, c: usize| p.dout[(b * s + i) * g.hq * d + h * d + c] as f64;
    let ds = &p.doc_start[b * s..(b + 1) * s];
    let sink = p.sinks.as_ref().map(|z| z[h] as f64);
    let mut r = HeadRef {
        o: vec![0.0; s * d],
        lse: vec![0.0; s],
        dq: vec![0.0; s * d],
        dk: vec![0.0; s * d],
        dv: vec![0.0; s * d],
        dsink: 0.0,
    };
    for i in 0..s {
        let lo = if window > 0 { (ds[i] as usize).max((i + 1).saturating_sub(window)) } else { ds[i] as usize };
        let sc: Vec<f64> = (lo..=i)
            .map(|j| (0..d).map(|c| q[i * d + c] as f64 * k[j * d + c] as f64).sum::<f64>() * scale)
            .collect();
        let mut m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        if let Some(z) = sink {
            m = m.max(z);
        }
        let mut z: f64 = sc.iter().map(|x| (x - m).exp()).sum();
        if let Some(zz) = sink {
            z += (zz - m).exp();
        }
        r.lse[i] = m + z.ln();
        let pr: Vec<f64> = sc.iter().map(|x| (x - r.lse[i]).exp()).collect();
        for (jj, j) in (lo..=i).enumerate() {
            for c in 0..d {
                r.o[i * d + c] += pr[jj] * v[j * d + c] as f64;
            }
        }
        let di: f64 = (0..d).map(|c| dor(i, c) * r.o[i * d + c]).sum();
        if let Some(zz) = sink {
            r.dsink -= (zz - r.lse[i]).exp() * di;
        }
        for (jj, j) in (lo..=i).enumerate() {
            let dp: f64 = (0..d).map(|c| dor(i, c) * v[j * d + c] as f64).sum();
            let dsc = pr[jj] * (dp - di) * scale;
            for c in 0..d {
                r.dq[i * d + c] += dsc * k[j * d + c] as f64;
                r.dk[j * d + c] += dsc * q[i * d + c] as f64;
                r.dv[j * d + c] += pr[jj] * dor(i, c);
            }
        }
    }
    r
}

/// f64 reference of the whole problem (threads over `(b, h)`).
pub fn cpu_reference(p: &HostProblem) -> Reference {
    let g = p.cfg.g;
    let (s, d) = (g.s, g.dh);
    let jobs: Vec<(usize, usize)> = (0..g.b).flat_map(|b| (0..g.hq).map(move |h| (b, h))).collect();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(jobs.len()).max(1);
    let mut heads: Vec<Option<HeadRef>> = (0..jobs.len()).map(|_| None).collect();
    std::thread::scope(|sc| {
        let chunks: Vec<_> = heads.chunks_mut(jobs.len().div_ceil(threads)).enumerate().collect();
        let per = jobs.len().div_ceil(threads);
        for (ci, chunk) in chunks {
            let jobs = &jobs;
            sc.spawn(move || {
                for (i, slot) in chunk.iter_mut().enumerate() {
                    let (b, h) = jobs[ci * per + i];
                    *slot = Some(head_reference(p, b, h));
                }
            });
        }
    });
    let mut r = Reference {
        o: vec![0.0; g.b * s * g.hq * d],
        lse: vec![0.0; g.b * g.hq * s],
        dq: vec![0.0; g.b * g.hq * s * d],
        dk: vec![0.0; g.b * g.hkv * s * d],
        dv: vec![0.0; g.b * g.hkv * s * d],
        dsinks: vec![0.0; g.hq],
    };
    for (&(b, h), hr) in jobs.iter().zip(heads) {
        let hr = hr.expect("computed");
        let hk = h / (g.hq / g.hkv);
        for i in 0..s {
            for c in 0..d {
                r.o[(b * s + i) * g.hq * d + h * d + c] = hr.o[i * d + c];
            }
            r.lse[(b * g.hq + h) * s + i] = hr.lse[i];
        }
        let qo = (b * g.hq + h) * s * d;
        r.dq[qo..qo + s * d].copy_from_slice(&hr.dq);
        let ko = (b * g.hkv + hk) * s * d;
        for i in 0..s * d {
            r.dk[ko + i] += hr.dk[i];
            r.dv[ko + i] += hr.dv[i];
        }
        r.dsinks[h] += hr.dsink;
    }
    r
}

// ----- checks ------------------------------------------------------------------------------

fn bf16v(x: Vec<f32>) -> Vec<f32> {
    x.into_iter().map(round_bf16).collect()
}

/// Random problem: scores have a standard deviation of about `sigma` (inputs uniform),
/// `doc_start` given, optional sinks, `kv_same` makes V equal to K.
fn make_problem(cfg: Config, doc_start: Vec<i32>, seed: u64, sinks: bool, kv_same: bool) -> HostProblem {
    let g = cfg.g;
    let nq = g.b * g.hq * g.s * g.dh;
    let nk = g.b * g.hkv * g.s * g.dh;
    // std(score) = scale * sqrt(D) * a / 3 for q ~ U(-a, a), k ~ U(-1, 1); aim for 2.
    let a = (6.0 / (cfg.scale as f64 * (g.dh as f64).sqrt())) as f32;
    let k = bf16v(rand_vec(nk, seed + 2, 1.0));
    let v = if kv_same { k.clone() } else { bf16v(rand_vec(nk, seed + 3, 1.0)) };
    HostProblem {
        cfg,
        q: bf16v(rand_vec(nq, seed + 1, a)),
        k,
        v,
        dout: bf16v(rand_vec(nq, seed + 4, 1.0)),
        doc_start,
        sinks: sinks.then(|| rand_vec(g.hq, seed + 5, 2.0)),
    }
}

struct GpuOut {
    o: Vec<f32>,
    lse: Vec<f32>,
    dq: Vec<f32>,
    dk: Vec<f32>,
    dv: Vec<f32>,
    dsinks: Option<Vec<f32>>,
}

fn upload_problem(gpu: &Gpu, p: &HostProblem) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor, Option<Tensor>)> {
    let g = p.cfg.g;
    let q = gpu.upload(&p.q, &[g.b, g.hq, g.s, g.dh], DType::BF16)?;
    let k = gpu.upload(&p.k, &[g.b, g.hkv, g.s, g.dh], DType::BF16)?;
    let v = if p.k == p.v { k.clone() } else { gpu.upload(&p.v, &[g.b, g.hkv, g.s, g.dh], DType::BF16)? };
    let ds = gpu.upload_i32(&p.doc_start, &[g.b * g.s])?;
    let dout = gpu.upload(&p.dout, &[g.b * g.s, g.hq * g.dh], DType::BF16)?;
    let sinks = match &p.sinks {
        Some(z) => Some(gpu.upload_f32(z, &[g.hq])?),
        None => None,
    };
    Ok((q, k, v, ds, dout, sinks))
}

/// Runs flash forward + backward (fresh BF16 gradients) on `p`.
fn run_flash(gpu: &Gpu, p: &HostProblem) -> Result<GpuOut> {
    let (q, k, v, ds, dout, sinks) = upload_problem(gpu, p)?;
    let (o, saved) = forward(gpu, &p.cfg, &q, &k, &v, &ds, sinks.as_ref())?;
    let gr = backward(gpu, &saved, &dout)?;
    Ok(GpuOut {
        o: gpu.to_vec_f32(&o)?,
        lse: gpu.to_vec_f32(&saved.lse)?,
        dq: gpu.to_vec_f32(&gr.dq)?,
        dk: gpu.to_vec_f32(&gr.dk)?,
        dv: gpu.to_vec_f32(&gr.dv)?,
        dsinks: match &gr.dsinks {
            Some(t) => Some(gpu.to_vec_f32(t)?),
            None => None,
        },
    })
}

/// `attention/naive` on the same problem: K/V repeated over each query-head group (MHA),
/// the window folded into `doc_start`, dK/dV summed over the group on the host. Only for the
/// default scale and no sinks (naive's own contract).
fn run_naive(gpu: &Gpu, p: &HostProblem) -> Result<GpuOut> {
    let g = p.cfg.g;
    assert!(p.sinks.is_none() && (p.cfg.scale - 1.0 / (g.dh as f32).sqrt()).abs() < 1e-7);
    let grp = g.hq / g.hkv;
    let (s, d) = (g.s, g.dh);
    let rep = |x: &[f32]| -> Vec<f32> {
        let mut out = Vec::with_capacity(g.b * g.hq * s * d);
        for b in 0..g.b {
            for h in 0..g.hq {
                let o = ((b * g.hkv + h / grp) * s) * d;
                out.extend_from_slice(&x[o..o + s * d]);
            }
        }
        out
    };
    let ds: Vec<i32> = (0..g.b * s)
        .map(|t| {
            let i = (t % s) as i64;
            let lo = if p.cfg.window > 0 { i - p.cfg.window as i64 + 1 } else { 0 };
            (p.doc_start[t] as i64).max(lo) as i32
        })
        .collect();
    let mg = Heads { hkv: g.hq, ..g };
    let q = gpu.upload(&p.q, &[g.b, g.hq, s, d], DType::BF16)?;
    let k = gpu.upload(&rep(&p.k), &[g.b, g.hq, s, d], DType::BF16)?;
    let v = gpu.upload(&rep(&p.v), &[g.b, g.hq, s, d], DType::BF16)?;
    let dsg = gpu.upload_i32(&ds, &[g.b * s])?;
    let dout = gpu.upload(&p.dout, &[g.b * s, g.hq * d], DType::BF16)?;
    let (o, saved) = naive::forward(gpu, mg, &q, &k, &v, &dsg)?;
    let (dq, dk, dv) = naive::backward(gpu, saved, &dout)?;
    let fold = |x: Vec<f32>| -> Vec<f32> {
        let mut out = vec![0f32; g.b * g.hkv * s * d];
        for b in 0..g.b {
            for h in 0..g.hq {
                let src = ((b * g.hq + h) * s) * d;
                let dst = ((b * g.hkv + h / grp) * s) * d;
                for i in 0..s * d {
                    out[dst + i] += x[src + i];
                }
            }
        }
        out
    };
    Ok(GpuOut {
        o: gpu.to_vec_f32(&o)?,
        lse: Vec::new(),
        dq: gpu.to_vec_f32(&dq)?,
        dk: fold(gpu.to_vec_f32(&dk)?),
        dv: fold(gpu.to_vec_f32(&dv)?),
        dsinks: None,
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

/// BF16 tolerance against a reference: elementwise `|got - want| <= max(frac * max|want|,
/// 1e-5) + rtol * |want|` and relative L2 error `<= l2`. Records `(what, max abs, rel L2, atol)`.
fn judge<W: Copy + Into<f64>>(r: &mut CheckReport, what: &str, got: &[f32], want: &[W], frac: f64, rtol: f64, l2: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    // Floor of 1e-5 for references that vanish (W = 1: dQ = dK = 0 exactly; the kernel's
    // FP32 dP - Di leaves ~1e-7).
    let atol = (frac * max_abs(want)).max(1e-5);
    let mut worst = 0f64;
    let mut ok = true;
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

/// Exact equality (bitwise for finite values).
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

// BF16 flash vs f64: outputs are rounded to BF16 (2^-9 relative), P and dS are rounded to
// BF16 before their matmuls (one more 2^-9 per term, averaging over the row). The
// elementwise bound 2% of the tensor's max plus 2% relative and the relative L2 bound 1%
// are about 4-5x what those roundings give (see the recorded rel L2, ~2e-3); structural
// errors (a missing or extra key, a wrong head, a wrong group sum) are far larger in the
// small-window cases, where each key carries 1/W of the row.
const F64_FRAC: f64 = 2e-2;
const F64_RTOL: f64 = 2e-2;
const F64_L2: f64 = 1e-2;

fn vs_reference(r: &mut CheckReport, f: &GpuOut, want: &Reference, with_lse: bool) {
    judge(r, "out", &f.o, &want.o, F64_FRAC, F64_RTOL, F64_L2);
    if with_lse {
        // LSE is F32 from FP32 scores of BF16 inputs (exact products, FP32 sums) and fast
        // exp2/log2: relative error ~1e-6, bounded at 1e-4.
        judge(r, "lse", &f.lse, &want.lse, 1e-4, 1e-4, 1e-4);
    }
    judge(r, "dQ", &f.dq, &want.dq, F64_FRAC, F64_RTOL, F64_L2);
    judge(r, "dK", &f.dk, &want.dk, F64_FRAC, F64_RTOL, F64_L2);
    judge(r, "dV", &f.dv, &want.dv, F64_FRAC, F64_RTOL, F64_L2);
    if let Some(ds) = &f.dsinks {
        judge(r, "dsinks", ds, &want.dsinks, F64_FRAC, F64_RTOL, F64_L2);
    }
}

fn note_l2(r: &mut CheckReport, tag: &str, f: &GpuOut, want: &Reference) {
    r.note.push_str(&format!(
        "{tag} relL2 out {:.2e} dQ {:.2e} dK {:.2e} dV {:.2e}; ",
        rel_l2(&f.o, &want.o),
        rel_l2(&f.dq, &want.dq),
        rel_l2(&f.dk, &want.dk),
        rel_l2(&f.dv, &want.dv)
    ));
}

/// Row-local doc_start for rows of `s` tokens cut into the given document lengths
/// (repeated over `b` rows; lengths must sum to `s`).
fn doc_start_rows(b: usize, s: usize, lengths: &[usize]) -> Vec<i32> {
    assert_eq!(lengths.iter().sum::<usize>(), s);
    let one = DocLayout::single_row(lengths).doc_start;
    (0..b).flat_map(|_| one.iter().copied()).collect()
}

fn heads(b: usize, s: usize, hq: usize, hkv: usize, dh: usize) -> Heads {
    Heads { b, s, hq, hkv, dh }
}

/// One f64 case: flash vs CPU, and naive vs CPU when naive applies (recorded in the note).
fn f64_case(gpu: &Gpu, name: String, p: &HostProblem) -> Result<CheckReport> {
    let want = cpu_reference(p);
    let f = run_flash(gpu, p)?;
    let mut r = CheckReport::new(name);
    vs_reference(&mut r, &f, &want, true);
    note_l2(&mut r, "flash", &f, &want);
    let default_scale = (p.cfg.scale - 1.0 / (p.cfg.g.dh as f32).sqrt()).abs() < 1e-7;
    if p.sinks.is_none() && default_scale {
        let n = run_naive(gpu, p)?;
        note_l2(&mut r, "naive", &n, &want);
    }
    Ok(r)
}

/// Mask probe: with Q = 0 every visible key has score 0, so `exp(lse[q])` is the exact count
/// of keys `q` sees, and with dO = 1 (F32 dK/dV target) `dV[k] = sum over queries that see k
/// of bf16(1/count)`; one key too many or too few anywhere changes these by >= 1/W.
fn mask_probe(gpu: &Gpu, cfg: Config, doc_start: Vec<i32>) -> Result<CheckReport> {
    let g = cfg.g;
    let (s, d) = (g.s, g.dh);
    let mut p = make_problem(cfg, doc_start, 77, false, false);
    p.q.iter_mut().for_each(|x| *x = 0.0);
    p.dout.iter_mut().for_each(|x| *x = 1.0);
    let (q, k, v, ds, dout, _) = upload_problem(gpu, &p)?;
    let (_, saved) = forward(gpu, &cfg, &q, &k, &v, &ds, None)?;
    let dq = gpu.empty(&[g.b, g.hq, s, d], DType::BF16)?;
    let dk = gpu.empty(&[g.b, g.hkv, s, d], DType::F32)?;
    let dv = gpu.empty(&[g.b, g.hkv, s, d], DType::F32)?;
    backward_into(gpu, &saved, &dout, &Targets { dq: &dq, dk: &dk, dv: &dv, accumulate: false, dsinks: None })?;
    let lse = gpu.to_vec_f32(&saved.lse)?;
    let dvh = gpu.to_vec_f32(&dv)?;
    let lo = |b: usize, i: usize| -> usize {
        let ds = p.doc_start[b * s + i] as usize;
        if cfg.window > 0 { ds.max((i + 1).saturating_sub(cfg.window)) } else { ds }
    };
    let mut want_n = vec![0f32; g.b * g.hq * s];
    let mut want_dv = vec![0f64; g.b * g.hkv * s * d];
    for b in 0..g.b {
        for h in 0..g.hq {
            for i in 0..s {
                let n = i + 1 - lo(b, i);
                want_n[(b * g.hq + h) * s + i] = n as f32;
                let w = round_bf16(1.0 / n as f32) as f64;
                for j in lo(b, i)..=i {
                    let o = ((b * g.hkv + h / (g.hq / g.hkv)) * s + j) * d;
                    for c in 0..d {
                        want_dv[o + c] += w;
                    }
                }
            }
        }
    }
    let got_n: Vec<f32> = lse.iter().map(|&l| (l as f64).exp().round() as f32).collect();
    let mut r = CheckReport::new(format!(
        "mask probe B={} S={s} Hq={} Hkv={} D={d} W={} (exp(lse)=count, dV=sum 1/count)",
        g.b, g.hq, g.hkv, cfg.window
    ));
    judge_exact(&mut r, "visible count", &got_n, &want_n);
    let min_step = 1.0 / (if cfg.window > 0 { cfg.window } else { s }) as f64;
    r.compare("dV", &dvh, &want_dv.iter().map(|&x| x as f32).collect::<Vec<_>>(), 0.1 * min_step, 0.0);
    Ok(r)
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();

    // 1. Every head dim, GQA, non-multiple-of-64 lengths, two documents in row 1, against f64.
    for (i, &dh) in HEAD_DIMS.iter().enumerate() {
        let s = 150;
        let cfg = Config::new(heads(2, s, 4, 2, dh));
        let mut ds = doc_start_rows(1, s, &[s]);
        ds.extend(doc_start_rows(1, s, &[67, 83]));
        let p = make_problem(cfg, ds, 100 + i as u64, false, false);
        out.push(f64_case(gpu, format!("f64 B=2 S=150 Hq=4 Hkv=2 D={dh} docs [150 | 67+83]"), &p)?);
    }
    // 2. Small windows and tiny documents: each key carries >= 1/W of its row.
    for &(dh, w, s) in &[(64usize, 1usize, 70usize), (64, 3, 129), (128, 17, 200), (256, 64, 191), (512, 65, 160), (96, 5, 77)] {
        let cfg = Config::new(heads(1, s, 4, 1, dh)).window(w);
        let ds = doc_start_rows(1, s, &[1, 2, 3, 5, 9, 40, s - 60]);
        let p = make_problem(cfg, ds, 200 + w as u64, false, false);
        out.push(f64_case(gpu, format!("f64 window W={w} S={s} Hq=4 Hkv=1 D={dh} docs 1,2,3,5,9,40,{}", s - 60), &p)?);
    }
    // 3. Host models' native heads and dims at small S against f64 (scale, window, sinks, K==V).
    let native: Vec<(&str, Config, bool, bool)> = vec![
        ("qwen35 GQA [8,2,256]", Config::new(heads(2, 200, 8, 2, 256)), false, false),
        ("maverick GQA [40,8,128]", Config::new(heads(2, 200, 40, 8, 128)), false, false),
        ("nemotron GQA [32,2,128]", Config::new(heads(2, 200, 32, 2, 128)), false, false),
        ("huginn MHA [55,55,96]", Config::new(heads(2, 200, 55, 55, 96)), false, false),
        ("gemma global MQA [8,1,512] scale=1", Config::new(heads(1, 300, 8, 1, 512)).scale(1.0), false, false),
    ];
    for (i, (name, cfg, sinks, same)) in native.into_iter().enumerate() {
        let s = cfg.g.s;
        let ds = doc_start_rows(cfg.g.b, s, &[s / 3, s - s / 3]);
        let p = make_problem(cfg, ds, 300 + i as u64, sinks, same);
        out.push(f64_case(gpu, format!("f64 {name} B={} S={s} docs", cfg.g.b), &p)?);
    }
    // 3b. Forced dK/dV head splits (1 = whole group per CTA, up to one head per CTA; the
    //     automatic choice depends on the GPU size) against f64.
    let splits: Vec<(&str, Config, bool, Vec<usize>)> = vec![
        ("nemotron [32,2,128]", Config::new(heads(2, 200, 32, 2, 128)), false, vec![1, 4, 16]),
        ("deepseek [64,1,512] W=128 sinks K==V", Config::new(heads(1, 129, 64, 1, 512)).window(128), true, vec![1, 8]),
    ];
    for (i, (name, cfg, ds_same, hs_list)) in splits.into_iter().enumerate() {
        let s = cfg.g.s;
        let ds = doc_start_rows(cfg.g.b, s, &[s / 3, s - s / 3]);
        let p = make_problem(cfg, ds, 350 + i as u64, ds_same, ds_same);
        for hs in hs_list {
            HSPLIT.with(|h| h.set(hs));
            let r = f64_case(gpu, format!("f64 {name} S={s} docs, dK/dV head split {hs}"), &p);
            HSPLIT.with(|h| h.set(0));
            out.push(r?);
        }
    }
    // 4. Window boundaries at native heads: Gemma local (W=512, scale 1) and DeepSeek
    //    (W=128, K==V, sinks).
    for &s in &[511usize, 512, 513] {
        let cfg = Config::new(heads(1, s, 8, 1, 256)).window(512).scale(1.0);
        let p = make_problem(cfg, vec![0; s], 400 + s as u64, false, false);
        out.push(f64_case(gpu, format!("f64 gemma local [8,1,256] W=512 scale=1 S={s}"), &p)?);
        out.push(mask_probe(gpu, Config::new(heads(1, s, 2, 1, 256)).window(512), vec![0; s])?);
    }
    for &s in &[127usize, 128, 129] {
        let cfg = Config::new(heads(1, s, 64, 1, 512)).window(128);
        let p = make_problem(cfg, vec![0; s], 500 + s as u64, true, true);
        out.push(f64_case(gpu, format!("f64 deepseek [64,1,512] W=128 sinks K==V S={s}"), &p)?);
        out.push(mask_probe(gpu, Config::new(heads(1, s, 2, 1, 512)).window(128), vec![0; s])?);
    }
    // 5. Native sizes (base 4x2048) against attention/naive on the GPU.
    out.extend(native_vs_naive(gpu)?);
    // 6. Packed documents (YAML lengths, T = 8192).
    out.extend(packed_checks(gpu)?);
    // 7. Shared KV: accumulation over consumers and K == V.
    out.extend(shared_kv_checks(gpu)?);
    Ok(out)
}

/// Flash vs naive at native heads and base input (B=4, S=2048, one document per row).
/// Both are BF16 with FP32 accumulation and differ by their own roundings (each ~2e-3
/// relative L2 against f64 in the small cases), so the bound is 1% relative L2 and 5% of
/// the tensor's max elementwise.
fn native_vs_naive(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let cases: Vec<(&str, Config)> = vec![
        ("qwen35 [8,2,256]", Config::new(heads(4, 2048, 8, 2, 256))),
        ("maverick [40,8,128]", Config::new(heads(4, 2048, 40, 8, 128))),
        ("nemotron [32,2,128]", Config::new(heads(4, 2048, 32, 2, 128))),
        ("gemma local [8,1,256] W=512", Config::new(heads(4, 2048, 8, 1, 256)).window(512)),
        ("gemma global [8,1,512]", Config::new(heads(4, 2048, 8, 1, 512))),
        // B=1 keeps the host copies (naive needs K/V repeated 64x) near 2 GB.
        ("deepseek [64,1,512] W=128", Config::new(heads(1, 2048, 64, 1, 512)).window(128)),
        ("huginn [55,55,96]", Config::new(heads(4, 2048, 55, 55, 96))),
        ("mha_probe [16,16,64] short", Config::new(heads(16, 512, 16, 16, 64))),
        ("mha_probe [16,16,96]", Config::new(heads(4, 2048, 16, 16, 96))),
        ("mha_probe [16,16,128]", Config::new(heads(4, 2048, 16, 16, 128))),
        ("mha_probe [16,16,256]", Config::new(heads(4, 2048, 16, 16, 256))),
        ("gqa_ratio_probe [32,2,128]", Config::new(heads(4, 2048, 32, 2, 128))),
        ("gqa_ratio_probe [32,8,128]", Config::new(heads(4, 2048, 32, 8, 128))),
        ("gqa_ratio_probe [32,32,128]", Config::new(heads(4, 2048, 32, 32, 128))),
    ];
    let mut out = Vec::new();
    for (i, (name, cfg)) in cases.into_iter().enumerate() {
        let g = cfg.g;
        let p = make_problem(cfg, vec![0; g.b * g.s], 600 + i as u64, false, false);
        let f = run_flash(gpu, &p)?;
        let n = run_naive(gpu, &p)?;
        let mut r = CheckReport::new(format!("vs naive {name} B={} S={}", g.b, g.s));
        judge(&mut r, "out", &f.o, &n.o, 5e-2, 0.0, 1e-2);
        judge(&mut r, "dQ", &f.dq, &n.dq, 5e-2, 0.0, 1e-2);
        judge(&mut r, "dK", &f.dk, &n.dk, 5e-2, 0.0, 1e-2);
        judge(&mut r, "dV", &f.dv, &n.dv, 5e-2, 0.0, 1e-2);
        out.push(r);
    }
    Ok(out)
}

/// Slices document `[start, start+len)` of row 0 out of `[B*S, H*D]` / `[B, H, S, D]` data.
fn slice_tokens(x: &[f32], start: usize, len: usize, width: usize) -> Vec<f32> {
    x[start * width..(start + len) * width].to_vec()
}
fn slice_heads(x: &[f32], h: usize, s: usize, d: usize, start: usize, len: usize) -> Vec<f32> {
    (0..h).flat_map(|hh| x[(hh * s + start) * d..(hh * s + start + len) * d].to_vec()).collect()
}

/// Packed YAML documents (one row, T = 8192): packed run = each document run alone, and
/// replacing every even-indexed document leaves every odd-indexed one bitwise unchanged.
fn packed_checks(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let layout = DocLayout::single_row(&YAML_DOC_LENGTHS);
    let s = layout.s;
    let cases: Vec<(&str, Config, bool, bool)> = vec![
        ("GQA [4,2,128]", Config::new(heads(1, s, 4, 2, 128)), false, false),
        ("gemma local [2,1,256] W=512 scale=1", Config::new(heads(1, s, 2, 1, 256)).window(512).scale(1.0), false, false),
        ("deepseek [4,1,512] W=128 sinks K==V", Config::new(heads(1, s, 4, 1, 512)).window(128), true, true),
    ];
    let mut out = Vec::new();
    for (ci, (name, cfg, sinks, same)) in cases.into_iter().enumerate() {
        let g = cfg.g;
        let d = g.dh;
        let p = make_problem(cfg, layout.doc_start.clone(), 700 + ci as u64, sinks, same);
        let f = run_flash(gpu, &p)?;
        // Each document alone.
        let (mut ao, mut adq, mut adk, mut adv) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut po, mut pdq, mut pdk, mut pdv) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (start, len) in layout.docs() {
            let sub = HostProblem {
                cfg: Config { g: Heads { s: len, ..g }, ..cfg },
                q: slice_heads(&p.q, g.hq, s, d, start, len),
                k: slice_heads(&p.k, g.hkv, s, d, start, len),
                v: slice_heads(&p.v, g.hkv, s, d, start, len),
                dout: slice_tokens(&p.dout, start, len, g.hq * d),
                doc_start: vec![0; len],
                sinks: p.sinks.clone(),
            };
            let a = run_flash(gpu, &sub)?;
            ao.extend(a.o);
            adq.extend(a.dq);
            adk.extend(a.dk);
            adv.extend(a.dv);
            po.extend(slice_tokens(&f.o, start, len, g.hq * d));
            pdq.extend(slice_heads(&f.dq, g.hq, s, d, start, len));
            pdk.extend(slice_heads(&f.dk, g.hkv, s, d, start, len));
            pdv.extend(slice_heads(&f.dv, g.hkv, s, d, start, len));
        }
        // Same math, different tile alignment: differences are FP32 summation order and
        // BF16 rounding of P / outputs (one BF16 ulp level).
        let mut r = CheckReport::new(format!("packed YAML docs (21, T=8192) = each doc alone: {name}"));
        judge(&mut r, "out", &po, &ao, 1e-2, 1e-2, 5e-3);
        judge(&mut r, "dQ", &pdq, &adq, 1e-2, 1e-2, 5e-3);
        judge(&mut r, "dK", &pdk, &adk, 1e-2, 1e-2, 5e-3);
        judge(&mut r, "dV", &pdv, &adv, 1e-2, 1e-2, 5e-3);
        out.push(r);

        // Replace every even-indexed document (inputs and upstream gradient).
        let mut p2 = p.clone();
        let fresh = make_problem(cfg, layout.doc_start.clone(), 900 + ci as u64, sinks, same);
        for (di, (start, len)) in layout.docs().enumerate() {
            if di % 2 == 1 {
                continue;
            }
            for h in 0..g.hq {
                let o = (h * s + start) * d;
                p2.q[o..o + len * d].copy_from_slice(&fresh.q[o..o + len * d]);
            }
            for h in 0..g.hkv {
                let o = (h * s + start) * d;
                p2.k[o..o + len * d].copy_from_slice(&fresh.k[o..o + len * d]);
                p2.v[o..o + len * d].copy_from_slice(&fresh.v[o..o + len * d]);
            }
            let w = g.hq * d;
            p2.dout[start * w..(start + len) * w].copy_from_slice(&fresh.dout[start * w..(start + len) * w]);
        }
        let f2 = run_flash(gpu, &p2)?;
        let mut r = CheckReport::new(format!("packed: replacing even documents leaves odd documents bitwise unchanged: {name}"));
        let (mut a, mut b) = ([Vec::new(), Vec::new(), Vec::new(), Vec::new()], [Vec::new(), Vec::new(), Vec::new(), Vec::new()]);
        for (di, (start, len)) in layout.docs().enumerate() {
            if di % 2 == 0 {
                continue;
            }
            a[0].extend(slice_tokens(&f.o, start, len, g.hq * d));
            b[0].extend(slice_tokens(&f2.o, start, len, g.hq * d));
            a[1].extend(slice_heads(&f.dq, g.hq, s, d, start, len));
            b[1].extend(slice_heads(&f2.dq, g.hq, s, d, start, len));
            a[2].extend(slice_heads(&f.dk, g.hkv, s, d, start, len));
            b[2].extend(slice_heads(&f2.dk, g.hkv, s, d, start, len));
            a[3].extend(slice_heads(&f.dv, g.hkv, s, d, start, len));
            b[3].extend(slice_heads(&f2.dv, g.hkv, s, d, start, len));
        }
        for (i, what) in ["out", "dQ", "dK", "dV"].iter().enumerate() {
            judge_exact(&mut r, what, &b[i], &a[i]);
        }
        out.push(r);
    }
    // Packed vs f64 for one small-head config, so the packed path is also checked absolutely.
    let small = DocLayout::single_row(&YAML_DOC_LENGTHS[..15]);
    let cfg = Config::new(heads(1, small.s, 2, 1, 64)).window(100);
    let p = make_problem(cfg, small.doc_start.clone(), 950, false, false);
    out.push(f64_case(gpu, format!("f64 packed YAML docs 1..511 (S={}) [2,1,64] W=100", small.s), &p)?);
    out.push(mask_probe(gpu, Config::new(heads(1, layout.s, 2, 1, 64)).window(512), layout.doc_start.clone())?);
    Ok(out)
}

/// Shared KV (C009). Gemma: one producer K/V (local [*,1,256] W=512 and global [*,1,512],
/// scale 1) read by several consumer layers; their dK/dV are accumulated into the producer's
/// gradient. DeepSeek: K == V is one tensor and receives dK + dV.
fn shared_kv_checks(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    let cases: Vec<(&str, Config, usize)> = vec![
        // Full Gemma 4 E2B: 16 local and 4 global consumer layers (15-34) per source.
        ("gemma local [8,1,256] W=512, 16 consumers", Config::new(heads(2, 700, 8, 1, 256)).window(512).scale(1.0), 16),
        ("gemma global [8,1,512], 4 consumers", Config::new(heads(1, 600, 8, 1, 512)).scale(1.0), 4),
    ];
    for (ci, (name, cfg, nc)) in cases.into_iter().enumerate() {
        let g = cfg.g;
        let ds = doc_start_rows(g.b, g.s, &[g.s / 2 + 3, g.s - g.s / 2 - 3]);
        let base = make_problem(cfg, ds.clone(), 1000 + ci as u64 * 10, false, false);
        let k = gpu.upload(&base.k, &[g.b, g.hkv, g.s, g.dh], DType::BF16)?;
        let v = gpu.upload(&base.v, &[g.b, g.hkv, g.s, g.dh], DType::BF16)?;
        let dsg = gpu.upload_i32(&ds, &[g.b * g.s])?;
        let nkv = g.b * g.hkv * g.s * g.dh;
        for gdt in [DType::F32, DType::BF16] {
            let acc_k = gpu.zeros(&[g.b, g.hkv, g.s, g.dh], gdt)?;
            let acc_v = gpu.zeros(&[g.b, g.hkv, g.s, g.dh], gdt)?;
            let (mut want_k, mut want_v) = (vec![0f32; nkv], vec![0f32; nkv]);
            let mut f64_err = String::new();
            for c in 0..nc {
                let pc = make_problem(cfg, ds.clone(), 1001 + ci as u64 * 10 + c as u64, false, false);
                let q = gpu.upload(&pc.q, &[g.b, g.hq, g.s, g.dh], DType::BF16)?;
                let dout = gpu.upload(&pc.dout, &[g.b * g.s, g.hq * g.dh], DType::BF16)?;
                let (_, saved) = forward(gpu, &cfg, &q, &k, &v, &dsg, None)?;
                let dq = gpu.empty(&[g.b, g.hq, g.s, g.dh], DType::BF16)?;
                // This consumer alone, F32 overwrite.
                let ck = gpu.empty(&[g.b, g.hkv, g.s, g.dh], DType::F32)?;
                let cv = gpu.empty(&[g.b, g.hkv, g.s, g.dh], DType::F32)?;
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
                    let rf = cpu_reference(&pr);
                    f64_err = format!("consumer 0 vs f64 relL2 dK {:.2e} dV {:.2e}; ", rel_l2(&ck, &rf.dk), rel_l2(&cv, &rf.dv));
                }
                // Accumulate into the producer's gradient.
                backward_into(gpu, &saved, &dout, &Targets { dq: &dq, dk: &acc_k, dv: &acc_v, accumulate: true, dsinks: None })?;
            }
            let mut r = CheckReport::new(format!("shared KV {name}: accumulated {gdt} dK/dV = sum of consumers"));
            judge_exact(&mut r, "dK", &gpu.to_vec_f32(&acc_k)?, &want_k);
            judge_exact(&mut r, "dV", &gpu.to_vec_f32(&acc_v)?, &want_v);
            r.note = f64_err;
            out.push(r);
        }
    }
    // K == V (DeepSeek [64,1,512] W=128 with sinks): one tensor, gradient dK + dV, also
    // accumulated over two consumers (CSA2 reuse).
    let cfg = Config::new(heads(1, 384, 64, 1, 512)).window(128);
    let g = cfg.g;
    let ds = doc_start_rows(1, g.s, &[100, 284]);
    let nkv = g.b * g.hkv * g.s * g.dh;
    let base = make_problem(cfg, ds.clone(), 1100, true, true);
    let kv = gpu.upload(&base.k, &[g.b, g.hkv, g.s, g.dh], DType::BF16)?;
    let dsg = gpu.upload_i32(&ds, &[g.b * g.s])?;
    let sinks = gpu.upload_f32(base.sinks.as_ref().unwrap(), &[g.hq])?;
    let acc = gpu.zeros(&[g.b, g.hkv, g.s, g.dh], DType::F32)?;
    let mut want = vec![0f32; nkv];
    let mut r = CheckReport::new("shared KV deepseek K==V [64,1,512] W=128 sinks: dKV = dK + dV, accumulated over 2 consumers");
    for c in 0..2u64 {
        let pc = make_problem(cfg, ds.clone(), 1101 + c, true, true);
        let q = gpu.upload(&pc.q, &[g.b, g.hq, g.s, g.dh], DType::BF16)?;
        let dout = gpu.upload(&pc.dout, &[g.b * g.s, g.hq * g.dh], DType::BF16)?;
        let (_, saved) = forward(gpu, &cfg, &q, &kv, &kv, &dsg, Some(&sinks))?;
        let dq = gpu.empty(&[g.b, g.hq, g.s, g.dh], DType::BF16)?;
        let ck = gpu.empty(&[g.b, g.hkv, g.s, g.dh], DType::F32)?;
        let cv = gpu.empty(&[g.b, g.hkv, g.s, g.dh], DType::F32)?;
        backward_into(gpu, &saved, &dout, &Targets { dq: &dq, dk: &ck, dv: &cv, accumulate: false, dsinks: None })?;
        let (ck, cv) = (gpu.to_vec_f32(&ck)?, gpu.to_vec_f32(&cv)?);
        let one = gpu.empty(&[g.b, g.hkv, g.s, g.dh], DType::F32)?;
        backward_into(gpu, &saved, &dout, &Targets { dq: &dq, dk: &one, dv: &one, accumulate: false, dsinks: None })?;
        let one = gpu.to_vec_f32(&one)?;
        let sum: Vec<f32> = ck.iter().zip(&cv).map(|(a, b)| a + b).collect();
        judge_exact(&mut r, &format!("consumer {c}: dKV = dK + dV"), &one, &sum);
        for i in 0..nkv {
            want[i] += sum[i];
        }
        backward_into(gpu, &saved, &dout, &Targets { dq: &dq, dk: &acc, dv: &acc, accumulate: true, dsinks: None })?;
        if c == 0 {
            let mut pr = base.clone();
            pr.q = pc.q.clone();
            pr.dout = pc.dout.clone();
            let rf = cpu_reference(&pr);
            let wsum: Vec<f64> = rf.dk.iter().zip(&rf.dv).map(|(a, b)| a + b).collect();
            judge(&mut r, "consumer 0 dKV vs f64", &one, &wsum, F64_FRAC, F64_RTOL, F64_L2);
        }
    }
    judge_exact(&mut r, "accumulated dKV", &gpu.to_vec_f32(&acc)?, &want);
    out.push(r);
    Ok(out)
}

// ----- benchmark ---------------------------------------------------------------------------

/// Dims: `B`, `S`, `Hq`, `Hkv`, `D`, `W` (window, 0 = none), `sinks` (0/1), `kv_same` (0/1),
/// `packed` (1 = YAML document lengths, needs B*S = 8192 in one row), `naive` (1 = also time
/// attention/naive on the MHA-equivalent problem without window), `hs` (force the dK/dV
/// query-head split; 0 = automatic). Default: qwen35 base.
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let g = Heads {
        b: args.get("B", 4),
        s: args.get("S", 2048),
        hq: args.get("Hq", 8),
        hkv: args.get("Hkv", 2),
        dh: args.get("D", 256),
    };
    let window = args.get("W", 0);
    let cfg = Config::new(g).window(window);
    let packed = args.get("packed", 0) == 1;
    let (ds_host, lengths) = if packed {
        let l = DocLayout::single_row(&YAML_DOC_LENGTHS);
        assert!(g.b == 1 && g.s == l.s, "packed bench needs B=1 S=8192");
        (l.doc_start.clone(), l.lengths.clone())
    } else {
        (vec![0; g.b * g.s], vec![g.s; g.b])
    };
    let nq = g.b * g.hq * g.s * g.dh;
    let nk = g.b * g.hkv * g.s * g.dh;
    let a = 6.0 / (cfg.scale * (g.dh as f32).sqrt());
    let q = gpu.upload(&rand_vec(nq, 1, a), &[g.b, g.hq, g.s, g.dh], DType::BF16)?;
    let k = gpu.upload(&rand_vec(nk, 2, 1.0), &[g.b, g.hkv, g.s, g.dh], DType::BF16)?;
    let v = if args.get("kv_same", 0) == 1 { k.clone() } else { gpu.upload(&rand_vec(nk, 3, 1.0), &[g.b, g.hkv, g.s, g.dh], DType::BF16)? };
    let ds = gpu.upload_i32(&ds_host, &[g.b * g.s])?;
    let dout = gpu.upload(&rand_vec(nq, 4, 1.0), &[g.b * g.s, g.hq * g.dh], DType::BF16)?;
    let sinks = if args.get("sinks", 0) == 1 { Some(gpu.upload_f32(&rand_vec(g.hq, 5, 2.0), &[g.hq])?) } else { None };
    HSPLIT.with(|h| h.set(args.get("hs", 0)));
    let hs = head_split(gpu, &g, &plan(g.dh));
    let shape = format!(
        "B={} S={} Hq={} Hkv={} D={} W={window}{}{} hs={hs}",
        g.b,
        g.s,
        g.hq,
        g.hkv,
        g.dh,
        if packed { " packed" } else { "" },
        if sinks.is_some() { " sinks" } else { "" }
    );
    let fl = forward_flops(&cfg, &lengths);
    let fwd = time_iters(gpu, args.warmup, args.iters, || forward(gpu, &cfg, &q, &k, &v, &ds, sinks.as_ref()).map(|_| ()))?;
    let (_, saved) = forward(gpu, &cfg, &q, &k, &v, &ds, sinks.as_ref())?;
    let dq = gpu.empty(&[g.b, g.hq, g.s, g.dh], DType::BF16)?;
    let dk = gpu.empty(&[g.b, g.hkv, g.s, g.dh], DType::BF16)?;
    let dv = if args.get("kv_same", 0) == 1 { dk.clone() } else { gpu.empty(&[g.b, g.hkv, g.s, g.dh], DType::BF16)? };
    let dsk = gpu.zeros(&[g.hq], DType::F32)?;
    let t = Targets { dq: &dq, dk: &dk, dv: &dv, accumulate: false, dsinks: sinks.as_ref().map(|_| &dsk) };
    let bwd = time_iters(gpu, args.warmup, args.iters, || backward_into(gpu, &saved, &dout, &t))?;
    let both = time_iters(gpu, args.warmup, args.iters, || {
        let (_, saved) = forward(gpu, &cfg, &q, &k, &v, &ds, sinks.as_ref())?;
        backward_into(gpu, &saved, &dout, &t)
    })?;
    // Per-kernel split of forward + backward (event-bracketed launches, averaged).
    gpu.set_profiling(true);
    let reps = 5;
    for _ in 0..reps {
        let (_, sv) = forward(gpu, &cfg, &q, &k, &v, &ds, sinks.as_ref())?;
        backward_into(gpu, &sv, &dout, &t)?;
    }
    gpu.profile_collect()?;
    let kernels = gpu.profile_take();
    gpu.set_profiling(false);
    drop(saved);
    let mut out = vec![
        BenchReport { name: "flash forward".into(), shape: shape.clone(), samples_ms: fwd, flops: fl, bytes: 0.0 },
        BenchReport { name: "flash backward (2.5x fwd FLOPs)".into(), shape: shape.clone(), samples_ms: bwd, flops: fl * 2.5, bytes: 0.0 },
        BenchReport { name: "flash forward+backward".into(), shape: shape.clone(), samples_ms: both, flops: fl * 3.5, bytes: 0.0 },
    ];
    for (name, n, ms) in kernels {
        let per = ms / reps as f64;
        let flops = if name.starts_with("flash_fwd") { fl } else { 0.0 };
        out.push(BenchReport {
            name: format!("kernel {name} (x{})", n / reps as u64),
            shape: shape.clone(),
            samples_ms: vec![per],
            flops,
            bytes: 0.0,
        });
    }
    if args.get("naive", 0) == 1 {
        let grp = g.hq / g.hkv;
        let mg = Heads { hkv: g.hq, ..g };
        let rep = |t: &Tensor| -> Result<Tensor> {
            let x = gpu.to_vec_f32(t)?;
            let mut o = Vec::with_capacity(nq);
            for b in 0..g.b {
                for h in 0..g.hq {
                    let off = ((b * g.hkv + h / grp) * g.s) * g.dh;
                    o.extend_from_slice(&x[off..off + g.s * g.dh]);
                }
            }
            gpu.upload(&o, &[g.b, g.hq, g.s, g.dh], DType::BF16)
        };
        let (kr, vr) = (rep(&k)?, rep(&v)?);
        let nfl = naive::causal_pairs(&lengths) * g.hq as f64 * g.dh as f64 * 4.0;
        let nf = time_iters(gpu, args.warmup.min(2), args.iters.min(10), || naive::forward(gpu, mg, &q, &kr, &vr, &ds).map(|_| ()))?;
        let nb = time_iters(gpu, args.warmup.min(2), args.iters.min(10), || {
            let (_, s) = naive::forward(gpu, mg, &q, &kr, &vr, &ds)?;
            naive::backward(gpu, s, &dout).map(|_| ())
        })?;
        let nshape = format!("{shape} (naive: MHA-equivalent, full causal)");
        out.push(BenchReport { name: "naive forward".into(), shape: nshape.clone(), samples_ms: nf, flops: nfl, bytes: 0.0 });
        out.push(BenchReport { name: "naive forward+backward".into(), shape: nshape, samples_ms: nb, flops: nfl * 3.5, bytes: 0.0 });
    }
    HSPLIT.with(|h| h.set(0));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_pairs_window() {
        assert_eq!(visible_pairs(&[5], 0), 15.0);
        assert_eq!(visible_pairs(&[5], 2), 1.0 + 2.0 * 4.0);
        assert_eq!(visible_pairs(&[5], 5), 15.0);
        assert_eq!(visible_pairs(&[3, 4], 0), 6.0 + 10.0);
    }

    #[test]
    fn cpu_reference_gqa_matches_naive_reference() {
        // With Hkv = Hq and no window the f64 reference equals naive's reference (up to the
        // F32 rounding of the scale, ~1e-8 relative).
        let cfg = Config::new(heads(1, 9, 2, 2, 8));
        let p = make_problem(cfg, vec![0, 0, 0, 0, 4, 4, 4, 4, 4], 1, false, false);
        let r = cpu_reference(&p);
        for h in 0..2 {
            let sl = |x: &[f32]| x[h * 72..(h + 1) * 72].to_vec();
            let d_o: Vec<f32> = (0..9).flat_map(|s| p.dout[s * 16 + h * 8..s * 16 + h * 8 + 8].to_vec()).collect();
            // naive's reference uses scale 1/sqrt(8) like Config::new.
            let (o, dq, dk, dv) = naive::cpu_reference(&sl(&p.q), &sl(&p.k), &sl(&p.v), &d_o, &p.doc_start, 9, 8);
            for s in 0..9 {
                for c in 0..8 {
                    assert!((o[s * 8 + c] - r.o[s * 16 + h * 8 + c]).abs() < 1e-6);
                }
            }
            for i in 0..72 {
                assert!((dq[i] - r.dq[h * 72 + i]).abs() < 1e-6);
                assert!((dk[i] - r.dk[h * 72 + i]).abs() < 1e-6);
                assert!((dv[i] - r.dv[h * 72 + i]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn sink_gradient_matches_finite_difference() {
        let cfg = Config::new(heads(1, 6, 2, 1, 8)).window(3);
        let p = make_problem(cfg, vec![0; 6], 3, true, false);
        let loss = |p: &HostProblem| -> f64 {
            let r = cpu_reference(p);
            r.o.iter().zip(&p.dout).map(|(o, d)| o * *d as f64).sum()
        };
        let r = cpu_reference(&p);
        for (h, &an) in r.dsinks.iter().enumerate() {
            let eps = 1e-3f32;
            let (mut a, mut b) = (p.clone(), p.clone());
            a.sinks.as_mut().unwrap()[h] += eps;
            b.sinks.as_mut().unwrap()[h] -= eps;
            let fd = (loss(&a) - loss(&b)) / (2.0 * eps as f64);
            assert!((fd - an).abs() < 1e-4 * (1.0 + fd.abs()), "h={h} fd={fd} an={an}");
        }
    }
}

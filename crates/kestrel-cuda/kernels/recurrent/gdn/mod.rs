//! `recurrent/gdn`: Gated DeltaNet (C013) and gated linear attention (C020) with document
//! resets (C154), forward and backward, as Qwen3.5 and Qwen4 define them
//! (`torch_chunk_gated_delta_rule` / `torch_recurrent_gated_delta_rule` with
//! `use_qk_l2norm_in_kernel=True`). Chunked algorithm (64-token chunks, FP32), plus a
//! token-by-token forward kernel ([`forward_recurrent`]) as reference and fallback.
//!
//! Per value head `h` (its key head is `h / (Hv/Hk)`, HF's `repeat_interleave`), with state
//! `S` `[dk=128, dv=128]` in FP32, reset to 0 at every document start:
//! `S_t = e^{g_t} S_{t-1} + k^_t beta_t (v_t - e^{g_t} S_{t-1}^T k^_t)^T`, `o_t = S_t^T q^_t`,
//! `q^ = scale * l2norm(q)`, `k^ = l2norm(k)` (`l2norm(x) = x / sqrt(sum x^2 + 1e-6)`). With
//! [`Rule::delta`] off it is gated linear attention `S_t = e^{g_t} S_{t-1} + beta_t k^_t v_t^T`
//! (C020; `beta = 1` gives plain decayed linear attention).
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `qkv` = HF `mixed_qkv` after the conv: `[q (Hk*128) \| k (Hk*128) \| v (Hv*128)]` | `[B*S, 2*Hk*128 + Hv*128]` | BF16 or F32 |
//! | in | `g` (log decay, `-exp(A_log) * softplus(a + dt_bias)`; computed by the model) | `[B*S, Hv]` | F32 |
//! | in | `beta` (`sigmoid(b)`; computed by the model) | `[B*S, Hv]` | F32 |
//! | in | [`Docs`]: row length `S`, optional `doc_start` | `[B*S]` | I32 |
//! | out | `o` (before the output gate / gated RMSNorm, which stays in the model) | `[B*S, Hv*128]` | BF16 or F32 |
//! | out | final state (optional) | `[B, Hv, 128, 128]` | F32 |
//! | saved | none: backward recomputes the chunk quantities and states from `qkv`, `g`, `beta` | | |
//!
//! Backward reads `d_o` (`[B*S, Hv*128]`) and writes `dqkv` (same layout as `qkv`, every
//! column), `dg` and `dbeta` (`[B*S, Hv]` F32). Gradients of `A_log`, `dt_bias`, `a`, `b`
//! follow from `dg`, `dbeta` elementwise in the model.
//!
//! Hosts: Qwen3.5 `Hk = Hv = 16`; Qwen4 `Hk = 16, Hv = 32`; `dk = dv = 128` (fixed here).

pub mod check;
#[cfg(test)]
mod chunk_sim;
pub mod cpu;

pub use crate::ops::conv::short_conv::Docs;
pub use cpu::{Dims, Rule};

use crate::blas::Operand;
use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::registry::{BenchArgs, BenchReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "gdn.cu",
    source: include_str!("gdn.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "gated delta rule / gated linear attention, chunked C=64, FP32 state, doc resets; qkv [B*S,2Hk*128+Hv*128], g,beta F32 [B*S,Hv] -> o [B*S,Hv*128]; no saved state",
    modules: &[&MODULE],
    check: Some(check::check),
    bench: Some(bench),
};

/// Key and value head dimension the kernels handle.
pub const D: usize = 128;
/// Chunk length.
pub const CHUNK: usize = 64;
const BV: usize = 32;
const NVT: usize = D / BV;

impl Rule {
    /// Qwen3.5 / Qwen4: L2-normalised q, k, `scale = 128^-0.5`, delta rule.
    pub fn qwen() -> Rule {
        Rule { l2norm: true, scale: 1.0 / (D as f64).sqrt(), delta: true }
    }
}

fn sfx(d: DType) -> usize {
    match d {
        DType::BF16 => 0,
        DType::F32 => 1,
        t => panic!("recurrent/gdn: unsupported dtype {t}"),
    }
}

fn validate(dims: &Dims, qkv: &Tensor, g: &Tensor, beta: &Tensor, docs: &Docs) {
    assert!(dims.dk == D && dims.dv == D, "recurrent/gdn: dk = dv = {D} only");
    assert!(dims.hk > 0 && dims.hv.is_multiple_of(dims.hk) && dims.hv <= 32, "recurrent/gdn: Hk | Hv <= 32");
    assert_eq!(docs.s, dims.s);
    let t = dims.t();
    assert_eq!(qkv.shape(), &[t, dims.width()], "recurrent/gdn: qkv shape");
    assert_eq!((g.numel(), g.dtype()), (t * dims.hv, DType::F32));
    assert_eq!((beta.numel(), beta.dtype()), (t * dims.hv, DType::F32));
    if let Some(d) = docs.doc_start {
        assert_eq!((d.numel(), d.dtype()), (t, DType::I32));
    }
}

/// Dynamic shared memory of the scan kernels (layouts in gdn.cu): the state tile, two padded
/// 64x128 matrix buffers and the 64x32 Vn tile; forward with output adds padded P, backward the dO
/// tile. All stay under 113 KB so two blocks share an SM.
const LDM: usize = D + 4;
const LDP: usize = CHUNK + 4;
const SCAN_BASE_SMEM: usize = D * BV + 2 * CHUNK * LDM + CHUNK * BV;
const SCAN_FWD_SMEM: u32 = ((SCAN_BASE_SMEM + CHUNK * LDP) * 4) as u32;
const SCAN_BWD_SMEM: u32 = ((SCAN_BASE_SMEM + CHUNK * BV) * 4) as u32;
const TRI_BWD_SMEM: u32 = (4 * CHUNK * (CHUNK + 1) * 4) as u32;

/// Chunk quantities shared by forward and backward.
struct Prep {
    sp: usize,
    nc: usize,
    /// Chunks over all rows and value heads.
    n: usize,
    qh: Tensor,
    kh: Tensor,
    vh: Tensor,
    gc: Tensor,
    bt: Tensor,
    code: Tensor,
    kk: Tensor,
    p: Tensor,
    t: Option<Tensor>,
    tb: Tensor,
    tw: Tensor,
    u: Tensor,
    w: Tensor,
}

const CH2: usize = CHUNK * CHUNK;
const CHD: usize = CHUNK * D;

#[allow(clippy::too_many_arguments)]
fn bgemm(
    gpu: &Gpu,
    label: &'static str,
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: Operand<'_>,
    sa: usize,
    b: Operand<'_>,
    sb: usize,
    beta: f32,
    c: &Tensor,
    ldc: usize,
    sc: usize,
) -> Result<()> {
    gpu.blas()?.gemm_batched(gpu, label, m, n, k, alpha, a, sa, b, sb, beta, c, ldc, sc, batch)
}

#[allow(clippy::too_many_arguments)]
fn prepare(
    gpu: &Gpu,
    dims: &Dims,
    rule: &Rule,
    qkv: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    docs: &Docs,
    keep_t: bool,
) -> Result<Prep> {
    let (b, s, hk, hv) = (dims.b, dims.s, dims.hk, dims.hv);
    let sp = s.div_ceil(CHUNK) * CHUNK;
    let nc = sp / CHUNK;
    let n = b * hv * nc;
    let ld = dims.width();
    let f32_ = DType::F32;
    let qh = gpu.empty(&[b * hv * sp, D], f32_)?;
    let kh = gpu.empty(&[b * hv * sp, D], f32_)?;
    let vh = gpu.empty(&[b * hv * sp, D], f32_)?;
    let f = gpu.function(&MODULE, ["gdn_prep_qk_bf16", "gdn_prep_qk_f32"][sfx(qkv.dtype())])?;
    gpu.launch(
        &f,
        (sp as u32, b as u32, 1),
        (32 * hv as u32, 1, 1),
        0,
        &Args::new()
            .ptr(qkv)
            .i32(ld as i32)
            .ptr(&qh)
            .ptr(&kh)
            .i32(s as i32)
            .i32(sp as i32)
            .i32(hk as i32)
            .i32(hv as i32)
            .i32(rule.l2norm as i32)
            .f32(rule.scale as f32),
    )?;
    to_heads(gpu, qkv, ld, 2 * hk * D, &vh, b, s, sp, hv)?;
    let gc = gpu.empty(&[b * hv * sp], f32_)?;
    let bt = gpu.empty(&[b * hv * sp], f32_)?;
    let code = gpu.empty(&[b * sp], DType::I32)?;
    let f = gpu.function(&MODULE, "gdn_prep_g")?;
    gpu.launch(
        &f,
        (n.div_ceil(128) as u32, 1, 1),
        (128, 1, 1),
        0,
        &Args::new()
            .ptr(g)
            .ptr(beta)
            .ptr_opt(docs.doc_start)
            .ptr(&gc)
            .ptr(&bt)
            .ptr(&code)
            .i32(b as i32)
            .i32(s as i32)
            .i32(sp as i32)
            .i32(hv as i32)
            .i32(nc as i32),
    )?;
    let kk = gpu.empty(&[n, CHUNK, CHUNK], f32_)?;
    let p = gpu.empty(&[n, CHUNK, CHUNK], f32_)?;
    let (nn, tt) = (Operand::n, Operand::t);
    bgemm(gpu, "gdn.kk", n, CHUNK, CHUNK, D, 1.0, nn(&kh, D), CHD, tt(&kh, D), CHD, 0.0, &kk, CHUNK, CH2)?;
    bgemm(gpu, "gdn.qk", n, CHUNK, CHUNK, D, 1.0, nn(&qh, D), CHD, tt(&kh, D), CHD, 0.0, &p, CHUNK, CH2)?;
    let t = keep_t.then(|| gpu.empty(&[n, CHUNK, CHUNK], f32_)).transpose()?;
    let tb = gpu.empty(&[n, CHUNK, CHUNK], f32_)?;
    let tw = gpu.empty(&[n, CHUNK, CHUNK], f32_)?;
    let f = gpu.function(&MODULE, "gdn_tri_fwd")?;
    gpu.launch(
        &f,
        (n as u32, 1, 1),
        (256, 1, 1),
        0,
        &Args::new()
            .ptr(&kk)
            .ptr(&p)
            .ptr(&gc)
            .ptr(&bt)
            .ptr(&code)
            .ptr_opt(t.as_ref())
            .ptr(&tb)
            .ptr(&tw)
            .i32(hv as i32)
            .i32(nc as i32)
            .i32(sp as i32)
            .i32(rule.delta as i32),
    )?;
    let u = gpu.empty(&[n, CHUNK, D], f32_)?;
    let w = gpu.empty(&[n, CHUNK, D], f32_)?;
    bgemm(gpu, "gdn.u", n, CHUNK, D, CHUNK, 1.0, nn(&tb, CHUNK), CH2, nn(&vh, D), CHD, 0.0, &u, D, CHD)?;
    bgemm(gpu, "gdn.w", n, CHUNK, D, CHUNK, 1.0, nn(&tw, CHUNK), CH2, nn(&kh, D), CHD, 0.0, &w, D, CHD)?;
    Ok(Prep { sp, nc, n, qh, kh, vh, gc, bt, code, kk, p, t, tb, tw, u, w })
}

/// Copies columns `col0 + h*128 ..` of a token-major `[B*S, ld]` tensor to head-major F32.
#[allow(clippy::too_many_arguments)]
fn to_heads(gpu: &Gpu, src: &Tensor, ld: usize, col0: usize, dst: &Tensor, b: usize, s: usize, sp: usize, hv: usize) -> Result<()> {
    let f = gpu.function(&MODULE, ["gdn_to_heads_bf16", "gdn_to_heads_f32"][sfx(src.dtype())])?;
    gpu.launch(
        &f,
        (sp as u32, b as u32, 1),
        (32 * hv as u32, 1, 1),
        0,
        &Args::new().ptr(src).i32(ld as i32).i32(col0 as i32).ptr(dst).i32(s as i32).i32(sp as i32).i32(hv as i32),
    )
}

fn scan_fwd(
    gpu: &Gpu,
    dims: &Dims,
    pr: &Prep,
    o: Option<&Tensor>,
    states: Option<&Tensor>,
    vn: Option<&Tensor>,
    fin: Option<&Tensor>,
) -> Result<()> {
    let od = o.map_or(DType::F32, Tensor::dtype);
    let f = gpu.function(&MODULE, ["gdn_scan_fwd_bf16", "gdn_scan_fwd_f32"][sfx(od)])?;
    gpu.set_max_dynamic_smem(&f, SCAN_FWD_SMEM)?;
    gpu.launch(
        &f,
        (NVT as u32, dims.hv as u32, dims.b as u32),
        (256, 1, 1),
        SCAN_FWD_SMEM,
        &Args::new()
            .ptr(&pr.w)
            .ptr(&pr.u)
            .ptr(&pr.qh)
            .ptr(&pr.kh)
            .ptr(&pr.p)
            .ptr(&pr.gc)
            .ptr(&pr.code)
            .ptr_opt(o)
            .i32((dims.hv * D) as i32)
            .ptr_opt(states)
            .ptr_opt(vn)
            .ptr_opt(fin)
            .i32(dims.s as i32)
            .i32(pr.sp as i32)
            .i32(dims.hv as i32)
            .i32(pr.nc as i32),
    )
}

/// Chunked forward: `o` (`[B*S, Hv*128]`, BF16 or F32) and optionally the final state of
/// each row (`[B, Hv, 128, 128]` F32).
#[allow(clippy::too_many_arguments)]
pub fn forward(
    gpu: &Gpu,
    dims: &Dims,
    rule: &Rule,
    qkv: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    docs: Docs,
    o: &Tensor,
    final_state: Option<&Tensor>,
) -> Result<()> {
    validate(dims, qkv, g, beta, &docs);
    assert_eq!(o.numel(), dims.t() * dims.hv * D);
    if let Some(f) = final_state {
        assert_eq!((f.numel(), f.dtype()), (dims.b * dims.hv * D * D, DType::F32));
    }
    let pr = prepare(gpu, dims, rule, qkv, g, beta, &docs, false)?;
    scan_fwd(gpu, dims, &pr, Some(o), None, None, final_state)
}

/// Token-by-token forward (one warp per 32 value columns of a head and row): the
/// reference for [`forward`] and a fallback. Same arguments.
#[allow(clippy::too_many_arguments)]
pub fn forward_recurrent(
    gpu: &Gpu,
    dims: &Dims,
    rule: &Rule,
    qkv: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    docs: Docs,
    o: &Tensor,
    final_state: Option<&Tensor>,
) -> Result<()> {
    validate(dims, qkv, g, beta, &docs);
    let name = match (qkv.dtype(), o.dtype()) {
        (DType::BF16, DType::BF16) => "gdn_recurrent_fwd_bf16_bf16",
        (DType::BF16, DType::F32) => "gdn_recurrent_fwd_bf16_f32",
        (DType::F32, DType::F32) => "gdn_recurrent_fwd_f32_f32",
        k => panic!("recurrent/gdn: unsupported qkv/o dtypes {k:?}"),
    };
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(
        &f,
        (NVT as u32, dims.hv as u32, dims.b as u32),
        (32, 1, 1),
        0,
        &Args::new()
            .ptr(qkv)
            .i32(dims.width() as i32)
            .ptr(g)
            .ptr(beta)
            .ptr_opt(docs.doc_start)
            .ptr(o)
            .i32((dims.hv * D) as i32)
            .ptr_opt(final_state)
            .i32(dims.s as i32)
            .i32(dims.hk as i32)
            .i32(dims.hv as i32)
            .i32(rule.l2norm as i32)
            .f32(rule.scale as f32)
            .i32(rule.delta as i32),
    )
}

/// Backward of [`forward`]: writes `dqkv` (`[B*S, width]`, BF16 or F32; every column),
/// `dg` and `dbeta` (`[B*S, Hv]` F32). Recomputes everything it needs from the inputs.
#[allow(clippy::too_many_arguments)]
pub fn backward(
    gpu: &Gpu,
    dims: &Dims,
    rule: &Rule,
    qkv: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    docs: Docs,
    d_o: &Tensor,
    dqkv: &Tensor,
    dg: &Tensor,
    dbeta: &Tensor,
) -> Result<()> {
    validate(dims, qkv, g, beta, &docs);
    let (b, s, hk, hv) = (dims.b, dims.s, dims.hk, dims.hv);
    assert_eq!(d_o.numel(), dims.t() * hv * D);
    assert_eq!(dqkv.shape(), qkv.shape());
    assert_eq!((dg.numel(), dg.dtype()), (dims.t() * hv, DType::F32));
    assert_eq!((dbeta.numel(), dbeta.dtype()), (dims.t() * hv, DType::F32));
    let pr = prepare(gpu, dims, rule, qkv, g, beta, &docs, true)?;
    let (n, sp, nc) = (pr.n, pr.sp, pr.nc);
    let f32_ = DType::F32;
    // Recompute the chunk-start states and Vn.
    let states = gpu.empty(&[n, D, D], f32_)?;
    let vn = gpu.empty(&[n, CHUNK, D], f32_)?;
    scan_fwd(gpu, dims, &pr, None, Some(&states), Some(&vn), None)?;
    // Reverse scan.
    let doh = gpu.empty(&[b * hv * sp, D], f32_)?;
    to_heads(gpu, d_o, hv * D, 0, &doh, b, s, sp, hv)?;
    let dstates = gpu.empty(&[n, D, D], f32_)?;
    let dvn = gpu.empty(&[n, CHUNK, D], f32_)?;
    let da = gpu.empty(&[n, NVT], f32_)?;
    // dVn starts as P^T dO; the scan adds the state term.
    bgemm(gpu, "gdn.ptdo", n, CHUNK, D, CHUNK, 1.0, Operand::t(&pr.p, CHUNK), CH2, Operand::n(&doh, D), CHD, 0.0, &dvn, D, CHD)?;
    let f = gpu.function(&MODULE, "gdn_scan_bwd")?;
    gpu.set_max_dynamic_smem(&f, SCAN_BWD_SMEM)?;
    gpu.launch(
        &f,
        (NVT as u32, hv as u32, b as u32),
        (256, 1, 1),
        SCAN_BWD_SMEM,
        &Args::new()
            .ptr(&doh)
            .ptr(&pr.qh)
            .ptr(&pr.kh)
            .ptr(&pr.w)
            .ptr(&pr.gc)
            .ptr(&pr.code)
            .ptr(&states)
            .ptr(&dstates)
            .ptr(&dvn)
            .ptr(&da)
            .i32(sp as i32)
            .i32(hv as i32)
            .i32(nc as i32),
    )?;
    // Chunk-local products (batched over every chunk of every head and row).
    let dd = D * D;
    let dqd = gpu.empty(&[n, CHUNK, D], f32_)?;
    let dkd = gpu.empty(&[n, CHUNK, D], f32_)?;
    let dwm = gpu.empty(&[n, CHUNK, D], f32_)?;
    let dp = gpu.empty(&[n, CHUNK, CHUNK], f32_)?;
    let dv = gpu.empty(&[n, CHUNK, D], f32_)?;
    let dtb = gpu.empty(&[n, CHUNK, CHUNK], f32_)?;
    let dtwn = gpu.empty(&[n, CHUNK, CHUNK], f32_)?;
    let (nn, tt) = (Operand::n, Operand::t);
    bgemm(gpu, "gdn.dqd", n, CHUNK, D, D, 1.0, nn(&doh, D), CHD, tt(&states, D), dd, 0.0, &dqd, D, CHD)?;
    bgemm(gpu, "gdn.dkd", n, CHUNK, D, D, 1.0, nn(&vn, D), CHD, tt(&dstates, D), dd, 0.0, &dkd, D, CHD)?;
    bgemm(gpu, "gdn.dwm", n, CHUNK, D, D, 1.0, nn(&dvn, D), CHD, tt(&states, D), dd, 0.0, &dwm, D, CHD)?;
    bgemm(gpu, "gdn.dp", n, CHUNK, CHUNK, D, 1.0, nn(&doh, D), CHD, tt(&vn, D), CHD, 0.0, &dp, CHUNK, CH2)?;
    bgemm(gpu, "gdn.dv", n, CHUNK, D, CHUNK, 1.0, tt(&pr.tb, CHUNK), CH2, nn(&dvn, D), CHD, 0.0, &dv, D, CHD)?;
    bgemm(gpu, "gdn.dtb", n, CHUNK, CHUNK, D, 1.0, nn(&dvn, D), CHD, tt(&pr.vh, D), CHD, 0.0, &dtb, CHUNK, CH2)?;
    bgemm(gpu, "gdn.dtw", n, CHUNK, CHUNK, D, 1.0, nn(&dwm, D), CHD, tt(&pr.kh, D), CHD, 0.0, &dtwn, CHUNK, CH2)?;
    let m1 = gpu.empty(&[n, CHUNK, CHUNK], f32_)?;
    let m2s = gpu.empty(&[n, CHUNK, CHUNK], f32_)?;
    let db_part = gpu.empty(&[n, CHUNK], f32_)?;
    let dgc_part = gpu.empty(&[n, CHUNK], f32_)?;
    let f = gpu.function(&MODULE, "gdn_tri_bwd")?;
    gpu.set_max_dynamic_smem(&f, TRI_BWD_SMEM)?;
    gpu.launch(
        &f,
        (n as u32, 1, 1),
        (256, 1, 1),
        TRI_BWD_SMEM,
        &Args::new()
            .ptr(pr.t.as_ref().expect("T kept"))
            .ptr(&pr.kk)
            .ptr(&pr.p)
            .ptr(&dp)
            .ptr(&dtb)
            .ptr(&dtwn)
            .ptr(&pr.gc)
            .ptr(&pr.bt)
            .ptr(&pr.code)
            .ptr(&m1)
            .ptr(&m2s)
            .ptr(&db_part)
            .ptr(&dgc_part)
            .i32(hv as i32)
            .i32(nc as i32)
            .i32(sp as i32)
            .i32(rule.delta as i32),
    )?;
    // dq^ = M1 K^ ; dk^ = M1^T Q^ + M2s K^ - Tw^T dWm.
    let dq = gpu.empty(&[n, CHUNK, D], f32_)?;
    let dk = gpu.empty(&[n, CHUNK, D], f32_)?;
    bgemm(gpu, "gdn.dq", n, CHUNK, D, CHUNK, 1.0, nn(&m1, CHUNK), CH2, nn(&pr.kh, D), CHD, 0.0, &dq, D, CHD)?;
    bgemm(gpu, "gdn.dk1", n, CHUNK, D, CHUNK, 1.0, tt(&m1, CHUNK), CH2, nn(&pr.qh, D), CHD, 0.0, &dk, D, CHD)?;
    bgemm(gpu, "gdn.dk2", n, CHUNK, D, CHUNK, 1.0, nn(&m2s, CHUNK), CH2, nn(&pr.kh, D), CHD, 1.0, &dk, D, CHD)?;
    bgemm(gpu, "gdn.dk3", n, CHUNK, D, CHUNK, -1.0, tt(&pr.tw, CHUNK), CH2, nn(&dwm, D), CHD, 1.0, &dk, D, CHD)?;
    let f = gpu.function(&MODULE, ["gdn_chunk_final_bf16", "gdn_chunk_final_f32"][sfx(dqkv.dtype())])?;
    gpu.launch(
        &f,
        (n as u32, 1, 1),
        (256, 1, 1),
        0,
        &Args::new()
            .ptr(&dq)
            .ptr(&dk)
            .ptr(&dqd)
            .ptr(&dkd)
            .ptr(&pr.qh)
            .ptr(&pr.kh)
            .ptr(&dv)
            .ptr(&pr.gc)
            .ptr(&pr.code)
            .ptr(&da)
            .ptr(&db_part)
            .ptr(&dgc_part)
            .ptr(dqkv)
            .i32(dims.width() as i32)
            .ptr(dg)
            .ptr(dbeta)
            .i32(s as i32)
            .i32(sp as i32)
            .i32(hk as i32)
            .i32(hv as i32)
            .i32(nc as i32),
    )?;
    let name = match (qkv.dtype(), dqkv.dtype()) {
        (DType::BF16, DType::BF16) => "gdn_qk_final_bf16_bf16",
        (DType::BF16, DType::F32) => "gdn_qk_final_bf16_f32",
        (DType::F32, DType::F32) => "gdn_qk_final_f32_f32",
        k => panic!("recurrent/gdn: unsupported qkv/dqkv dtypes {k:?}"),
    };
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(
        &f,
        (s as u32, b as u32, 1),
        (32 * hk as u32, 1, 1),
        0,
        &Args::new()
            .ptr(qkv)
            .i32(dims.width() as i32)
            .ptr(&dq)
            .ptr(&dk)
            .ptr(dqkv)
            .i32(s as i32)
            .i32(sp as i32)
            .i32(hk as i32)
            .i32(hv as i32)
            .i32(rule.l2norm as i32)
            .f32(rule.scale as f32),
    )
}

// ---------------------------------------------------------------------------------------
// Inputs shaped like the models' (also used by the checks)

/// Model-like inputs: `qkv` uniform in [-1, 1) (rounded to BF16), `g = -A * softplus(a + 1)`
/// with per-head `A` spread over HF's init range [0.01, 16], `beta = sigmoid(b)`.
pub fn model_inputs(dims: &Dims, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let t = dims.t();
    let qkv: Vec<f32> = rand_vec(t * dims.width(), seed, 1.0).iter().map(|&v| crate::gpu::round_bf16(v)).collect();
    let a_head: Vec<f32> = rand_vec(dims.hv, seed + 1, 1.0).iter().map(|v| 0.01 + 7.995 * (v + 1.0)).collect();
    let a = rand_vec(t * dims.hv, seed + 2, 2.0);
    let g: Vec<f32> = a
        .iter()
        .enumerate()
        .map(|(i, &x)| -a_head[i % dims.hv] * ((x + 1.0) as f64).exp().ln_1p() as f32)
        .collect();
    let beta: Vec<f32> = rand_vec(t * dims.hv, seed + 3, 3.0).iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
    (qkv, g, beta)
}

// ---------------------------------------------------------------------------------------
// Benchmarks

/// FLOPs of one chunked forward (GEMM-equivalent work per 64-token chunk and value head).
fn chunk_flops_fwd(n: usize) -> f64 {
    let (c, d) = (CHUNK as f64, D as f64);
    // KK, QK; U, W; scan: W S, Q S + P Vn, Kd^T Vn
    n as f64 * 2.0 * (2.0 * c * c * d + 2.0 * c * d * c + c * d * d + (c * d * d + c * c * d) + d * c * d)
}

/// `--dims B=,S=,Hk=,Hv=,delta=1,docs=0|1,rec=0|1` (defaults: Qwen4 heads, base 4x2048).
/// `docs=1` uses the YAML packed lengths (B = 1, S = 8192); `rec=1` also times the
/// token-by-token forward.
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    use crate::registry::packed::{DocLayout, YAML_DOC_LENGTHS};
    let packed = args.get("docs", 0) == 1;
    let (b, s) = if packed { (1, 8192) } else { (args.get("B", 4), args.get("S", 2048)) };
    let dims = Dims { b, s, hk: args.get("Hk", 16), hv: args.get("Hv", 32), dk: D, dv: D };
    let rule = Rule { delta: args.get("delta", 1) == 1, ..Rule::qwen() };
    let t = dims.t();
    let layout = if packed { DocLayout::single_row(&YAML_DOC_LENGTHS) } else { DocLayout::unpacked(b, s) };
    let (qkv, g, beta) = model_inputs(&dims, 1);
    let dt = args.dtype;
    let gq = gpu.upload(&qkv, &[t, dims.width()], dt)?;
    let gg = gpu.upload_f32(&g, &[t, dims.hv])?;
    let gb = gpu.upload_f32(&beta, &[t, dims.hv])?;
    let ds = gpu.upload_i32(&layout.doc_start, &[t])?;
    let docs = Docs { s, doc_start: Some(&ds) };
    let o = gpu.empty(&[t, dims.hv * D], dt)?;
    let d_o = gpu.upload(&rand_vec(t * dims.hv * D, 5, 1.0), &[t, dims.hv * D], dt)?;
    let dqkv = gpu.empty(&[t, dims.width()], dt)?;
    let dg = gpu.empty(&[t, dims.hv], DType::F32)?;
    let db = gpu.empty(&[t, dims.hv], DType::F32)?;
    let shape = format!(
        "B={b} S={s} Hk={} Hv={} d=128 {} {dt}{}",
        dims.hk,
        dims.hv,
        if rule.delta { "delta" } else { "linear" },
        if packed { " packed" } else { "" }
    );
    let n = b * dims.hv * s.div_ceil(CHUNK);
    let fl = chunk_flops_fwd(n);
    let fwd = time_iters(gpu, args.warmup, args.iters, || forward(gpu, &dims, &rule, &gq, &gg, &gb, docs, &o, None))?;
    let bwd = time_iters(gpu, args.warmup, args.iters, || {
        backward(gpu, &dims, &rule, &gq, &gg, &gb, docs, &d_o, &dqkv, &dg, &db)
    })?;
    let io = (t * (dims.width() + dims.hv * D)) as f64 * dt.size() as f64;
    let mut out = vec![
        BenchReport { name: "forward".into(), shape: shape.clone(), samples_ms: fwd, flops: fl, bytes: io },
        BenchReport { name: "backward".into(), shape: shape.clone(), samples_ms: bwd, flops: 2.5 * fl, bytes: 2.0 * io },
    ];
    // Per-kernel breakdown of forward + backward (mean of 3 profiled iterations).
    if args.get("prof", 1) == 1 {
        gpu.sync()?;
        gpu.set_profiling(true);
        for _ in 0..3 {
            forward(gpu, &dims, &rule, &gq, &gg, &gb, docs, &o, None)?;
            backward(gpu, &dims, &rule, &gq, &gg, &gb, docs, &d_o, &dqkv, &dg, &db)?;
        }
        gpu.profile_collect()?;
        gpu.set_profiling(false);
        let mut prof = gpu.profile_take();
        prof.sort_by(|a, b| b.2.total_cmp(&a.2));
        for (label, launches, ms) in prof {
            out.push(BenchReport {
                name: format!("profile {label} x{}", launches / 3),
                shape: shape.clone(),
                samples_ms: vec![ms / 3.0],
                flops: 0.0,
                bytes: 0.0,
            });
        }
    }
    if args.get("rec", 0) == 1 {
        let rec = time_iters(gpu, args.warmup.min(2), args.iters.min(5), || {
            forward_recurrent(gpu, &dims, &rule, &gq, &gg, &gb, docs, &o, None)
        })?;
        let fl_rec = (t * dims.hv) as f64 * 6.0 * (D * D) as f64;
        out.push(BenchReport { name: "forward_recurrent".into(), shape, samples_ms: rec, flops: fl_rec, bytes: io });
    }
    Ok(out)
}

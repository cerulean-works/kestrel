//! `embedding/ple`: Gemma 4 per-layer embeddings (PLE): the combine of the token table and the
//! context projection (`Gemma4TextModel.get_per_layer_inputs` + `project_per_layer_inputs`) and
//! the per-layer gate (`Gemma4TextDecoderLayer.forward`, PLE block, before `per_layer_projection`).
//!
//! Combine (`T` tokens, `L` layers, per-layer width `P`, `W = L·P`, model width `D`):
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `ids` | `[T]` | I32 |
//! | in | `table` (`embed_tokens_per_layer.weight`, FP32 master) | `[V, W]` | F32 |
//! | in | `proj` (`per_layer_model_projection` GEMM output, unscaled) | `[T, W]` | BF16 |
//! | in | `w` (`per_layer_projection_norm.weight`) | `[P]` | F32 |
//! | out | `ple` (per-layer inputs, layer `l` at columns `l·P..`) | `[T, W]` | F32 |
//! | saved | `proj`, `rstd` | `rstd`: `[T·L]` | F32 |
//! | backward in | `dple` (sum of the gate backwards of all layers) | `[T, W]` | F32 |
//! | backward out | `dproj` (into the GEMM backward), `dw +=`, `table_grad +=` | `[T, W]`, `[P]`, `[V, W]` | BF16, F32, F32 |
//!
//! Dtype chain of the reference (HF Trainer `bf16=True`: CUDA autocast, FP32 parameters):
//!
//! ```text
//! tok   = table[id] · 16                    F32 (embedding is not autocast; embed_scale F32, √P = 16 exact)
//! s     = bf16(f32(proj) · f32(D^-0.5))     autocast linear → BF16; BF16 tensor × Python scalar → BF16
//! r     = rsqrt(mean(f32(s)²) + eps)        Gemma4RMSNorm in FP32 (torch.pow(·, -0.5) → rsqrtf)
//! n     = bf16((f32(s) · r) · w)            `.type_as(hidden_states)` → BF16
//! ple   = (f32(n) + tok) · f32(2^-0.5)      BF16 + F32 → F32, then × Python scalar → F32
//! ```
//!
//! Backward (autograd): `d(n+tok) = dple · 2^-0.5` (F32); `dn = bf16(·)` (cast back to n's dtype);
//! `dtok = dple · 2^-0.5`, `dtable[id] += 16 · Σ dtok` (dense embedding gradient); the RMSNorm
//! backward in FP32 gives `dx`, cast to BF16 (`.float()` of a BF16 tensor), then the scalar
//! multiply's backward `dproj = bf16(f32(bf16(dx)) · D^-0.5)`; `dw += Σ_{t,l} dn · (x·r)`.
//! `nn.Embedding(padding_idx = pad_token_id = 0)`: the padding row gets no gradient
//! ([`SortedIds::padding_idx`]).
//!
//! Gate of layer `i` (`a = act_fn(per_layer_input_gate(h))`, `m = a · per_layer_input`):
//!
//! ```text
//! a      = bf16(gelu_tanh(f32(gate)))        gate: autocast linear → BF16 [T, P]
//! m      = bf16(f32(a) · ple[:, i])          BF16 × F32 → F32, autocast cast into per_layer_projection
//! da     = bf16(f32(dm) · ple[:, i])         MulBackward → F32, cast to a's dtype
//! dgate  = bf16(gelu_tanh'(gate) · f32(da))
//! dple[:, i] += f32(dm) · f32(a)             F32 (one contribution per element: exact)
//! ```
//!
//! Determinism: every output is bitwise reproducible run to run (fixed reduction orders; the
//! table gradient sums each id's positions in position order through [`SortedIds`]).
//! Requirements: `P ∈ {128, 256, 512}`; ids outside `[0, V)` read a zero table row and must
//! not appear in [`SortedIds`] (as `TokenGroups` drops them).

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor, round_bf16};
use std::collections::HashMap;

use crate::ops::activation::geglu::{Stats, bit_equal, exact, gelu_f32, gelu_grad_f32, tanh_sensitive, torch_golden};
use crate::ops::embedding::lookup::TokenGroups;
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "ple.cu",
    source: include_str!("ple.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "Gemma 4 PLE: ple F32 [T,L*P] = (bf16(norm(bf16(proj*D^-0.5))) + 16*table[id]) * 2^-0.5; saves proj, rstd; bwd dproj BF16, dw +=, sorted table_grad +=; gate m = bf16(bf16(gelu(gate))*ple_i) fwd/bwd",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

const WARPS: usize = 8;

/// Token positions grouped by id, as `DeviceBatch` holds them (`embedding/lookup::TokenGroups`
/// on the device): `order[offsets[u]..offsets[u+1]]` are the positions (increasing) of
/// `uniq[u]`, `u < n_uniq`.
#[derive(Clone, Copy, Debug)]
pub struct SortedIds<'a> {
    pub uniq: &'a Tensor,
    pub offsets: &'a Tensor,
    pub order: &'a Tensor,
    pub n_uniq: usize,
    /// Table row that receives no gradient (`nn.Embedding` `padding_idx`; Gemma 4:
    /// `pad_token_id = 0`). `None`: every row.
    pub padding_idx: Option<usize>,
}

impl<'a> SortedIds<'a> {
    /// From `DeviceBatch` fields (`tok_uniq`, `tok_offsets`, `tok_order`, `n_uniq`), with
    /// Gemma 4's `padding_idx = 0`.
    pub fn new(uniq: &'a Tensor, offsets: &'a Tensor, order: &'a Tensor, n_uniq: usize) -> SortedIds<'a> {
        SortedIds { uniq, offsets, order, n_uniq, padding_idx: Some(GEMMA4_PAD_ID) }
    }
}

/// `Gemma4TextConfig.pad_token_id`.
pub const GEMMA4_PAD_ID: usize = 0;

fn nc(p: usize) -> usize {
    assert!(matches!(p, 128 | 256 | 512), "ple: P must be 128, 256 or 512 (got {p})");
    p / 128
}

/// `(k, tok_scale, out_scale)`: `D^-0.5`, `√P`, `2^-0.5` as the reference's FP32 scalars.
fn scales(p: usize, d_model: usize) -> (f32, f32, f32) {
    ((d_model as f64).powf(-0.5) as f32, (p as f64).sqrt() as f32, 0.5f64.sqrt() as f32)
}

/// Writes `ple [T, L·P]` F32 and `rstd [T·L]` F32 (see the module table).
#[allow(clippy::too_many_arguments)]
pub fn combine_forward_into(
    gpu: &Gpu,
    ids: &Tensor,
    table: &Tensor,
    proj: &Tensor,
    w: &Tensor,
    layers: usize,
    p: usize,
    d_model: usize,
    eps: f32,
    ple: &Tensor,
    rstd: &Tensor,
) -> Result<()> {
    let nc = nc(p);
    let t = ids.numel();
    let wd = layers * p;
    assert_eq!(ids.dtype(), DType::I32);
    assert_eq!((table.dtype(), table.dim(-1)), (DType::F32, wd), "ple: table [V, L*P] F32");
    assert_eq!((proj.dtype(), proj.numel()), (DType::BF16, t * wd), "ple: proj [T, L*P] BF16");
    assert_eq!((w.dtype(), w.numel()), (DType::F32, p), "ple: w [P] F32");
    assert_eq!((ple.dtype(), ple.numel()), (DType::F32, t * wd), "ple: ple [T, L*P] F32");
    assert_eq!((rstd.dtype(), rstd.numel()), (DType::F32, t * layers), "ple: rstd [T*L] F32");
    if t == 0 {
        return Ok(());
    }
    let (k, ts, os) = scales(p, d_model);
    let name = ["ple_combine_fwd_nc1", "ple_combine_fwd_nc2", "", "ple_combine_fwd_nc4"][nc - 1];
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(
        &f,
        ((t * layers).div_ceil(WARPS) as u32, 1, 1),
        ((32 * WARPS) as u32, 1, 1),
        0,
        &Args::new()
            .ptr(ids)
            .ptr(table)
            .ptr(proj)
            .ptr(w)
            .ptr(ple)
            .ptr(rstd)
            .i32(t as i32)
            .i32(layers as i32)
            .i32(table.rows() as i32)
            .f32(k)
            .f32((1.0 / p as f64) as f32)
            .f32(eps)
            .f32(ts)
            .f32(os),
    )
}

/// `ple [T, L·P]` F32 = `(bf16(norm_P(bf16(proj·D^-0.5))) + table[id]·√P)·2^-0.5`; returns
/// `(ple, rstd)`, `rstd` F32 `[T·L]` saved for backward.
#[allow(clippy::too_many_arguments)]
pub fn combine_forward(
    gpu: &Gpu,
    ids: &Tensor,
    table: &Tensor,
    proj: &Tensor,
    w: &Tensor,
    layers: usize,
    p: usize,
    d_model: usize,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    let t = ids.numel();
    let ple = gpu.empty(&[t, layers * p], DType::F32)?;
    let rstd = gpu.empty(&[t * layers], DType::F32)?;
    combine_forward_into(gpu, ids, table, proj, w, layers, p, d_model, eps, &ple, &rstd)?;
    Ok((ple, rstd))
}

/// Number of blocks of the row backward (= rows of the dw partial buffer).
fn bwd_blocks(gpu: &Gpu, rows: usize) -> usize {
    let sms = gpu.info().multiprocessors.max(1) as usize;
    rows.div_ceil(WARPS).clamp(1, sms * 4)
}

/// `dple F32 [T, L·P]` → `dproj BF16 [T, L·P]` (already × D^-0.5: straight into the GEMM
/// backward), `dw += ` (F32 `[P]`), `table_grad += √P·2^-0.5·dple` scattered by token, sorted,
/// bitwise reproducible. `eps` is unused (the saved `rstd` carries it); kept for the interface.
#[allow(clippy::too_many_arguments)]
pub fn combine_backward(
    gpu: &Gpu,
    sorted: &SortedIds<'_>,
    table_grad: &Tensor,
    proj: &Tensor,
    w: &Tensor,
    rstd: &Tensor,
    dple: &Tensor,
    dproj: &Tensor,
    dw: &Tensor,
    layers: usize,
    p: usize,
    d_model: usize,
    eps: f32,
) -> Result<()> {
    let _ = eps;
    combine_backward_rows(gpu, proj, w, rstd, dple, dproj, dw, layers, p, d_model)?;
    scatter_table_grad(gpu, sorted, dple, table_grad, layers, p)
}

/// The per-row half of [`combine_backward`]: `dproj` and `dw +=`.
#[allow(clippy::too_many_arguments)]
pub fn combine_backward_rows(
    gpu: &Gpu,
    proj: &Tensor,
    w: &Tensor,
    rstd: &Tensor,
    dple: &Tensor,
    dproj: &Tensor,
    dw: &Tensor,
    layers: usize,
    p: usize,
    d_model: usize,
) -> Result<()> {
    let nc = nc(p);
    let wd = layers * p;
    let t = proj.numel() / wd;
    assert_eq!((proj.dtype(), proj.numel()), (DType::BF16, t * wd), "ple bwd: proj");
    assert_eq!((dple.dtype(), dple.numel()), (DType::F32, t * wd), "ple bwd: dple");
    assert_eq!((dproj.dtype(), dproj.numel()), (DType::BF16, t * wd), "ple bwd: dproj");
    assert_eq!((rstd.dtype(), rstd.numel()), (DType::F32, t * layers), "ple bwd: rstd");
    assert_eq!((w.dtype(), w.numel()), (DType::F32, p), "ple bwd: w");
    assert_eq!((dw.dtype(), dw.numel()), (DType::F32, p), "ple bwd: dw");
    if t == 0 {
        return Ok(());
    }
    let (k, _, os) = scales(p, d_model);
    let blocks = bwd_blocks(gpu, t * layers);
    let partial = gpu.empty(&[blocks, p], DType::F32)?;
    let name = ["ple_combine_bwd_nc1", "ple_combine_bwd_nc2", "", "ple_combine_bwd_nc4"][nc - 1];
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(
        &f,
        (blocks as u32, 1, 1),
        ((32 * WARPS) as u32, 1, 1),
        0,
        &Args::new()
            .ptr(proj)
            .ptr(w)
            .ptr(rstd)
            .ptr(dple)
            .ptr(dproj)
            .ptr(&partial)
            .i32(t as i32)
            .i32(layers as i32)
            .f32(k)
            .f32((1.0 / p as f64) as f32)
            .f32(os),
    )?;
    let f = gpu.function(&MODULE, "ple_colsum")?;
    gpu.launch(&f, (p.div_ceil(32) as u32, 1, 1), (32, 16, 1), 0, &Args::new().ptr(&partial).ptr(dw).i32(blocks as i32).i32(p as i32))
}

/// The table half of [`combine_backward`]: `table_grad[id] += √P·2^-0.5·Σ dple` (sorted).
pub fn scatter_table_grad(gpu: &Gpu, sorted: &SortedIds<'_>, dple: &Tensor, table_grad: &Tensor, layers: usize, p: usize) -> Result<()> {
    let wd = layers * p;
    assert!(wd.is_multiple_of(4));
    assert_eq!((table_grad.dtype(), table_grad.dim(-1)), (DType::F32, wd), "ple bwd: table_grad [V, L*P] F32");
    assert_eq!(dple.dtype(), DType::F32);
    if sorted.n_uniq == 0 {
        return Ok(());
    }
    let (_, ts, os) = scales(p, 1);
    let threads = sorted.n_uniq * (wd / 4);
    let f = gpu.function(&MODULE, "ple_scatter")?;
    gpu.launch(
        &f,
        (threads.div_ceil(256) as u32, 1, 1),
        (256, 1, 1),
        0,
        &Args::new()
            .ptr(sorted.uniq)
            .ptr(sorted.offsets)
            .ptr(sorted.order)
            .ptr(dple)
            .ptr(table_grad)
            .i32(sorted.n_uniq as i32)
            .i32(wd as i32)
            .f32(ts)
            .f32(os)
            .i32(sorted.padding_idx.map_or(-1, |v| v as i32)),
    )
}

fn gate_args(gate: &Tensor, ple: &Tensor, layer: usize, layers: usize, p: usize) -> usize {
    assert!(p.is_multiple_of(4) && layer < layers, "ple gate: P % 4 == 0, layer < L");
    let t = gate.numel() / p;
    assert_eq!((gate.dtype(), gate.numel()), (DType::BF16, t * p), "ple gate: gate [T, P] BF16");
    assert_eq!((ple.dtype(), ple.numel()), (DType::F32, t * layers * p), "ple gate: ple [T, L*P] F32");
    t
}

fn gate_grid(gpu: &Gpu, t: usize, p: usize) -> u32 {
    let sms = gpu.info().multiprocessors.max(1) as usize;
    (t * p / 4).div_ceil(256).clamp(1, sms * 16) as u32
}

/// Layer `layer`: `m = bf16(f32(bf16(gelu_tanh(gate)))·ple[:, layer, :])`; gate, m BF16 `[T, P]`.
pub fn gate_forward(gpu: &Gpu, gate: &Tensor, ple: &Tensor, layer: usize, layers: usize, p: usize, m: &Tensor) -> Result<()> {
    let t = gate_args(gate, ple, layer, layers, p);
    assert_eq!((m.dtype(), m.numel()), (DType::BF16, t * p), "ple gate: m [T, P] BF16");
    if t == 0 {
        return Ok(());
    }
    let f = gpu.function(&MODULE, "ple_gate_fwd")?;
    gpu.launch(
        &f,
        (gate_grid(gpu, t, p), 1, 1),
        (256, 1, 1),
        0,
        &Args::new().ptr(gate).ptr(ple).ptr(m).i32(t as i32).i32(p as i32).i32((layers * p) as i32).i32(layer as i32),
    )
}

/// Layer `layer` backward: `dm BF16 [T, P]` → `dgate BF16 [T, P]`; `dple[:, layer, :] += dm·f32(a)` (F32).
#[allow(clippy::too_many_arguments)]
pub fn gate_backward(gpu: &Gpu, gate: &Tensor, ple: &Tensor, layer: usize, layers: usize, p: usize, dm: &Tensor, dgate: &Tensor, dple: &Tensor) -> Result<()> {
    let t = gate_args(gate, ple, layer, layers, p);
    assert_eq!((dm.dtype(), dm.numel()), (DType::BF16, t * p), "ple gate: dm [T, P] BF16");
    assert_eq!((dgate.dtype(), dgate.numel()), (DType::BF16, t * p), "ple gate: dgate [T, P] BF16");
    assert_eq!((dple.dtype(), dple.numel()), (DType::F32, t * layers * p), "ple gate: dple [T, L*P] F32");
    if t == 0 {
        return Ok(());
    }
    let f = gpu.function(&MODULE, "ple_gate_bwd")?;
    gpu.launch(
        &f,
        (gate_grid(gpu, t, p), 1, 1),
        (256, 1, 1),
        0,
        &Args::new()
            .ptr(gate)
            .ptr(ple)
            .ptr(dm)
            .ptr(dgate)
            .ptr(dple)
            .i32(t as i32)
            .i32(p as i32)
            .i32((layers * p) as i32)
            .i32(layer as i32),
    )
}

// ---------------------------------------------------------------------------------------------
// CPU emulation of the reference rounding points.

/// Shapes of one combine problem.
#[derive(Clone, Copy, Debug)]
pub struct Dims {
    pub t: usize,
    pub layers: usize,
    pub p: usize,
    pub d_model: usize,
    pub eps: f32,
}

/// `x = bf16(proj·k)` of one element.
fn xs(proj: f32, k: f32) -> f32 {
    round_bf16(proj * k)
}

/// Emulated forward: `(ple, rstd)`. With `rstd_in`, uses those rstd values (the GPU's: then
/// every output is bit-exact, as the only non-emulable steps are the sum order and rsqrtf);
/// otherwise rstd from an f64 sum.
pub fn emulate_forward(d: Dims, ids: &[i32], table: &[f32], v: usize, proj: &[f32], w: &[f32], rstd_in: Option<&[f32]>) -> (Vec<f32>, Vec<f32>) {
    let (k, ts, os) = scales(d.p, d.d_model);
    let wd = d.layers * d.p;
    let mut ple = vec![0f32; d.t * wd];
    let mut rstd = vec![0f32; d.t * d.layers];
    for (t, &id) in ids.iter().enumerate().take(d.t) {
        let valid = id >= 0 && (id as usize) < v;
        for l in 0..d.layers {
            let base = t * wd + l * d.p;
            let x: Vec<f32> = (0..d.p).map(|j| xs(proj[base + j], k)).collect();
            let r = match rstd_in {
                Some(rs) => rs[t * d.layers + l],
                None => {
                    let ss: f64 = x.iter().map(|&v| (v * v) as f64).sum();
                    let ms = (ss as f32) * (1.0 / d.p as f64) as f32 + d.eps;
                    (1.0 / (ms as f64).sqrt()) as f32
                }
            };
            rstd[t * d.layers + l] = r;
            for j in 0..d.p {
                let n = round_bf16((x[j] * r) * w[j]);
                let tok = if valid { table[id as usize * wd + l * d.p + j] * ts } else { 0.0 };
                ple[base + j] = (n + tok) * os;
            }
        }
    }
    (ple, rstd)
}

/// Exact f64 forward (no intermediate rounding).
pub fn exact_forward(d: Dims, ids: &[i32], table: &[f32], v: usize, proj: &[f32], w: &[f32]) -> Vec<f64> {
    let wd = d.layers * d.p;
    let k = (d.d_model as f64).powf(-0.5);
    let mut ple = vec![0f64; d.t * wd];
    for (t, &id) in ids.iter().enumerate().take(d.t) {
        let valid = id >= 0 && (id as usize) < v;
        for l in 0..d.layers {
            let base = t * wd + l * d.p;
            let x: Vec<f64> = (0..d.p).map(|j| proj[base + j] as f64 * k).collect();
            let ms = x.iter().map(|v| v * v).sum::<f64>() / d.p as f64 + d.eps as f64;
            let r = 1.0 / ms.sqrt();
            for j in 0..d.p {
                let tok = if valid { table[id as usize * wd + l * d.p + j] as f64 * (d.p as f64).sqrt() } else { 0.0 };
                ple[base + j] = (x[j] * r * w[j] as f64 + tok) * 0.5f64.sqrt();
            }
        }
    }
    ple
}

/// Emulated row backward with the given (GPU) rstd: `(dproj, dw_terms_sum f64)`. The FP32 sum
/// of `g·x` is taken in f64 here (the GPU's order differs: ≤ 1 BF16 ulp of dproj, rarely).
pub fn emulate_backward_rows(d: Dims, proj: &[f32], w: &[f32], rstd: &[f32], dple: &[f32]) -> (Vec<f32>, Vec<f64>) {
    let (k, _, os) = scales(d.p, d.d_model);
    let wd = d.layers * d.p;
    let inv_p = (1.0 / d.p as f64) as f32;
    let mut dproj = vec![0f32; d.t * wd];
    let mut dw = vec![0f64; d.p];
    for t in 0..d.t {
        for l in 0..d.layers {
            let base = t * wd + l * d.p;
            let r = rstd[t * d.layers + l];
            let x: Vec<f32> = (0..d.p).map(|j| xs(proj[base + j], k)).collect();
            let dn: Vec<f32> = (0..d.p).map(|j| round_bf16(dple[base + j] * os)).collect();
            let g: Vec<f32> = (0..d.p).map(|j| dn[j] * w[j]).collect();
            for j in 0..d.p {
                dw[j] += (dn[j] * (x[j] * r)) as f64;
            }
            let dot = (0..d.p).map(|j| (g[j] * x[j]) as f64).sum::<f64>() as f32;
            let gms = dot * (-0.5 * ((r * r) * r));
            let coef = (gms * inv_p) * 2.0;
            for j in 0..d.p {
                let dx = g[j] * r + coef * x[j];
                dproj[base + j] = round_bf16(round_bf16(dx) * k);
            }
        }
    }
    (dproj, dw)
}

/// Exact f64 row backward: `(dproj, dw)` of `L = Σ dple·ple` through the f64 forward.
pub fn exact_backward_rows(d: Dims, proj: &[f32], w: &[f32], dple: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let wd = d.layers * d.p;
    let k = (d.d_model as f64).powf(-0.5);
    let c = 0.5f64.sqrt();
    let mut dproj = vec![0f64; d.t * wd];
    let mut dw = vec![0f64; d.p];
    for t in 0..d.t {
        for l in 0..d.layers {
            let base = t * wd + l * d.p;
            let x: Vec<f64> = (0..d.p).map(|j| proj[base + j] as f64 * k).collect();
            let ms = x.iter().map(|v| v * v).sum::<f64>() / d.p as f64 + d.eps as f64;
            let r = 1.0 / ms.sqrt();
            let dn: Vec<f64> = (0..d.p).map(|j| dple[base + j] as f64 * c).collect();
            let g: Vec<f64> = (0..d.p).map(|j| dn[j] * w[j] as f64).collect();
            let dot: f64 = (0..d.p).map(|j| g[j] * x[j]).sum();
            for j in 0..d.p {
                dw[j] += dn[j] * x[j] * r;
                dproj[base + j] = (g[j] * r - x[j] * r * r * r * dot / d.p as f64) * k;
            }
        }
    }
    (dproj, dw)
}

/// Exact table gradient rows for `ids` (f64), skipping `pad`.
fn exact_table_grad(d: Dims, ids: &[i32], v: usize, dple: &[f32], pad: Option<usize>) -> Vec<f64> {
    let wd = d.layers * d.p;
    let s = (d.p as f64).sqrt() * 0.5f64.sqrt();
    let mut g = vec![0f64; v * wd];
    for (t, &id) in ids.iter().enumerate() {
        if id < 0 || id as usize >= v || Some(id as usize) == pad {
            continue;
        }
        for j in 0..wd {
            g[id as usize * wd + j] += dple[t * wd + j] as f64 * s;
        }
    }
    g
}

fn f32s(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&a| a as f32).collect()
}

struct DevGroups {
    uniq: Tensor,
    offsets: Tensor,
    order: Tensor,
    n: usize,
}

impl DevGroups {
    fn new(gpu: &Gpu, ids: &[i32], v: usize) -> Result<DevGroups> {
        let g = TokenGroups::new(ids, v);
        let n = g.uniq.len();
        let up = |v: &[i32]| if v.is_empty() { gpu.upload_i32(&[0], &[1]) } else { gpu.upload_i32(v, &[v.len()]) };
        Ok(DevGroups { uniq: up(&g.uniq)?, offsets: up(&g.offsets)?, order: up(&g.order)?, n })
    }
    fn sorted(&self, pad: Option<usize>) -> SortedIds<'_> {
        SortedIds { uniq: &self.uniq, offsets: &self.offsets, order: &self.order, n_uniq: self.n, padding_idx: pad }
    }
}

/// Small-shape combine check: forward and backward against the emulation and f64.
fn check_combine(gpu: &Gpu, d: Dims, v: usize, ids: &[i32], pad: Option<usize>, label: &str, seed: u64) -> Result<CheckReport> {
    let wd = d.layers * d.p;
    let table = rand_vec(v * wd, seed, 0.1);
    let proj: Vec<f32> = rand_vec(d.t * wd, seed + 1, 3.0).into_iter().map(round_bf16).collect();
    let w: Vec<f32> = rand_vec(d.p, seed + 2, 1.0).into_iter().map(|x| 1.0 + 0.5 * x).collect();
    let dple = rand_vec(d.t * wd, seed + 3, 1.0);
    let tg0 = rand_vec(v * wd, seed + 4, 0.5);
    let dw0 = rand_vec(d.p, seed + 5, 0.5);
    let gids = gpu.upload_i32(ids, &[d.t])?;
    let gtab = gpu.upload_f32(&table, &[v, wd])?;
    let gproj = gpu.upload_bf16(&proj, &[d.t, wd])?;
    let gw = gpu.upload_f32(&w, &[d.p])?;
    let (ple, rstd) = combine_forward(gpu, &gids, &gtab, &gproj, &gw, d.layers, d.p, d.d_model, d.eps)?;
    let (ple_v, rstd_v) = (gpu.to_vec_f32(&ple)?, gpu.to_vec_f32(&rstd)?);
    let mut r = CheckReport::new(format!("combine {label} T={} L={} P={} V={v} D={}", d.t, d.layers, d.p, d.d_model));
    let (ple_e, _) = emulate_forward(d, ids, &table, v, &proj, &w, Some(&rstd_v));
    r.compare("ple == emulation given rstd (bitwise)", &ple_v, &ple_e, 0.0, 0.0);
    let (ple_e2, rstd_e) = emulate_forward(d, ids, &table, v, &proj, &w, None);
    r.compare("rstd vs f64-sum emulation", &rstd_v, &rstd_e, 0.0, 6e-7);
    let mut st = Stats::default();
    let ple_x = exact_forward(d, ids, &table, v, &proj, &w);
    for i in 0..ple_v.len() {
        // n carries two BF16 roundings (x and n): |err| ≤ ~2^-8·|n|·2^-0.5 (|n| ≲ 4).
        st.add(ple_v[i], ple_e2[i], ple_x[i], DType::F32, 2.5e-2, 8e-3);
    }
    st.report(&mut r, "ple vs own-rsqrt emulation (F32 ulps) and f64", u32::MAX, 0.02, 2.5e-2);
    // Backward.
    let gdple = gpu.upload_f32(&dple, &[d.t, wd])?;
    let gdproj = gpu.empty(&[d.t, wd], DType::BF16)?;
    let gdw = gpu.upload_f32(&dw0, &[d.p])?;
    let gtg = gpu.upload_f32(&tg0, &[v, wd])?;
    let groups = DevGroups::new(gpu, ids, v)?;
    combine_backward(gpu, &groups.sorted(pad), &gtg, &gproj, &gw, &rstd, &gdple, &gdproj, &gdw, d.layers, d.p, d.d_model, d.eps)?;
    let dproj_v = gpu.to_vec_f32(&gdproj)?;
    let (dproj_e, dw_e) = emulate_backward_rows(d, &proj, &w, &rstd_v, &dple);
    let (dproj_x, dw_x) = exact_backward_rows(d, &proj, &w, &dple);
    let mut sd = Stats::default();
    let amax = dproj_x.iter().fold(0f64, |a, b| a.max(b.abs()));
    for i in 0..dproj_v.len() {
        sd.add(dproj_v[i], dproj_e[i], dproj_x[i], DType::BF16, 2e-2 * amax, 1.6e-2);
    }
    sd.report(&mut r, "dproj vs emulation (BF16 ulps) and f64", 1, 0.01, 2e-2 * amax);
    let dw_v = gpu.to_vec_f32(&gdw)?;
    let dw_want: Vec<f32> = (0..d.p).map(|j| (dw0[j] as f64 + dw_e[j]) as f32).collect();
    let n_rows = (d.t * d.layers) as f64;
    r.compare("dw (+= onto nonzero) vs emulated terms", &dw_v, &dw_want, 1e-6 * n_rows, 1e-5);
    let dw_wx: Vec<f32> = (0..d.p).map(|j| (dw0[j] as f64 + dw_x[j]) as f32).collect();
    r.compare("dw vs f64", &dw_v, &dw_wx, 2e-2 * n_rows.sqrt(), 1e-2);
    let tg_v = gpu.to_vec_f32(&gtg)?;
    let tgx = exact_table_grad(d, ids, v, &dple, pad);
    let tg_want: Vec<f32> = (0..tg0.len()).map(|i| (tg0[i] as f64 + tgx[i]) as f32).collect();
    r.compare("table_grad (+= onto nonzero, duplicate ids) vs f64", &tg_v, &tg_want, 1e-5, 1e-5);
    if let Some(pd) = pad {
        r.compare("padding row untouched", &tg_v[pd * wd..(pd + 1) * wd], &tg0[pd * wd..(pd + 1) * wd], 0.0, 0.0);
    }
    // Run to run: bitwise.
    let gtg2 = gpu.upload_f32(&tg0, &[v, wd])?;
    let gdw2 = gpu.upload_f32(&dw0, &[d.p])?;
    let gdproj2 = gpu.empty(&[d.t, wd], DType::BF16)?;
    combine_backward(gpu, &groups.sorted(pad), &gtg2, &gproj, &gw, &rstd, &gdple, &gdproj2, &gdw2, d.layers, d.p, d.d_model, d.eps)?;
    r.compare("run to run: table_grad", &gpu.to_vec_f32(&gtg2)?, &tg_v, 0.0, 0.0);
    r.compare("run to run: dw", &gpu.to_vec_f32(&gdw2)?, &dw_v, 0.0, 0.0);
    r.compare("run to run: dproj", &gpu.to_vec_f32(&gdproj2)?, &dproj_v, 0.0, 0.0);
    Ok(r)
}

/// Gate forward/backward at layers 0 and L-1 and the accumulation of dple over all layers.
fn check_gate(gpu: &Gpu, t: usize, layers: usize, p: usize, seed: u64) -> Result<CheckReport> {
    let wd = layers * p;
    let ple = rand_vec(t * wd, seed, 2.0);
    let dple0 = rand_vec(t * wd, seed + 1, 0.5);
    let gple = gpu.upload_f32(&ple, &[t, wd])?;
    let gdple = gpu.upload_f32(&dple0, &[t, wd])?;
    let mut r = CheckReport::new(format!("gate T={t} L={layers} P={p}: all layers (0 and L-1 included), dple accumulated"));
    let (mut sm, mut sg, mut sp) = (Stats::default(), Stats::default(), Stats::default());
    let mut dple_e = dple0.clone();
    let mut sens = vec![false; t * wd];
    let mut gates = Vec::new();
    for layer in 0..layers {
        let gate: Vec<f32> = rand_vec(t * p, seed + 10 + layer as u64, 5.0).into_iter().map(round_bf16).collect();
        let dm: Vec<f32> = rand_vec(t * p, seed + 100 + layer as u64, 1.0).into_iter().map(round_bf16).collect();
        let (gg, gdm) = (gpu.upload_bf16(&gate, &[t, p])?, gpu.upload_bf16(&dm, &[t, p])?);
        let (m, dg) = (gpu.empty(&[t, p], DType::BF16)?, gpu.empty(&[t, p], DType::BF16)?);
        gate_forward(gpu, &gg, &gple, layer, layers, p, &m)?;
        gate_backward(gpu, &gg, &gple, layer, layers, p, &gdm, &dg, &gdple)?;
        let (mv, dgv) = (gpu.to_vec_f32(&m)?, gpu.to_vec_f32(&dg)?);
        for tt in 0..t {
            for j in 0..p {
                let (g, d, pl) = (gate[tt * p + j], dm[tt * p + j], ple[tt * wd + layer * p + j]);
                let a = round_bf16(gelu_f32(g));
                let da = round_bf16(d * pl);
                let i = tt * wd + layer * p + j;
                dple_e[i] += d * a;
                let (xa, xg) = {
                    let (xh, xg, _) = exact(g as f64, 1.0, 1.0);
                    (xh, xg)
                };
                if tanh_sensitive(g) {
                    sens[i] = true;
                    sm.add_exact_only(mv[tt * p + j], xa * pl as f64, 1e-5, 1.6e-2);
                    sg.add_exact_only(dgv[tt * p + j], xg * da as f64, 1e-5, 1.6e-2);
                } else {
                    sm.add(mv[tt * p + j], round_bf16(a * pl), xa * pl as f64, DType::BF16, 1e-5, 1.6e-2);
                    sg.add(dgv[tt * p + j], round_bf16(gelu_grad_f32(g, da)), xg * da as f64, DType::BF16, 1e-5, 1.6e-2);
                }
            }
        }
        gates.push((gg, gdm));
    }
    sm.report(&mut r, "m", 1, 2e-3, 1e-5);
    sg.report(&mut r, "dgate", 2, 2e-3, 1e-5);
    let dv = gpu.to_vec_f32(&gdple)?;
    for i in 0..dv.len() {
        if sens[i] {
            // a = bf16(gelu(g)) may differ by its last bit (device tanhf).
            sp.add_exact_only(dv[i], dple_e[i] as f64, 1e-6, 8e-3);
        } else {
            sp.add(dv[i], dple_e[i], dple_e[i] as f64, DType::F32, 1e-6, 1e-6);
        }
    }
    sp.report(&mut r, "dple (+= onto nonzero, every layer slice)", 1 << 16, 2e-3, 1e-6);
    // Layer L-1 alone, on a zero dple: the other slices stay zero.
    let z = gpu.zeros(&[t, wd], DType::F32)?;
    let dg = gpu.empty(&[t, p], DType::BF16)?;
    gate_backward(gpu, &gates[layers - 1].0, &gple, layers - 1, layers, p, &gates[layers - 1].1, &dg, &z)?;
    let zv = gpu.to_vec_f32(&z)?;
    let outside = (0..t).flat_map(|tt| (0..(layers - 1) * p).map(move |j| tt * wd + j)).filter(|&i| zv[i] != 0.0).count();
    r.compare(&format!("layer L-1 alone: {outside} nonzero outside its slice"), &[outside as f32], &[0.0], 0.0, 0.0);
    Ok(r)
}

/// Native widths with the full vocabulary (int64 row offsets: id·W > 2^31 for id ≥ 239675 at
/// W = 8960): only the used rows are written and read back.
fn check_native(gpu: &Gpu, t: usize, layers: usize, seed: u64) -> Result<CheckReport> {
    let (v, p) = (262_144usize, 256usize);
    let wd = layers * p;
    let d = Dims { t, layers, p, d_model: 1536, eps: 1e-6 };
    let pool: Vec<i32> = vec![0, 1, 2, 239_674, 239_675, 239_676, 262_143, 100_000, 5, 77_777];
    let ids: Vec<i32> = rand_vec(t, seed, 1.0).iter().map(|&x| pool[((x + 1.0) * 0.5 * pool.len() as f32) as usize % pool.len()]).collect();
    let table = gpu.zeros(&[v, wd], DType::F32)?;
    let table_grad = gpu.zeros(&[v, wd], DType::F32)?;
    // Compact host copy: rows of the pool only.
    let mut host_rows = vec![0f32; pool.len() * wd];
    for (k, &id) in pool.iter().enumerate() {
        let row = rand_vec(wd, seed + 10 + k as u64, 0.1);
        gpu.write_f32(&table.narrow0(id as usize, 1), &row)?;
        host_rows[k * wd..(k + 1) * wd].copy_from_slice(&row);
    }
    let compact: Vec<i32> = ids.iter().map(|id| pool.iter().position(|p| p == id).unwrap() as i32).collect();
    let proj: Vec<f32> = rand_vec(t * wd, seed + 1, 3.0).into_iter().map(round_bf16).collect();
    let w: Vec<f32> = rand_vec(p, seed + 2, 1.0).into_iter().map(|x| 1.0 + 0.5 * x).collect();
    let dple = rand_vec(t * wd, seed + 3, 1.0);
    let gids = gpu.upload_i32(&ids, &[t])?;
    let gproj = gpu.upload_bf16(&proj, &[t, wd])?;
    let gw = gpu.upload_f32(&w, &[p])?;
    let (ple, rstd) = combine_forward(gpu, &gids, &table, &gproj, &gw, layers, p, 1536, 1e-6)?;
    let rstd_v = gpu.to_vec_f32(&rstd)?;
    let (ple_e, _) = emulate_forward(d, &compact, &host_rows, pool.len(), &proj, &w, Some(&rstd_v));
    let mut r = CheckReport::new(format!("native V={v} L={layers} P={p} T={t}: ids incl. 0, 239675 (id*W > 2^31), V-1"));
    r.compare("ple == emulation given rstd (bitwise)", &gpu.to_vec_f32(&ple)?, &ple_e, 0.0, 0.0);
    let groups = DevGroups::new(gpu, &ids, v)?;
    let (gdple, gdproj, gdw) = (gpu.upload_f32(&dple, &[t, wd])?, gpu.empty(&[t, wd], DType::BF16)?, gpu.zeros(&[p], DType::F32)?);
    combine_backward(gpu, &groups.sorted(Some(0)), &table_grad, &gproj, &gw, &rstd, &gdple, &gdproj, &gdw, layers, p, 1536, 1e-6)?;
    let tgx = exact_table_grad(d, &compact, pool.len(), &dple, Some(0));
    let mut got = Vec::with_capacity(pool.len() * wd);
    for &id in &pool {
        got.extend(gpu.to_vec_f32(&table_grad.narrow0(id as usize, 1))?);
    }
    r.compare("table_grad rows (row 0 = padding: zero) vs f64", &got, &f32s(&tgx), 1e-5, 1e-5);
    let other = gpu.to_vec_f32(&table_grad.narrow0(239_673, 1))?;
    r.compare("unused row stays zero", &other, &vec![0.0; wd], 0.0, 0.0);
    Ok(r)
}

/// Torch golden (`src/kestrel/tasks/gemma_ops.py`): the decoder layer's PLE gate (bit for bit)
/// and `get_per_layer_inputs` + `project_per_layer_inputs` with autograd.
fn check_torch(gpu: &Gpu, gd: &HashMap<String, Vec<f32>>) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    {
        let (t, layers, p, layer, sd) = (512usize, 3usize, 256usize, 2usize, 911u64);
        let gate: Vec<f32> = rand_vec(t * p, sd, 5.0).into_iter().map(round_bf16).collect();
        let ple = rand_vec(t * layers * p, sd + 1, 2.0);
        let dm: Vec<f32> = rand_vec(t * p, sd + 2, 1.0).into_iter().map(round_bf16).collect();
        let (gg, gp, gdm) = (gpu.upload_bf16(&gate, &[t, p])?, gpu.upload_f32(&ple, &[t, layers * p])?, gpu.upload_bf16(&dm, &[t, p])?);
        let (m, dgate, dple) = (gpu.empty(&[t, p], DType::BF16)?, gpu.empty(&[t, p], DType::BF16)?, gpu.zeros(&[t, layers * p], DType::F32)?);
        gate_forward(gpu, &gg, &gp, layer, layers, p, &m)?;
        gate_backward(gpu, &gg, &gp, layer, layers, p, &gdm, &dgate, &dple)?;
        let (mv, dgv, dpv) = (gpu.to_vec_f32(&m)?, gpu.to_vec_f32(&dgate)?, gpu.to_vec_f32(&dple)?);
        let (tm, tg, tp) = (&gd["gate.m"], &gd["gate.dgate"], &gd["gate.dple"]);
        let mut r = CheckReport::new(format!(
            "torch CUDA golden: PLE gate T={t} L={layers} layer {layer}: bit-equal m {}/{}, dgate {}/{}, dple {}/{}",
            bit_equal(&mv, tm),
            mv.len(),
            bit_equal(&dgv, tg),
            dgv.len(),
            bit_equal(&dpv, tp),
            dpv.len()
        ));
        r.compare("m == torch", &mv, tm, 0.0, 0.0);
        r.compare("dgate == torch", &dgv, tg, 0.0, 0.0);
        r.compare("dple == torch", &dpv, tp, 0.0, 0.0);
        out.push(r);
    }
    {
        let d = Dims { t: 256, layers: 3, p: 256, d_model: 1536, eps: 1e-6 };
        let (v, sd, wd) = (50usize, 921u64, 3 * 256);
        let ids: Vec<i32> = (0..d.t as i32).map(|i| (i * 7) % 13 * 3).collect();
        let table = rand_vec(v * wd, sd, 0.1);
        let proj: Vec<f32> = rand_vec(d.t * wd, sd + 1, 3.0).into_iter().map(round_bf16).collect();
        let w: Vec<f32> = rand_vec(d.p, sd + 2, 1.0).into_iter().map(|x| 1.0 + 0.5 * x).collect();
        let dple = rand_vec(d.t * wd, sd + 3, 1.0);
        let gids = gpu.upload_i32(&ids, &[d.t])?;
        let (gtab, gproj, gw) = (gpu.upload_f32(&table, &[v, wd])?, gpu.upload_bf16(&proj, &[d.t, wd])?, gpu.upload_f32(&w, &[d.p])?);
        let (ple, rstd) = combine_forward(gpu, &gids, &gtab, &gproj, &gw, d.layers, d.p, d.d_model, d.eps)?;
        let (gdple, gdproj, gdw, gtg) = (gpu.upload_f32(&dple, &[d.t, wd])?, gpu.empty(&[d.t, wd], DType::BF16)?, gpu.zeros(&[d.p], DType::F32)?, gpu.zeros(&[v, wd], DType::F32)?);
        let groups = DevGroups::new(gpu, &ids, v)?;
        combine_backward(gpu, &groups.sorted(Some(0)), &gtg, &gproj, &gw, &rstd, &gdple, &gdproj, &gdw, d.layers, d.p, d.d_model, d.eps)?;
        let (pv, rv, dpv) = (gpu.to_vec_f32(&ple)?, gpu.to_vec_f32(&rstd)?, gpu.to_vec_f32(&gdproj)?);
        let (tp, tr, tdp) = (&gd["comb.ple"], &gd["comb.rstd"], &gd["comb.dproj"]);
        let mut r = CheckReport::new(format!(
            "torch CUDA golden: combine T={} L={} P={} V={v} (dup ids, padding 0): bit-equal ple {}/{}, rstd {}/{}, dproj {}/{} (sum orders differ)",
            d.t,
            d.layers,
            d.p,
            bit_equal(&pv, tp),
            pv.len(),
            bit_equal(&rv, tr),
            rv.len(),
            bit_equal(&dpv, tdp),
            dpv.len()
        ));
        r.compare("rstd vs torch", &rv, tr, 0.0, 4e-7);
        let (mut sp, mut sd2) = (Stats::default(), Stats::default());
        for i in 0..pv.len() {
            sp.add(pv[i], tp[i], tp[i] as f64, DType::F32, 2e-2, 0.0);
            sd2.add(dpv[i], tdp[i], tdp[i] as f64, DType::BF16, 1e-2, 1.6e-2);
        }
        sp.report(&mut r, "ple vs torch (n moves by a BF16 ulp where rstd's last bit flips it)", u32::MAX, 1e-3, 2e-2);
        sd2.report(&mut r, "dproj vs torch (BF16 ulps)", 2, 1e-2, 1e-2);
        r.compare("dw vs torch", &gpu.to_vec_f32(&gdw)?, &gd["comb.dw"], 1e-3, 1e-4);
        r.compare("table_grad vs torch (padding row 0 zero)", &gpu.to_vec_f32(&gtg)?, &gd["comb.dtable"], 1e-5, 1e-5);
        out.push(r);
    }
    Ok(out)
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    if let Some(gd) = torch_golden() {
        out.extend(check_torch(gpu, &gd)?);
    }
    // Duplicate ids (13 distinct over 67 positions), out-of-range ids excluded from the batch.
    let ids67: Vec<i32> = (0..67).map(|i| ((i * 7) % 13) * 3).collect();
    let d = |t, layers, p| Dims { t, layers, p, d_model: 1536, eps: 1e-6 };
    out.push(check_combine(gpu, d(67, 3, 256), 50, &ids67, Some(0), "gemma P, dup ids, padding 0", 11)?);
    out.push(check_combine(gpu, d(67, 3, 256), 50, &ids67, None, "no padding", 21)?);
    out.push(check_combine(gpu, d(40, 2, 128), 40, &ids67[..40], Some(0), "P=128", 31)?);
    out.push(check_combine(gpu, d(9, 1, 512), 30, &[3, 3, 3, 3, 0, 29, 1, 3, 29], Some(0), "P=512 L=1, one id 5x", 41)?);
    out.push(check_combine(gpu, d(256, 7, 256), 1000, &rand_vec(256, 51, 1.0).iter().map(|x| ((x + 1.0) * 500.0) as i32 % 1000).collect::<Vec<_>>(), Some(0), "7-layer slice", 51)?);
    out.push(check_gate(gpu, 67, 3, 256, 61)?);
    out.push(check_gate(gpu, 33, 35, 256, 71)?);
    out.push(check_native(gpu, 512, 35, 81)?);
    out.push(check_native(gpu, 256, 7, 91)?);
    Ok(out)
}

/// Zipf(1) ids over `v` (real-text-like skew: the top id ≈ 7.6% of positions at V = 262144).
fn zipf_ids(t: usize, v: usize, seed: u64) -> Vec<i32> {
    let mut cdf = Vec::with_capacity(v);
    let mut s = 0f64;
    for k in 1..=v {
        s += 1.0 / k as f64;
        cdf.push(s);
    }
    rand_vec(t, seed, 1.0)
        .iter()
        .map(|&x| {
            let u = (x as f64 + 1.0) * 0.5 * s;
            cdf.partition_point(|&c| c < u).min(v - 1) as i32
        })
        .collect()
}

/// Default: T ∈ {2048, 8192} × L ∈ {35, 7} uniform ids, plus T = 8192, L = 35 Zipf ids.
/// `--dims T=..,L=..[,P=256][,V=262144][,ZIPF=1]` for one shape.
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let one = args.dims.iter().any(|(k, _)| k == "T" || k == "L");
    let shapes: Vec<(usize, usize, bool)> = if one {
        vec![(args.get("T", 8192), args.get("L", 35), args.get("ZIPF", 0) == 1)]
    } else {
        vec![(2048, 35, false), (8192, 35, false), (2048, 7, false), (8192, 7, false), (8192, 35, true)]
    };
    let (p, v) = (args.get("P", 256), args.get("V", 262_144));
    let mut out = Vec::new();
    for (t, layers, zipf) in shapes {
        let wd = layers * p;
        let ids: Vec<i32> = if zipf { zipf_ids(t, v, 5) } else { rand_vec(t, 5, 1.0).iter().map(|&x| (((x + 1.0) * 0.5) as f64 * v as f64) as i32 % v as i32).collect() };
        let groups = DevGroups::new(gpu, &ids, v)?;
        let top = {
            let g = TokenGroups::new(&ids, v);
            g.offsets.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0)
        };
        let shape = format!("T={t} L={layers} P={p} V={v} {} ids (distinct {}, max repeat {top})", if zipf { "zipf" } else { "uniform" }, groups.n);
        let table = gpu.zeros(&[v, wd], DType::F32)?;
        gpu.fill_f32(&table, 0.01)?;
        let table_grad = gpu.zeros(&[v, wd], DType::F32)?;
        let gids = gpu.upload_i32(&ids, &[t])?;
        let proj = gpu.upload_bf16(&rand_vec(t * wd, 1, 3.0), &[t, wd])?;
        let w = gpu.upload_f32(&vec![1.0; p], &[p])?;
        let ple = gpu.empty(&[t, wd], DType::F32)?;
        let rstd = gpu.empty(&[t * layers], DType::F32)?;
        let dple = gpu.upload_f32(&rand_vec(t * wd, 2, 1.0), &[t, wd])?;
        let dproj = gpu.empty(&[t, wd], DType::BF16)?;
        let dw = gpu.zeros(&[p], DType::F32)?;
        let n = (t * wd) as f64;
        let s_fwd = time_iters(gpu, args.warmup, args.iters, || combine_forward_into(gpu, &gids, &table, &proj, &w, layers, p, 1536, 1e-6, &ple, &rstd))?;
        out.push(BenchReport { name: "combine forward".into(), shape: shape.clone(), samples_ms: s_fwd, flops: 0.0, bytes: n * 10.0 + (t * 4 + t * layers * 4) as f64 });
        let s_rows = time_iters(gpu, args.warmup, args.iters, || combine_backward_rows(gpu, &proj, &w, &rstd, &dple, &dproj, &dw, layers, p, 1536))?;
        out.push(BenchReport { name: "combine backward rows (dproj, dw)".into(), shape: shape.clone(), samples_ms: s_rows, flops: 0.0, bytes: n * 8.0 + (t * layers * 4) as f64 });
        let sorted = groups.sorted(Some(0));
        let s_sc = time_iters(gpu, args.warmup, args.iters, || scatter_table_grad(gpu, &sorted, &dple, &table_grad, layers, p))?;
        let sc_bytes = n * 4.0 + (groups.n * wd * 8) as f64;
        out.push(BenchReport { name: "combine backward table scatter".into(), shape: shape.clone(), samples_ms: s_sc, flops: 0.0, bytes: sc_bytes });
        let s_all = time_iters(gpu, args.warmup, args.iters, || combine_backward(gpu, &sorted, &table_grad, &proj, &w, &rstd, &dple, &dproj, &dw, layers, p, 1536, 1e-6))?;
        out.push(BenchReport { name: "combine backward total".into(), shape: shape.clone(), samples_ms: s_all, flops: 0.0, bytes: n * 8.0 + sc_bytes });
        if !zipf {
            let gate = gpu.upload_bf16(&rand_vec(t * p, 3, 3.0), &[t, p])?;
            let dm = gpu.upload_bf16(&rand_vec(t * p, 4, 1.0), &[t, p])?;
            let (m, dgate) = (gpu.empty(&[t, p], DType::BF16)?, gpu.empty(&[t, p], DType::BF16)?);
            let np = (t * p) as f64;
            let gs = format!("T={t} L={layers} P={p} layer {}", layers - 1);
            let s = time_iters(gpu, args.warmup, args.iters, || gate_forward(gpu, &gate, &ple, layers - 1, layers, p, &m))?;
            out.push(BenchReport { name: "gate forward (one layer)".into(), shape: gs.clone(), samples_ms: s, flops: 0.0, bytes: np * 8.0 });
            let s = time_iters(gpu, args.warmup, args.iters, || gate_backward(gpu, &gate, &ple, layers - 1, layers, p, &dm, &dgate, &dple))?;
            out.push(BenchReport { name: "gate backward (one layer)".into(), shape: gs, samples_ms: s, flops: 0.0, bytes: np * 18.0 });
        }
        drop((table, table_grad));
        gpu.release_pool();
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emulation_close_to_exact() {
        let d = Dims { t: 5, layers: 3, p: 128, d_model: 1536, eps: 1e-6 };
        let v = 7;
        let wd = d.layers * d.p;
        let ids = [0, 6, 3, 3, 9];
        let table = rand_vec(v * wd, 1, 0.1);
        let proj: Vec<f32> = rand_vec(d.t * wd, 2, 3.0).into_iter().map(round_bf16).collect();
        let w = rand_vec(d.p, 3, 1.0);
        let (ple, _) = emulate_forward(d, &ids, &table, v, &proj, &w, None);
        let x = exact_forward(d, &ids, &table, v, &proj, &w);
        for i in 0..ple.len() {
            assert!((ple[i] as f64 - x[i]).abs() <= 2.5e-2, "{i}: {} vs {}", ple[i], x[i]);
        }
        let dple = rand_vec(d.t * wd, 4, 1.0);
        let rstd: Vec<f32> = emulate_forward(d, &ids, &table, v, &proj, &w, None).1;
        let (dp, dw) = emulate_backward_rows(d, &proj, &w, &rstd, &dple);
        let (dpx, dwx) = exact_backward_rows(d, &proj, &w, &dple);
        let amax = dpx.iter().fold(0f64, |a, b| a.max(b.abs()));
        for i in 0..dp.len() {
            assert!((dp[i] as f64 - dpx[i]).abs() <= 2e-2 * amax + 1.6e-2 * dpx[i].abs(), "dproj {i}");
        }
        for j in 0..d.p {
            assert!((dw[j] - dwx[j]).abs() <= 2e-2 * (1.0 + dwx[j].abs()), "dw {j}: {} vs {}", dw[j], dwx[j]);
        }
    }

    /// The exact backward is the gradient of the exact forward (finite differences).
    #[test]
    fn exact_backward_is_gradient() {
        let d = Dims { t: 2, layers: 2, p: 128, d_model: 1536, eps: 1e-6 };
        let wd = d.layers * d.p;
        let ids = [1, 1];
        let table = rand_vec(3 * wd, 1, 0.1);
        let proj = rand_vec(d.t * wd, 2, 3.0);
        let w = rand_vec(d.p, 3, 1.0);
        let dple = rand_vec(d.t * wd, 4, 1.0);
        let (dp, _) = exact_backward_rows(d, &proj, &w, &dple);
        let loss = |pr: &[f32]| -> f64 { exact_forward(d, &ids, &table, 3, pr, &w).iter().zip(&dple).map(|(a, b)| a * *b as f64).sum() };
        for &i in &[0usize, 17, 200, 300, 511] {
            let h = 1e-2f32;
            let (mut a, mut b) = (proj.clone(), proj.clone());
            a[i] += h;
            b[i] -= h;
            let fd = (loss(&a) - loss(&b)) / (a[i] as f64 - b[i] as f64);
            assert!((fd - dp[i]).abs() <= 1e-3 * (1.0 + dp[i].abs()), "{i}: fd {fd} vs {}", dp[i]);
        }
    }

    /// With `KESTREL_TORCH_GOLDEN` pointing at a golden written on the CPU
    /// (`write_golden(path, "cpu")` of `src/kestrel/tasks/gemma_ops.py`): the emulated dtype
    /// chain reproduces HF's modules (combine given torch's rstd: bit for bit; gate: except
    /// where torch's CPU tanh and ours differ in the last bit).
    #[test]
    #[ignore]
    fn emulation_matches_torch_cpu_golden() {
        let gd = torch_golden().expect("set KESTREL_TORCH_GOLDEN");
        let d = Dims { t: 256, layers: 3, p: 256, d_model: 1536, eps: 1e-6 };
        let (v, sd, wd) = (50usize, 921u64, 3 * 256);
        let ids: Vec<i32> = (0..d.t as i32).map(|i| (i * 7) % 13 * 3).collect();
        let table = rand_vec(v * wd, sd, 0.1);
        let proj: Vec<f32> = rand_vec(d.t * wd, sd + 1, 3.0).into_iter().map(round_bf16).collect();
        let w: Vec<f32> = rand_vec(d.p, sd + 2, 1.0).into_iter().map(|x| 1.0 + 0.5 * x).collect();
        let dple = rand_vec(d.t * wd, sd + 3, 1.0);
        let (ple, _) = emulate_forward(d, &ids, &table, v, &proj, &w, Some(&gd["comb.rstd"]));
        let eq = bit_equal(&ple, &gd["comb.ple"]);
        assert_eq!(eq, ple.len(), "ple bit-equal {eq}/{}", ple.len());
        let (dproj, dw) = emulate_backward_rows(d, &proj, &w, &gd["comb.rstd"], &dple);
        let eq = bit_equal(&dproj, &gd["comb.dproj"]);
        let far = dproj.iter().zip(&gd["comb.dproj"]).filter(|(a, b)| crate::ops::activation::geglu::ulps(**a, **b, DType::BF16) > 2).count();
        eprintln!("dproj bit-equal {eq}/{}, > 2 ulp: {far}", dproj.len());
        assert!(eq as f64 >= 0.99 * dproj.len() as f64 && far == 0);
        for (j, (a, b)) in dw.iter().zip(&gd["comb.dw"]).enumerate() {
            assert!((a - *b as f64).abs() <= 1e-3 + 1e-4 * a.abs(), "dw {j}: {a} vs {b}");
        }
        let tg = exact_table_grad(d, &ids, v, &dple, Some(0));
        for (i, (a, b)) in tg.iter().zip(&gd["comb.dtable"]).enumerate() {
            assert!((a - *b as f64).abs() <= 1e-5 + 1e-5 * a.abs(), "dtable {i}: {a} vs {b}");
        }
        // Gate.
        let (t, layers, p, layer, sd) = (512usize, 3usize, 256usize, 2usize, 911u64);
        let gate: Vec<f32> = rand_vec(t * p, sd, 5.0).into_iter().map(round_bf16).collect();
        let plev = rand_vec(t * layers * p, sd + 1, 2.0);
        let dm: Vec<f32> = rand_vec(t * p, sd + 2, 1.0).into_iter().map(round_bf16).collect();
        let (mut ok, mut n) = (0, 0);
        for tt in 0..t {
            for j in 0..p {
                let g = gate[tt * p + j];
                if tanh_sensitive(g) {
                    continue;
                }
                let pl = plev[tt * layers * p + layer * p + j];
                let a = round_bf16(gelu_f32(g));
                let m = round_bf16(a * pl);
                let dg = round_bf16(gelu_grad_f32(g, round_bf16(dm[tt * p + j] * pl)));
                let dp = dm[tt * p + j] * a;
                n += 3;
                ok += (m == gd["gate.m"][tt * p + j]) as usize
                    + (dg == gd["gate.dgate"][tt * p + j]) as usize
                    + (dp == gd["gate.dple"][tt * layers * p + layer * p + j]) as usize;
            }
        }
        eprintln!("gate bit-equal {ok}/{n}");
        assert!(ok as f64 >= 0.995 * n as f64);
    }

    #[test]
    fn zipf_is_skewed() {
        let ids = zipf_ids(8192, 262_144, 5);
        let top = ids.iter().filter(|&&i| i == 0).count();
        assert!(top > 400 && top < 900, "{top}");
    }
}

//! `conv/short_conv`: depthwise causal convolution over tokens (width `W <= 4`), optional
//! bias and SiLU, with document resets (C035 short convolution + C154 state reset).
//!
//! Hugging Face form (`causal_conv1d_fn`, `nn.Conv1d(groups=C, padding=W-1)` cut to `S`):
//! `y[t,c] = act(bias[c] + sum_k w[c,k] * x[t-(W-1)+k, c])`, where inputs before the
//! token's document start count as zero (the convolution never reads another document).
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `x`: columns `[col, col+C)` of a `[B*S, ld]` matrix ([`Cols`]) | `[B*S, C]` | BF16 or F32 |
//! | in | `w` (HF `conv1d.weight[:, 0, :]`) | `[C, W]` | F32 |
//! | in | `bias` (optional; Nemotron has one, Qwen does not) | `[C]` | F32 |
//! | in | [`Docs`]: row length `s`, optional `doc_start` | `[B*S]` | I32 |
//! | out | `y` | `[B*S, C]` | BF16 or F32 |
//! | saved | none: backward recomputes the pre-activation from `x` | | |
//!
//! Backward reads `dy` (`[B*S, C]`, BF16 or F32), `x`, `w`, `bias` and writes or accumulates
//! `dx` (a [`Cols`] view, BF16 or F32), `dw` (`[C, W]` F32) and `db` (`[C]` F32). `dw`/`db`
//! are reduced deterministically (per-block partials, then a fixed-order sum).
//!
//! Hosts: Qwen3.5 (C = 6144, no bias), Qwen4 (C = 8192, no bias), Nemotron Mamba-2
//! (C = 8192 + 2*8*128 = 10240, bias, input = columns 8192.. of `in_proj`'s 18560-wide output).
//! All use W = 4 and SiLU.

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::registry::packed::{DocLayout, YAML_DOC_LENGTHS};
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "short_conv.cu",
    source: include_str!("short_conv.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "depthwise causal conv1d (W<=4) + bias + SiLU, doc resets; x BF16|F32 cols of [B*S,ld], w F32 [C,W] -> y [B*S,C]; no saved state",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

/// Widest kernel the CUDA code handles (`CONV_MAXW`).
pub const MAX_W: usize = 4;
const TT: usize = 32;
const VT: usize = 64;
const THREADS: u32 = 128;

/// Document structure of the token rows: `b*s` tokens in rows of `s`; `doc_start[t]` is the
/// row-local index of the first token of `t`'s document (`None`: one document per row).
/// The same layout the engine's batches carry (`Batch::doc_start`).
#[derive(Clone, Copy)]
pub struct Docs<'a> {
    pub s: usize,
    pub doc_start: Option<&'a Tensor>,
}

/// Columns `[col, col + width)` of a row-major `[rows, ld]` tensor (`ld = t.dim(-1)`).
#[derive(Clone, Copy)]
pub struct Cols<'a> {
    pub t: &'a Tensor,
    pub col: usize,
}

impl<'a> Cols<'a> {
    /// The whole tensor.
    pub fn all(t: &'a Tensor) -> Self {
        Cols { t, col: 0 }
    }
    fn ld(&self) -> usize {
        self.t.dim(-1)
    }
    fn ptr(&self) -> u64 {
        self.t.ptr() + (self.col * self.t.dtype().size()) as u64
    }
}

/// Activation after the convolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    None,
    Silu,
}

fn sfx(d: DType) -> &'static str {
    match d {
        DType::BF16 => "bf16",
        DType::F32 => "f32",
        t => panic!("short_conv: unsupported dtype {t}"),
    }
}

fn fwd_name(x: DType, y: DType, v4: bool) -> &'static str {
    let k = (sfx(x), sfx(y));
    let names = match k {
        ("bf16", "bf16") => ["short_conv_fwd_bf16_bf16", "short_conv_fwd_v4_bf16_bf16"],
        ("bf16", "f32") => ["short_conv_fwd_bf16_f32", "short_conv_fwd_v4_bf16_f32"],
        ("f32", "f32") => ["short_conv_fwd_f32_f32", "short_conv_fwd_v4_f32_f32"],
        _ => ["short_conv_fwd_f32_bf16", "short_conv_fwd_v4_f32_bf16"],
    };
    names[v4 as usize]
}

fn bwd_name(x: DType, dy: DType, dx: DType, v4: bool) -> &'static str {
    let names = match (sfx(x), sfx(dy), sfx(dx)) {
        ("bf16", "bf16", "bf16") => ["short_conv_bwd_bf16_bf16_bf16", "short_conv_bwd_v4_bf16_bf16_bf16"],
        ("bf16", "bf16", "f32") => ["short_conv_bwd_bf16_bf16_f32", "short_conv_bwd_v4_bf16_bf16_f32"],
        ("bf16", "f32", "f32") => ["short_conv_bwd_bf16_f32_f32", "short_conv_bwd_v4_bf16_f32_f32"],
        ("bf16", "f32", "bf16") => ["short_conv_bwd_bf16_f32_bf16", "short_conv_bwd_v4_bf16_f32_bf16"],
        ("f32", "f32", "f32") => ["short_conv_bwd_f32_f32_f32", "short_conv_bwd_v4_f32_f32_f32"],
        ("f32", "bf16", "f32") => ["short_conv_bwd_f32_bf16_f32", "short_conv_bwd_v4_f32_bf16_f32"],
        k => panic!("short_conv: unsupported dtypes x/dy/dx {k:?}"),
    };
    names[v4 as usize]
}

/// Kernel path: 4 channels per thread with sliding windows (`V4`, needs C, ld and the column
/// offsets to be multiples of 4) or one channel per thread (`Scalar`, any layout).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    Auto,
    Scalar,
}

impl Path {
    fn v4(self, c: usize, views: &[&Cols]) -> bool {
        self == Path::Auto && c.is_multiple_of(4) && views.iter().all(|v| v.ld().is_multiple_of(4) && v.col.is_multiple_of(4))
    }
}

/// `(channels per thread, tokens per tile)` of a path.
fn geometry(v4: bool) -> (usize, usize) {
    if v4 { (4, VT) } else { (1, TT) }
}

fn check_shapes(x: &Cols, w: &Tensor, bias: Option<&Tensor>, docs: &Docs) -> (usize, usize, usize) {
    let (c, width) = (w.dim(0), w.dim(1));
    assert!((1..=MAX_W).contains(&width), "short_conv: W={width} (max {MAX_W})");
    assert_eq!(w.dtype(), DType::F32);
    let t = x.t.rows();
    assert!(x.col + c <= x.ld(), "short_conv: columns {}..{} of width {}", x.col, x.col + c, x.ld());
    assert!(docs.s > 0 && t.is_multiple_of(docs.s), "short_conv: T={t} not rows of s={}", docs.s);
    if let Some(b) = bias {
        assert_eq!((b.numel(), b.dtype()), (c, DType::F32));
    }
    if let Some(d) = docs.doc_start {
        assert_eq!((d.numel(), d.dtype()), (t, DType::I32));
    }
    (t, c, width)
}

/// `y = act(conv(x) + bias)` into `y` (`[B*S, C]`, BF16 or F32).
pub fn forward(
    gpu: &Gpu,
    x: Cols,
    w: &Tensor,
    bias: Option<&Tensor>,
    act: Act,
    docs: Docs,
    y: &Tensor,
) -> Result<()> {
    forward_path(gpu, x, w, bias, act, docs, y, Path::Auto)
}

/// [`forward`] on a chosen kernel path.
#[allow(clippy::too_many_arguments)]
pub fn forward_path(
    gpu: &Gpu,
    x: Cols,
    w: &Tensor,
    bias: Option<&Tensor>,
    act: Act,
    docs: Docs,
    y: &Tensor,
    path: Path,
) -> Result<()> {
    let (t, c, width) = check_shapes(&x, w, bias, &docs);
    assert_eq!(y.numel(), t * c);
    let v4 = path.v4(c, &[&x]);
    let (cpt, tile) = geometry(v4);
    let f = gpu.function(&MODULE, fwd_name(x.t.dtype(), y.dtype(), v4))?;
    gpu.launch(
        &f,
        (c.div_ceil(cpt * THREADS as usize) as u32, t.div_ceil(tile) as u32, 1),
        (THREADS, 1, 1),
        0,
        &Args::new()
            .raw_ptr(x.ptr())
            .i32(x.ld() as i32)
            .ptr(w)
            .ptr_opt(bias)
            .ptr_opt(docs.doc_start)
            .ptr(y)
            .i32(c as i32)
            .i32(width as i32)
            .i64(t as i64)
            .i32(docs.s as i32)
            .i32((act == Act::Silu) as i32),
    )
}

/// Rows of the `dw`/`db` partial buffer: about 8 blocks per SM.
fn partial_rows(gpu: &Gpu, t: usize, c: usize, v4: bool) -> usize {
    let (cpt, tile) = geometry(v4);
    let bx = c.div_ceil(cpt * THREADS as usize);
    let target = 8 * gpu.info().multiprocessors.max(1) as usize;
    target.div_ceil(bx).clamp(1, t.div_ceil(tile))
}

/// Backward: `dx` (a [`Cols`] view, BF16 or F32) is overwritten or, with `accumulate_dx`,
/// added to; `dw` (`[C, W]`) and `db` (`[C]`, when `bias` is used) likewise with `accumulate_w`.
#[allow(clippy::too_many_arguments)]
pub fn backward(
    gpu: &Gpu,
    dy: &Tensor,
    x: Cols,
    w: &Tensor,
    bias: Option<&Tensor>,
    act: Act,
    docs: Docs,
    dx: Cols,
    accumulate_dx: bool,
    dw: &Tensor,
    db: Option<&Tensor>,
    accumulate_w: bool,
) -> Result<()> {
    backward_path(gpu, dy, x, w, bias, act, docs, dx, accumulate_dx, dw, db, accumulate_w, Path::Auto)
}

/// [`backward`] on a chosen kernel path.
#[allow(clippy::too_many_arguments)]
pub fn backward_path(
    gpu: &Gpu,
    dy: &Tensor,
    x: Cols,
    w: &Tensor,
    bias: Option<&Tensor>,
    act: Act,
    docs: Docs,
    dx: Cols,
    accumulate_dx: bool,
    dw: &Tensor,
    db: Option<&Tensor>,
    accumulate_w: bool,
    path: Path,
) -> Result<()> {
    let (t, c, width) = check_shapes(&x, w, bias, &docs);
    assert_eq!(dy.numel(), t * c);
    assert_eq!(dx.t.rows(), t);
    assert!(dx.col + c <= dx.ld());
    assert_eq!((dw.numel(), dw.dtype()), (c * width, DType::F32));
    if let Some(db) = db {
        assert_eq!((db.numel(), db.dtype()), (c, DType::F32));
    }
    let v4 = path.v4(c, &[&x, &dx]);
    let rows = partial_rows(gpu, t, c, v4);
    let part = gpu.empty(&[rows, c, width + 1], DType::F32)?;
    let f = gpu.function(&MODULE, bwd_name(x.t.dtype(), dy.dtype(), dx.t.dtype(), v4))?;
    gpu.launch(
        &f,
        (c.div_ceil(geometry(v4).0 * THREADS as usize) as u32, rows as u32, 1),
        (THREADS, 1, 1),
        0,
        &Args::new()
            .ptr(dy)
            .raw_ptr(x.ptr())
            .i32(x.ld() as i32)
            .ptr(w)
            .ptr_opt(bias)
            .ptr_opt(docs.doc_start)
            .raw_ptr(dx.ptr())
            .i32(dx.ld() as i32)
            .i32(accumulate_dx as i32)
            .ptr(&part)
            .i32(c as i32)
            .i32(width as i32)
            .i64(t as i64)
            .i32(docs.s as i32)
            .i32((act == Act::Silu) as i32),
    )?;
    let f = gpu.function(&MODULE, "short_conv_wsum")?;
    gpu.launch(
        &f,
        ((c * (width + 1)).div_ceil(256) as u32, 1, 1),
        (256, 1, 1),
        0,
        &Args::new()
            .ptr(&part)
            .ptr(dw)
            .ptr_opt(db)
            .i32(rows as i32)
            .i32(c as i32)
            .i32(width as i32)
            .i32(accumulate_w as i32),
    )
}

// ---------------------------------------------------------------------------------------
// CPU reference (f64)

/// How many earlier tokens of its own document each token may read (its in-document
/// position), from a row length and optional `doc_start`.
pub fn doc_pos(s: usize, doc_start: Option<&[i32]>, t_total: usize) -> Vec<usize> {
    (0..t_total)
        .map(|t| t % s - doc_start.map_or(0, |d| d[t] as usize))
        .collect()
}

fn silu(z: f64) -> f64 {
    z / (1.0 + (-z).exp())
}

fn silu_grad(z: f64) -> f64 {
    let s = 1.0 / (1.0 + (-z).exp());
    s * (1.0 + z * (1.0 - s))
}

/// Pre-activations `z[t,c]` (f64), `x` is `[T, C]`.
fn cpu_z(x: &[f32], w: &[f32], bias: Option<&[f32]>, pos: &[usize], c: usize, width: usize) -> Vec<f64> {
    let t_total = pos.len();
    let mut z = vec![0f64; t_total * c];
    for t in 0..t_total {
        for ch in 0..c {
            let mut acc = bias.map_or(0.0, |b| b[ch] as f64);
            for m in 0..width.min(pos[t] + 1) {
                acc += w[ch * width + width - 1 - m] as f64 * x[(t - m) * c + ch] as f64;
            }
            z[t * c + ch] = acc;
        }
    }
    z
}

/// CPU forward: `y` `[T, C]`.
pub fn cpu_forward(x: &[f32], w: &[f32], bias: Option<&[f32]>, act: Act, pos: &[usize], c: usize, width: usize) -> Vec<f32> {
    cpu_z(x, w, bias, pos, c, width)
        .into_iter()
        .map(|z| if act == Act::Silu { silu(z) } else { z } as f32)
        .collect()
}

/// CPU backward: `(dx, dw, db)`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_backward(
    dy: &[f32],
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    act: Act,
    pos: &[usize],
    c: usize,
    width: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let t_total = pos.len();
    let z = cpu_z(x, w, bias, pos, c, width);
    let dz: Vec<f64> = z
        .iter()
        .zip(dy)
        .map(|(&z, &g)| if act == Act::Silu { g as f64 * silu_grad(z) } else { g as f64 })
        .collect();
    let mut dx = vec![0f64; t_total * c];
    let mut dw = vec![0f64; c * width];
    let mut db = vec![0f64; c];
    for t in 0..t_total {
        for ch in 0..c {
            let g = dz[t * c + ch];
            db[ch] += g;
            for m in 0..width.min(pos[t] + 1) {
                let k = width - 1 - m;
                dw[ch * width + k] += g * x[(t - m) * c + ch] as f64;
                dx[(t - m) * c + ch] += g * w[ch * width + k] as f64;
            }
        }
    }
    let f = |v: Vec<f64>| v.into_iter().map(|v| v as f32).collect::<Vec<_>>();
    (f(dx), f(dw), f(db))
}

// ---------------------------------------------------------------------------------------
// Checks

fn q(v: &[f32], d: DType) -> Vec<f32> {
    match d {
        DType::BF16 => v.iter().map(|&x| crate::gpu::round_bf16(x)).collect(),
        _ => v.to_vec(),
    }
}

/// Copies columns `[col, col+c)` of a `[t, ld]` matrix.
fn take_cols(m: &[f32], ld: usize, col: usize, c: usize) -> Vec<f32> {
    m.chunks_exact(ld).flat_map(|r| r[col..col + c].iter().copied()).collect()
}

struct Case {
    name: &'static str,
    c: usize,
    bias: bool,
    /// Input width and column offset (Nemotron reads a slice of in_proj's output).
    ld: usize,
    col: usize,
}

/// GPU results of one run: `(y, dx (the C columns), dw, db)`.
type Run = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

#[allow(clippy::too_many_arguments)]
fn run_gpu(
    gpu: &Gpu,
    xm: &[f32],
    ld: usize,
    col: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    dy: &[f32],
    layout: &DocLayout,
    y_dt: DType,
    dx_dt: DType,
    path: Path,
) -> Result<Run> {
    let width = MAX_W;
    let c = w.len() / width;
    let t = layout.b * layout.s;
    let gx = gpu.upload(xm, &[t, ld], DType::BF16)?;
    let gw = gpu.upload_f32(w, &[c, width])?;
    let gb = bias.map(|b| gpu.upload_f32(b, &[c])).transpose()?;
    let ds = gpu.upload_i32(&layout.doc_start, &[t])?;
    let docs = Docs { s: layout.s, doc_start: Some(&ds) };
    let gy = gpu.empty(&[t, c], y_dt)?;
    forward_path(gpu, Cols { t: &gx, col }, &gw, gb.as_ref(), Act::Silu, docs, &gy, path)?;
    let gdy = gpu.upload(dy, &[t, c], DType::BF16)?;
    let gdx = gpu.zeros(&[t, ld], dx_dt)?;
    let gdw = gpu.zeros(&[c, width], DType::F32)?;
    let gdb = gpu.zeros(&[c], DType::F32)?;
    backward_path(
        gpu,
        &gdy,
        Cols { t: &gx, col },
        &gw,
        gb.as_ref(),
        Act::Silu,
        docs,
        Cols { t: &gdx, col },
        false,
        &gdw,
        gb.as_ref().map(|_| &gdb),
        false,
        path,
    )?;
    Ok((
        gpu.to_vec_f32(&gy)?,
        take_cols(&gpu.to_vec_f32(&gdx)?, ld, col, c),
        gpu.to_vec_f32(&gdw)?,
        gpu.to_vec_f32(&gdb)?,
    ))
}

/// Inputs of a check: `(x [T, ld] (BF16 values), w, bias, dy [T, C] (BF16 values))`.
fn inputs(t: usize, ld: usize, c: usize, bias: bool, seed: u64) -> (Vec<f32>, Vec<f32>, Option<Vec<f32>>, Vec<f32>) {
    let xm = q(&rand_vec(t * ld, seed, 2.0), DType::BF16);
    // HF init scale: kaiming-uniform bound 1/sqrt(W) = 0.5.
    let w = rand_vec(c * MAX_W, seed + 1, 0.5);
    let b = bias.then(|| rand_vec(c, seed + 2, 0.5));
    let dy = q(&rand_vec(t * c, seed + 3, 1.0), DType::BF16);
    (xm, w, b, dy)
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut reports = Vec::new();
    let hosts = [
        Case { name: "qwen35", c: 6144, bias: false, ld: 6144, col: 0 },
        Case { name: "qwen4", c: 8192, bias: false, ld: 8192, col: 0 },
        Case { name: "nemotron", c: 10240, bias: true, ld: 18560, col: 8192 },
    ];
    // Two rows of 160: a 1-token first document, documents crossing tile edges (32), a
    // short last document, and a row that is one document.
    let layout = DocLayout::rows(&[1, 70, 86, 3, 160], 160);
    let t = layout.b * layout.s;
    let pos = doc_pos(layout.s, Some(&layout.doc_start), t);
    for (i, h) in hosts.iter().enumerate() {
        let (xm, w, b, dy) = inputs(t, h.ld, h.c, h.bias, 100 + i as u64);
        let x = take_cols(&xm, h.ld, h.col, h.c);
        let y_ref = cpu_forward(&x, &w, b.as_deref(), Act::Silu, &pos, h.c, MAX_W);
        let (dx_ref, dw_ref, db_ref) = cpu_backward(&dy, &x, &w, b.as_deref(), Act::Silu, &pos, h.c, MAX_W);
        for (y_dt, dx_dt, path) in [
            (DType::F32, DType::F32, Path::Auto),
            (DType::BF16, DType::BF16, Path::Auto),
            (DType::F32, DType::F32, Path::Scalar),
        ] {
            let (y, dx, dw, db) = run_gpu(gpu, &xm, h.ld, h.col, &w, b.as_deref(), &dy, &layout, y_dt, dx_dt, path)?;
            let mut r = CheckReport::new(format!(
                "{} C={} W=4 bias={} docs=[1,70,86,3|160] y={y_dt} dx={dx_dt} path={path:?}",
                h.name, h.c, h.bias
            ));
            // F32 outputs: FP32 sums of <= 4 products and __expf in SiLU (2 ulp) against
            // f64. BF16 outputs add one rounding (relative 2^-9; 4e-3 leaves headroom).
            let (rt_y, rt_dx) = (
                if y_dt == DType::BF16 { 4e-3 } else { 1e-5 },
                if dx_dt == DType::BF16 { 4e-3 } else { 1e-5 },
            );
            r.compare("y", &y, &y_ref, 1e-6, rt_y);
            r.compare("dx", &dx, &dx_ref, 1e-5, rt_dx);
            // dw/db: FP32 sums over 320 tokens (|terms| <= ~2) in a different order.
            r.compare("dw", &dw, &dw_ref, 2e-4, 1e-5);
            if h.bias {
                r.compare("db", &db, &db_ref, 2e-4, 1e-5);
            }
            reports.push(r);
        }
    }
    reports.extend(check_packed(gpu)?);
    Ok(reports)
}

/// C154 on the YAML packed layout (T = 8192, 21 documents): packed = each document alone,
/// and replacing the previous document leaves a document's outputs and dx unchanged.
fn check_packed(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let c = 256; // the convolution is per channel: the channel count does not change the doc logic
    let layout = DocLayout::single_row(&YAML_DOC_LENGTHS);
    let t = layout.s;
    let (x, w, b, dy) = inputs(t, c, c, true, 7);
    let b = b.as_deref();
    let (y, dx, dw, db) = run_gpu(gpu, &x, c, 0, &w, b, &dy, &layout, DType::F32, DType::F32, Path::Auto)?;
    let pos = doc_pos(t, Some(&layout.doc_start), t);
    let y_ref = cpu_forward(&x, &w, b, Act::Silu, &pos, c, MAX_W);
    let (dx_ref, dw_ref, db_ref) = cpu_backward(&dy, &x, &w, b, Act::Silu, &pos, c, MAX_W);
    let mut r = CheckReport::new("packed YAML T=8192 C=256 vs CPU");
    r.compare("y", &y, &y_ref, 1e-6, 1e-5);
    r.compare("dx", &dx, &dx_ref, 1e-5, 1e-5);
    r.compare("dw", &dw, &dw_ref, 2e-3, 1e-5);
    r.compare("db", &db, &db_ref, 2e-3, 1e-5);
    let mut reports = vec![r];

    // Each document alone (its own single-row layout): outputs and dx bitwise equal; dw/db
    // are sums over documents of the per-document sums (FP32, different order).
    let mut alone = CheckReport::new("packed YAML: each document alone = packed (y, dx bitwise; sum dw, db)");
    let (mut y_a, mut dx_a) = (Vec::with_capacity(t * c), Vec::with_capacity(t * c));
    let (mut dw_a, mut db_a) = (vec![0f32; w.len()], vec![0f32; c]);
    for (start, len) in layout.docs() {
        let one = DocLayout::single_row(&[len]);
        let sl = |v: &[f32]| v[start * c..(start + len) * c].to_vec();
        let (yd, dxd, dwd, dbd) = run_gpu(gpu, &sl(&x), c, 0, &w, b, &sl(&dy), &one, DType::F32, DType::F32, Path::Auto)?;
        y_a.extend(yd);
        dx_a.extend(dxd);
        dw_a.iter_mut().zip(&dwd).for_each(|(a, v)| *a += v);
        db_a.iter_mut().zip(&dbd).for_each(|(a, v)| *a += v);
    }
    alone.compare("y", &y, &y_a, 0.0, 0.0);
    alone.compare("dx", &dx, &dx_a, 0.0, 0.0);
    alone.compare("dw", &dw, &dw_a, 2e-3, 1e-5);
    alone.compare("db", &db, &db_a, 2e-3, 1e-5);
    reports.push(alone);

    // Replace every other document's tokens and output grads; the documents after each
    // replaced one must keep y and dx bit for bit.
    let mut x2 = x.clone();
    let mut dy2 = dy.clone();
    let replaced: Vec<bool> = (0..layout.lengths.len()).map(|d| d % 2 == 0).collect();
    for (d, (start, len)) in layout.docs().enumerate() {
        if replaced[d] {
            let xr = q(&rand_vec(len * c, 9000 + d as u64, 2.0), DType::BF16);
            let dyr = q(&rand_vec(len * c, 9500 + d as u64, 1.0), DType::BF16);
            x2[start * c..(start + len) * c].copy_from_slice(&xr);
            dy2[start * c..(start + len) * c].copy_from_slice(&dyr);
        }
    }
    let (y2, dx2, _, _) = run_gpu(gpu, &x2, c, 0, &w, b, &dy2, &layout, DType::F32, DType::F32, Path::Auto)?;
    let keep = |v: &[f32]| -> Vec<f32> {
        layout
            .docs()
            .enumerate()
            .filter(|(d, _)| !replaced[*d])
            .flat_map(|(_, (s0, l))| v[s0 * c..(s0 + l) * c].to_vec())
            .collect()
    };
    let mut rep = CheckReport::new("packed YAML: replace previous documents, later y/dx unchanged (bitwise)");
    rep.compare("y", &keep(&y2), &keep(&y), 0.0, 0.0);
    rep.compare("dx", &keep(&dx2), &keep(&dx), 0.0, 0.0);
    reports.push(rep);
    Ok(reports)
}

// ---------------------------------------------------------------------------------------
// Benchmarks

/// `--dims B=,S=,C=,bias=0|1,ld=,col=` (defaults: qwen4 base 4x2048, C = 8192). The packed
/// YAML document layout is used when `packed=1` (S = 8192, B = 1).
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let packed = args.get("packed", 0) == 1;
    let (b, s) = if packed { (1, 8192) } else { (args.get("B", 4), args.get("S", 2048)) };
    let c = args.get("C", 8192);
    let ld = args.get("ld", c);
    let col = args.get("col", 0);
    let bias = args.get("bias", 0) == 1;
    let t = b * s;
    let layout = if packed { DocLayout::single_row(&YAML_DOC_LENGTHS) } else { DocLayout::unpacked(b, s) };
    let dt = args.dtype;
    let x = gpu.upload(&rand_vec(t * ld, 1, 1.0), &[t, ld], dt)?;
    let w = gpu.upload_f32(&rand_vec(c * MAX_W, 2, 0.5), &[c, MAX_W])?;
    let gb = bias.then(|| gpu.upload_f32(&rand_vec(c, 3, 0.5), &[c])).transpose()?;
    let ds = gpu.upload_i32(&layout.doc_start, &[t])?;
    let docs = Docs { s, doc_start: Some(&ds) };
    let y = gpu.empty(&[t, c], dt)?;
    let dy = gpu.upload(&rand_vec(t * c, 4, 1.0), &[t, c], dt)?;
    let dx = gpu.empty(&[t, ld], dt)?;
    let dw = gpu.empty(&[c, MAX_W], DType::F32)?;
    let db = gpu.empty(&[c], DType::F32)?;
    let xc = Cols { t: &x, col };
    let shape = format!("B={b} S={s} C={c} W=4 bias={bias} ld={ld} {dt}{}", if packed { " packed" } else { "" });
    let fwd = time_iters(gpu, args.warmup, args.iters, || forward(gpu, xc, &w, gb.as_ref(), Act::Silu, docs, &y))?;
    let bwd = time_iters(gpu, args.warmup, args.iters, || {
        backward(gpu, &dy, xc, &w, gb.as_ref(), Act::Silu, docs, Cols { t: &dx, col }, false, &dw, gb.as_ref().map(|_| &db), false)
    })?;
    let n = (t * c) as f64;
    let e = dt.size() as f64;
    Ok(vec![
        BenchReport { name: "forward".into(), shape: shape.clone(), samples_ms: fwd, flops: n * 2.0 * MAX_W as f64, bytes: n * 2.0 * e },
        BenchReport { name: "backward".into(), shape, samples_ms: bwd, flops: n * 6.0 * MAX_W as f64, bytes: n * 3.0 * e },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_backward_matches_finite_differences() {
        let (c, width) = (3, 4);
        let layout = DocLayout::rows(&[2, 5, 1, 4], 6);
        let t = layout.b * layout.s;
        let pos = doc_pos(layout.s, Some(&layout.doc_start), t);
        let x = rand_vec(t * c, 1, 1.0);
        let w = rand_vec(c * width, 2, 0.5);
        let b = rand_vec(c, 3, 0.5);
        let dy = rand_vec(t * c, 4, 1.0);
        let (dx, dw, db) = cpu_backward(&dy, &x, &w, Some(&b), Act::Silu, &pos, c, width);
        let loss = |x: &[f32], w: &[f32], b: &[f32]| -> f64 {
            let y = cpu_forward(x, w, Some(b), Act::Silu, &pos, c, width);
            y.iter().zip(&dy).map(|(a, g)| *a as f64 * *g as f64).sum()
        };
        let h = 1e-3f32;
        let fd = |f: &dyn Fn(f32) -> f64| (f(h) - f(-h)) / (2.0 * h as f64);
        for i in 0..x.len() {
            let g = fd(&|e| {
                let mut x2 = x.clone();
                x2[i] += e;
                loss(&x2, &w, &b)
            });
            assert!((g - dx[i] as f64).abs() < 1e-2, "dx[{i}] {g} vs {}", dx[i]);
        }
        for i in 0..w.len() {
            let g = fd(&|e| {
                let mut w2 = w.clone();
                w2[i] += e;
                loss(&x, &w2, &b)
            });
            assert!((g - dw[i] as f64).abs() < 1e-2, "dw[{i}] {g} vs {}", dw[i]);
        }
        for i in 0..c {
            let g = fd(&|e| {
                let mut b2 = b.clone();
                b2[i] += e;
                loss(&x, &w, &b2)
            });
            assert!((g - db[i] as f64).abs() < 1e-2, "db[{i}] {g} vs {}", db[i]);
        }
    }

    #[test]
    fn doc_pos_resets_at_documents_and_rows() {
        let l = DocLayout::rows(&[3, 4, 1], 4);
        assert_eq!(doc_pos(4, Some(&l.doc_start), 8), vec![0, 1, 2, 0, 0, 1, 2, 0]);
        assert_eq!(doc_pos(4, None, 8), vec![0, 1, 2, 3, 0, 1, 2, 3]);
    }
}

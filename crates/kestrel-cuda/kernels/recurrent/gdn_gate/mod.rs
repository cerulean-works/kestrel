//! `recurrent/gdn_gate`: the Gated DeltaNet gates of Qwen3.5 / Qwen4 (HF
//! `Qwen3_5GatedDeltaNet.forward`): `beta = sigmoid(b)`, `g = -exp(A_log) * softplus(a + dt_bias)`,
//! the inputs of `recurrent/gdn`.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `a` (`in_proj_a` output): columns `[col, col+Hv)` of a `[T, ld]` matrix ([`Cols`]) | `[T, Hv]` | BF16 or F32 |
//! | in | `b` (`in_proj_b` output): [`Cols`] view | `[T, Hv]` | same as `a` |
//! | in | `A_log`, `dt_bias` (parameters) | `[Hv]` | F32 |
//! | out | `g` (log decay) | `[T, Hv]` dense | F32 |
//! | out | `beta` (BF16 inputs: values rounded to BF16, as HF's BF16 `b.sigmoid()`) | `[T, Hv]` dense | F32 |
//! | saved | none: backward recomputes from `a`, `b` | | |
//!
//! Backward reads `dg`, `dbeta` (`[T, Hv]` F32, dense) and overwrites `da`, `db` ([`Cols`] views,
//! same dtype as `a`), and **accumulates** `d_A_log`, `d_dt_bias` (`[Hv]` F32). The parameter
//! gradients are reduced in a fixed order (per-block partials over a fixed row partition, then a
//! fixed-order column sum): bitwise deterministic, no atomics.
//!
//! Mixed precision as `torch.autocast(bfloat16)` over FP32 parameters: `a`, `b` are BF16 linear
//! outputs; `beta = bf16(sigmoid(b))`; `g` is FP32 math on `a.float() + dt_bias` (torch softplus,
//! threshold 20). Backward mirrors autograd: `db = bf16(bf16(dbeta) * (1 - beta) * beta)`,
//! `du = dg * (-exp(A_log)) * sigmoid(u)` (identity for `u > 20`), `da = bf16(du)`,
//! `d_dt_bias += Σ_t du`, `d_A_log += (-Σ_t dg * softplus(u)) * exp(A_log)`. F32 inputs: no rounding.
//!
//! Layout: any `ld` and column offset (scalar accesses); `Hv <= 256`. Qwen3.5's fused
//! `in_proj_qkv | in_proj_z | in_proj_b | in_proj_a` output `[T, 6144+2048+16+16]` gives
//! `b = Cols { col: 8192 }`, `a = Cols { col: 8208 }` (ld 8224); `da`/`db` can point into the
//! same columns of the fused gradient buffer, leaving the other columns untouched.

#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
mod golden;

pub use crate::ops::conv::short_conv::Cols;

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor, round_bf16};
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "gdn_gate.cu",
    source: include_str!("gdn_gate.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "GDN gates: beta = sigmoid(b), g = -exp(A_log)*softplus(a+dt_bias); a,b BF16|F32 column views of [T,ld], A_log,dt_bias F32 [Hv] -> g,beta F32 [T,Hv]; bwd da,db (views) + d_A_log,d_dt_bias (+=, deterministic); no saved state",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

fn ld(c: &Cols) -> usize {
    c.t.dim(-1)
}
fn ptr(c: &Cols) -> u64 {
    c.t.ptr() + (c.col * c.t.dtype().size()) as u64
}

fn validate(c: &Cols, t: usize, hv: usize, dt: DType, what: &str) {
    assert_eq!(c.t.dtype(), dt, "gdn_gate: {what} dtype");
    assert!(c.col + hv <= ld(c), "gdn_gate: {what} columns {}..{} of width {}", c.col, c.col + hv, ld(c));
    assert_eq!(c.t.rows(), t, "gdn_gate: {what} has {} rows, want T={t}", c.t.rows());
}

fn check_args(a: &Cols, b: &Cols, hv: usize, a_log: &Tensor, dt_bias: &Tensor, f32s: &[(&Tensor, &str)]) -> (usize, DType) {
    let dt = a.t.dtype();
    assert!(matches!(dt, DType::BF16 | DType::F32), "gdn_gate: dtype {dt}");
    assert!((1..=256).contains(&hv), "gdn_gate: Hv={hv}");
    let t = a.t.rows();
    validate(a, t, hv, dt, "a");
    validate(b, t, hv, dt, "b");
    for (p, w) in [(a_log, "A_log"), (dt_bias, "dt_bias")] {
        assert_eq!((p.numel(), p.dtype()), (hv, DType::F32), "gdn_gate: {w} must be F32 [Hv]");
    }
    for (x, w) in f32s {
        assert_eq!((x.numel(), x.dtype()), (t * hv, DType::F32), "gdn_gate: {w} must be F32 [T, Hv]");
    }
    (t, dt)
}

/// `g`, `beta` (`[T, Hv]` F32) from the `a`, `b` column views.
#[allow(clippy::too_many_arguments)]
pub fn forward(gpu: &Gpu, a: Cols, b: Cols, hv: usize, a_log: &Tensor, dt_bias: &Tensor, g: &Tensor, beta: &Tensor) -> Result<()> {
    let (t, dt) = check_args(&a, &b, hv, a_log, dt_bias, &[(g, "g"), (beta, "beta")]);
    let f = gpu.function(&MODULE, if dt == DType::BF16 { "gdn_gate_fwd_bf16" } else { "gdn_gate_fwd_f32" })?;
    let cap = gpu.info().multiprocessors.max(1) as usize * 8;
    gpu.launch(
        &f,
        ((t * hv).div_ceil(256).clamp(1, cap) as u32, 1, 1),
        (256, 1, 1),
        0,
        &Args::new()
            .raw_ptr(ptr(&a))
            .i64(ld(&a) as i64)
            .raw_ptr(ptr(&b))
            .i64(ld(&b) as i64)
            .ptr(a_log)
            .ptr(dt_bias)
            .ptr(g)
            .ptr(beta)
            .i64(t as i64)
            .i32(hv as i32),
    )
}

/// Rows per block of the backward: 4 rows per thread (depends on `Hv` only, so the reduction
/// order, and the result, are fixed for a given shape).
fn rows_per_block(hv: usize) -> usize {
    (256 / hv) * 4
}

/// Backward: overwrites `da`, `db` (views like `a`, `b`); `d_a_log`, `d_dt_bias` (+=).
#[allow(clippy::too_many_arguments)]
pub fn backward(
    gpu: &Gpu,
    a: Cols,
    b: Cols,
    hv: usize,
    a_log: &Tensor,
    dt_bias: &Tensor,
    dg: &Tensor,
    dbeta: &Tensor,
    da: Cols,
    db: Cols,
    d_a_log: &Tensor,
    d_dt_bias: &Tensor,
) -> Result<()> {
    let (t, dt) = check_args(&a, &b, hv, a_log, dt_bias, &[(dg, "dg"), (dbeta, "dbeta")]);
    validate(&da, t, hv, dt, "da");
    validate(&db, t, hv, dt, "db");
    for (p, w) in [(d_a_log, "d_A_log"), (d_dt_bias, "d_dt_bias")] {
        assert_eq!((p.numel(), p.dtype()), (hv, DType::F32), "gdn_gate: {w} must be F32 [Hv]");
    }
    let rpb = rows_per_block(hv);
    let blocks = t.div_ceil(rpb);
    let partial = gpu.empty(&[blocks, 2 * hv], DType::F32)?;
    let f = gpu.function(&MODULE, if dt == DType::BF16 { "gdn_gate_bwd_bf16" } else { "gdn_gate_bwd_f32" })?;
    gpu.launch(
        &f,
        (blocks as u32, 1, 1),
        (256, 1, 1),
        0,
        &Args::new()
            .raw_ptr(ptr(&a))
            .i64(ld(&a) as i64)
            .raw_ptr(ptr(&b))
            .i64(ld(&b) as i64)
            .ptr(a_log)
            .ptr(dt_bias)
            .ptr(dg)
            .ptr(dbeta)
            .raw_ptr(ptr(&da))
            .i64(ld(&da) as i64)
            .raw_ptr(ptr(&db))
            .i64(ld(&db) as i64)
            .ptr(&partial)
            .i64(t as i64)
            .i32(hv as i32)
            .i32(rpb as i32),
    )?;
    let r = gpu.function(&MODULE, "gdn_gate_reduce")?;
    gpu.launch(
        &r,
        ((2 * hv).div_ceil(32) as u32, 1, 1),
        (32, 8, 1),
        0,
        &Args::new().ptr(&partial).i32(blocks as i32).i32(hv as i32).ptr(a_log).ptr(d_a_log).ptr(d_dt_bias),
    )
}

// ------------------------------------------------------------------------------ checks

fn softplus(u: f64) -> f64 {
    if u > 20.0 { u } else { u.exp().ln_1p() }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Reference outputs: `(g, beta, da, db, d_a_log, d_dt_bias, abs-sum bounds of the two sums)`.
struct Ref {
    g: Vec<f32>,
    beta: Vec<f32>,
    da: Vec<f32>,
    db: Vec<f32>,
    d_a_log: Vec<f32>,
    d_dt_bias: Vec<f32>,
    /// `max_h Σ_t |term|` of the two reductions (error scale of an FP32 sum).
    sum_scale: f64,
}

/// CPU f64 reference of the HF math. `beta_dev`: for BF16, the device's `beta` (= the BF16
/// sigmoid output that autograd saves), checked separately to one BF16 ulp, so an f64-vs-f32
/// difference never flips a rounding of `y` (which would move `1 - y` by a whole ulp).
#[allow(clippy::too_many_arguments)]
fn reference(
    a: &[f32],
    b: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    dg: &[f32],
    dbeta: &[f32],
    hv: usize,
    bf16: bool,
    beta_dev: Option<&[f32]>,
) -> Ref {
    let n = a.len();
    let q = |v: f64| if bf16 { round_bf16(v as f32) } else { v as f32 };
    let mut r = Ref {
        g: vec![0.0; n],
        beta: vec![0.0; n],
        da: vec![0.0; n],
        db: vec![0.0; n],
        d_a_log: vec![0.0; hv],
        d_dt_bias: vec![0.0; hv],
        sum_scale: 0.0,
    };
    let (mut s_sp, mut s_du, mut abs_sp, mut abs_du) = (vec![0f64; hv], vec![0f64; hv], vec![0f64; hv], vec![0f64; hv]);
    for i in 0..n {
        let h = i % hv;
        let e = (a_log[h] as f64).exp();
        let u = (a[i] + dt_bias[h]) as f64; // FP32 add (a.float() + dt_bias), then FP32 math
        let sp = softplus(u);
        r.g[i] = (-e * sp) as f32;
        let y = match beta_dev {
            Some(bd) => bd[i] as f64,
            None => q(sigmoid(b[i] as f64)) as f64,
        };
        r.beta[i] = q(sigmoid(b[i] as f64));
        let gb = q(dbeta[i] as f64) as f64;
        r.db[i] = q(gb * (1.0 - y) * y);
        let dsp = dg[i] as f64 * -e;
        let du = if u > 20.0 { dsp } else { dsp * sigmoid(u) };
        r.da[i] = q(du);
        s_sp[h] += dg[i] as f64 * sp;
        s_du[h] += du;
        abs_sp[h] += (dg[i] as f64 * sp).abs();
        abs_du[h] += du.abs();
    }
    for h in 0..hv {
        r.d_a_log[h] = (-s_sp[h] * (a_log[h] as f64).exp()) as f32;
        r.d_dt_bias[h] = s_du[h] as f32;
        r.sum_scale = r.sum_scale.max(abs_sp[h] * (a_log[h] as f64).exp()).max(abs_du[h]);
    }
    r
}

/// A `[T, ld]` matrix with `vals` (`[T, Hv]`) in columns `col..col+Hv`, `fill` elsewhere.
fn embed(vals: &[f32], t: usize, hv: usize, ld: usize, col: usize, base: &mut [f32]) {
    for r in 0..t {
        base[r * ld + col..r * ld + col + hv].copy_from_slice(&vals[r * hv..(r + 1) * hv]);
    }
}
fn extract(m: &[f32], t: usize, hv: usize, ld: usize, col: usize) -> Vec<f32> {
    (0..t).flat_map(|r| m[r * ld + col..r * ld + col + hv].to_vec()).collect()
}

/// One layout: `a` at `col_a`, `b` at `col_b` of one `[T, ld]` matrix (the fused projection
/// output), gradients into the same columns of a `[T, ld]` gradient buffer.
struct Case {
    dt: DType,
    t: usize,
    hv: usize,
    ld: usize,
    col_a: usize,
    col_b: usize,
}

fn quant(v: Vec<f32>, dt: DType) -> Vec<f32> {
    if dt == DType::BF16 { v.into_iter().map(round_bf16).collect() } else { v }
}

fn run_case(gpu: &Gpu, c: &Case, seed: u64) -> Result<CheckReport> {
    let (t, hv, ld, dt) = (c.t, c.hv, c.ld, c.dt);
    let n = t * hv;
    // a + dt_bias spans the softplus threshold (|a| up to 24).
    let mut a = rand_vec(n, seed, 6.0);
    for (i, v) in a.iter_mut().enumerate() {
        if i % 7 == 3 {
            *v *= 4.0;
        }
    }
    let a = quant(a, dt);
    let b = quant(rand_vec(n, seed + 1, 8.0), dt);
    let a_log = rand_vec(hv, seed + 2, 1.5);
    let dt_bias = rand_vec(hv, seed + 3, 1.0);
    let dg = rand_vec(n, seed + 4, 1.0);
    let dbeta = rand_vec(n, seed + 5, 1.0);
    let other = quant(rand_vec(t * ld, seed + 6, 5.0), dt);
    let mut m = other.clone();
    embed(&a, t, hv, ld, c.col_a, &mut m);
    embed(&b, t, hv, ld, c.col_b, &mut m);
    let gm = gpu.upload(&m, &[t, ld], dt)?;
    let (ga_log, gdt_bias) = (gpu.upload_f32(&a_log, &[hv])?, gpu.upload_f32(&dt_bias, &[hv])?);
    let (gg, gbeta) = (gpu.empty(&[t, hv], DType::F32)?, gpu.empty(&[t, hv], DType::F32)?);
    let (ca, cb) = (Cols { t: &gm, col: c.col_a }, Cols { t: &gm, col: c.col_b });
    forward(gpu, ca, cb, hv, &ga_log, &gdt_bias, &gg, &gbeta)?;
    let beta_dev = gpu.to_vec_f32(&gbeta)?;
    let bf = dt == DType::BF16;
    let rf = reference(&a, &b, &a_log, &dt_bias, &dg, &dbeta, hv, bf, bf.then_some(&beta_dev[..]));
    // Gradient buffer: the other columns hold a sentinel that must survive.
    let sentinel = quant(rand_vec(t * ld, seed + 7, 3.0), dt);
    let mut dm0 = sentinel.clone();
    embed(&vec![1e30; n], t, hv, ld, c.col_a, &mut dm0);
    embed(&vec![1e30; n], t, hv, ld, c.col_b, &mut dm0);
    let gdm = gpu.upload(&dm0, &[t, ld], dt)?;
    let (gdg, gdbeta) = (gpu.upload_f32(&dg, &[t, hv])?, gpu.upload_f32(&dbeta, &[t, hv])?);
    let base_al = rand_vec(hv, seed + 8, 0.5);
    let base_dt = rand_vec(hv, seed + 9, 0.5);
    let (gdal, gddt) = (gpu.upload_f32(&base_al, &[hv])?, gpu.upload_f32(&base_dt, &[hv])?);
    let (cda, cdb) = (Cols { t: &gdm, col: c.col_a }, Cols { t: &gdm, col: c.col_b });
    backward(gpu, ca, cb, hv, &ga_log, &gdt_bias, &gdg, &gdbeta, cda, cdb, &gdal, &gddt)?;
    let dm = gpu.to_vec_f32(&gdm)?;
    let mut r = CheckReport::new(format!("{dt} T={t} Hv={hv} ld={ld} a@{} b@{}", c.col_a, c.col_b));
    r.compare("g (FP32 math)", &gpu.to_vec_f32(&gg)?, &rf.g, 1e-6, 4e-6);
    let (atol, rtol) = if bf { (1e-30, 8e-3) } else { (1e-7, 4e-6) };
    r.compare("beta", &beta_dev, &rf.beta, atol, rtol);
    r.compare("da", &extract(&dm, t, hv, ld, c.col_a), &rf.da, if bf { 1e-30 } else { 1e-7 }, if bf { 8e-3 } else { 1e-5 });
    r.compare("db", &extract(&dm, t, hv, ld, c.col_b), &rf.db, atol, if bf { 8e-3 } else { 1e-5 });
    let mut dm_other = dm.clone();
    embed(&vec![0.0; n], t, hv, ld, c.col_a, &mut dm_other);
    embed(&vec![0.0; n], t, hv, ld, c.col_b, &mut dm_other);
    let mut want_other = sentinel;
    embed(&vec![0.0; n], t, hv, ld, c.col_a, &mut want_other);
    embed(&vec![0.0; n], t, hv, ld, c.col_b, &mut want_other);
    r.compare("other gradient columns untouched", &dm_other, &want_other, 0.0, 0.0);
    r.compare("input matrix untouched", &gpu.to_vec_f32(&gm)?, &m, 0.0, 0.0);
    // FP32 sums of T terms: error ≲ T·2^-24·Σ|terms| worst case; 1e-6·Σ|terms| is ample.
    let sum_atol = 1e-6 * rf.sum_scale + 1e-6;
    let want_al: Vec<f32> = rf.d_a_log.iter().zip(&base_al).map(|(x, y)| x + y).collect();
    let want_dt: Vec<f32> = rf.d_dt_bias.iter().zip(&base_dt).map(|(x, y)| x + y).collect();
    r.compare("d_A_log (+=)", &gpu.to_vec_f32(&gdal)?, &want_al, sum_atol, 1e-5);
    r.compare("d_dt_bias (+=)", &gpu.to_vec_f32(&gddt)?, &want_dt, sum_atol, 1e-5);
    // Determinism: a second backward adds exactly the same values again.
    let first = (gpu.to_vec_f32(&gdal)?, gpu.to_vec_f32(&gddt)?);
    gpu.write_f32(&gdal, &vec![0.0; hv])?;
    gpu.write_f32(&gddt, &vec![0.0; hv])?;
    backward(gpu, ca, cb, hv, &ga_log, &gdt_bias, &gdg, &gdbeta, cda, cdb, &gdal, &gddt)?;
    gpu.sync()?;
    let again_al: Vec<f32> = gpu.to_vec_f32(&gdal)?.iter().zip(&base_al).map(|(x, y)| x + y).collect();
    let again_dt: Vec<f32> = gpu.to_vec_f32(&gddt)?.iter().zip(&base_dt).map(|(x, y)| x + y).collect();
    r.compare("rerun d_A_log", &again_al, &first.0, 1e-30, 1e-6);
    r.compare("rerun d_dt_bias", &again_dt, &first.1, 1e-30, 1e-6);
    Ok(r)
}

/// Perturbs `(matrix, A_log, dt_bias)` by a step.
type Perturb<'a> = dyn Fn(&mut Vec<f32>, &mut Vec<f32>, &mut Vec<f32>, f32) + 'a;

/// Central finite differences of `L = Σ wg ⊙ g + Σ wb ⊙ beta` (F32, device forward) against
/// the device backward, for elements of `a`, `b` and all of `A_log`, `dt_bias`.
fn finite_differences(gpu: &Gpu) -> Result<CheckReport> {
    let (t, hv, ld, col_a, col_b) = (6, 4, 11, 7, 1);
    let dt = DType::F32;
    let n = t * hv;
    let mut m = rand_vec(t * ld, 81, 3.0);
    let a_log = rand_vec(hv, 82, 1.0);
    let dt_bias = rand_vec(hv, 83, 1.0);
    let wg = rand_vec(n, 84, 1.0);
    let wb = rand_vec(n, 85, 1.0);
    m[col_a + 2] = 21.5; // softplus identity branch
    let loss = |m: &[f32], al: &[f32], db: &[f32]| -> Result<f64> {
        let gm = gpu.upload(m, &[t, ld], dt)?;
        let (gal, gdb) = (gpu.upload_f32(al, &[hv])?, gpu.upload_f32(db, &[hv])?);
        let (gg, gb) = (gpu.empty(&[t, hv], dt)?, gpu.empty(&[t, hv], dt)?);
        forward(gpu, Cols { t: &gm, col: col_a }, Cols { t: &gm, col: col_b }, hv, &gal, &gdb, &gg, &gb)?;
        let (g, b) = (gpu.to_vec_f32(&gg)?, gpu.to_vec_f32(&gb)?);
        Ok((0..n).map(|i| g[i] as f64 * wg[i] as f64 + b[i] as f64 * wb[i] as f64).sum())
    };
    let gm = gpu.upload(&m, &[t, ld], dt)?;
    let (gal, gdb) = (gpu.upload_f32(&a_log, &[hv])?, gpu.upload_f32(&dt_bias, &[hv])?);
    let (gwg, gwb) = (gpu.upload_f32(&wg, &[t, hv])?, gpu.upload_f32(&wb, &[t, hv])?);
    let gdm = gpu.zeros(&[t, ld], dt)?;
    let (gdal, gddb) = (gpu.zeros(&[hv], dt)?, gpu.zeros(&[hv], dt)?);
    backward(
        gpu,
        Cols { t: &gm, col: col_a },
        Cols { t: &gm, col: col_b },
        hv,
        &gal,
        &gdb,
        &gwg,
        &gwb,
        Cols { t: &gdm, col: col_a },
        Cols { t: &gdm, col: col_b },
        &gdal,
        &gddb,
    )?;
    let (dm, dal, ddb) = (gpu.to_vec_f32(&gdm)?, gpu.to_vec_f32(&gdal)?, gpu.to_vec_f32(&gddb)?);
    let h = 1e-2f32;
    let (mut got, mut want) = (Vec::new(), Vec::new());
    let fd = |mm: &Perturb<'_>| -> Result<f32> {
        let (mut m1, mut a1, mut d1) = (m.clone(), a_log.clone(), dt_bias.clone());
        let (mut m2, mut a2, mut d2) = (m.clone(), a_log.clone(), dt_bias.clone());
        mm(&mut m1, &mut a1, &mut d1, h);
        mm(&mut m2, &mut a2, &mut d2, -h);
        Ok(((loss(&m1, &a1, &d1)? - loss(&m2, &a2, &d2)?) / (2.0 * h as f64)) as f32)
    };
    for &(r, k) in &[(0usize, 0usize), (0, 2), (3, 1), (5, 3)] {
        for col in [col_a, col_b] {
            let idx = r * ld + col + k;
            want.push(fd(&|m, _, _, e| m[idx] += e)?);
            got.push(dm[idx]);
        }
    }
    for k in 0..hv {
        want.push(fd(&|_, al, _, e| al[k] += e)?);
        got.push(dal[k]);
        want.push(fd(&|_, _, db, e| db[k] += e)?);
        got.push(ddb[k]);
    }
    let mut r = CheckReport::new("F32 finite differences (a, b, A_log, dt_bias)".to_string());
    r.compare("grad vs central FD (h=1e-2)", &got, &want, 3e-3, 3e-3);
    Ok(r)
}

/// Against torch itself (`hf_values.py` → `golden.rs`: HF's two lines with autocast's dtypes,
/// autograd gradients; torch CPU). BF16 values may differ by one BF16 ulp (CPU vs CUDA libm).
fn hf_golden(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    use golden as h;
    let mut out = Vec::new();
    #[allow(clippy::type_complexity)]
    let sets: [(DType, &[f32], &[f32], [&[f32]; 6]); 2] = [
        (DType::BF16, h::BF16_A, h::BF16_B, [h::BF16_G, h::BF16_BETA, h::BF16_DA, h::BF16_DB, h::BF16_D_A_LOG, h::BF16_D_DT_BIAS]),
        (DType::F32, h::F32_A, h::F32_B, [h::F32_G, h::F32_BETA, h::F32_DA, h::F32_DB, h::F32_D_A_LOG, h::F32_D_DT_BIAS]),
    ];
    for (dt, a, b, want) in sets {
        let (t, hv) = (h::T, h::HV);
        let (ga, gb) = (gpu.upload(a, &[t, hv], dt)?, gpu.upload(b, &[t, hv], dt)?);
        let (gal, gdb) = (gpu.upload_f32(h::A_LOG, &[hv])?, gpu.upload_f32(h::DT_BIAS, &[hv])?);
        let (gg, gbeta) = (gpu.empty(&[t, hv], DType::F32)?, gpu.empty(&[t, hv], DType::F32)?);
        forward(gpu, Cols::all(&ga), Cols::all(&gb), hv, &gal, &gdb, &gg, &gbeta)?;
        let (gdg, gdbeta) = (gpu.upload_f32(h::DG, &[t, hv])?, gpu.upload_f32(h::DBETA, &[t, hv])?);
        let (gda, gdbb) = (gpu.empty(&[t, hv], dt)?, gpu.empty(&[t, hv], dt)?);
        let (gdal, gddt) = (gpu.zeros(&[hv], DType::F32)?, gpu.zeros(&[hv], DType::F32)?);
        backward(gpu, Cols::all(&ga), Cols::all(&gb), hv, &gal, &gdb, &gdg, &gdbeta, Cols::all(&gda), Cols::all(&gdbb), &gdal, &gddt)?;
        let rt = if dt == DType::BF16 { 8e-3 } else { 1e-5 };
        let mut r = CheckReport::new(format!("HF golden (torch autograd) {dt} T={t} Hv={hv}"));
        r.compare("g", &gpu.to_vec_f32(&gg)?, want[0], 1e-6, 1e-5);
        r.compare("beta", &gpu.to_vec_f32(&gbeta)?, want[1], 1e-7, rt);
        r.compare("da", &gpu.to_vec_f32(&gda)?, want[2], 1e-7, rt);
        r.compare("db", &gpu.to_vec_f32(&gdbb)?, want[3], 1e-7, rt);
        r.compare("d_A_log", &gpu.to_vec_f32(&gdal)?, want[4], 1e-5, 1e-5);
        r.compare("d_dt_bias", &gpu.to_vec_f32(&gddt)?, want[5], 1e-5, 1e-5);
        out.push(r);
    }
    Ok(out)
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    for (i, dt) in [DType::BF16, DType::F32].into_iter().enumerate() {
        let s = 700 + 20 * i as u64;
        let c = |t, hv, ld, col_a, col_b| Case { dt, t, hv, ld, col_a, col_b };
        // qwen35 fused in_proj layout [qkv 6144 | z 2048 | b 16 | a 16], T = 4 x 2048
        out.push(run_case(gpu, &c(8192, 16, 8224, 8208, 8192), s)?);
        out.push(run_case(gpu, &c(37, 16, 8224, 8208, 8192), s + 1)?);
        // b and a apart; a before b; small odd layouts; dense [T, Hv]
        out.push(run_case(gpu, &c(129, 16, 8224, 6144, 8208), s + 2)?);
        out.push(run_case(gpu, &c(5, 3, 11, 5, 1), s + 3)?);
        out.push(run_case(gpu, &c(1000, 32, 64, 0, 32), s + 4)?); // qwen4 Hv = 32
    }
    out.push(finite_differences(gpu)?);
    out.extend(hf_golden(gpu)?);
    Ok(out)
}

/// Default: qwen35 `T=8192, Hv=16` in the fused layout (ld 8224), `--dtype`.
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let (t, hv) = (args.get("T", 8192), args.get("HV", 16));
    let ld = args.get("LD", 8192 + 32);
    let (col_b, col_a) = (ld - 2 * hv, ld - hv);
    let dt = args.dtype;
    let m = gpu.upload(&rand_vec(t * ld, 1, 4.0), &[t, ld], dt)?;
    let dm = gpu.zeros(&[t, ld], dt)?;
    let al = gpu.upload_f32(&rand_vec(hv, 2, 1.0), &[hv])?;
    let db = gpu.upload_f32(&rand_vec(hv, 3, 1.0), &[hv])?;
    let (g, beta) = (gpu.empty(&[t, hv], DType::F32)?, gpu.empty(&[t, hv], DType::F32)?);
    let dg = gpu.upload_f32(&rand_vec(t * hv, 4, 1.0), &[t, hv])?;
    let dbeta = gpu.upload_f32(&rand_vec(t * hv, 5, 1.0), &[t, hv])?;
    let (dal, ddb) = (gpu.zeros(&[hv], DType::F32)?, gpu.zeros(&[hv], DType::F32)?);
    let (a, b) = (Cols { t: &m, col: col_a }, Cols { t: &m, col: col_b });
    let (da, dbv) = (Cols { t: &dm, col: col_a }, Cols { t: &dm, col: col_b });
    let shape = format!("T={t} Hv={hv} ld={ld} {dt}");
    let e = (t * hv) as f64;
    let es = dt.size() as f64;
    let fwd = time_iters(gpu, args.warmup, args.iters, || forward(gpu, a, b, hv, &al, &db, &g, &beta))?;
    let bwd = time_iters(gpu, args.warmup, args.iters, || {
        backward(gpu, a, b, hv, &al, &db, &dg, &dbeta, da, dbv, &dal, &ddb)
    })?;
    Ok(vec![
        BenchReport { name: "forward".into(), shape: shape.clone(), samples_ms: fwd, flops: 0.0, bytes: e * (2.0 * es + 8.0) },
        BenchReport { name: "backward (+ param reduce)".into(), shape, samples_ms: bwd, flops: 0.0, bytes: e * (4.0 * es + 8.0) },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The CPU reference (used by the GPU checks) agrees with torch autograd (`golden.rs`).
    #[test]
    fn reference_matches_torch() {
        use golden as h;
        for (bf, a, b, want) in [
            (true, h::BF16_A, h::BF16_B, [h::BF16_G, h::BF16_BETA, h::BF16_DA, h::BF16_DB, h::BF16_D_A_LOG, h::BF16_D_DT_BIAS]),
            (false, h::F32_A, h::F32_B, [h::F32_G, h::F32_BETA, h::F32_DA, h::F32_DB, h::F32_D_A_LOG, h::F32_D_DT_BIAS]),
        ] {
            let r = reference(a, b, h::A_LOG, h::DT_BIAS, h::DG, h::DBETA, h::HV, bf, None);
            let rt = if bf { 8e-3 } else { 1e-5 };
            for (got, want, tol, what) in [
                (&r.g, want[0], 1e-5, "g"),
                (&r.beta, want[1], rt, "beta"),
                (&r.da, want[2], rt, "da"),
                (&r.db, want[3], rt, "db"),
                (&r.d_a_log, want[4], 1e-5, "d_A_log"),
                (&r.d_dt_bias, want[5], 1e-5, "d_dt_bias"),
            ] {
                for (i, (g, w)) in got.iter().zip(want).enumerate() {
                    assert!((g - w).abs() as f64 <= 1e-6 + tol * w.abs() as f64, "{what}[{i}] bf16={bf}: {g} vs torch {w}");
                }
            }
        }
    }
}

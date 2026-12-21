//! `norm/gated_rmsnorm` (C147): Qwen3.5 / Qwen4 `Qwen3_5RMSNormGated`, the GDN output norm:
//! per value head (`D = 128`), RMSNorm with a plain weight `w` (ones init, not `1 + w`), then
//! times `silu(z)`.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `x`: GDN core output (dense) | `[T, H*128]` | BF16 or F32 |
//! | in | `z` (`in_proj_z` output): columns `[col, col + H*128)` of a `[T, ld]` matrix ([`Cols`]) | `[T, H*128]` | same as `x` |
//! | in | `w` | `[128]` | F32 |
//! | out | `y` (dense) | `[T, H*128]` | same as `x` |
//! | saved | `rstd` = `rsqrt(mean(x^2) + eps)` per (token, head) | `[T*H]` | F32 |
//!
//! Backward reads `dy` (dense, `x`'s dtype), `x`, `z`, `w`, `rstd`; overwrites `dx` (dense) and
//! `dz` (a [`Cols`] view, e.g. into the fused projection's gradient buffer), and **accumulates**
//! `dw` `[128]` F32, reduced in a fixed order (per-block partials over a fixed partition of the
//! T×H groups, then a fixed-order column sum): deterministic, no atomics.
//!
//! HF under `torch.autocast(bfloat16)` (x, z BF16, w an F32 parameter):
//! `xf = x.float(); r = rsqrt(mean(xf^2) + eps); y = ((w * bf16(xf * r)) * silu(z.float())).to(bf16)`
//! — `w * bf16(..)` promotes to F32, so only `xf * r` and the result are rounded. Backward,
//! following autograd's dtypes: `dp = dy.float()`, `q = w * nb`, `dq = dp * silu(z)`,
//! `dz = bf16(dp * q * silu'(z))`, `dw += Σ dq * nb`, `dn = bf16(dq * w)` (the gradient of the
//! BF16 tensor `nb`), `dx = bf16(dn * r - x * r^3 * Σ(dn * x) / D)` (computed as autograd does:
//! `2 x · (-0.5 Σ(dn·x) r^3) / D`). F32 inputs: the same math without rounding.
//!
//! Layout: `D = 128` fixed; `x`, `y`, `dy`, `dx` dense. The `z`/`dz` views need `ld` and `col`
//! multiples of 4 elements (8: 16-byte vector path, chosen automatically when every view allows).

#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
mod golden;

pub use crate::ops::conv::short_conv::Cols;

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor, round_bf16};
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "gated_rmsnorm.cu",
    source: include_str!("gated_rmsnorm.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "Qwen3.5 gated RMSNorm per 128-wide head: y = (w * norm(x)) * silu(z); x,y [T,H*128] BF16|F32 dense, z column view of [T,ld], w F32 [128]; saves rstd [T*H]; bwd dx, dz (view), dw (+=, deterministic)",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

/// Head (group) width.
pub const D: usize = 128;
const THREADS: u32 = 256;
/// Most blocks of either kernel (fixed, so the dw partition does not depend on the device).
const MAX_BLOCKS: usize = 1024;

fn ld(c: &Cols) -> usize {
    c.t.dim(-1)
}
fn ptr(c: &Cols) -> u64 {
    c.t.ptr() + (c.col * c.t.dtype().size()) as u64
}

/// Elements per lane: 8 when every view is 8-aligned, else 4.
fn vec_width(views: &[&Cols]) -> usize {
    let a8 = views.iter().all(|v| v.col.is_multiple_of(8) && ld(v).is_multiple_of(8) && v.t.ptr().is_multiple_of(16));
    if a8 { 8 } else { 4 }
}

fn validate_cols(c: &Cols, t: usize, heads: usize, dt: DType, what: &str) {
    assert_eq!(c.t.dtype(), dt, "gated_rmsnorm: {what} dtype");
    assert!(c.col + heads * D <= ld(c), "gated_rmsnorm: {what} columns {}..{} of width {}", c.col, c.col + heads * D, ld(c));
    assert_eq!(c.t.rows(), t, "gated_rmsnorm: {what} rows");
    assert!(c.col.is_multiple_of(4) && ld(c).is_multiple_of(4) && c.t.ptr().is_multiple_of(16), "gated_rmsnorm: {what} col/ld must be multiples of 4");
}

fn validate_dense(x: &Tensor, t: usize, heads: usize, dt: DType, what: &str) {
    assert_eq!((x.numel(), x.dtype()), (t * heads * D, dt), "gated_rmsnorm: {what} must be [T, H*128] {dt}");
    assert!(x.ptr().is_multiple_of(16), "gated_rmsnorm: {what} not 16-byte aligned");
}

fn blocks(groups: usize, v: usize) -> usize {
    let per_block = THREADS as usize / (D / v);
    groups.div_ceil(per_block).clamp(1, MAX_BLOCKS)
}

/// `y = (w * rmsnorm(x)) * silu(z)` per 128-wide head; saves `rstd` `[T*H]`.
#[allow(clippy::too_many_arguments)]
pub fn forward(gpu: &Gpu, t: usize, heads: usize, x: &Tensor, z: Cols, w: &Tensor, eps: f32, y: &Tensor, rstd: &Tensor) -> Result<()> {
    let dt = x.dtype();
    validate_dense(x, t, heads, dt, "x");
    validate_dense(y, t, heads, dt, "y");
    validate_cols(&z, t, heads, dt, "z");
    assert_eq!((w.numel(), w.dtype()), (D, DType::F32), "gated_rmsnorm: w must be F32 [128]");
    assert_eq!((rstd.numel(), rstd.dtype()), (t * heads, DType::F32), "gated_rmsnorm: rstd must be F32 [T*H]");
    let v = vec_width(&[&z]);
    let name = match (v, dt) {
        (8, DType::BF16) => "gated_rmsnorm_fwd_v8_bf16",
        (8, _) => "gated_rmsnorm_fwd_v8_f32",
        (_, DType::BF16) => "gated_rmsnorm_fwd_v4_bf16",
        _ => "gated_rmsnorm_fwd_v4_f32",
    };
    assert!(matches!(dt, DType::BF16 | DType::F32), "gated_rmsnorm: dtype {dt}");
    let f = gpu.function(&MODULE, name)?;
    let groups = t * heads;
    gpu.launch(
        &f,
        (blocks(groups, v) as u32, 1, 1),
        (THREADS, 1, 1),
        0,
        &Args::new()
            .ptr(x)
            .raw_ptr(ptr(&z))
            .i64(ld(&z) as i64)
            .ptr(w)
            .ptr(y)
            .ptr(rstd)
            .i64(groups as i64)
            .i32(heads as i32)
            .f32(eps),
    )
}

/// Backward: overwrites `dx` (dense) and `dz` (view); `dw` (+=).
#[allow(clippy::too_many_arguments)]
pub fn backward(
    gpu: &Gpu,
    t: usize,
    heads: usize,
    dy: &Tensor,
    x: &Tensor,
    z: Cols,
    w: &Tensor,
    rstd: &Tensor,
    dx: &Tensor,
    dz: Cols,
    dw: &Tensor,
) -> Result<()> {
    let dt = x.dtype();
    for (a, n) in [(dy, "dy"), (x, "x"), (dx, "dx")] {
        validate_dense(a, t, heads, dt, n);
    }
    validate_cols(&z, t, heads, dt, "z");
    validate_cols(&dz, t, heads, dt, "dz");
    assert_eq!((w.numel(), w.dtype()), (D, DType::F32), "gated_rmsnorm: w must be F32 [128]");
    assert_eq!((dw.numel(), dw.dtype()), (D, DType::F32), "gated_rmsnorm: dw must be F32 [128]");
    assert_eq!((rstd.numel(), rstd.dtype()), (t * heads, DType::F32), "gated_rmsnorm: rstd must be F32 [T*H]");
    let v = vec_width(&[&z, &dz]);
    let name = match (v, dt) {
        (8, DType::BF16) => "gated_rmsnorm_bwd_v8_bf16",
        (8, _) => "gated_rmsnorm_bwd_v8_f32",
        (_, DType::BF16) => "gated_rmsnorm_bwd_v4_bf16",
        _ => "gated_rmsnorm_bwd_v4_f32",
    };
    assert!(matches!(dt, DType::BF16 | DType::F32), "gated_rmsnorm: dtype {dt}");
    let groups = t * heads;
    let nb = blocks(groups, v);
    let partial = gpu.empty(&[nb, D], DType::F32)?;
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(
        &f,
        (nb as u32, 1, 1),
        (THREADS, 1, 1),
        0,
        &Args::new()
            .ptr(dy)
            .ptr(x)
            .raw_ptr(ptr(&z))
            .i64(ld(&z) as i64)
            .ptr(w)
            .ptr(rstd)
            .ptr(dx)
            .raw_ptr(ptr(&dz))
            .i64(ld(&dz) as i64)
            .ptr(&partial)
            .i64(groups as i64)
            .i32(heads as i32),
    )?;
    let cs = gpu.function(&MODULE, "gated_rmsnorm_colsum")?;
    gpu.launch(&cs, ((D / 32) as u32, 1, 1), (32, 16, 1), 0, &Args::new().ptr(&partial).ptr(dw).i32(nb as i32))
}

// ------------------------------------------------------------------------------ checks

fn quant(v: Vec<f32>, dt: DType) -> Vec<f32> {
    if dt == DType::BF16 { v.into_iter().map(round_bf16).collect() } else { v }
}

/// One BF16 ulp at `v`.
fn ulp_bf16(v: f32) -> f32 {
    let e = (v.abs().max(f32::MIN_POSITIVE).to_bits() >> 23) as i32 - 127;
    2f32.powi(e - 7)
}

/// True when an FP32 computation within ~1e-6 relative of `v` could round to another BF16.
fn ambiguous_bf16(v: f64) -> bool {
    round_bf16((v * (1.0 + 2e-6)) as f32) != round_bf16((v * (1.0 - 2e-6)) as f32)
}

struct Ref {
    y: Vec<f32>,
    rstd: Vec<f32>,
    dx: Vec<f32>,
    /// Allowed extra `dx` deviation: an ambiguous BF16 rounding of `dn` moves `dx` by `r·ulp`.
    dx_slack: Vec<f32>,
    dz: Vec<f32>,
    dw: Vec<f32>,
    dw_scale: f64,
}

/// CPU f64 reference with HF's dtypes. `rstd_dev`: the device's `rstd` for BF16, so that
/// `nb = bf16(x * r)` is computed from the same FP32 product (checked separately to 2e-6).
#[allow(clippy::too_many_arguments)]
fn reference(x: &[f32], z: &[f32], w: &[f32], dy: &[f32], eps: f32, bf16: bool, rstd_dev: Option<&[f32]>) -> Ref {
    let n = x.len();
    let groups = n / D;
    let q = |v: f64| if bf16 { round_bf16(v as f32) } else { v as f32 };
    let mut rf = Ref {
        y: vec![0.0; n],
        rstd: vec![0.0; groups],
        dx: vec![0.0; n],
        dx_slack: vec![0.0; n],
        dz: vec![0.0; n],
        dw: vec![0.0; D],
        dw_scale: 0.0,
    };
    let mut dw = vec![0f64; D];
    let mut dw_abs = vec![0f64; D];
    for gi in 0..groups {
        let xs = &x[gi * D..(gi + 1) * D];
        let ss: f64 = xs.iter().map(|&v| v as f64 * v as f64).sum();
        let r64 = 1.0 / (ss / D as f64 + eps as f64).sqrt();
        rf.rstd[gi] = r64 as f32;
        let r32 = rstd_dev.map_or(r64 as f32, |h| h[gi]);
        let r = if bf16 { r32 as f64 } else { r64 };
        let mut dn = [0f64; D];
        let mut dot = 0f64;
        for j in 0..D {
            let i = gi * D + j;
            let xf = x[i] as f64;
            let nb = if bf16 { round_bf16(x[i] * r32) as f64 } else { xf * r };
            let zf = z[i] as f64;
            let sig = 1.0 / (1.0 + (-zf).exp());
            let s = zf * sig;
            let qv = w[j] as f64 * nb;
            rf.y[i] = q(qv * s);
            let dp = dy[i] as f64;
            let dq = dp * s;
            rf.dz[i] = q(dp * qv * sig * (1.0 + zf * (1.0 - sig)));
            dw[j] += dq * nb;
            dw_abs[j] += (dq * nb).abs();
            let dnr = dq * w[j] as f64;
            dn[j] = q(dnr) as f64;
            if bf16 && ambiguous_bf16(dnr) {
                rf.dx_slack[i] = 1.01 * (r as f32) * ulp_bf16(dnr as f32);
            }
            dot += dn[j] * xf;
        }
        let c = -0.5 * dot * r * r * r / D as f64;
        for (j, dnj) in dn.iter().enumerate() {
            let i = gi * D + j;
            rf.dx[i] = q(dnj * r + 2.0 * x[i] as f64 * c);
        }
    }
    for j in 0..D {
        rf.dw[j] = dw[j] as f32;
        rf.dw_scale = rf.dw_scale.max(dw_abs[j]);
    }
    rf
}

/// `got` with each deviation from `want` reduced by `slack` (for [`CheckReport::compare`]).
fn minus_slack(got: &[f32], want: &[f32], slack: &[f32]) -> Vec<f32> {
    got.iter()
        .zip(want)
        .zip(slack)
        .map(|((&g, &w), &s)| {
            let d = g - w;
            if !d.is_finite() || d.abs() > s { g - d.signum() * s } else { w }
        })
        .collect()
}

fn embed(vals: &[f32], t: usize, width: usize, ld: usize, col: usize, base: &mut [f32]) {
    for r in 0..t {
        base[r * ld + col..r * ld + col + width].copy_from_slice(&vals[r * width..(r + 1) * width]);
    }
}
fn extract(m: &[f32], t: usize, width: usize, ld: usize, col: usize) -> Vec<f32> {
    (0..t).flat_map(|r| m[r * ld + col..r * ld + col + width].to_vec()).collect()
}

struct Case {
    dt: DType,
    t: usize,
    heads: usize,
    /// `z` at column `col` of a `[T, ld]` matrix (`ld = heads*128, col = 0`: dense).
    ld: usize,
    col: usize,
    /// `dz` at column `dcol` of a `[T, dld]` matrix.
    dld: usize,
    dcol: usize,
}

fn run_case(gpu: &Gpu, c: &Case, seed: u64) -> Result<CheckReport> {
    let (t, heads, dt) = (c.t, c.heads, c.dt);
    let wd = heads * D;
    let n = t * wd;
    let eps = 1e-6f32;
    let bf = dt == DType::BF16;
    // Per-group scales from 0.02 to 4 so rstd covers a range.
    let mut x = rand_vec(n, seed, 1.0);
    for (gi, chunk) in x.chunks_mut(D).enumerate() {
        let s = [0.02f32, 0.5, 1.0, 4.0][gi % 4];
        chunk.iter_mut().for_each(|v| *v *= s);
    }
    let x = quant(x, dt);
    let z = quant(rand_vec(n, seed + 1, 6.0), dt);
    let w: Vec<f32> = rand_vec(D, seed + 2, 0.5).iter().map(|v| 1.0 + v).collect();
    let dy = quant(rand_vec(n, seed + 3, 1.0), dt);
    let mut zm = quant(rand_vec(t * c.ld, seed + 4, 2.0), dt);
    embed(&z, t, wd, c.ld, c.col, &mut zm);
    let gx = gpu.upload(&x, &[t, wd], dt)?;
    let gzm = gpu.upload(&zm, &[t, c.ld], dt)?;
    let gw = gpu.upload_f32(&w, &[D])?;
    let gy = gpu.empty(&[t, wd], dt)?;
    let grstd = gpu.empty(&[t * heads], DType::F32)?;
    let zc = Cols { t: &gzm, col: c.col };
    forward(gpu, t, heads, &gx, zc, &gw, eps, &gy, &grstd)?;
    let rstd_dev = gpu.to_vec_f32(&grstd)?;
    let rf = reference(&x, &z, &w, &dy, eps, bf, bf.then_some(&rstd_dev[..]));
    // dz buffer: sentinel outside the view must survive.
    let sentinel = quant(rand_vec(t * c.dld, seed + 5, 3.0), dt);
    let mut dzm0 = sentinel.clone();
    embed(&vec![1e30; n], t, wd, c.dld, c.dcol, &mut dzm0);
    let gdzm = gpu.upload(&dzm0, &[t, c.dld], dt)?;
    let gdy = gpu.upload(&dy, &[t, wd], dt)?;
    let gdx = gpu.upload(&vec![1e30; n], &[t, wd], dt)?;
    let base = rand_vec(D, seed + 6, 0.5);
    let gdw = gpu.upload_f32(&base, &[D])?;
    let dzc = Cols { t: &gdzm, col: c.dcol };
    backward(gpu, t, heads, &gdy, &gx, zc, &gw, &grstd, &gdx, dzc, &gdw)?;
    let v = vec_width(&[&zc, &dzc]);
    let mut r = CheckReport::new(format!("{dt} T={t} H={heads} z@{}/{} dz@{}/{} v{v}", c.col, c.ld, c.dcol, c.dld));
    let (atol, rtol) = if bf { (1e-30, 8e-3) } else { (1e-6, 1e-5) };
    r.compare("rstd", &rstd_dev, &rf.rstd, 0.0, 2e-6);
    r.compare("y", &gpu.to_vec_f32(&gy)?, &rf.y, atol, rtol);
    let dzm = gpu.to_vec_f32(&gdzm)?;
    r.compare("dz", &extract(&dzm, t, wd, c.dld, c.dcol), &rf.dz, if bf { 1e-30 } else { 2e-6 }, if bf { 8e-3 } else { 2e-5 });
    let mut other = dzm.clone();
    embed(&vec![0.0; n], t, wd, c.dld, c.dcol, &mut other);
    let mut want_other = sentinel;
    embed(&vec![0.0; n], t, wd, c.dld, c.dcol, &mut want_other);
    r.compare("dz buffer outside the view untouched", &other, &want_other, 0.0, 0.0);
    let dx = gpu.to_vec_f32(&gdx)?;
    let ambiguous = rf.dx_slack.iter().filter(|&&s| s > 0.0).count();
    // F32: dx = r·(dn - n·mean(dn·n)) cancels; FP32 error scales with max |dx|.
    let dx_max = rf.dx.iter().fold(0f64, |m, v| m.max(v.abs() as f64));
    let (ax, rx) = if bf { (5e-5, 8e-3) } else { (2e-5 + 2e-6 * dx_max, 1e-4) };
    r.compare(&format!("dx ({ambiguous} ambiguous dn roundings given r*ulp slack)"), &minus_slack(&dx, &rf.dx, &rf.dx_slack), &rf.dx, ax, rx);
    let want_dw: Vec<f32> = rf.dw.iter().zip(&base).map(|(a, b)| a + b).collect();
    r.compare("dw (+=)", &gpu.to_vec_f32(&gdw)?, &want_dw, 1e-6 * rf.dw_scale + 1e-6, 1e-5);
    // Determinism: rerun from zero gives the same dw.
    let first: Vec<f32> = gpu.to_vec_f32(&gdw)?;
    gpu.write_f32(&gdw, &vec![0.0; D])?;
    backward(gpu, t, heads, &gdy, &gx, zc, &gw, &grstd, &gdx, dzc, &gdw)?;
    let again: Vec<f32> = gpu.to_vec_f32(&gdw)?.iter().zip(&base).map(|(a, b)| a + b).collect();
    r.compare("rerun dw", &again, &first, 1e-30, 1e-6);
    Ok(r)
}

/// Central finite differences of `L = Σ v ⊙ y` (F32, device forward) against the device
/// backward at a few elements of `x`, `z` and `w`.
fn finite_differences(gpu: &Gpu) -> Result<CheckReport> {
    let (t, heads, ld, col) = (3, 2, 2 * D + 12, 4);
    let dt = DType::F32;
    let n = t * heads * D;
    let x = rand_vec(n, 91, 1.0);
    let mut zm = rand_vec(t * ld, 92, 3.0);
    let w: Vec<f32> = rand_vec(D, 93, 0.5).iter().map(|v| 1.0 + v).collect();
    let vv = rand_vec(n, 94, 1.0);
    zm[0] = 0.0;
    let eps = 1e-6;
    let loss = |x: &[f32], zm: &[f32], w: &[f32]| -> Result<f64> {
        let gx = gpu.upload(x, &[t, heads * D], dt)?;
        let gz = gpu.upload(zm, &[t, ld], dt)?;
        let gw = gpu.upload_f32(w, &[D])?;
        let gy = gpu.empty(&[t, heads * D], dt)?;
        let gr = gpu.empty(&[t * heads], dt)?;
        forward(gpu, t, heads, &gx, Cols { t: &gz, col }, &gw, eps, &gy, &gr)?;
        Ok(gpu.to_vec_f32(&gy)?.iter().zip(&vv).map(|(a, b)| *a as f64 * *b as f64).sum())
    };
    let gx = gpu.upload(&x, &[t, heads * D], dt)?;
    let gz = gpu.upload(&zm, &[t, ld], dt)?;
    let gw = gpu.upload_f32(&w, &[D])?;
    let gy = gpu.empty(&[t, heads * D], dt)?;
    let gr = gpu.empty(&[t * heads], dt)?;
    forward(gpu, t, heads, &gx, Cols { t: &gz, col }, &gw, eps, &gy, &gr)?;
    let gv = gpu.upload(&vv, &[t, heads * D], dt)?;
    let gdx = gpu.empty(&[t, heads * D], dt)?;
    let gdz = gpu.zeros(&[t, ld], dt)?;
    let gdw = gpu.zeros(&[D], dt)?;
    backward(gpu, t, heads, &gv, &gx, Cols { t: &gz, col }, &gw, &gr, &gdx, Cols { t: &gdz, col }, &gdw)?;
    let (dx, dz, dw) = (gpu.to_vec_f32(&gdx)?, gpu.to_vec_f32(&gdz)?, gpu.to_vec_f32(&gdw)?);
    let h = 1e-2f32;
    let (mut got, mut want) = (Vec::new(), Vec::new());
    for &i in &[0usize, 77, 130, 300, n - 1] {
        let (mut a, mut b) = (x.clone(), x.clone());
        a[i] += h;
        b[i] -= h;
        want.push(((loss(&a, &zm, &w)? - loss(&b, &zm, &w)?) / (2.0 * h as f64)) as f32);
        got.push(dx[i]);
        // z element of the same (token, column)
        let (tok, cc) = (i / (heads * D), i % (heads * D));
        let zi = tok * ld + col + cc;
        let (mut a, mut b) = (zm.clone(), zm.clone());
        a[zi] += h;
        b[zi] -= h;
        want.push(((loss(&x, &a, &w)? - loss(&x, &b, &w)?) / (2.0 * h as f64)) as f32);
        got.push(dz[zi]);
    }
    for &j in &[0usize, 5, 127] {
        let (mut a, mut b) = (w.clone(), w.clone());
        a[j] += h;
        b[j] -= h;
        want.push(((loss(&x, &zm, &a)? - loss(&x, &zm, &b)?) / (2.0 * h as f64)) as f32);
        got.push(dw[j]);
    }
    let mut r = CheckReport::new("F32 finite differences (x, z, w)".to_string());
    r.compare("grad vs central FD (h=1e-2)", &got, &want, 3e-3, 3e-3);
    Ok(r)
}

/// Against `Qwen3_5RMSNormGated` itself (`hf_values.py` → `golden.rs`, autograd; torch CPU).
/// BF16 values may differ by one BF16 ulp (CPU vs CUDA libm and reduction order).
fn hf_golden(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    use golden as h;
    let (t, heads) = (h::T, h::H);
    let wd = heads * D;
    let mut out = Vec::new();
    for (dt, x, z, dy, want) in [
        (DType::BF16, h::BF16_X, h::BF16_Z, h::BF16_DY, [h::BF16_Y, h::BF16_DX, h::BF16_DZ, h::BF16_DW]),
        (DType::F32, h::F32_X, h::F32_Z, h::F32_DY, [h::F32_Y, h::F32_DX, h::F32_DZ, h::F32_DW]),
    ] {
        let (gx, gz, gdy) = (gpu.upload(x, &[t, wd], dt)?, gpu.upload(z, &[t, wd], dt)?, gpu.upload(dy, &[t, wd], dt)?);
        let gw = gpu.upload_f32(h::W, &[D])?;
        let (gy, grstd) = (gpu.empty(&[t, wd], dt)?, gpu.empty(&[t * heads], DType::F32)?);
        forward(gpu, t, heads, &gx, Cols::all(&gz), &gw, 1e-6, &gy, &grstd)?;
        let (gdx, gdz, gdw) = (gpu.empty(&[t, wd], dt)?, gpu.empty(&[t, wd], dt)?, gpu.zeros(&[D], DType::F32)?);
        backward(gpu, t, heads, &gdy, &gx, Cols::all(&gz), &gw, &grstd, &gdx, Cols::all(&gdz), &gdw)?;
        let bf = dt == DType::BF16;
        let rt = if bf { 8e-3 } else { 1e-5 };
        let mut r = CheckReport::new(format!("HF golden (Qwen3_5RMSNormGated, autograd) {dt} T={t} H={heads}"));
        r.compare("y", &gpu.to_vec_f32(&gy)?, want[0], 1e-6, rt);
        // dx: BF16 cancellation in dn·r − x·c and one-ulp flips of dn; scale-relative atol.
        let dx_max = want[1].iter().fold(0f64, |m, v| m.max(v.abs() as f64));
        r.compare("dx", &gpu.to_vec_f32(&gdx)?, want[1], if bf { 2e-3 * dx_max } else { 1e-5 * dx_max }, rt);
        r.compare("dz", &gpu.to_vec_f32(&gdz)?, want[2], 1e-6, rt);
        let dw_max = want[3].iter().fold(0f64, |m, v| m.max(v.abs() as f64));
        r.compare("dw", &gpu.to_vec_f32(&gdw)?, want[3], 1e-5 * dw_max, 1e-4);
        out.push(r);
    }
    Ok(out)
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    // qwen35 fused in_proj output [qkv 6144 | z 2048 | b 16 | a 16] (ld 8224): z at 6144.
    let fused = 6144 + 2048 + 32;
    for (i, dt) in [DType::BF16, DType::F32].into_iter().enumerate() {
        let s = 600 + 20 * i as u64;
        let c = |t, heads, ld, col, dld, dcol| Case { dt, t, heads, ld, col, dld, dcol };
        out.push(run_case(gpu, &c(8192, 16, fused, 6144, fused, 6144), s)?); // native, T = 4 x 2048
        out.push(run_case(gpu, &c(37, 16, fused, 6144, 2048, 0), s + 1)?); // dz dense
        out.push(run_case(gpu, &c(5, 3, 3 * D + 12, 4, 3 * D + 20, 8), s + 2)?); // 4-aligned views (v4)
        out.push(run_case(gpu, &c(129, 2, 8224, 8208 - 256 - 8, 8224, 8192 - 256), s + 3)?); // odd T, other 8-aligned offsets
    }
    out.push(finite_differences(gpu)?);
    out.extend(hf_golden(gpu)?);
    Ok(out)
}

/// Default: qwen35 `T=8192, H=16`, z/dz inside the fused `[T, 8224]` projection output (`--dims
/// T=..,H=..,DENSE=1` for dense z), `--dtype`.
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let (t, heads) = (args.get("T", 8192), args.get("H", 16));
    let dense = args.get("DENSE", 0) == 1;
    let wd = heads * D;
    let (ld, col) = if dense { (wd, 0) } else { (wd * 4 + 32, wd * 3) };
    let dt = args.dtype;
    let n = t * wd;
    let x = gpu.upload(&rand_vec(n, 1, 2.0), &[t, wd], dt)?;
    let zm = gpu.upload(&rand_vec(t * ld, 2, 3.0), &[t, ld], dt)?;
    let w = gpu.upload_f32(&rand_vec(D, 3, 1.0), &[D])?;
    let y = gpu.empty(&[t, wd], dt)?;
    let rstd = gpu.empty(&[t * heads], DType::F32)?;
    let dy = gpu.upload(&rand_vec(n, 4, 1.0), &[t, wd], dt)?;
    let dx = gpu.empty(&[t, wd], dt)?;
    let dzm = gpu.zeros(&[t, ld], dt)?;
    let dw = gpu.zeros(&[D], DType::F32)?;
    let (z, dz) = (Cols { t: &zm, col }, Cols { t: &dzm, col });
    let shape = format!("T={t} H={heads} z@{col}/{ld} {dt}");
    let es = dt.size() as f64 * n as f64;
    let fwd = time_iters(gpu, args.warmup, args.iters, || forward(gpu, t, heads, &x, z, &w, 1e-6, &y, &rstd))?;
    let bwd = time_iters(gpu, args.warmup, args.iters, || backward(gpu, t, heads, &dy, &x, z, &w, &rstd, &dx, dz, &dw))?;
    let rs = 4.0 * (t * heads) as f64;
    Ok(vec![
        BenchReport { name: "forward".into(), shape: shape.clone(), samples_ms: fwd, flops: 0.0, bytes: 3.0 * es + rs },
        BenchReport { name: "backward (+ dw reduce)".into(), shape, samples_ms: bwd, flops: 0.0, bytes: 5.0 * es + rs },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The CPU reference (used by the GPU checks) agrees with `Qwen3_5RMSNormGated` + autograd.
    #[test]
    fn reference_matches_torch() {
        use golden as h;
        for (bf, x, z, dy, want) in [
            (true, h::BF16_X, h::BF16_Z, h::BF16_DY, [h::BF16_Y, h::BF16_DX, h::BF16_DZ, h::BF16_DW]),
            (false, h::F32_X, h::F32_Z, h::F32_DY, [h::F32_Y, h::F32_DX, h::F32_DZ, h::F32_DW]),
        ] {
            let r = reference(x, z, h::W, dy, 1e-6, bf, None);
            let rt = if bf { 8e-3 } else { 1e-5 };
            let dx_max = want[1].iter().fold(0f64, |m, v| m.max(v.abs() as f64));
            let dw_max = want[3].iter().fold(0f64, |m, v| m.max(v.abs() as f64));
            let dx_at = if bf { 1e-2 * dx_max } else { 1e-5 * dx_max };
            for (got, want, at, what) in
                [(&r.y, want[0], 1e-6, "y"), (&r.dx, want[1], dx_at, "dx"), (&r.dz, want[2], 1e-6, "dz"), (&r.dw, want[3], 1e-5 * dw_max, "dw")]
            {
                let mut worst = 0f64;
                for (i, (g, w)) in got.iter().zip(want).enumerate() {
                    let e = (g - w).abs() as f64;
                    worst = worst.max(e / (at + rt * w.abs() as f64));
                    assert!(e <= at + rt * w.abs() as f64, "{what}[{i}] bf16={bf}: {g} vs torch {w}");
                }
                eprintln!("{what} bf16={bf}: worst error / tolerance {worst:.3}");
            }
        }
    }
}

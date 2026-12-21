//! `activation/geglu`: `h = gelu_tanh(g) * u` (Gemma 4 `Gemma4TextMLP`, `gelu_pytorch_tanh`).
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `g` (gate_proj output), `u` (up_proj output) | `[T, F]` | T = BF16 or F32 |
//! | in (packed) | `gu` = gate \| up (one GEMM with the weights stacked `[2F, D]`, gate rows first) | `[T, 2F]` | T |
//! | out | `h` | `[T, F]` | T |
//! | saved | `g`, `u` (or `gu`) | | T |
//! | backward in | `dh` | `[T, F]` | T |
//! | backward out | `dg`, `du` (or `dgu` = dg \| du, may be `gu` itself) | | T |
//!
//! Dtype chain of the reference (HF Trainer `bf16=True` = CUDA autocast over FP32 parameters):
//! `gate_proj(x)`, `up_proj(x)` are autocast linears → BF16; `GELUTanh` is
//! `F.gelu(·, approximate="tanh")` on a BF16 tensor, computed in FP32 (ATen opmath) and stored
//! BF16; the product of two BF16 tensors is computed in FP32 and stored BF16. Autograd: `MulBackward0`
//! gives `grad·other` per operand in BF16, `GeluBackward0` computes in FP32 and stores BF16:
//!
//! ```text
//! a  = bf16(gelu_tanh(f32(g)))          h  = bf16(f32(a) · f32(u))
//! da = bf16(f32(dh) · f32(u))           du = bf16(f32(dh) · f32(a))
//! dg = bf16(gelu_tanh'(f32(g)) · f32(da))
//! ```
//!
//! `a` is recomputed in backward (one tanh, no extra saved tensor). With F32 tensors every
//! `bf16(·)` above is the identity. The device math is ATen's own expression
//! (`gelu_tanh.cuh`); the only non-elementwise-reproducible part on the CPU is `tanhf`, so the
//! check compares against a CPU emulation of these rounding points (bit-equal except where
//! `tanhf`'s last FP32 bit moves a BF16 rounding, ≤ 1 BF16 ulp) and against f64.
//!
//! Layout: the vectorized kernel needs `F`, row strides and view offsets in multiples of 8
//! elements (Gemma: F = 6144 / 12288); other shapes take the scalar kernel.

use std::collections::HashMap;

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor, f32_from_bf16, round_bf16};
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "geglu.cu",
    source: include_str!("geglu.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "h = gelu_tanh(g)*u, HF autocast rounding; g,u T [T,F] (or packed gu [T,2F]) -> h T [T,F]; saves g,u; bwd dg,du (dgu [T,2F], in place ok)",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

/// Row view: row `t` starts at element `offset + t * ld` of `t`.
#[derive(Clone, Copy, Debug)]
struct View<'a> {
    t: &'a Tensor,
    offset: usize,
    ld: usize,
}

impl<'a> View<'a> {
    fn ptr(&self) -> u64 {
        self.t.ptr() + (self.offset * self.t.dtype().size()) as u64
    }
    fn check(&self, rows: usize, f: usize, dt: DType, what: &str) {
        assert_eq!(self.t.dtype(), dt, "geglu {what}: dtype");
        assert!(self.offset + (rows - 1) * self.ld + f <= self.t.numel(), "geglu {what}: view exceeds tensor");
    }
    fn aligned8(&self) -> bool {
        self.offset.is_multiple_of(8) && self.ld.is_multiple_of(8)
    }
}

fn kernel_name(dt: DType, fwd: bool, vec: bool) -> &'static str {
    match (dt, fwd, vec) {
        (DType::BF16, true, true) => "geglu_fwd_v8_bf16",
        (DType::BF16, true, false) => "geglu_fwd_s_bf16",
        (DType::BF16, false, true) => "geglu_bwd_v8_bf16",
        (DType::BF16, false, false) => "geglu_bwd_s_bf16",
        (DType::F32, true, true) => "geglu_fwd_v8_f32",
        (DType::F32, true, false) => "geglu_fwd_s_f32",
        (DType::F32, false, true) => "geglu_bwd_v8_f32",
        (DType::F32, false, false) => "geglu_bwd_s_f32",
        (d, _, _) => panic!("geglu: {d}"),
    }
}

fn grid(gpu: &Gpu, work: usize) -> u32 {
    let sms = gpu.info().multiprocessors.max(1) as usize;
    work.div_ceil(256).clamp(1, sms * 32) as u32
}

fn launch_fwd(gpu: &Gpu, rows: usize, f: usize, g: View, u: View, h: View) -> Result<()> {
    if rows == 0 || f == 0 {
        return Ok(());
    }
    let dt = g.t.dtype();
    for (v, w) in [(g, "g"), (u, "u"), (h, "h")] {
        v.check(rows, f, dt, w);
    }
    let vec = f.is_multiple_of(8) && [g, u, h].iter().all(View::aligned8);
    let func = gpu.function(&MODULE, kernel_name(dt, true, vec))?;
    let work = if vec { rows * f / 8 } else { rows * f };
    gpu.launch(
        &func,
        (grid(gpu, work), 1, 1),
        (256, 1, 1),
        0,
        &Args::new()
            .raw_ptr(g.ptr())
            .i64(g.ld as i64)
            .raw_ptr(u.ptr())
            .i64(u.ld as i64)
            .raw_ptr(h.ptr())
            .i64(h.ld as i64)
            .i32(rows as i32)
            .i32(f as i32),
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_bwd(gpu: &Gpu, rows: usize, f: usize, g: View, u: View, dh: View, dg: View, du: View) -> Result<()> {
    if rows == 0 || f == 0 {
        return Ok(());
    }
    let dt = g.t.dtype();
    for (v, w) in [(g, "g"), (u, "u"), (dh, "dh"), (dg, "dg"), (du, "du")] {
        v.check(rows, f, dt, w);
    }
    let vec = f.is_multiple_of(8) && [g, u, dh, dg, du].iter().all(View::aligned8);
    let func = gpu.function(&MODULE, kernel_name(dt, false, vec))?;
    let work = if vec { rows * f / 8 } else { rows * f };
    gpu.launch(
        &func,
        (grid(gpu, work), 1, 1),
        (256, 1, 1),
        0,
        &Args::new()
            .raw_ptr(g.ptr())
            .i64(g.ld as i64)
            .raw_ptr(u.ptr())
            .i64(u.ld as i64)
            .raw_ptr(dh.ptr())
            .i64(dh.ld as i64)
            .raw_ptr(dg.ptr())
            .i64(dg.ld as i64)
            .raw_ptr(du.ptr())
            .i64(du.ld as i64)
            .i32(rows as i32)
            .i32(f as i32),
    )
}

fn dense(t: &Tensor, f: usize) -> View<'_> {
    View { t, offset: 0, ld: f }
}

/// `h = gelu_tanh(g) * u`; `g`, `u`, `h` `[.., F]`, BF16 or F32.
pub fn forward_into(gpu: &Gpu, g: &Tensor, u: &Tensor, h: &Tensor) -> Result<()> {
    let f = g.dim(-1);
    let rows = g.rows();
    assert_eq!(u.numel(), g.numel(), "geglu: u");
    assert_eq!(h.numel(), g.numel(), "geglu: h");
    launch_fwd(gpu, rows, f, dense(g, f), dense(u, f), dense(h, f))
}

pub fn forward(gpu: &Gpu, g: &Tensor, u: &Tensor) -> Result<Tensor> {
    let h = gpu.empty(g.shape(), g.dtype())?;
    forward_into(gpu, g, u, &h)?;
    Ok(h)
}

/// Writes `dg`, `du` (may be `g`, `u` themselves).
pub fn backward_into(gpu: &Gpu, g: &Tensor, u: &Tensor, dh: &Tensor, dg: &Tensor, du: &Tensor) -> Result<()> {
    let f = g.dim(-1);
    let rows = g.rows();
    for (t, w) in [(u, "u"), (dh, "dh"), (dg, "dg"), (du, "du")] {
        assert_eq!(t.numel(), g.numel(), "geglu: {w}");
    }
    launch_bwd(gpu, rows, f, dense(g, f), dense(u, f), dense(dh, f), dense(dg, f), dense(du, f))
}

/// Returns `(dg, du)`.
pub fn backward(gpu: &Gpu, g: &Tensor, u: &Tensor, dh: &Tensor) -> Result<(Tensor, Tensor)> {
    let dg = gpu.empty(g.shape(), g.dtype())?;
    let du = gpu.empty(u.shape(), u.dtype())?;
    backward_into(gpu, g, u, dh, &dg, &du)?;
    Ok((dg, du))
}

/// Packed: `gu [T, 2F]` (gate = first F columns, up = last F) → `h [T, F]`.
pub fn forward_packed(gpu: &Gpu, gu: &Tensor, h: &Tensor) -> Result<()> {
    let f2 = gu.dim(-1);
    assert!(f2.is_multiple_of(2), "geglu packed: last dim must be 2F");
    let (f, rows) = (f2 / 2, gu.rows());
    assert_eq!(h.numel(), rows * f, "geglu packed: h");
    launch_fwd(gpu, rows, f, View { t: gu, offset: 0, ld: f2 }, View { t: gu, offset: f, ld: f2 }, dense(h, f))
}

/// Packed backward: `dgu [T, 2F]` = dg | du. `dgu` may be `gu` (in place).
pub fn backward_packed(gpu: &Gpu, gu: &Tensor, dh: &Tensor, dgu: &Tensor) -> Result<()> {
    let f2 = gu.dim(-1);
    assert!(f2.is_multiple_of(2), "geglu packed: last dim must be 2F");
    let (f, rows) = (f2 / 2, gu.rows());
    assert_eq!(dh.numel(), rows * f, "geglu packed: dh");
    assert_eq!(dgu.numel(), gu.numel(), "geglu packed: dgu");
    launch_bwd(
        gpu,
        rows,
        f,
        View { t: gu, offset: 0, ld: f2 },
        View { t: gu, offset: f, ld: f2 },
        dense(dh, f),
        View { t: dgu, offset: 0, ld: f2 },
        View { t: dgu, offset: f, ld: f2 },
    )
}

// ---------------------------------------------------------------------------------------------
// CPU emulation of the reference (torch CUDA, BF16 autocast) and f64 math.

/// `float(M_SQRT2 * M_2_SQRTPI * 0.5)`, ATen's kBeta.
pub const GELU_BETA: f32 = (std::f64::consts::SQRT_2 * std::f64::consts::FRAC_2_SQRT_PI * 0.5) as f32;
pub const GELU_KAPPA: f32 = 0.044715;

/// FP32 `gelu_tanh(x)` in ATen's order (fused multiply-adds where NVVM contracts them);
/// `tanh` is correctly rounded here, `tanhf` on the device is within 2 ulp of it.
pub fn gelu_f32(x: f32) -> f32 {
    let x_cube = x * x * x;
    let inner = GELU_BETA * GELU_KAPPA.mul_add(x_cube, x);
    0.5 * x * (1.0 + (inner as f64).tanh() as f32)
}

/// FP32 `gelu_tanh'(x) * dy` in ATen's order.
pub fn gelu_grad_f32(x: f32, dy: f32) -> f32 {
    let x_sq = x * x;
    let x_cube = x_sq * x;
    let inner = GELU_BETA * GELU_KAPPA.mul_add(x_cube, x);
    let t = (inner as f64).tanh() as f32;
    let left = 0.5 * x;
    let right = 1.0 + t;
    let left_d = 0.5 * right;
    let tanh_d = (-t).mul_add(t, 1.0);
    let inner_d = GELU_BETA * (3.0f32 * GELU_KAPPA).mul_add(x_sq, 1.0);
    let right_d = (left * tanh_d) * inner_d;
    dy * (left_d + right_d)
}

/// The reference's rounding points: `(h, dg, du)` for one element; `bf16` selects BF16
/// intermediates (F32 tensors: none).
pub fn emulate(g: f32, u: f32, dh: f32, bf16: bool) -> (f32, f32, f32) {
    let r = |v: f32| if bf16 { round_bf16(v) } else { v };
    let a = r(gelu_f32(g));
    let h = r(a * u);
    let da = r(dh * u);
    let du = r(dh * a);
    let dg = r(gelu_grad_f32(g, da));
    (h, dg, du)
}

/// Exact math in f64 (no intermediate rounding): `(h, dg, du)`.
pub fn exact(g: f64, u: f64, dh: f64) -> (f64, f64, f64) {
    let c = (2.0 / std::f64::consts::PI).sqrt();
    let k = 0.044715;
    let inner = c * (g + k * g * g * g);
    let t = inner.tanh();
    let a = 0.5 * g * (1.0 + t);
    let da_dg = 0.5 * (1.0 + t) + 0.5 * g * (1.0 - t * t) * c * (1.0 + 3.0 * k * g * g);
    (a * u, dh * u * da_dg, dh * a)
}

/// Gate values where torch's own result is dominated by `tanhf`'s last FP32 bit: for
/// `g < -2`, `1 + tanh(inner)` cancels (×22 at -2, ×400 at -3, all bits at -5), so the device
/// tanhf (≤ 2 ulp, not reproducible on the CPU) decides the BF16 rounding. These elements are
/// compared against f64 only; elsewhere against the emulation at the bit level.
pub fn tanh_sensitive(g: f32) -> bool {
    g < -2.0
}

/// Distance in units in the last place of `dt` between two values representable in `dt`.
pub fn ulps(a: f32, b: f32, dt: DType) -> u32 {
    if a == b || (a.is_nan() && b.is_nan()) {
        return 0;
    }
    let key = |v: f32| -> i64 {
        let bits = v.to_bits() as i32 as i64;
        let k = if bits < 0 { i32::MIN as i64 - bits } else { bits };
        if dt == DType::BF16 { k >> 16 } else { k }
    };
    (key(a) - key(b)).unsigned_abs().min(u32::MAX as u64) as u32
}

/// Running comparison of a GPU output against an emulation (bit-level) and against f64.
#[derive(Default)]
pub struct Stats {
    pub n: usize,
    pub differ: usize,
    pub max_ulp: u32,
    pub max_abs_exact: f64,
    pub exact_fail: usize,
    /// Compared against f64 only ([`Stats::add_exact_only`]).
    pub excluded: usize,
}

impl Stats {
    /// `got` (GPU), `emu` (emulation), `want` (f64), f64 tolerance `atol + rtol * |want|`.
    pub fn add(&mut self, got: f32, emu: f32, want: f64, dt: DType, atol: f64, rtol: f64) {
        self.n += 1;
        let u = ulps(got, emu, dt);
        if u > 0 {
            self.differ += 1;
            self.max_ulp = self.max_ulp.max(u);
        }
        let e = (got as f64 - want).abs();
        self.max_abs_exact = self.max_abs_exact.max(e);
        if e.is_nan() || e > atol + rtol * want.abs() {
            self.exact_fail += 1;
        }
    }
    /// f64 comparison only (no bit-level emulation possible for this element).
    pub fn add_exact_only(&mut self, got: f32, want: f64, atol: f64, rtol: f64) {
        self.excluded += 1;
        let e = (got as f64 - want).abs();
        self.max_abs_exact = self.max_abs_exact.max(e);
        if e.is_nan() || e > atol + rtol * want.abs() {
            self.exact_fail += 1;
        }
    }
    /// Records into `r`: passes when at most `max_ulp` ulps from the emulation, at most
    /// `max_frac` of the elements differ at all, and all are within the f64 tolerance.
    pub fn report(&self, r: &mut CheckReport, what: &str, max_ulp: u32, max_frac: f64, atol: f64) {
        let frac = self.differ as f64 / self.n.max(1) as f64;
        let ok = self.max_ulp <= max_ulp && frac <= max_frac && self.exact_fail == 0;
        r.errors.push((
            format!(
                "{what}: vs emulation {}/{} differ (max {} ulp; allowed {max_ulp} ulp, {max_frac:e}); {} more vs f64 only; vs f64 {} over tolerance",
                self.differ, self.n, self.max_ulp, self.excluded, self.exact_fail
            ),
            self.max_abs_exact,
            frac,
            atol,
        ));
        r.passed &= ok;
    }
}

/// Torch-CUDA golden records written by the Nest task `gemma_ops`
/// (`src/kestrel/tasks/gemma_ops.py`: the HF modules under CUDA BF16 autocast on the same GPU),
/// when `KESTREL_TORCH_GOLDEN` names the file. Panics if it is named but unreadable.
pub fn torch_golden() -> Option<HashMap<String, Vec<f32>>> {
    let path = std::env::var_os("KESTREL_TORCH_GOLDEN")?;
    let b = std::fs::read(&path).unwrap_or_else(|e| panic!("KESTREL_TORCH_GOLDEN {path:?}: {e}"));
    let mut out = HashMap::new();
    let mut i = 0;
    let take = |i: &mut usize, n: usize| -> &[u8] {
        let s = &b[*i..*i + n];
        *i += n;
        s
    };
    while i < b.len() {
        let len = u32::from_le_bytes(take(&mut i, 4).try_into().unwrap()) as usize;
        let name = String::from_utf8(take(&mut i, len).to_vec()).unwrap();
        let code = take(&mut i, 1)[0];
        let n = u64::from_le_bytes(take(&mut i, 8).try_into().unwrap()) as usize;
        let v: Vec<f32> = match code {
            0 => take(&mut i, 4 * n).as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
            1 => take(&mut i, 2 * n).as_chunks::<2>().0.iter().map(|c| f32_from_bf16(u16::from_le_bytes(*c))).collect(),
            c => panic!("torch golden: dtype code {c}"),
        };
        out.insert(name, v);
    }
    Some(out)
}

/// Number of bit-identical elements.
pub fn bit_equal(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() == y.to_bits()).count()
}

/// Torch golden of `Gemma4TextMLP`'s `act_fn(gate) * up` and its autograd (seeds 901..903,
/// `GEGLU_N` elements): bit for bit.
fn check_torch(gpu: &Gpu, gd: &HashMap<String, Vec<f32>>) -> Result<CheckReport> {
    let n = 1 << 20;
    let q = |s: u64, sc: f32| -> Vec<f32> { rand_vec(n, s, sc).into_iter().map(round_bf16).collect() };
    let (g, u, dh) = (q(901, 6.0), q(902, 2.0), q(903, 1.0));
    let (gg, gu, gd_) = (gpu.upload_bf16(&g, &[n])?, gpu.upload_bf16(&u, &[n])?, gpu.upload_bf16(&dh, &[n])?);
    let h = gpu.to_vec_f32(&forward(gpu, &gg, &gu)?)?;
    let (dg, du) = backward(gpu, &gg, &gu, &gd_)?;
    let (dg, du) = (gpu.to_vec_f32(&dg)?, gpu.to_vec_f32(&du)?);
    let (th, tg, tu) = (&gd["geglu.h"], &gd["geglu.dg"], &gd["geglu.du"]);
    let mut r = CheckReport::new(format!(
        "torch CUDA golden (HF GELUTanh * up, autograd; n={n} BF16): bit-equal h {}/{n}, dg {}/{n}, du {}/{n}",
        bit_equal(&h, th),
        bit_equal(&dg, tg),
        bit_equal(&du, tu)
    ));
    r.compare("h == torch", &h, th, 0.0, 0.0);
    r.compare("dg == torch", &dg, tg, 0.0, 0.0);
    r.compare("du == torch", &du, tu, 0.0, 0.0);
    Ok(r)
}

/// (T, F, dtype, label).
const CASES: [(usize, usize, DType, &str); 8] = [
    (8192, 6144, DType::BF16, "gemma F"),
    (8192, 12288, DType::BF16, "gemma kv-shared F"),
    (37, 1000, DType::BF16, "odd T"),
    (5, 1003, DType::BF16, "odd F (scalar)"),
    (1, 7, DType::BF16, "tiny"),
    (64, 6144, DType::F32, "gemma F"),
    (37, 1003, DType::F32, "odd F (scalar)"),
    (3, 16, DType::F32, "tiny"),
];

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    for (i, &(rows, f, dt, label)) in CASES.iter().enumerate() {
        let seed = 7000 + 10 * i as u64;
        let q = |v: Vec<f32>| -> Vec<f32> { if dt == DType::BF16 { v.into_iter().map(round_bf16).collect() } else { v } };
        // Gate pre-activations over [-6, 6): both tails and the derivative's zero near -0.75.
        let gu = q(rand_vec(rows * 2 * f, seed, 6.0));
        let dh = q(rand_vec(rows * f, seed + 1, 1.0));
        let ggu = gpu.upload(&gu, &[rows, 2 * f], dt)?;
        let gdh = gpu.upload(&dh, &[rows, f], dt)?;
        let h = gpu.empty(&[rows, f], dt)?;
        forward_packed(gpu, &ggu, &h)?;
        let dgu = gpu.empty(&[rows, 2 * f], dt)?;
        backward_packed(gpu, &ggu, &gdh, &dgu)?;
        let hv = gpu.to_vec_f32(&h)?;
        let dv = gpu.to_vec_f32(&dgu)?;
        let mut r = CheckReport::new(format!("{label} T={rows} F={f} {dt}: packed vs torch-rounding emulation and f64"));
        let (mut sh, mut sg, mut su) = (Stats::default(), Stats::default(), Stats::default());
        let (atol, rtol) = if dt == DType::BF16 { (1e-5, 8e-3) } else { (4e-6, 2e-5) };
        for t in 0..rows {
            for j in 0..f {
                let (g, u, d) = (gu[t * 2 * f + j], gu[t * 2 * f + f + j], dh[t * f + j]);
                let (xh, xg, xu) = exact(g as f64, u as f64, d as f64);
                let (gh, gg, gu_) = (hv[t * f + j], dv[t * 2 * f + j], dv[t * 2 * f + f + j]);
                if tanh_sensitive(g) {
                    sh.add_exact_only(gh, xh, atol, rtol);
                    sg.add_exact_only(gg, xg, atol, rtol);
                    su.add_exact_only(gu_, xu, atol, rtol);
                } else {
                    let (eh, eg, eu) = emulate(g, u, d, dt == DType::BF16);
                    sh.add(gh, eh, xh, dt, atol, rtol);
                    sg.add(gg, eg, xg, dt, atol, rtol);
                    su.add(gu_, eu, xu, dt, atol, rtol);
                }
            }
        }
        // BF16: tanhf (≤ 2 FP32 ulp, amplified ≤ 22x for g ≥ -2) moves a BF16 rounding of `a`
        // in ~1e-4 of the elements; h and du follow `a` by ≤ 1 ulp, dg follows `a` and `da` by
        // ≤ 2. F32 has no rounding point to verify: the f64 comparison is the check.
        let (mu, mf) = if dt == DType::BF16 { (1, 2e-3) } else { (u32::MAX - 1, 1.0) };
        sh.report(&mut r, "h", mu, mf, atol);
        sg.report(&mut r, "dg", mu + 1, mf, atol);
        su.report(&mut r, "du", mu, mf, atol);
        // Separate tensors (same kernel family): bit-identical to packed.
        let g_sep: Vec<f32> = (0..rows).flat_map(|t| gu[t * 2 * f..t * 2 * f + f].to_vec()).collect();
        let u_sep: Vec<f32> = (0..rows).flat_map(|t| gu[t * 2 * f + f..(t + 1) * 2 * f].to_vec()).collect();
        let (gg, guu) = (gpu.upload(&g_sep, &[rows, f], dt)?, gpu.upload(&u_sep, &[rows, f], dt)?);
        drop((g_sep, u_sep));
        let h1 = forward(gpu, &gg, &guu)?;
        r.compare("h separate == packed", &gpu.to_vec_f32(&h1)?, &hv, 0.0, 0.0);
        let (dg1, du1) = backward(gpu, &gg, &guu, &gdh)?;
        let (a, b) = (gpu.to_vec_f32(&dg1)?, gpu.to_vec_f32(&du1)?);
        let d1: Vec<f32> = (0..rows).flat_map(|t| a[t * f..(t + 1) * f].iter().chain(&b[t * f..(t + 1) * f]).copied().collect::<Vec<_>>()).collect();
        r.compare("dg|du separate == packed", &d1, &dv, 0.0, 0.0);
        // In-place packed backward (dgu over gu).
        backward_packed(gpu, &ggu, &gdh, &ggu)?;
        r.compare("dgu in place == out of place", &gpu.to_vec_f32(&ggu)?, &dv, 0.0, 0.0);
        out.push(r);
    }
    if let Some(gd) = torch_golden() {
        out.push(check_torch(gpu, &gd)?);
    }
    // Rounding points matter: dropping the BF16 rounding of `a` (or of `da`) is detected.
    {
        let n = 1 << 16;
        let g: Vec<f32> = rand_vec(n, 91, 6.0).into_iter().map(round_bf16).collect();
        let u: Vec<f32> = rand_vec(n, 92, 2.0).into_iter().map(round_bf16).collect();
        let dh: Vec<f32> = rand_vec(n, 93, 1.0).into_iter().map(round_bf16).collect();
        let (gg, gu, gd) = (gpu.upload_bf16(&g, &[n])?, gpu.upload_bf16(&u, &[n])?, gpu.upload_bf16(&dh, &[n])?);
        let h = gpu.to_vec_f32(&forward(gpu, &gg, &gu)?)?;
        let (dg, _) = backward(gpu, &gg, &gu, &gd)?;
        let dg = gpu.to_vec_f32(&dg)?;
        let fused_h = (0..n).filter(|&i| h[i] != round_bf16(gelu_f32(g[i]) * u[i])).count();
        let fused_dg = (0..n).filter(|&i| dg[i] != round_bf16(gelu_grad_f32(g[i], dh[i] * u[i]))).count();
        let mut r = CheckReport::new(format!(
            "rounding points are observable: h differs from bf16(gelu*u) without the rounding of a in {fused_h}/{n}, dg without the rounding of da in {fused_dg}/{n}"
        ));
        r.passed = fused_h > n / 100 && fused_dg > n / 100;
        out.push(r);
    }
    Ok(out)
}

/// Default: T ∈ {2048, 8192} × F ∈ {6144, 12288} (Gemma 4 E2B: 12288 in the KV-shared layers),
/// packed and separate. `--dims T=..,F=..` for one shape.
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let dt = args.dtype;
    let one = args.dims.iter().any(|(k, _)| k == "F" || k == "T");
    let shapes: Vec<(usize, usize)> =
        if one { vec![(args.get("T", 8192), args.get("F", 6144))] } else { vec![(2048, 6144), (2048, 12288), (8192, 6144), (8192, 12288)] };
    let mut out = Vec::new();
    for (t, f) in shapes {
        let n = t * f;
        let es = dt.size() as f64 * n as f64;
        let shape = format!("T={t} F={f} {dt}");
        let gu = gpu.upload(&rand_vec(2 * n, 1, 3.0), &[t, 2 * f], dt)?;
        let dh = gpu.upload(&rand_vec(n, 2, 1.0), &[t, f], dt)?;
        let h = gpu.empty(&[t, f], dt)?;
        let dgu = gpu.empty(&[t, 2 * f], dt)?;
        let fwd = time_iters(gpu, args.warmup, args.iters, || forward_packed(gpu, &gu, &h))?;
        let bwd = time_iters(gpu, args.warmup, args.iters, || backward_packed(gpu, &gu, &dh, &dgu))?;
        out.push(BenchReport { name: "packed forward".into(), shape: shape.clone(), samples_ms: fwd, flops: 0.0, bytes: 3.0 * es });
        out.push(BenchReport { name: "packed backward".into(), shape: shape.clone(), samples_ms: bwd, flops: 0.0, bytes: 5.0 * es });
        let g = gpu.upload(&rand_vec(n, 3, 3.0), &[t, f], dt)?;
        let u = gpu.upload(&rand_vec(n, 4, 3.0), &[t, f], dt)?;
        let (dg, du) = (gpu.empty(&[t, f], dt)?, gpu.empty(&[t, f], dt)?);
        let fwd = time_iters(gpu, args.warmup, args.iters, || forward_into(gpu, &g, &u, &h))?;
        let bwd = time_iters(gpu, args.warmup, args.iters, || backward_into(gpu, &g, &u, &dh, &dg, &du))?;
        out.push(BenchReport { name: "separate forward".into(), shape: shape.clone(), samples_ms: fwd, flops: 0.0, bytes: 3.0 * es });
        out.push(BenchReport { name: "separate backward".into(), shape, samples_ms: bwd, flops: 0.0, bytes: 5.0 * es });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_aten() {
        assert_eq!(GELU_BETA.to_bits(), 0x3F4C_422A);
        assert_eq!(GELU_BETA, 0.797_884_6_f32);
    }

    #[test]
    fn emulation_close_to_exact() {
        let g = rand_vec(10_000, 5, 6.0);
        let u = rand_vec(10_000, 6, 2.0);
        let d = rand_vec(10_000, 7, 1.0);
        for i in 0..g.len() {
            let (h, dg, du) = emulate(g[i], u[i], d[i], false);
            let (xh, xg, xu) = exact(g[i] as f64, u[i] as f64, d[i] as f64);
            assert!((h as f64 - xh).abs() <= 1e-6 + 1e-5 * xh.abs(), "h {i}");
            assert!((du as f64 - xu).abs() <= 1e-6 + 1e-5 * xu.abs(), "du {i}");
            assert!((dg as f64 - xg).abs() <= 4e-6 + 1e-5 * xg.abs(), "dg {i}: {dg} vs {xg}");
        }
    }

    #[test]
    fn ulp_distance() {
        assert_eq!(ulps(1.0, 1.0078125, DType::BF16), 1);
        assert_eq!(ulps(-1.0, 1.0, DType::BF16), 2 * 0x3F80);
        assert_eq!(ulps(0.0, -0.0, DType::F32), 0);
        assert_eq!(ulps(1.0, f32::from_bits(1.0f32.to_bits() + 3), DType::F32), 3);
    }
}

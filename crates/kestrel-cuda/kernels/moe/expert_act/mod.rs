//! `moe/expert_act`: expert (and shared-expert) FFN activations on row-strided inputs.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | gated: `h` = fused gate_up GEMM output (gate first, HF `chunk(2)`) | `[R, 2F]` | T |
//! | in | gated, split: `g`, `u` | `[R, F]` each | T |
//! | in | non-gated ([`Act::Relu2`]): `h` | `[R, F]` | T |
//! | out | `a` | `[R, F]` | T |
//!
//! Backward writes `dh` with the layout of the input. Saved state: the input `h` (or `g`, `u`).
//! SwiGLU (Qwen, Llama 4, DeepSeek without its clamp), clamped SwiGLU (the hook for
//! DeepSeek-V4's `swiglu_limit`; verifying it on DeepSeek data stays with that model group),
//! ReLU² (Nemotron-H `relu2`, C036 is Nemotron's item; this is the shared expert path).

use crate::driver::DevicePtr;
use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::ops::elementwise::residual_add::grid_for;
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "expert_act.cu",
    source: include_str!("expert_act.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "expert activations on fused/split/non-gated rows: SwiGLU, clamped SwiGLU (limit), ReLU^2; h T [R,2F]|[R,F] -> a T [R,F]; saves h",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

/// Expert activation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    /// `silu(g) * u`.
    SwiGlu,
    /// `silu(min(g, L)) * clamp(u, -L, L)`.
    SwiGluClamped(f32),
    /// `relu(h)^2`, non-gated.
    Relu2,
}

impl Act {
    pub fn gated(self) -> bool {
        !matches!(self, Act::Relu2)
    }
    /// Width of the first projection's output per intermediate unit (2 when gated).
    pub fn width(self) -> usize {
        if self.gated() { 2 } else { 1 }
    }
    fn code(self) -> (i32, f32) {
        match self {
            Act::SwiGlu => (0, 0.0),
            Act::SwiGluClamped(l) => (1, l),
            Act::Relu2 => (2, 0.0),
        }
    }
}

/// Input of an activation: one `[R, width·F]` tensor, or separate gate / up tensors.
#[derive(Clone, Copy)]
pub enum ActIn<'a> {
    Fused(&'a Tensor),
    Split(&'a Tensor, &'a Tensor),
}

impl ActIn<'_> {
    /// `(g, u, ld, dtype, rows)`.
    fn parts(&self, act: Act, f: usize) -> (DevicePtr, DevicePtr, usize, DType, usize) {
        match *self {
            ActIn::Fused(h) => {
                assert_eq!(h.dim(-1), act.width() * f, "fused input {:?} for F={f}", h.shape());
                let es = h.dtype().size() as u64;
                (h.ptr(), if act.gated() { h.ptr() + f as u64 * es } else { 0 }, act.width() * f, h.dtype(), h.rows())
            }
            ActIn::Split(g, u) => {
                assert!(act.gated() && g.numel() == u.numel() && g.dim(-1) == f && g.dtype() == u.dtype());
                (g.ptr(), u.ptr(), f, g.dtype(), g.rows())
            }
        }
    }
}

thread_local! {
    static FORCE_SCALAR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Use the scalar kernels even where the 16-byte BF16 ones apply (benchmark baseline, checks).
pub fn set_force_scalar(on: bool) {
    FORCE_SCALAR.with(|c| c.set(on));
}

/// 16-byte BF16 kernels: BF16, `F % 8 == 0`, row strides `% 8 == 0`, 16-byte aligned pointers.
fn vec8(dt: DType, f: usize, lds: &[usize], ptrs: &[DevicePtr]) -> bool {
    !FORCE_SCALAR.with(|c| c.get())
        && dt == DType::BF16
        && f.is_multiple_of(8)
        && lds.iter().all(|l| l.is_multiple_of(8))
        && ptrs.iter().all(|p| p.is_multiple_of(16))
}

fn name(dt: DType, fwd: bool) -> &'static str {
    match (dt, fwd) {
        (DType::F32, true) => "moe_act_fwd_f32",
        (DType::BF16, true) => "moe_act_fwd_bf16",
        (DType::F32, false) => "moe_act_bwd_f32",
        (DType::BF16, false) => "moe_act_bwd_bf16",
        (d, _) => panic!("moe/expert_act: {d}"),
    }
}

/// `a = act(input)`, `a` `[R, F]`.
pub fn forward(gpu: &Gpu, act: Act, input: ActIn<'_>, a: &Tensor) -> Result<()> {
    let f = a.dim(-1);
    let (g, u, ld, dt, rows) = input.parts(act, f);
    assert!(a.dtype() == dt && a.numel() == rows * f);
    let (kind, lim) = act.code();
    let v8 = vec8(dt, f, &[ld], &[g, u, a.ptr()]);
    let func = gpu.function(&MODULE, if v8 { "moe_act_fwd_v8" } else { name(dt, true) })?;
    gpu.launch(
        &func,
        (grid_for(gpu, if v8 { rows * f / 8 } else { rows * f }), 1, 1),
        (256, 1, 1),
        0,
        &Args::new().raw_ptr(g).raw_ptr(u).i64(ld as i64).ptr(a).i64(f as i64).i64(rows as i64).i32(f as i32).i32(kind).f32(lim),
    )
}

/// `d(input)` from `da` (`[R, F]`); `dinput` has the layout of `input`.
pub fn backward(gpu: &Gpu, act: Act, input: ActIn<'_>, da: &Tensor, dinput: ActIn<'_>) -> Result<()> {
    let f = da.dim(-1);
    let (g, u, ld, dt, rows) = input.parts(act, f);
    let (dg, du, dld, ddt, drows) = dinput.parts(act, f);
    assert!(ld == dld && dt == ddt && rows == drows && da.dtype() == dt && da.numel() == rows * f);
    let (kind, lim) = act.code();
    let v8 = vec8(dt, f, &[ld], &[g, u, da.ptr(), dg, du]);
    let func = gpu.function(&MODULE, if v8 { "moe_act_bwd_v8" } else { name(dt, false) })?;
    gpu.launch(
        &func,
        (grid_for(gpu, if v8 { rows * f / 8 } else { rows * f }), 1, 1),
        (256, 1, 1),
        0,
        &Args::new()
            .raw_ptr(g)
            .raw_ptr(u)
            .i64(ld as i64)
            .ptr(da)
            .i64(f as i64)
            .raw_ptr(dg)
            .raw_ptr(du)
            .i64(rows as i64)
            .i32(f as i32)
            .i32(kind)
            .f32(lim),
    )
}

/// f64 reference of one element: `(a, dg, du)` for gate `x`, up `v` (ignored when non-gated).
pub fn reference(act: Act, x: f64, v: f64, da: f64) -> (f64, f64, f64) {
    match act {
        Act::Relu2 => {
            let p = x.max(0.0);
            (p * p, if x > 0.0 { 2.0 * x * da } else { 0.0 }, 0.0)
        }
        Act::SwiGlu | Act::SwiGluClamped(_) => {
            let (mut xx, mut vv, mut pg, mut pu) = (x, v, 1.0, 1.0);
            if let Act::SwiGluClamped(l) = act {
                let l = l as f64;
                if x > l {
                    xx = l;
                    pg = 0.0;
                }
                if v > l || v < -l {
                    vv = v.clamp(-l, l);
                    pu = 0.0;
                }
            }
            let sig = 1.0 / (1.0 + (-xx).exp());
            (xx * sig * vv, pg * da * vv * sig * (1.0 + xx * (1.0 - sig)), pu * da * xx * sig)
        }
    }
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    let (r, f) = (97usize, 136usize);
    for dt in [DType::F32, DType::BF16] {
        for act in [Act::SwiGlu, Act::SwiGluClamped(1.5), Act::Relu2] {
            for split in [false, true] {
                if split && !act.gated() {
                    continue;
                }
                let rnd = |v: Vec<f32>| -> Vec<f32> { if dt == DType::BF16 { v.into_iter().map(crate::gpu::round_bf16).collect() } else { v } };
                let w = act.width();
                let mut h = rnd(rand_vec(r * w * f, 1, 4.0));
                if let Act::SwiGluClamped(l) = act {
                    // Values exactly at the limits (gradient passes, as torch.clamp).
                    for i in (0..h.len()).step_by(17) {
                        h[i] = if i % 2 == 0 { l } else { -l };
                    }
                }
                let da = rnd(rand_vec(r * f, 2, 1.0));
                let gda = gpu.upload(&da, &[r, f], dt)?;
                let a = gpu.empty(&[r, f], dt)?;
                let (gx, gv);
                let gh = gpu.upload(&h, &[r, w * f], dt)?;
                let dh = gpu.zeros(&[r, w * f], dt)?;
                let (dgs, dus);
                if split {
                    let gate: Vec<f32> = (0..r).flat_map(|i| h[i * 2 * f..i * 2 * f + f].to_vec()).collect();
                    let up: Vec<f32> = (0..r).flat_map(|i| h[i * 2 * f + f..(i + 1) * 2 * f].to_vec()).collect();
                    gx = gpu.upload(&gate, &[r, f], dt)?;
                    gv = gpu.upload(&up, &[r, f], dt)?;
                    dgs = gpu.empty(&[r, f], dt)?;
                    dus = gpu.empty(&[r, f], dt)?;
                    forward(gpu, act, ActIn::Split(&gx, &gv), &a)?;
                    backward(gpu, act, ActIn::Split(&gx, &gv), &gda, ActIn::Split(&dgs, &dus))?;
                } else {
                    forward(gpu, act, ActIn::Fused(&gh), &a)?;
                    backward(gpu, act, ActIn::Fused(&gh), &gda, ActIn::Fused(&dh))?;
                    (dgs, dus) = (dh.clone(), dh.clone());
                }
                let (mut wa, mut wdg, mut wdu) = (Vec::new(), Vec::new(), Vec::new());
                for i in 0..r {
                    for j in 0..f {
                        let x = h[i * w * f + j] as f64;
                        let v = if act.gated() { h[i * w * f + f + j] as f64 } else { 0.0 };
                        let (aa, g, u) = reference(act, x, v, da[i * f + j] as f64);
                        wa.push(aa as f32);
                        wdg.push(g as f32);
                        wdu.push(u as f32);
                    }
                }
                let (atol, rtol) = if dt == DType::BF16 { (1e-5, 8e-3) } else { (1e-6, 2e-5) };
                // BF16 runs the 16-byte kernels (F = 136): compare with the scalar ones bitwise.
                let scalar = if dt == DType::BF16 {
                    let (a2, dh2) = (gpu.empty(&[r, f], dt)?, gpu.zeros(&[r, w * f], dt)?);
                    set_force_scalar(true);
                    forward(gpu, act, ActIn::Fused(&gh), &a2)?;
                    backward(gpu, act, ActIn::Fused(&gh), &gda, ActIn::Fused(&dh2))?;
                    set_force_scalar(false);
                    let (a1, dh1) = (gpu.empty(&[r, f], dt)?, gpu.zeros(&[r, w * f], dt)?);
                    forward(gpu, act, ActIn::Fused(&gh), &a1)?;
                    backward(gpu, act, ActIn::Fused(&gh), &gda, ActIn::Fused(&dh1))?;
                    Some((gpu.to_vec_f32(&a1)?, gpu.to_vec_f32(&a2)?, gpu.to_vec_f32(&dh1)?, gpu.to_vec_f32(&dh2)?))
                } else {
                    None
                };
                let mut rep = CheckReport::new(format!("{act:?} {} R={r} F={f} {dt}", if split { "split g,u" } else { "fused rows" }));
                rep.compare("a", &gpu.to_vec_f32(&a)?, &wa, atol, rtol);
                if let Some((a1, a2, d1, d2)) = &scalar {
                    rep.compare("a 16B == scalar (bitwise)", a1, a2, 0.0, 0.0);
                    rep.compare("d(gate_up) 16B == scalar (bitwise)", d1, d2, 0.0, 0.0);
                }
                if split {
                    rep.compare("dg", &gpu.to_vec_f32(&dgs)?, &wdg, atol, rtol);
                    rep.compare("du", &gpu.to_vec_f32(&dus)?, &wdu, atol, rtol);
                } else {
                    let got = gpu.to_vec_f32(&dh)?;
                    let gg: Vec<f32> = (0..r).flat_map(|i| got[i * w * f..i * w * f + f].to_vec()).collect();
                    rep.compare("dgate", &gg, &wdg, atol, rtol);
                    if act.gated() {
                        let gu: Vec<f32> = (0..r).flat_map(|i| got[i * w * f + f..(i + 1) * w * f].to_vec()).collect();
                        rep.compare("dup", &gu, &wdu, atol, rtol);
                    }
                }
                let _ = (&dgs, &dus);
                out.push(rep);
            }
        }
    }
    Ok(out)
}

/// Dims: `R`, `F`, `A` (0 SwiGLU, 1 clamped, 2 ReLU²).
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let (r, f) = (args.get("R", 65536), args.get("F", 512));
    let act = [Act::SwiGlu, Act::SwiGluClamped(10.0), Act::Relu2][args.get("A", 0).min(2)];
    let dt = args.dtype;
    let scalar = args.get("SCALAR", 0) == 1;
    set_force_scalar(scalar);
    let w = act.width();
    let h = gpu.upload(&rand_vec(r * w * f, 1, 3.0), &[r, w * f], dt)?;
    let a = gpu.empty(&[r, f], dt)?;
    let dh = gpu.empty(&[r, w * f], dt)?;
    let fw = time_iters(gpu, args.warmup, args.iters, || forward(gpu, act, ActIn::Fused(&h), &a))?;
    let bw = time_iters(gpu, args.warmup, args.iters, || backward(gpu, act, ActIn::Fused(&h), &a, ActIn::Fused(&dh)))?;
    let es = dt.size() as f64;
    set_force_scalar(false);
    let shape = format!("R={r} F={f} {act:?} {dt}{}", if scalar { " scalar" } else { "" });
    Ok(vec![
        BenchReport { name: "forward".into(), shape: shape.clone(), samples_ms: fw, flops: 0.0, bytes: es * ((w + 1) * r * f) as f64 },
        BenchReport { name: "backward".into(), shape, samples_ms: bw, flops: 0.0, bytes: es * ((2 * w + 1) * r * f) as f64 },
    ])
}

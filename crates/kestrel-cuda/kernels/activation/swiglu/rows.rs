//! Row-strided SwiGLU (00.5 C005) with the fused gate_up layout.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `gu` (one gate_up GEMM output; gate = first half, up = second) | `[T, 2F]` | T |
//! | out | `h` | `[T, F]` | T |
//! | saved | `gu` | `[T, 2F]` | T |
//! | backward out | `dgu` (may be `gu` itself, in place) | `[T, 2F]` | T |
//!
//! Layouts of the hosts (HF): Huginn `GatedMLP.fc` → `chunk(2, -1)` (halves, gate first);
//! Llama 4 `Llama4TextExperts.gate_up_proj` → `chunk(2, -1)` (halves, gate first); Qwen3.5 and
//! Llama 4 dense/shared MLP use separate `gate_proj`/`up_proj`: either call the separate form
//! (`ld = F`) or stack the two weights `[2F, D]` (gate rows first) so one GEMM writes the halves
//! layout. Interleaved gate/up is not used by any host and is not implemented.
//! The general entry points take any row views ([`Rows`]).

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor, round_bf16};
use crate::registry::{BenchArgs, BenchReport, CheckReport, rand_vec, time_iters};

pub const MODULE_ROWS: KernelModule = KernelModule {
    dir: super::super::DIR,
    file: "swiglu_rows.cu",
    source: include_str!("swiglu_rows.cu"),
};

/// Rows of a tensor: row `t` starts at element `offset + t * ld`.
#[derive(Clone, Copy, Debug)]
pub struct Rows<'a> {
    pub t: &'a Tensor,
    pub offset: usize,
    pub ld: usize,
}

impl<'a> Rows<'a> {
    pub fn dense(t: &'a Tensor, f: usize) -> Rows<'a> {
        Rows { t, offset: 0, ld: f }
    }
    /// Gate half of a `[T, 2F]` gate_up tensor.
    pub fn gate(gu: &'a Tensor, f: usize) -> Rows<'a> {
        Rows { t: gu, offset: 0, ld: 2 * f }
    }
    /// Up half of a `[T, 2F]` gate_up tensor.
    pub fn up(gu: &'a Tensor, f: usize) -> Rows<'a> {
        Rows { t: gu, offset: f, ld: 2 * f }
    }
    fn ptr(&self) -> u64 {
        self.t.ptr() + (self.offset * self.t.dtype().size()) as u64
    }
    fn validate(&self, rows: usize, f: usize, dtype: DType, what: &str) {
        assert_eq!(self.t.dtype(), dtype, "{what}: dtype");
        assert!(self.offset.is_multiple_of(8) && self.ld.is_multiple_of(8), "{what}: offset/ld must be multiples of 8");
        assert!(self.offset + (rows - 1) * self.ld + f <= self.t.numel(), "{what}: view exceeds tensor");
    }
}

fn grid(gpu: &Gpu, rows: usize, f: usize) -> u32 {
    let sms = gpu.info().multiprocessors.max(1) as usize;
    (rows * f / 8).div_ceil(256).clamp(1, sms * 32) as u32
}

/// `h = silu(g) * u` on row views (`rows` × `f`, F32 or BF16, `f % 8 == 0`).
pub fn forward_rows(gpu: &Gpu, rows: usize, f: usize, g: Rows, u: Rows, h: Rows) -> Result<()> {
    assert!(f.is_multiple_of(8) && rows > 0, "swiglu rows: F % 8 == 0");
    let dt = g.t.dtype();
    g.validate(rows, f, dt, "g");
    u.validate(rows, f, dt, "u");
    h.validate(rows, f, dt, "h");
    let name = match dt {
        DType::F32 => "swiglu_rows_fwd_f32",
        DType::BF16 => "swiglu_rows_fwd_bf16",
        d => panic!("swiglu: {d}"),
    };
    let func = gpu.function(&MODULE_ROWS, name)?;
    gpu.launch(
        &func,
        (grid(gpu, rows, f), 1, 1),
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

/// Backward on row views: `dg`, `du` (overwritten; may be `g`, `u` themselves).
#[allow(clippy::too_many_arguments)]
pub fn backward_rows(gpu: &Gpu, rows: usize, f: usize, g: Rows, u: Rows, dh: Rows, dg: Rows, du: Rows) -> Result<()> {
    assert!(f.is_multiple_of(8) && rows > 0, "swiglu rows: F % 8 == 0");
    let dt = g.t.dtype();
    for (v, w) in [(g, "g"), (u, "u"), (dh, "dh"), (dg, "dg"), (du, "du")] {
        v.validate(rows, f, dt, w);
    }
    let name = match dt {
        DType::F32 => "swiglu_rows_bwd_f32",
        DType::BF16 => "swiglu_rows_bwd_bf16",
        d => panic!("swiglu: {d}"),
    };
    let func = gpu.function(&MODULE_ROWS, name)?;
    gpu.launch(
        &func,
        (grid(gpu, rows, f), 1, 1),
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

/// Fused layout: `h [T, F] = silu(gu[:, :F]) * gu[:, F:]`.
pub fn fused_forward_into(gpu: &Gpu, gu: &Tensor, h: &Tensor) -> Result<()> {
    let f = gu.dim(-1) / 2;
    let rows = gu.rows();
    assert_eq!(h.numel(), rows * f);
    forward_rows(gpu, rows, f, Rows::gate(gu, f), Rows::up(gu, f), Rows::dense(h, f))
}

pub fn fused_forward(gpu: &Gpu, gu: &Tensor) -> Result<Tensor> {
    let mut shape = gu.shape().to_vec();
    *shape.last_mut().unwrap() /= 2;
    let h = gpu.empty(&shape, gu.dtype())?;
    fused_forward_into(gpu, gu, &h)?;
    Ok(h)
}

/// Fused layout backward: `dgu [T, 2F]` = (dgate | dup). `dgu` may be `gu` (in place).
pub fn fused_backward_into(gpu: &Gpu, gu: &Tensor, dh: &Tensor, dgu: &Tensor) -> Result<()> {
    let f = gu.dim(-1) / 2;
    let rows = gu.rows();
    assert_eq!(dgu.numel(), gu.numel());
    assert_eq!(dh.numel(), rows * f);
    backward_rows(
        gpu,
        rows,
        f,
        Rows::gate(gu, f),
        Rows::up(gu, f),
        Rows::dense(dh, f),
        Rows::gate(dgu, f),
        Rows::up(dgu, f),
    )
}

pub fn fused_backward(gpu: &Gpu, gu: &Tensor, dh: &Tensor) -> Result<Tensor> {
    let dgu = gpu.empty(gu.shape(), gu.dtype())?;
    fused_backward_into(gpu, gu, dh, &dgu)?;
    Ok(dgu)
}

/// CPU f64 reference on the halves layout: `(h, dgu)`.
pub fn cpu_fused(gu: &[f32], dh: &[f32], rows: usize, f: usize) -> (Vec<f64>, Vec<f64>) {
    let mut h = vec![0f64; rows * f];
    let mut dgu = vec![0f64; rows * 2 * f];
    for t in 0..rows {
        for j in 0..f {
            let (x, u, d) = (gu[t * 2 * f + j] as f64, gu[t * 2 * f + f + j] as f64, dh[t * f + j] as f64);
            let sig = 1.0 / (1.0 + (-x).exp());
            h[t * f + j] = x * sig * u;
            dgu[t * 2 * f + j] = d * u * sig * (1.0 + x * (1.0 - sig));
            dgu[t * 2 * f + f + j] = d * x * sig;
        }
    }
    (h, dgu)
}

fn f32s(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&a| a as f32).collect()
}

/// Native widths: qwen35 6144, maverick expert/shared 8192 and dense 16384, huginn 17920.
const NATIVE_F: [(&str, usize, usize); 4] =
    [("qwen35", 6144, 2048), ("maverick expert/shared", 8192, 5120), ("maverick dense", 16384, 5120), ("huginn", 17920, 5280)];

pub fn check_rows(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    for (i, &(label, f, _)) in NATIVE_F.iter().enumerate() {
        for (rows, dt) in [(67usize, DType::BF16), (16, DType::F32)] {
            let seed = 300 + 10 * i as u64;
            let q = |v: Vec<f32>| -> Vec<f32> { if dt == DType::BF16 { v.into_iter().map(round_bf16).collect() } else { v } };
            let gu = q(rand_vec(rows * 2 * f, seed, 6.0));
            let dh = q(rand_vec(rows * f, seed + 1, 1.0));
            let (h_ref, dgu_ref) = cpu_fused(&gu, &dh, rows, f);
            let ggu = gpu.upload(&gu, &[rows, 2 * f], dt)?;
            let gdh = gpu.upload(&dh, &[rows, f], dt)?;
            let h = fused_forward(gpu, &ggu)?;
            let dgu = fused_backward(gpu, &ggu, &gdh)?;
            let (atol, rtol) = if dt == DType::BF16 { (1e-5, 8e-3) } else { (1e-6, 2e-5) };
            let mut r = CheckReport::new(format!("fused gate_up {label} T={rows} F={f} {dt} vs CPU f64"));
            let hv = gpu.to_vec_f32(&h)?;
            let dv = gpu.to_vec_f32(&dgu)?;
            r.compare("h", &hv, &f32s(&h_ref), atol, rtol);
            r.compare("dgu (dgate|dup)", &dv, &f32s(&dgu_ref), atol, rtol);
            // Separate layout through the 00 kernel (contiguous g, u): bit-identical.
            let g_sep: Vec<f32> = (0..rows).flat_map(|t| gu[t * 2 * f..t * 2 * f + f].to_vec()).collect();
            let u_sep: Vec<f32> = (0..rows).flat_map(|t| gu[t * 2 * f + f..(t + 1) * 2 * f].to_vec()).collect();
            let (gg, gu_) = (gpu.upload(&g_sep, &[rows, f], dt)?, gpu.upload(&u_sep, &[rows, f], dt)?);
            let h0 = super::forward(gpu, &gg, &gu_)?;
            let (dg0, du0) = super::backward(gpu, &gg, &gu_, &gdh)?;
            let d0: Vec<f32> = {
                let (a, b) = (gpu.to_vec_f32(&dg0)?, gpu.to_vec_f32(&du0)?);
                (0..rows).flat_map(|t| a[t * f..(t + 1) * f].iter().chain(&b[t * f..(t + 1) * f]).copied().collect::<Vec<_>>()).collect()
            };
            r.compare("h == 00 kernel (separate g, u)", &hv, &gpu.to_vec_f32(&h0)?, 0.0, 0.0);
            r.compare("dgu == 00 kernel (separate g, u)", &dv, &d0, 0.0, 0.0);
            // Separate-layout views of this kernel and in-place backward: bit-identical.
            let h1 = gpu.empty(&[rows, f], dt)?;
            forward_rows(gpu, rows, f, Rows::dense(&gg, f), Rows::dense(&gu_, f), Rows::dense(&h1, f))?;
            r.compare("h separate views", &gpu.to_vec_f32(&h1)?, &hv, 0.0, 0.0);
            fused_backward_into(gpu, &ggu, &gdh, &ggu)?;
            r.compare("dgu in place", &gpu.to_vec_f32(&ggu)?, &dv, 0.0, 0.0);
            out.push(r);
        }
    }
    // HF modules (Huginn GatedMLP chunk, Llama 4 experts chunk, Qwen3.5 separate) on CPU.
    for c in crate::ops::norm::rmsnorm::golden::cases("swiglu") {
        let (rows, f) = (c.num("rows"), c.num("f"));
        let (gu, dh) = c.swiglu_inputs();
        let h = fused_forward(gpu, &gpu.upload(&gu, &[rows, 2 * f], DType::BF16)?)?;
        let ggu = gpu.upload_f32(&gu, &[rows, 2 * f])?;
        let dgu = fused_backward(gpu, &ggu, &gpu.upload_f32(&dh, &[rows, f])?)?;
        let hv = gpu.to_vec_f32(&h)?;
        let same = hv.iter().zip(&c.y).filter(|(a, b)| a == b).count();
        let mut r = CheckReport::new(format!(
            "HF golden {} ({}) T={rows} F={f}: h BF16 bit-equal {same}/{} (HF rounds silu(g) to BF16 first)",
            c.get("name"),
            c.get("layout"),
            hv.len()
        ));
        r.compare("h vs HF BF16 (<= 1 ulp + HF's extra rounding)", &hv, &c.y, 1e-5, 1.6e-2);
        let got = crate::ops::norm::rmsnorm::golden::pick(&gpu.to_vec_f32(&dgu)?, &c.dx_idx());
        r.compare("dgu F32 vs HF FP32 autograd (sampled)", &got, &c.dx, 1e-6, 2e-5);
        out.push(r);
    }
    Ok(out)
}

/// Native sweep (no `--dims`): F ∈ {6144, 8192, 16384, 17920} × T ∈ {128, 8192}: fused layout,
/// the 00 separate kernel, and (T = 8192) the adjacent cuBLAS projections for scale. With
/// `T=..,F=..` one shape (fused and 00 kernel).
pub fn bench_rows(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    use crate::ops::gemm::cublas;
    let dt = args.dtype;
    let one = args.dims.iter().any(|(k, _)| k == "F" || k == "T");
    let shapes: Vec<(&str, usize, usize, usize)> = if one {
        vec![("custom", args.get("T", 8192), args.get("F", 6144), args.get("D", 0))]
    } else {
        NATIVE_F.iter().flat_map(|&(l, f, d)| [(l, 128usize, f, d), (l, 8192, f, d)]).collect()
    };
    let mut out = Vec::new();
    for (label, t, f, d) in shapes {
        let n = t * f;
        let es = dt.size() as f64;
        let gu = gpu.upload(&rand_vec(2 * n, 1, 3.0), &[t, 2 * f], dt)?;
        let h = gpu.empty(&[t, f], dt)?;
        let dh = gpu.upload(&rand_vec(n, 2, 1.0), &[t, f], dt)?;
        let dgu = gpu.empty(&[t, 2 * f], dt)?;
        let shape = format!("{label} T={t} F={f} {dt}");
        let fwd = time_iters(gpu, args.warmup, args.iters, || fused_forward_into(gpu, &gu, &h))?;
        let bwd = time_iters(gpu, args.warmup, args.iters, || fused_backward_into(gpu, &gu, &dh, &dgu))?;
        out.push(BenchReport { name: "fused gate_up forward".into(), shape: shape.clone(), samples_ms: fwd, flops: 0.0, bytes: 3.0 * n as f64 * es });
        out.push(BenchReport { name: "fused gate_up backward".into(), shape: shape.clone(), samples_ms: bwd, flops: 0.0, bytes: 5.0 * n as f64 * es });
        let g = gpu.upload(&rand_vec(n, 3, 3.0), &[t, f], dt)?;
        let u = gpu.upload(&rand_vec(n, 4, 3.0), &[t, f], dt)?;
        let (dg, du) = (gpu.empty(&[t, f], dt)?, gpu.empty(&[t, f], dt)?);
        let fwd = time_iters(gpu, args.warmup, args.iters, || super::forward_into(gpu, &g, &u, &h))?;
        let bwd = time_iters(gpu, args.warmup, args.iters, || super::backward_into(gpu, &g, &u, &dh, &dg, &du))?;
        out.push(BenchReport { name: "00 separate forward".into(), shape: shape.clone(), samples_ms: fwd, flops: 0.0, bytes: 3.0 * n as f64 * es });
        out.push(BenchReport { name: "00 separate backward".into(), shape: shape.clone(), samples_ms: bwd, flops: 0.0, bytes: 5.0 * n as f64 * es });
        if d > 0 && t == 8192 && dt == DType::BF16 {
            // Adjacent projections (cuBLAS, BF16, FP32 accumulate): gate_up [T,D]x[D,2F], down [T,F]x[F,D].
            let x = gpu.upload(&rand_vec(t * d, 5, 1.0), &[t, d], dt)?;
            let w_gu = gpu.upload(&rand_vec(2 * f * d, 6, 0.02), &[2 * f, d], dt)?;
            let w_dn = gpu.upload(&rand_vec(d * f, 7, 0.02), &[d, f], dt)?;
            let y = gpu.empty(&[t, d], dt)?;
            let s_gu = time_iters(gpu, args.warmup, args.iters, || cublas::forward(gpu, "gate_up", &x, &w_gu, &gu))?;
            let s_dn = time_iters(gpu, args.warmup, args.iters, || cublas::forward(gpu, "down", &h, &w_dn, &y))?;
            let fl = 2.0 * t as f64 * d as f64;
            out.push(BenchReport { name: format!("context: gate_up GEMM D={d}"), shape: shape.clone(), samples_ms: s_gu, flops: fl * 2.0 * f as f64, bytes: 0.0 });
            out.push(BenchReport { name: format!("context: down GEMM D={d}"), shape, samples_ms: s_dn, flops: fl * f as f64, bytes: 0.0 });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::norm::rmsnorm::golden;

    /// The halves layout (gate first) reproduces the HF modules: Huginn `GatedMLP`
    /// (`fc(x).chunk(2)`), Llama 4 experts (`gate_up.chunk(2)`), Qwen3.5 separate projections.
    /// Swapping the halves does not.
    #[test]
    fn halves_layout_matches_hf() {
        let cases = golden::cases("swiglu");
        assert_eq!(cases.len(), 3);
        for c in &cases {
            let (rows, f) = (c.num("rows"), c.num("f"));
            let (gu, dh) = c.swiglu_inputs();
            let (h, dgu) = cpu_fused(&gu, &dh, rows, f);
            // HF BF16 rounds silu(g) to BF16 before the product: allow that plus our rounding.
            let close = |a: f64, b: f32| (a - b as f64).abs() <= 1.2e-2 * (b as f64).abs() + 1e-6;
            assert!(h.iter().zip(&c.y).all(|(a, b)| close(*a, *b)), "{}: h", c.get("name"));
            let swapped: Vec<f32> = (0..rows)
                .flat_map(|t| [&gu[t * 2 * f + f..(t + 1) * 2 * f], &gu[t * 2 * f..t * 2 * f + f]].concat())
                .collect();
            let (hs, _) = cpu_fused(&swapped, &dh, rows, f);
            let bad = hs.iter().zip(&c.y).filter(|(a, b)| !close(**a, **b)).count();
            assert!(bad > h.len() / 2, "{}: swapped halves not detected", c.get("name"));
            let dgu = golden::pick(&f32s(&dgu), &c.dx_idx());
            for (a, b) in dgu.iter().zip(&c.dx) {
                assert!((a - b).abs() <= 1e-6 + 1e-5 * b.abs(), "{}: dgu {a} vs HF {b}", c.get("name"));
            }
        }
    }
}

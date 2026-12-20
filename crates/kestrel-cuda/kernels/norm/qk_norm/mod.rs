//! `norm/qk_norm` (00.5 C002): per-head RMSNorm over `head_dim` of q or k (and Gemma 4's
//! weight-free v_norm), backward included. Thin layer over the general kernel of
//! [`crate::ops::norm::rmsnorm`] (`rmsnorm_ex.cu`, warp per head for `head_dim <= 512`).
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `x` = q or k, a view of `[T, H, Dh]` (dense, or strided inside a fused projection output) | `[T, H*Dh]` | BF16 (or F32) |
//! | in | `w` (optional) | `[Dh]`, shared by all heads | F32 |
//! | out | `y` (view) | `[T, H*Dh]` | BF16 (or F32) |
//! | saved | `rstd` | `[T*H]` | F32 |
//!
//! Backward reads `dy`, `x`, `w`, `rstd`; writes or accumulates `dx` (a view, e.g. back into
//! the gradient of the fused q|gate projection output) and `dw` `[Dh]` (F32, reduced over T×H).
//!
//! Host settings ([`NormSpec`] presets): Gemma 4 q_norm/k_norm `GEMMA4` (`w`, eps 1e-6,
//! cast after weight) and v_norm with no weight; Qwen3.5 q_norm/k_norm `QWEN35` (`1 + w`),
//! q read from the q_proj output laid out `[T, H, 2*Dh]` = per head `q | gate`
//! ([`qwen35_q_view`]). Not fused with RoPE (that is `position/rope`'s business).

use crate::gpu::{DType, Gpu, Result, Tensor};
use crate::ops::norm::rmsnorm::{
    self, Groups, NormSpec, Strided, Weight, backward_general, cpu_backward_hint, cpu_forward_hint,
    forward_general, quantize,
};
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "per-head RMSNorm of q/k [T,H*Dh] (strided views ok), w [Dh] shared (w or 1+w) or none; BF16 in/out, saves rstd [T*H]; dq/dk + dw reduced over T*H",
    modules: &[&rmsnorm::MODULE_EX],
    check: Some(check),
    bench: Some(bench),
};

/// Dense `[rows, heads*head_dim]` view.
pub fn dense(t: &Tensor, rows: usize, heads: usize, head_dim: usize) -> Strided<'_> {
    Strided::dense(t, Groups { rows, heads, group: head_dim })
}

/// The q part of a Qwen3.5 / Qwen4 `q_proj` output `[T, H, 2*Dh]` (per head: q then gate).
pub fn qwen35_q_view(q_gate: &Tensor, heads: usize, head_dim: usize) -> Strided<'_> {
    Strided { t: q_gate, offset: 0, row_stride: heads * 2 * head_dim, head_stride: 2 * head_dim }
}

/// The gate part of a Qwen3.5 / Qwen4 `q_proj` output (for the model's output gate).
pub fn qwen35_gate_view(q_gate: &Tensor, heads: usize, head_dim: usize) -> Strided<'_> {
    Strided { t: q_gate, offset: head_dim, row_stride: heads * 2 * head_dim, head_stride: 2 * head_dim }
}

/// `y = rmsnorm_per_head(x) * w_eff` for `rows` tokens of `heads` heads of `head_dim`.
#[allow(clippy::too_many_arguments)]
pub fn forward(
    gpu: &Gpu,
    rows: usize,
    heads: usize,
    head_dim: usize,
    spec: &NormSpec,
    x: Strided,
    w: Option<&Tensor>,
    y: Strided,
    rstd: &Tensor,
) -> Result<()> {
    let g = Groups { rows, heads, group: head_dim };
    forward_general(gpu, g, spec, x, w.map_or(Weight::None, Weight::Shared), y, rstd, None)
}

/// Backward of [`forward`]: `dx` (+)= …, `dw` `[Dh]` (+)= Σ over tokens and heads.
#[allow(clippy::too_many_arguments)]
pub fn backward(
    gpu: &Gpu,
    rows: usize,
    heads: usize,
    head_dim: usize,
    spec: &NormSpec,
    dy: Strided,
    x: Strided,
    w: Option<&Tensor>,
    rstd: &Tensor,
    dx: Strided,
    accumulate_dx: bool,
    dw: Option<&Tensor>,
    accumulate_dw: bool,
) -> Result<()> {
    let g = Groups { rows, heads, group: head_dim };
    let wt = w.map_or(Weight::None, Weight::Shared);
    backward_general(gpu, g, spec, dy, x, wt, rstd, dx, accumulate_dx, dw, accumulate_dw)
}

const B: DType = DType::BF16;
const F: DType = DType::F32;

struct Case {
    label: &'static str,
    spec: NormSpec,
    rows: usize,
    heads: usize,
    dh: usize,
    weight: bool,
    /// Read q from a `[T, H, 2*Dh]` q|gate buffer and write dq back into it.
    q_gate: bool,
    accumulate_dx: bool,
}

fn run_case(gpu: &Gpu, c: &Case, seed: u64) -> Result<CheckReport> {
    let g = Groups { rows: c.rows, heads: c.heads, group: c.dh };
    let n = g.count() * c.dh;
    let x = quantize(&rand_vec(n, seed, 3.0), B);
    let dy = quantize(&rand_vec(n, seed + 1, 1.0), B);
    let wv: Vec<f32> = rand_vec(c.dh, seed + 2, 1.0)
        .iter()
        .map(|v| if c.spec.offset != 0.0 { 0.5 * v } else { 1.0 + 0.5 * v })
        .collect();
    let w = c.weight.then_some(wv.as_slice());
    let gw = if c.weight { Some(gpu.upload_f32(&wv, &[c.dh])?) } else { None };
    let gy = gpu.empty(&[c.rows, c.heads * c.dh], B)?;
    let grstd = gpu.empty(&[g.count()], F)?;
    let gdy = gpu.upload(&dy, &[c.rows, c.heads * c.dh], B)?;
    let wbase = rand_vec(c.dh, seed + 4, 0.5);
    let gdw = if c.weight { Some(gpu.upload_f32(&wbase, &[c.dh])?) } else { None };
    // The rstd-dependent BF16 roundings (DeepSeek's rstd cast) take the kernel's rstd, checked
    // separately to 2e-6: an f64-vs-f32 ulp could otherwise flip a BF16 rounding.
    {
        let gx0 = gpu.upload(&x, &[c.rows, c.heads * c.dh], B)?;
        forward(gpu, c.rows, c.heads, c.dh, &c.spec, dense(&gx0, c.rows, c.heads, c.dh), gw.as_ref(), dense(&gy, c.rows, c.heads, c.dh), &grstd)?;
    }
    let hint = gpu.to_vec_f32(&grstd)?;
    let (y_ref, rstd_ref) = cpu_forward_hint(&x, w, false, g, &c.spec, true, true, Some(&hint));
    let (dx_ref, dw_ref) = cpu_backward_hint(&dy, &x, w, false, g, &c.spec, true, true, Some(&hint));
    let mut r = CheckReport::new(format!(
        "{} T={} H={} Dh={} weight={} offset={} q|gate={} dx+={}",
        c.label, c.rows, c.heads, c.dh, c.weight, c.spec.offset, c.q_gate, c.accumulate_dx
    ));
    let (dx_got, dx_want) = if c.q_gate {
        // q|gate buffer: q from the first half of each head's 2*Dh slot, gate untouched.
        let gate = quantize(&rand_vec(n, seed + 5, 1.0), B);
        let mut qg = vec![0f32; 2 * n];
        for gi in 0..g.count() {
            qg[gi * 2 * c.dh..gi * 2 * c.dh + c.dh].copy_from_slice(&x[gi * c.dh..(gi + 1) * c.dh]);
            qg[gi * 2 * c.dh + c.dh..(gi + 1) * 2 * c.dh].copy_from_slice(&gate[gi * c.dh..(gi + 1) * c.dh]);
        }
        let gqg = gpu.upload(&qg, &[c.rows, 2 * c.heads * c.dh], B)?;
        forward(gpu, c.rows, c.heads, c.dh, &c.spec, qwen35_q_view(&gqg, c.heads, c.dh), gw.as_ref(), dense(&gy, c.rows, c.heads, c.dh), &grstd)?;
        // d(q|gate): gate half holds the gate gradient (kept), q half gets dq.
        let dgate = quantize(&rand_vec(n, seed + 6, 1.0), B);
        let base = quantize(&rand_vec(n, seed + 3, 0.5), B);
        let mut dqg = vec![0f32; 2 * n];
        for gi in 0..g.count() {
            let q = &mut dqg[gi * 2 * c.dh..gi * 2 * c.dh + c.dh];
            if c.accumulate_dx {
                q.copy_from_slice(&base[gi * c.dh..(gi + 1) * c.dh]);
            } else {
                q.fill(1e30); // must be overwritten
            }
            dqg[gi * 2 * c.dh + c.dh..(gi + 1) * 2 * c.dh].copy_from_slice(&dgate[gi * c.dh..(gi + 1) * c.dh]);
        }
        let gdqg = gpu.upload(&dqg, &[c.rows, 2 * c.heads * c.dh], B)?;
        backward(
            gpu,
            c.rows,
            c.heads,
            c.dh,
            &c.spec,
            dense(&gdy, c.rows, c.heads, c.dh),
            qwen35_q_view(&gqg, c.heads, c.dh),
            gw.as_ref(),
            &grstd,
            qwen35_q_view(&gdqg, c.heads, c.dh),
            c.accumulate_dx,
            gdw.as_ref(),
            true,
        )?;
        let got = gpu.to_vec_f32(&gdqg)?;
        let mut want = vec![0f32; 2 * n];
        for gi in 0..g.count() {
            for i in 0..c.dh {
                let add = if c.accumulate_dx { base[gi * c.dh + i] } else { 0.0 };
                want[gi * 2 * c.dh + i] = dx_ref[gi * c.dh + i] + add;
                want[gi * 2 * c.dh + c.dh + i] = dgate[gi * c.dh + i];
            }
        }
        // The q|gate input must be untouched too.
        r.compare("q|gate input unchanged", &gpu.to_vec_f32(&gqg)?, &qg, 0.0, 0.0);
        (got, want)
    } else {
        let gx = gpu.upload(&x, &[c.rows, c.heads * c.dh], B)?;
        forward(gpu, c.rows, c.heads, c.dh, &c.spec, dense(&gx, c.rows, c.heads, c.dh), gw.as_ref(), dense(&gy, c.rows, c.heads, c.dh), &grstd)?;
        let base = if c.accumulate_dx { quantize(&rand_vec(n, seed + 3, 0.5), B) } else { vec![0.0; n] };
        let gdx = gpu.upload(&base, &[c.rows, c.heads * c.dh], B)?;
        backward(
            gpu,
            c.rows,
            c.heads,
            c.dh,
            &c.spec,
            dense(&gdy, c.rows, c.heads, c.dh),
            dense(&gx, c.rows, c.heads, c.dh),
            gw.as_ref(),
            &grstd,
            dense(&gdx, c.rows, c.heads, c.dh),
            c.accumulate_dx,
            gdw.as_ref(),
            true,
        )?;
        let want = dx_ref.iter().zip(&base).map(|(a, b)| a + b).collect();
        (gpu.to_vec_f32(&gdx)?, want)
    };
    let (a, rt) = rmsnorm::y_tol(B);
    r.compare("y", &gpu.to_vec_f32(&gy)?, &y_ref, a, rt);
    r.compare("rstd", &gpu.to_vec_f32(&grstd)?, &rstd_ref, 0.0, 2e-6);
    let (a, rt) = rmsnorm::dx_tol(B);
    r.compare(if c.q_gate { "d(q|gate): dq, dgate kept" } else { "dx" }, &dx_got, &dx_want, a, rt);
    if let (Some(gdw), Some(dw_ref)) = (gdw.as_ref(), dw_ref) {
        let want: Vec<f32> = dw_ref.iter().zip(&wbase).map(|(a, b)| a + b).collect();
        let (a, rt) = rmsnorm::dw_tol(g.count());
        r.compare("dw(+=) over T*H", &gpu.to_vec_f32(gdw)?, &want, a, rt);
    }
    Ok(r)
}

fn cases() -> Vec<Case> {
    let c = |label, spec, rows, heads, dh, weight, q_gate, accumulate_dx| Case {
        label,
        spec,
        rows,
        heads,
        dh,
        weight,
        q_gate,
        accumulate_dx,
    };
    let (g4, q35, q4) = (NormSpec::GEMMA4, NormSpec::QWEN35, NormSpec::QWEN4);
    vec![
        // gemma: local [8, 1, 256], global [8, 1, 512]; v_norm without weight.
        c("gemma local q_norm", g4, 300, 8, 256, true, false, false),
        c("gemma local k_norm", g4, 300, 1, 256, true, false, true),
        c("gemma local v_norm", g4, 300, 1, 256, false, false, false),
        c("gemma global q_norm", g4, 300, 8, 512, true, false, false),
        c("gemma global k_norm", g4, 300, 1, 512, true, false, false),
        c("gemma global v_norm", g4, 300, 1, 512, false, false, true),
        // qwen35: [8, 2, 256], q inside the q|gate projection output, (1 + w).
        c("qwen35 q_norm (q|gate view)", q35, 300, 8, 256, true, true, false),
        c("qwen35 q_norm (q|gate view, dq+=)", q35, 129, 8, 256, true, true, true),
        c("qwen35 k_norm", q35, 300, 2, 256, true, false, false),
        c("qwen35 q_norm dense", q35, 128, 8, 256, true, false, false),
        // Extra (not C002 hosts): qwen4 [16, 2, 256] q|gate, index q/k Dh 128; DeepSeek q_b_norm
        // [64 heads, 512] weight-free with rstd cast to BF16; Huginn head 96.
        c("qwen4 q_norm (q|gate view)", q4, 100, 16, 256, true, true, false),
        c("qwen4 index q_layernorm", q4, 100, 4, 128, true, false, false),
        c("deepseek q_b_norm", NormSpec::DEEPSEEK_V4_UNWEIGHTED, 40, 64, 512, false, false, false),
        c("head 96", g4, 77, 55, 96, true, false, false),
    ]
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    for (i, c) in cases().iter().enumerate() {
        out.push(run_case(gpu, c, 500 + 10 * i as u64)?);
    }
    // Against the HF modules themselves (per-head layouts of the golden file).
    out.extend(rmsnorm::check_hf_golden(gpu, |c| c.num("heads") > 1 && c.get("weight") != "wfull")?);
    out.extend(rmsnorm::check_hf_golden(gpu, |c| c.get("name") == "gemma4_v_h1_d256")?);
    Ok(out)
}

/// Default: gemma local/global and qwen35 geometries at T = 8192 (`--dims T=..,H=..,DH=..,Q=1`
/// for one shape; `Q=1` reads q from the q|gate layout).
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let t = args.get("T", 8192);
    let shapes: Vec<(&str, NormSpec, usize, usize, bool)> = if args.dims.iter().any(|(k, _)| k == "H") {
        vec![("custom", NormSpec::QWEN35, args.get("H", 8), args.get("DH", 256), args.get("Q", 0) == 1)]
    } else {
        vec![
            ("gemma local q", NormSpec::GEMMA4, 8, 256, false),
            ("gemma global q", NormSpec::GEMMA4, 8, 512, false),
            ("gemma global k", NormSpec::GEMMA4, 1, 512, false),
            ("qwen35 q (q|gate)", NormSpec::QWEN35, 8, 256, true),
            ("qwen35 k", NormSpec::QWEN35, 2, 256, false),
        ]
    };
    let mut out = Vec::new();
    for (label, spec, h, dh, qg) in shapes {
        let n = t * h * dh;
        let src = gpu.upload(&rand_vec(if qg { 2 * n } else { n }, 1, 2.0), &[t, if qg { 2 * h * dh } else { h * dh }], B)?;
        let x = if qg { qwen35_q_view(&src, h, dh) } else { dense(&src, t, h, dh) };
        let w = gpu.upload_f32(&rand_vec(dh, 2, 0.5), &[dh])?;
        let y = gpu.empty(&[t, h * dh], B)?;
        let rstd = gpu.empty(&[t * h], F)?;
        let dy = gpu.upload(&rand_vec(n, 3, 1.0), &[t, h * dh], B)?;
        let dsrc = gpu.empty(src.shape(), B)?;
        let dx = if qg { qwen35_q_view(&dsrc, h, dh) } else { dense(&dsrc, t, h, dh) };
        let dw = gpu.zeros(&[dh], F)?;
        let shape = format!("{label} T={t} H={h} Dh={dh}");
        let fwd = time_iters(gpu, args.warmup, args.iters, || {
            forward(gpu, t, h, dh, &spec, x, Some(&w), dense(&y, t, h, dh), &rstd)
        })?;
        let bwd = time_iters(gpu, args.warmup, args.iters, || {
            backward(gpu, t, h, dh, &spec, dense(&dy, t, h, dh), x, Some(&w), &rstd, dx, false, Some(&dw), true)
        })?;
        let nb = n as f64 * 2.0;
        out.push(BenchReport { name: "forward".into(), shape: shape.clone(), samples_ms: fwd, flops: 0.0, bytes: 2.0 * nb });
        out.push(BenchReport { name: "backward (dx, dw)".into(), shape, samples_ms: bwd, flops: 0.0, bytes: 3.0 * nb });
    }
    Ok(out)
}

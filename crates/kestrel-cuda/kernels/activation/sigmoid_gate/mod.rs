//! `activation/sigmoid_gate` (C038, Qwen3.5 / Qwen4 gated attention output):
//! `y = att * sigmoid(gate)`, the gate taken from the `q_proj` output.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `att`: attention output, heads concatenated (dense) | `[T, Hq*Dh]` | BF16 or F32 |
//! | in | `qg`: `q_proj` output, per head `q (Dh) \| gate (Dh)` (dense) | `[T, Hq, 2*Dh]` | same |
//! | out | `y` (dense) | `[T, Hq*Dh]` | same |
//! | saved | none beyond the inputs: backward rereads `att` and `qg` | | |
//!
//! Backward reads `dy` `[T, Hq*Dh]`, `att`, `qg`; overwrites `datt` `[T, Hq*Dh]` (dense) and the
//! gate half of each head of `dqg` `[T, Hq, 2*Dh]`. The q half of `dqg` is never touched (it is
//! `norm/qk_norm`'s backward output), so the two can run in either order.
//!
//! HF (`Qwen3_5Attention.forward`, autocast BF16): `attn_output * torch.sigmoid(gate)` on BF16
//! tensors, so `s = bf16(sigmoid(gate))`, `y = bf16(att * s)`; autograd (FP32 opmath, BF16
//! tensors): `datt = bf16(dy * s)`, `dgate = bf16(bf16(dy * att) * (1 - s) * s)`. The kernels
//! reproduce exactly these rounding points (F32 inputs: same math, no rounding).
//!
//! Needs `Dh % 8 == 0` (16-byte vectors). One elementwise kernel each way.

#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
mod golden;

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor, round_bf16};
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "sigmoid_gate.cu",
    source: include_str!("sigmoid_gate.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "y = att * sigmoid(gate), gate = 2nd half of each head of q_proj out [T,Hq,2Dh]; att,y [T,Hq*Dh] BF16|F32 (HF BF16 roundings); bwd datt + gate half of dqg; no saved state",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

fn grid(gpu: &Gpu, n8: usize) -> u32 {
    let cap = gpu.info().multiprocessors.max(1) as usize * 16;
    n8.div_ceil(256).clamp(1, cap) as u32
}

fn validate(t: usize, hq: usize, dh: usize, dense: &[(&Tensor, &str)], qg: &[(&Tensor, &str)]) -> DType {
    assert!(t > 0 && hq > 0 && dh.is_multiple_of(8), "sigmoid_gate: T={t} Hq={hq} Dh={dh} (Dh % 8 == 0)");
    let dt = dense[0].0.dtype();
    assert!(matches!(dt, DType::BF16 | DType::F32), "sigmoid_gate: dtype {dt}");
    for (x, w) in dense {
        assert_eq!((x.numel(), x.dtype()), (t * hq * dh, dt), "sigmoid_gate: {w} must be [T, Hq*Dh] {dt}");
    }
    for (x, w) in qg {
        assert_eq!((x.numel(), x.dtype()), (2 * t * hq * dh, dt), "sigmoid_gate: {w} must be [T, Hq, 2*Dh] {dt}");
    }
    for x in dense.iter().chain(qg) {
        assert!(x.0.ptr().is_multiple_of(16), "sigmoid_gate: {} not 16-byte aligned", x.1);
    }
    dt
}

/// `y = att * sigmoid(gate)` (see the module table).
pub fn forward(gpu: &Gpu, t: usize, hq: usize, dh: usize, att: &Tensor, qg: &Tensor, y: &Tensor) -> Result<()> {
    let dt = validate(t, hq, dh, &[(att, "att"), (y, "y")], &[(qg, "qg")]);
    let name = if dt == DType::BF16 { "sigmoid_gate_fwd_bf16" } else { "sigmoid_gate_fwd_f32" };
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(
        &f,
        (grid(gpu, t * hq * dh / 8), 1, 1),
        (256, 1, 1),
        0,
        &Args::new().ptr(att).ptr(qg).ptr(y).i64(t as i64).i32(hq as i32).i32(dh as i32),
    )
}

/// Backward: overwrites `datt` and the gate half of `dqg` (the q half is left as is).
#[allow(clippy::too_many_arguments)]
pub fn backward(
    gpu: &Gpu,
    t: usize,
    hq: usize,
    dh: usize,
    dy: &Tensor,
    att: &Tensor,
    qg: &Tensor,
    datt: &Tensor,
    dqg: &Tensor,
) -> Result<()> {
    let dt = validate(t, hq, dh, &[(dy, "dy"), (att, "att"), (datt, "datt")], &[(qg, "qg"), (dqg, "dqg")]);
    let name = if dt == DType::BF16 { "sigmoid_gate_bwd_bf16" } else { "sigmoid_gate_bwd_f32" };
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(
        &f,
        (grid(gpu, t * hq * dh / 8), 1, 1),
        (256, 1, 1),
        0,
        &Args::new().ptr(dy).ptr(att).ptr(qg).ptr(datt).ptr(dqg).i64(t as i64).i32(hq as i32).i32(dh as i32),
    )
}

// ------------------------------------------------------------------------------ checks

fn quant(v: Vec<f32>, dt: DType) -> Vec<f32> {
    if dt == DType::BF16 { v.into_iter().map(round_bf16).collect() } else { v }
}

/// CPU reference with HF's rounding points. `s_bf16`: for BF16, the device's `bf16(sigmoid)`
/// (obtained by a forward with `att = 1`), checked separately against f64 to one BF16 ulp, so
/// that an f64-vs-f32 difference never flips a BF16 rounding of `s` (which would move `1 - s`
/// by a whole ulp of `s`). Returns `(y, datt, dqg_gate_half)` as flat `[T, Hq*Dh]`.
fn reference(att: &[f32], gate: &[f32], dy: &[f32], s_bf16: Option<&[f32]>) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = att.len();
    let (mut y, mut da, mut dg) = (vec![0f32; n], vec![0f32; n], vec![0f32; n]);
    for i in 0..n {
        let (a, g, d) = (att[i] as f64, gate[i] as f64, dy[i] as f64);
        match s_bf16 {
            Some(sb) => {
                let s = sb[i] as f64;
                y[i] = round_bf16((a * s) as f32);
                da[i] = round_bf16((d * s) as f32);
                let ds = round_bf16((d * a) as f32) as f64;
                dg[i] = round_bf16((ds * (1.0 - s) * s) as f32);
            }
            None => {
                let s = 1.0 / (1.0 + (-g).exp());
                y[i] = (a * s) as f32;
                da[i] = (d * s) as f32;
                dg[i] = (d * a * (1.0 - s) * s) as f32;
            }
        }
    }
    (y, da, dg)
}

/// `[T, Hq*Dh]` gate values → `[T, Hq, 2*Dh]` with the given q-half values.
fn interleave(q: &[f32], gate: &[f32], dh: usize) -> Vec<f32> {
    let heads = q.len() / dh;
    let mut out = vec![0f32; 2 * q.len()];
    for g in 0..heads {
        out[g * 2 * dh..g * 2 * dh + dh].copy_from_slice(&q[g * dh..(g + 1) * dh]);
        out[g * 2 * dh + dh..(g + 1) * 2 * dh].copy_from_slice(&gate[g * dh..(g + 1) * dh]);
    }
    out
}

fn split(qg: &[f32], dh: usize) -> (Vec<f32>, Vec<f32>) {
    let heads = qg.len() / (2 * dh);
    let (mut q, mut g) = (Vec::with_capacity(heads * dh), Vec::with_capacity(heads * dh));
    for h in 0..heads {
        q.extend_from_slice(&qg[h * 2 * dh..h * 2 * dh + dh]);
        g.extend_from_slice(&qg[h * 2 * dh + dh..(h + 1) * 2 * dh]);
    }
    (q, g)
}

fn run_case(gpu: &Gpu, dt: DType, t: usize, hq: usize, dh: usize, seed: u64) -> Result<CheckReport> {
    let n = t * hq * dh;
    let att = quant(rand_vec(n, seed, 3.0), dt);
    let gate = quant(rand_vec(n, seed + 1, 8.0), dt);
    let q = quant(rand_vec(n, seed + 2, 1.0), dt);
    let dy = quant(rand_vec(n, seed + 3, 1.0), dt);
    let qg = interleave(&q, &gate, dh);
    let (gatt, gqg, gdy) = (gpu.upload(&att, &[t, hq * dh], dt)?, gpu.upload(&qg, &[t, 2 * hq * dh], dt)?, gpu.upload(&dy, &[t, hq * dh], dt)?);
    let gy = gpu.empty(&[t, hq * dh], dt)?;
    let mut r = CheckReport::new(format!("{dt} T={t} Hq={hq} Dh={dh}"));
    let s_hint = if dt == DType::BF16 {
        let ones = gpu.upload(&vec![1.0; n], &[t, hq * dh], dt)?;
        forward(gpu, t, hq, dh, &ones, &gqg, &gy)?;
        let s = gpu.to_vec_f32(&gy)?;
        let want: Vec<f32> = gate.iter().map(|&g| (1.0 / (1.0 + (-(g as f64)).exp())) as f32).collect();
        r.compare("bf16(sigmoid(gate)) vs f64 (1 BF16 ulp)", &s, &want, 1e-7, 4.0e-3);
        Some(s)
    } else {
        None
    };
    let (y_ref, da_ref, dg_ref) = reference(&att, &gate, &dy, s_hint.as_deref());
    forward(gpu, t, hq, dh, &gatt, &gqg, &gy)?;
    // dqg: q half pre-filled with a sentinel that must survive, gate half with garbage.
    let sentinel = quant(rand_vec(n, seed + 4, 7.0), dt);
    let dqg0 = interleave(&sentinel, &vec![1e30; n], dh);
    let gdqg = gpu.upload(&dqg0, &[t, 2 * hq * dh], dt)?;
    let gdatt = gpu.upload(&vec![1e30; n], &[t, hq * dh], dt)?;
    backward(gpu, t, hq, dh, &gdy, &gatt, &gqg, &gdatt, &gdqg)?;
    let (dq_got, dg_got) = split(&gpu.to_vec_f32(&gdqg)?, dh);
    let (atol, rtol) = if dt == DType::BF16 { (1e-30, 8e-3) } else { (1e-6, 1e-5) };
    r.compare("y", &gpu.to_vec_f32(&gy)?, &y_ref, atol, rtol);
    r.compare("datt", &gpu.to_vec_f32(&gdatt)?, &da_ref, atol, rtol);
    r.compare("dgate (gate half of dqg)", &dg_got, &dg_ref, atol, rtol);
    r.compare("q half of dqg untouched", &dq_got, &sentinel, 0.0, 0.0);
    r.compare("qg input untouched", &gpu.to_vec_f32(&gqg)?, &qg, 0.0, 0.0);
    Ok(r)
}

/// Central finite differences of `L = Σ w ⊙ y` on the F32 path (device forward only) against
/// the device backward, at a few positions of `att` and `gate`.
fn finite_differences(gpu: &Gpu) -> Result<CheckReport> {
    let (t, hq, dh) = (3, 2, 16);
    let n = t * hq * dh;
    let dt = DType::F32;
    let att = rand_vec(n, 71, 2.0);
    let gate = rand_vec(n, 72, 4.0);
    let wv = rand_vec(n, 73, 1.0);
    let q = rand_vec(n, 74, 1.0);
    let loss = |att: &[f32], gate: &[f32]| -> Result<f64> {
        let ga = gpu.upload(att, &[t, hq * dh], dt)?;
        let gq = gpu.upload(&interleave(&q, gate, dh), &[t, 2 * hq * dh], dt)?;
        let gy = gpu.empty(&[t, hq * dh], dt)?;
        forward(gpu, t, hq, dh, &ga, &gq, &gy)?;
        Ok(gpu.to_vec_f32(&gy)?.iter().zip(&wv).map(|(y, w)| *y as f64 * *w as f64).sum())
    };
    let ga = gpu.upload(&att, &[t, hq * dh], dt)?;
    let gq = gpu.upload(&interleave(&q, &gate, dh), &[t, 2 * hq * dh], dt)?;
    let gw = gpu.upload(&wv, &[t, hq * dh], dt)?;
    let (gda, gdq) = (gpu.empty(&[t, hq * dh], dt)?, gpu.zeros(&[t, 2 * hq * dh], dt)?);
    backward(gpu, t, hq, dh, &gw, &ga, &gq, &gda, &gdq)?;
    let da = gpu.to_vec_f32(&gda)?;
    let (_, dg) = split(&gpu.to_vec_f32(&gdq)?, dh);
    let h = 1e-2f32;
    let (mut got, mut want) = (Vec::new(), Vec::new());
    for &i in &[0usize, 5, 17, 40, 63, n - 1] {
        for which in 0..2 {
            let (mut a1, mut g1) = (att.clone(), gate.clone());
            let (mut a2, mut g2) = (att.clone(), gate.clone());
            if which == 0 {
                a1[i] += h;
                a2[i] -= h;
            } else {
                g1[i] += h;
                g2[i] -= h;
            }
            let fd = (loss(&a1, &g1)? - loss(&a2, &g2)?) / (2.0 * h as f64);
            want.push(fd as f32);
            got.push(if which == 0 { da[i] } else { dg[i] });
        }
    }
    let mut r = CheckReport::new("F32 finite differences (att, gate)".to_string());
    r.compare("grad vs central FD (h=1e-2)", &got, &want, 2e-3, 2e-3);
    Ok(r)
}

/// Against torch itself (`hf_values.py` → `golden.rs`: HF's chunk + `att * torch.sigmoid(gate)`
/// with autograd; torch CPU). BF16 values may differ by one BF16 ulp (CPU vs CUDA libm).
fn hf_golden(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    use golden as h;
    let (t, hq, dh) = (h::T, h::HQ, h::DH);
    let mut out = Vec::new();
    for (dt, qg, att, dy, want) in [
        (DType::BF16, h::BF16_QG, h::BF16_ATT, h::BF16_DY, [h::BF16_Y, h::BF16_DATT, h::BF16_DQG]),
        (DType::F32, h::F32_QG, h::F32_ATT, h::F32_DY, [h::F32_Y, h::F32_DATT, h::F32_DQG]),
    ] {
        let (gqg, gatt, gdy) = (gpu.upload(qg, &[t, 2 * hq * dh], dt)?, gpu.upload(att, &[t, hq * dh], dt)?, gpu.upload(dy, &[t, hq * dh], dt)?);
        let (gy, gdatt, gdqg) = (gpu.empty(&[t, hq * dh], dt)?, gpu.empty(&[t, hq * dh], dt)?, gpu.zeros(&[t, 2 * hq * dh], dt)?);
        forward(gpu, t, hq, dh, &gatt, &gqg, &gy)?;
        backward(gpu, t, hq, dh, &gdy, &gatt, &gqg, &gdatt, &gdqg)?;
        let rt = if dt == DType::BF16 { 8e-3 } else { 1e-5 };
        let mut r = CheckReport::new(format!("HF golden (torch autograd) {dt} T={t} Hq={hq} Dh={dh}"));
        r.compare("y", &gpu.to_vec_f32(&gy)?, want[0], 1e-7, rt);
        r.compare("datt", &gpu.to_vec_f32(&gdatt)?, want[1], 1e-7, rt);
        r.compare("dqg (q half 0, gate half dgate)", &gpu.to_vec_f32(&gdqg)?, want[2], 1e-6, rt);
        out.push(r);
    }
    Ok(out)
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    for (i, dt) in [DType::BF16, DType::F32].into_iter().enumerate() {
        let s = 900 + 10 * i as u64;
        out.push(run_case(gpu, dt, 8192, 8, 256, s)?); // qwen35 native, 4 x 2048
        out.push(run_case(gpu, dt, 37, 8, 256, s + 1)?);
        out.push(run_case(gpu, dt, 5, 3, 24, s + 2)?); // odd shape
    }
    out.push(finite_differences(gpu)?);
    out.extend(hf_golden(gpu)?);
    Ok(out)
}

/// Default: qwen35 `T=8192, Hq=8, Dh=256` (`--dims T=..,H=..,DH=..`), `--dtype`.
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let (t, hq, dh) = (args.get("T", 8192), args.get("H", 8), args.get("DH", 256));
    let dt = args.dtype;
    let n = t * hq * dh;
    let att = gpu.upload(&rand_vec(n, 1, 2.0), &[t, hq * dh], dt)?;
    let qg = gpu.upload(&rand_vec(2 * n, 2, 4.0), &[t, 2 * hq * dh], dt)?;
    let y = gpu.empty(&[t, hq * dh], dt)?;
    let dy = gpu.upload(&rand_vec(n, 3, 1.0), &[t, hq * dh], dt)?;
    let datt = gpu.empty(&[t, hq * dh], dt)?;
    let dqg = gpu.zeros(&[t, 2 * hq * dh], dt)?;
    let shape = format!("T={t} Hq={hq} Dh={dh} {dt}");
    let es = dt.size() as f64 * n as f64;
    let fwd = time_iters(gpu, args.warmup, args.iters, || forward(gpu, t, hq, dh, &att, &qg, &y))?;
    let bwd = time_iters(gpu, args.warmup, args.iters, || backward(gpu, t, hq, dh, &dy, &att, &qg, &datt, &dqg))?;
    Ok(vec![
        BenchReport { name: "forward".into(), shape: shape.clone(), samples_ms: fwd, flops: 0.0, bytes: 3.0 * es },
        BenchReport { name: "backward".into(), shape, samples_ms: bwd, flops: 0.0, bytes: 5.0 * es },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The CPU reference (used by the GPU checks) agrees with torch autograd (`golden.rs`).
    #[test]
    fn reference_matches_torch() {
        use golden as h;
        for (bf, qg, att, dy, want) in [
            (true, h::BF16_QG, h::BF16_ATT, h::BF16_DY, [h::BF16_Y, h::BF16_DATT, h::BF16_DQG]),
            (false, h::F32_QG, h::F32_ATT, h::F32_DY, [h::F32_Y, h::F32_DATT, h::F32_DQG]),
        ] {
            let (_, gate) = split(qg, h::DH);
            let s: Vec<f32> = gate.iter().map(|&g| round_bf16((1.0 / (1.0 + (-(g as f64)).exp())) as f32)).collect();
            let (y, da, dg) = reference(att, &gate, dy, bf.then_some(&s[..]));
            let (dq_w, dg_w) = split(want[2], h::DH);
            assert!(dq_w.iter().all(|&v| v == 0.0));
            let rt = if bf { 8e-3 } else { 1e-5 };
            for (got, want, what) in [(&y, want[0], "y"), (&da, want[1], "datt"), (&dg, &dg_w[..], "dgate")] {
                for (i, (g, w)) in got.iter().zip(want).enumerate() {
                    assert!((g - w).abs() as f64 <= 1e-6 + rt * w.abs() as f64, "{what}[{i}] bf16={bf}: {g} vs torch {w}");
                }
            }
        }
    }
}

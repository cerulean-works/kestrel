//! Checks of `position/rope` (run on the GPU by `kestrel op check position/rope`) and the
//! CPU unit tests of the host frequency tables against HF (`hf_fixture.txt`).
//!
//! The CPU reference [`hf_apply`] transcribes each model file's formula literally
//! (Gemma 4 / Qwen `apply_rotary_pos_emb` with `cat(freqs, freqs)` and `rotate_half` on
//! the first `cos.shape[-1]` dims, Gemma 4 proportional with its zero frequencies;
//! DeepSeek V4 `repeat_interleave` cos/sin on the trailing dims with its interleaved
//! `rotate_half`; Llama 4 complex multiply; Huginn's stacked form). It never reads the
//! kernel's [`RopeLayout`]; the unit tests run it on HF's own cos/sin and compare with HF's
//! outputs.

use super::*;
use crate::gpu::round_bf16;
use crate::registry::CheckReport;
use crate::registry::packed::{DocLayout, YAML_DOC_LENGTHS};

/// HF formula family of a host configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// `x[..rd]*cos + rotate_half(x[..rd])*sin`, `cos = cat(f, f)`, `rd = cos.shape[-1]`.
    RotateHalfPrefix,
    /// DeepSeek V4: `x[D-rd..]*cos + rotate_half_interleaved(x[D-rd..])*sin`,
    /// `cos = repeat_interleave(f, 2)`.
    DeepseekTail,
    /// Llama 4: `view_as_complex(x) * polar(1, f)`.
    Complex,
    /// Huginn: `stack([x0*c - x1*s, x1*c + x0*s])`.
    Huginn,
    /// NoPE: no rotation.
    Identity,
}

pub(crate) fn form(name: &str) -> Form {
    match name {
        n if n.starts_with("gemma") || n.starts_with("qwen") => Form::RotateHalfPrefix,
        n if n.starts_with("deepseek") => Form::DeepseekTail,
        "huginn" => Form::Huginn,
        "maverick_nope" => Form::Identity,
        _ => Form::Complex,
    }
}

/// `inv_freq` as the HF module holds it: Gemma 4 proportional appends
/// `head_dim/2 - rope_angles` zeros.
pub(crate) fn hf_inv_freq(h: &HostRope) -> Vec<f32> {
    let mut v = h.freqs.inv_freq.clone();
    if h.name == "gemma_global" {
        v.resize(h.dh / 2, 0.0);
    }
    v
}

/// HF cos/sin (one copy, `[len(inv)]`) at position `p` from FP32 `p * inv_freq`.
pub(crate) fn hf_cos_sin(inv: &[f32], scaling: f32, p: i32) -> (Vec<f32>, Vec<f32>) {
    let sc = |v: f32| if scaling != 1.0 { v * scaling } else { v };
    inv.iter()
        .map(|&f| {
            let a = (p as f32 * f) as f64;
            (sc(a.cos() as f32), sc(a.sin() as f32))
        })
        .unzip()
}

/// The model file's rotation of one head vector, given its one-copy cos/sin.
pub(crate) fn hf_apply(form: Form, x: &[f32], c: &[f32], s: &[f32]) -> Vec<f32> {
    let mut y = x.to_vec();
    let n = c.len();
    match form {
        Form::Identity => {}
        Form::RotateHalfPrefix => {
            let rd = 2 * n;
            let cos: Vec<f32> = (0..rd).map(|i| c[i % n]).collect();
            let sin: Vec<f32> = (0..rd).map(|i| s[i % n]).collect();
            for i in 0..rd {
                let rh = if i < n { -x[i + n] } else { x[i - n] };
                y[i] = x[i] * cos[i] + rh * sin[i];
            }
        }
        Form::DeepseekTail => {
            let rd = 2 * n;
            let base = x.len() - rd;
            let xr = &x[base..];
            let cos: Vec<f32> = (0..rd).map(|i| c[i / 2]).collect();
            let sin: Vec<f32> = (0..rd).map(|i| s[i / 2]).collect();
            for i in 0..rd {
                let rh = if i % 2 == 0 { -xr[i + 1] } else { xr[i - 1] };
                y[base + i] = xr[i] * cos[i] + rh * sin[i];
            }
        }
        Form::Complex => {
            for j in 0..n {
                let (a, b) = (x[2 * j], x[2 * j + 1]);
                y[2 * j] = a * c[j] - b * s[j];
                y[2 * j + 1] = a * s[j] + b * c[j];
            }
        }
        Form::Huginn => {
            for j in 0..n {
                let (a, b) = (x[2 * j], x[2 * j + 1]);
                y[2 * j] = a * c[j] - b * s[j];
                y[2 * j + 1] = b * c[j] + a * s[j];
            }
        }
    }
    y
}

/// Transposed rotation `J^T dy` of one head vector (pairs from the layout, whose forward
/// pairing is validated against [`hf_apply`]): per pair `[[c, s], [-s, c]] (a, b)`.
pub(crate) fn cpu_transpose(l: &RopeLayout, dy: &[f32], c: &[f32], s: &[f32]) -> Vec<f32> {
    (0..dy.len())
        .map(|i| match l.pair_of(i) {
            None => dy[i],
            Some((p, j, true)) => dy[i] * c[j] + dy[p] * s[j],
            Some((p, j, false)) => dy[i] * c[j] - dy[p] * s[j],
        })
        .collect()
}

fn rnd(dt: DType, v: &[f32]) -> Vec<f32> {
    if dt == DType::BF16 { v.iter().map(|&x| round_bf16(x)).collect() } else { v.to_vec() }
}

fn bit_mismatches(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits() && !(**x == 0.0 && **y == 0.0)).count()
}

/// Positions for the per-host checks: row 0 packs documents (positions reset), row 1
/// holds long positions around the Maverick chunk boundary and the end of `stress`.
fn check_positions(s: usize) -> Vec<i32> {
    let docs = DocLayout::rows(&[5, 1, s - 6 - 9, 9], s);
    let mut p = docs.positions.clone();
    for i in 0..s {
        p.push(if i < s / 2 { 8184 + i as i32 } else { 32767 - (i - s / 2) as i32 });
    }
    p
}

pub const MAX_POS: usize = 32768;

pub fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = check_hf_fixture(gpu)?;
    for h in hosts::all() {
        for dt in [DType::F32, DType::BF16] {
            out.push(check_host(gpu, &h, dt)?);
        }
    }
    for h in hosts::all() {
        out.push(check_packed(gpu, &h)?);
    }
    out.extend(check_legacy_compat(gpu)?);
    out.extend(check_legacy(gpu)?);
    Ok(out)
}

/// The kernel on HF's fixture: (1) with HF's own cos/sin rows as the table, the FP32
/// kernel must reproduce HF's FP32 output bit for bit and the BF16 kernel must be at least
/// as close to it as HF's BF16 path; (2) with our table (`RopeFreqs`) at the real
/// positions up to 32767, FP32 output within rounding plus the effect of `inv_freq`
/// 1-ulp differences (`p * |dinv| * |x|`).
fn check_hf_fixture(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    for h in hosts::with_variants() {
        if h.layout.pairs == 0 {
            continue;
        }
        let case = fixture::case(h.name);
        let n = h.freqs.pairs();
        let np = case.positions.len();
        let g = Geom { b: 1, s: np, heads: 1, dh: h.dh };
        let x: Vec<f32> = case.x.concat();
        let y: Vec<f32> = case.y.concat();
        let ybf: Vec<f32> = case.ybf16.concat();
        // HF's table rows (first `n` of HF's one-copy cos/sin), at positions 0..np.
        let hc: Vec<f32> = case.cos.iter().flat_map(|r| r[..n].to_vec()).collect();
        let hs: Vec<f32> = case.sin.iter().flat_map(|r| r[..n].to_vec()).collect();
        let hf_rope = Rope {
            table: Some(RopeTable { cos: gpu.upload_f32(&hc, &[np, n])?, sin: gpu.upload_f32(&hs, &[np, n])?, rot: 2 * n, max_pos: np }),
            layout: h.layout,
        };
        let idx: Vec<i32> = (0..np as i32).collect();
        let gidx = gpu.upload_i32(&idx, &[np])?;
        let ours = Rope::new(gpu, &h.freqs, h.layout, MAX_POS)?;
        let gpos = gpu.upload_i32(&case.positions, &[np])?;
        let mut r = CheckReport::new(format!("hf-fixture {} Dh={} pairs={n} positions {:?}", h.name, h.dh, case.positions));
        let gx32 = gpu.upload(&x, &[np, h.dh], DType::F32)?;
        let got = gpu.to_vec_f32(&forward_split(gpu, g, &hf_rope, &gidx, &gx32)?)?;
        r.compare("fp32 kernel on HF table == HF fp32 (bits)", &got, &y, 0.0, 0.0);
        let gxbf = gpu.upload(&x, &[np, h.dh], DType::BF16)?;
        let gotbf = gpu.to_vec_f32(&forward_split(gpu, g, &hf_rope, &gidx, &gxbf)?)?;
        let maxerr = |a: &[f32]| a.iter().zip(&y).map(|(p, q)| (p - q).abs() as f64).fold(0.0, f64::max);
        let (hf_err, our_err) = (maxerr(&ybf), maxerr(&gotbf));
        r.compare("bf16 kernel vs HF fp32 (atol = HF bf16 max error)", &gotbf, &y, hf_err, 0.0);
        let got_ours = gpu.to_vec_f32(&forward_split(gpu, g, &ours, &gpos, &gx32)?)?;
        let inv = hf_inv_freq(&h);
        let dinv = inv.iter().zip(&case.inv_freq).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) as f64;
        let xmax = x.iter().map(|v| v.abs()).fold(0f32, f32::max) as f64;
        let allow = 2e-6 + 2.0 * xmax * 32767.0 * dinv;
        r.compare("fp32 kernel on RopeFreqs table vs HF fp32", &got_ours, &y, allow, 1e-6);
        r.note = format!(
            "bf16 max|err| kernel {our_err:.3e} vs HF bf16 {hf_err:.3e}; RopeFreqs table: {} of {} fp32 values bit-identical to HF (max |dinv_freq| {dinv:.1e})",
            y.len() - bit_mismatches(&got_ours, &y),
            y.len()
        );
        out.push(r);
    }
    Ok(out)
}

/// Native geometry of one host: forward vs the HF-literal reference, pass-through bits,
/// backward vs the transposed rotation, adjoint identity, strided/in-place/sliced forms
/// equal to the fused one.
fn check_host(gpu: &Gpu, h: &HostRope, dt: DType) -> Result<CheckReport> {
    let (b, s) = (2usize, 48usize);
    let t = b * s;
    let g = Heads { b, s, hq: h.hq, hkv: h.hkv, dh: h.dh };
    let rope = Rope::new(gpu, &h.freqs, h.layout, MAX_POS)?;
    let pos = check_positions(s);
    let gp = gpu.upload_i32(&pos, &[t])?;
    let q = rnd(dt, &rand_vec(t * h.hq * h.dh, 11, 1.0));
    let k = rnd(dt, &rand_vec(t * h.hkv * h.dh, 12, 1.0));
    let v = rnd(dt, &rand_vec(t * h.hkv * h.dh, 13, 1.0));
    let gq = gpu.upload(&q, &[t, h.hq * h.dh], dt)?;
    let gk = gpu.upload(&k, &[t, h.hkv * h.dh], dt)?;
    let gv = gpu.upload(&v, &[t, h.hkv * h.dh], dt)?;
    let (qq, kk, vv) = forward_qkv(gpu, g, &rope, &gp, &gq, &gk, &gv)?;
    let dq_h = rnd(dt, &rand_vec(t * h.hq * h.dh, 14, 1.0));
    let dk_h = rnd(dt, &rand_vec(t * h.hkv * h.dh, 15, 1.0));
    let dv_h = rnd(dt, &rand_vec(t * h.hkv * h.dh, 16, 1.0));
    let gdq_h = gpu.upload(&dq_h, &[b, h.hq, s, h.dh], dt)?;
    let gdk_h = gpu.upload(&dk_h, &[b, h.hkv, s, h.dh], dt)?;
    let gdv_h = gpu.upload(&dv_h, &[b, h.hkv, s, h.dh], dt)?;
    let (dq, dk, dv) = backward_qkv(gpu, g, &rope, &gp, &gdq_h, &gdk_h, &gdv_h)?;

    // CPU references.
    let fm = form(h.name);
    let inv = hf_inv_freq(h);
    let lay = &h.layout;
    let ref_fwd = |src: &[f32], heads: usize, rotate: bool| -> Vec<f32> {
        let mut dst = vec![0f32; src.len()];
        for ti in 0..t {
            let (bi, si) = (ti / s, ti % s);
            let (c, sn) = hf_cos_sin(&inv, h.freqs.attention_scaling, pos[ti]);
            for hh in 0..heads {
                let x = &src[(ti * heads + hh) * h.dh..(ti * heads + hh + 1) * h.dh];
                let y = if rotate { hf_apply(fm, x, &c, &sn) } else { x.to_vec() };
                let o = ((bi * heads + hh) * s + si) * h.dh;
                dst[o..o + h.dh].copy_from_slice(&rnd(dt, &y));
            }
        }
        dst
    };
    let ref_bwd = |src: &[f32], heads: usize, rotate: bool| -> Vec<f32> {
        let mut dst = vec![0f32; src.len()];
        for ti in 0..t {
            let (bi, si) = (ti / s, ti % s);
            let (c, sn) = hf_cos_sin(&h.freqs.inv_freq, h.freqs.attention_scaling, pos[ti]);
            for hh in 0..heads {
                let o = ((bi * heads + hh) * s + si) * h.dh;
                let dy = &src[o..o + h.dh];
                let dx = if rotate { cpu_transpose(lay, dy, &c, &sn) } else { dy.to_vec() };
                dst[(ti * heads + hh) * h.dh..(ti * heads + hh + 1) * h.dh].copy_from_slice(&rnd(dt, &dx));
            }
        }
        dst
    };
    let want_q = ref_fwd(&q, h.hq, true);
    let want_k = ref_fwd(&k, h.hkv, true);
    let want_v = ref_fwd(&v, h.hkv, false);
    let (got_q, got_k, got_v) = (gpu.to_vec_f32(&qq)?, gpu.to_vec_f32(&kk)?, gpu.to_vec_f32(&vv)?);
    let (atol, rtol) = if dt == DType::BF16 { (1e-6, 2f64.powi(-8)) } else { (1e-6, 1e-6) };
    let mut r = CheckReport::new(format!(
        "{} {dt} [Hq,Hkv,Dh]=[{},{},{}] {:?} off={} span={} pairs={} B={b} S={s} pos<=32767",
        h.name, h.hq, h.hkv, h.dh, lay.pairing, lay.offset, lay.span, lay.pairs
    ));
    r.compare("Q vs HF formula", &got_q, &want_q, atol, rtol);
    r.compare("K vs HF formula", &got_k, &want_k, atol, rtol);
    r.compare("V re-layout", &got_v, &want_v, 0.0, 0.0);
    // Pass-through dims bit-exact.
    let pass: Vec<usize> = (0..h.dh).filter(|&i| lay.pair_of(i).is_none()).collect();
    let pick = |v: &[f32]| -> Vec<f32> { v.chunks(h.dh).flat_map(|c| pass.iter().map(|&i| c[i])).collect() };
    if !pass.is_empty() {
        r.compare(&format!("Q pass-through ({} dims) bits", pass.len()), &pick(&got_q), &pick(&want_q), 0.0, 0.0);
        r.compare("K pass-through bits", &pick(&got_k), &pick(&want_k), 0.0, 0.0);
    }
    let mut mism = bit_mismatches(&got_q, &want_q) + bit_mismatches(&got_k, &want_k);
    let (got_dq, got_dk, got_dv) = (gpu.to_vec_f32(&dq)?, gpu.to_vec_f32(&dk)?, gpu.to_vec_f32(&dv)?);
    let want_dq = ref_bwd(&dq_h, h.hq, true);
    let want_dk = ref_bwd(&dk_h, h.hkv, true);
    r.compare("dq vs J^T dQ", &got_dq, &want_dq, atol, rtol);
    r.compare("dk vs J^T dK", &got_dk, &want_dk, atol, rtol);
    r.compare("dv re-layout", &got_dv, &ref_bwd(&dv_h, h.hkv, false), 0.0, 0.0);
    mism += bit_mismatches(&got_dq, &want_dq) + bit_mismatches(&got_dk, &want_dk);
    let mut adj = String::new();
    if dt == DType::F32 {
        // <dY, J x> = <J^T dY, x> (q and k together), from the GPU's outputs.
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>();
        let lhs = dot(&dq_h, &got_q) + dot(&dk_h, &got_k);
        let rhs = dot(&got_dq, &q) + dot(&got_dk, &k);
        let rel = (lhs - rhs).abs() / lhs.abs().max(1e-30);
        r.compare("adjoint <dY,Jx> - <J^T dY,x> (relative)", &[rel as f32], &[0.0], 1e-6, 0.0);
        adj = format!(", adjoint rel {rel:.2e}");
    }
    // Strided forms equal the fused one bit for bit.
    let gq1 = Geom { b, s, heads: h.hq, dh: h.dh };
    let gk1 = Geom { b, s, heads: h.hkv, dh: h.dh };
    r.compare("forward_split(q) == fused Q", &gpu.to_vec_f32(&forward_split(gpu, gq1, &rope, &gp, &gq)?)?, &got_q, 0.0, 0.0);
    r.compare("backward_split(dQ) == fused dq", &gpu.to_vec_f32(&backward_split(gpu, gq1, &rope, &gp, &gdq_h)?)?, &got_dq, 0.0, 0.0);
    let kin = gpu.upload(&k, &[t, h.hkv * h.dh], dt)?;
    apply_inplace(gpu, gk1, &rope, &gp, &kin, HeadView::tokens(gk1), false)?;
    let kin_split = forward_split(gpu, gk1, &Rope::nope(), &gp, &kin)?;
    r.compare("apply_inplace(k) == fused K", &gpu.to_vec_f32(&kin_split)?, &got_k, 0.0, 0.0);
    apply_inplace(gpu, gk1, &rope, &gp, &kin, HeadView::tokens(gk1), true)?;
    let back = gpu.to_vec_f32(&kin)?;
    let (ia, ir) = if dt == DType::BF16 { (2.0 * 2f64.powi(-8) * 2.0, 1.6e-2) } else { (1e-5, 1e-5) };
    r.compare("inverse(apply_inplace(k)) ~ k", &back, &k, ia, ir);
    // q as a column slice of a fused [T, Hq, 2*Dh] q|gate projection (Qwen's q_proj).
    let mut qg = vec![0f32; t * h.hq * 2 * h.dh];
    for (row, chunk) in q.chunks(h.dh).enumerate() {
        qg[row * 2 * h.dh..row * 2 * h.dh + h.dh].copy_from_slice(chunk);
    }
    let gqg = gpu.upload(&qg, &[t, h.hq * 2 * h.dh], dt)?;
    let ysl = gpu.empty(&[b, h.hq, s, h.dh], dt)?;
    apply(gpu, gq1, &rope, &gp, &gqg, HeadView::rows(gq1, h.hq * 2 * h.dh, 2 * h.dh, 0), &ysl, HeadView::split(gq1), false)?;
    r.compare("q from q|gate slice == fused Q", &gpu.to_vec_f32(&ysl)?, &got_q, 0.0, 0.0);
    r.note = format!("{mism} values differ in bits from the CPU reference{adj}");
    Ok(r)
}

/// Packed YAML documents in one row of 8192: each document alone equals its slice of the
/// packed result (forward and backward), and replacing one document leaves every other
/// token's output unchanged. Heads are capped at 8 q and 8 kv heads (heads are independent).
fn check_packed(gpu: &Gpu, h: &HostRope) -> Result<CheckReport> {
    let dt = DType::BF16;
    let lay = DocLayout::single_row(&YAML_DOC_LENGTHS);
    let (hq, hkv) = (h.hq.min(8), h.hkv.min(8));
    let t = lay.s;
    let rope = Rope::new(gpu, &h.freqs, h.layout, MAX_POS)?;
    let g = Heads { b: 1, s: t, hq, hkv, dh: h.dh };
    let q = rand_vec(t * hq * h.dh, 21, 1.0);
    let k = rand_vec(t * hkv * h.dh, 22, 1.0);
    let v = rand_vec(t * hkv * h.dh, 23, 1.0);
    let gp = gpu.upload_i32(&lay.positions, &[t])?;
    let (gq, gk, gv) = (gpu.upload(&q, &[t, hq * h.dh], dt)?, gpu.upload(&k, &[t, hkv * h.dh], dt)?, gpu.upload(&v, &[t, hkv * h.dh], dt)?);
    let (qq, kk, vv) = forward_qkv(gpu, g, &rope, &gp, &gq, &gk, &gv)?;
    let (dq, dk, _) = backward_qkv(gpu, g, &rope, &gp, &qq, &kk, &vv)?;
    let (pq, pk, pv) = (gpu.to_vec_f32(&qq)?, gpu.to_vec_f32(&kk)?, gpu.to_vec_f32(&vv)?);
    let (pdq, pdk) = (gpu.to_vec_f32(&dq)?, gpu.to_vec_f32(&dk)?);
    let mut r = CheckReport::new(format!(
        "packed {} bf16 YAML docs ({} docs, T={t}) [Hq,Hkv,Dh]=[{hq},{hkv},{}]",
        h.name,
        lay.lengths.len(),
        h.dh
    ));
    // Gather the head-major [1, H, T, Dh] rows of tokens [start, start+len).
    let slice = |v: &[f32], heads: usize, start: usize, len: usize| -> Vec<f32> {
        (0..heads).flat_map(|hh| v[(hh * t + start) * h.dh..(hh * t + start + len) * h.dh].to_vec()).collect()
    };
    let (mut fq, mut fk, mut fv, mut wq, mut wk, mut wv) = (vec![], vec![], vec![], vec![], vec![], vec![]);
    let (mut bq, mut bk, mut wbq, mut wbk) = (vec![], vec![], vec![], vec![]);
    for (start, len) in lay.docs() {
        let gd = Heads { b: 1, s: len, hq, hkv, dh: h.dh };
        let dpos: Vec<i32> = (0..len as i32).collect();
        let gdp = gpu.upload_i32(&dpos, &[len])?;
        let dq_ = gpu.upload(&q[start * hq * h.dh..(start + len) * hq * h.dh], &[len, hq * h.dh], dt)?;
        let dk_ = gpu.upload(&k[start * hkv * h.dh..(start + len) * hkv * h.dh], &[len, hkv * h.dh], dt)?;
        let dv_ = gpu.upload(&v[start * hkv * h.dh..(start + len) * hkv * h.dh], &[len, hkv * h.dh], dt)?;
        let (a, b_, c) = forward_qkv(gpu, gd, &rope, &gdp, &dq_, &dk_, &dv_)?;
        let (da, db, _) = backward_qkv(gpu, gd, &rope, &gdp, &a, &b_, &c)?;
        fq.extend(gpu.to_vec_f32(&a)?);
        fk.extend(gpu.to_vec_f32(&b_)?);
        fv.extend(gpu.to_vec_f32(&c)?);
        bq.extend(gpu.to_vec_f32(&da)?);
        bk.extend(gpu.to_vec_f32(&db)?);
        wq.extend(slice(&pq, hq, start, len));
        wk.extend(slice(&pk, hkv, start, len));
        wv.extend(slice(&pv, hkv, start, len));
        wbq.extend_from_slice(&pdq[start * hq * h.dh..(start + len) * hq * h.dh]);
        wbk.extend_from_slice(&pdk[start * hkv * h.dh..(start + len) * hkv * h.dh]);
    }
    r.compare("Q per doc == packed", &fq, &wq, 0.0, 0.0);
    r.compare("K per doc == packed", &fk, &wk, 0.0, 0.0);
    r.compare("V per doc == packed", &fv, &wv, 0.0, 0.0);
    r.compare("dq per doc == packed", &bq, &wbq, 0.0, 0.0);
    r.compare("dk per doc == packed", &bk, &wbk, 0.0, 0.0);
    // Replace document 17 (the 1026-token one): every other token's output is unchanged.
    let (s17, l17) = lay.docs().nth(17).unwrap();
    let mut q2 = q.clone();
    for x in &mut q2[s17 * hq * h.dh..(s17 + l17) * hq * h.dh] {
        *x = -*x * 0.5 + 0.25;
    }
    let gq2 = gpu.upload(&q2, &[t, hq * h.dh], dt)?;
    let (qq2, _, _) = forward_qkv(gpu, g, &rope, &gp, &gq2, &gk, &gv)?;
    let p2 = gpu.to_vec_f32(&qq2)?;
    let others = |v: &[f32]| -> Vec<f32> {
        (0..hq)
            .flat_map(|hh| {
                let row = &v[hh * t * h.dh..(hh + 1) * t * h.dh];
                [&row[..s17 * h.dh], &row[(s17 + l17) * h.dh..]].concat()
            })
            .collect()
    };
    r.compare("other docs unchanged after replacing doc 17", &others(&p2), &others(&pq), 0.0, 0.0);
    Ok(r)
}

/// The general kernel with the legacy layout equals the legacy kernel bit for bit.
fn check_legacy_compat(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    for &(rot, dt) in &[(64usize, DType::BF16), (32, DType::F32)] {
        let g = Heads { b: 2, s: 37, hq: 4, hkv: 2, dh: 64 };
        let t = g.b * g.s;
        let pos: Vec<i32> = (0..t).map(|i| if i < g.s { i as i32 } else { ((i - g.s) % 20) as i32 }).collect();
        let gp = gpu.upload_i32(&pos, &[t])?;
        let gq = gpu.upload(&rand_vec(t * g.hq * g.dh, 1, 1.0), &[t, g.hq * g.dh], dt)?;
        let gk = gpu.upload(&rand_vec(t * g.hkv * g.dh, 2, 1.0), &[t, g.hkv * g.dh], dt)?;
        let gv = gpu.upload(&rand_vec(t * g.hkv * g.dh, 3, 1.0), &[t, g.hkv * g.dh], dt)?;
        let legacy = RopeTable::new(gpu, 10000.0, rot, 64)?;
        let (a, b, c) = forward(gpu, g, &legacy, &gp, &gq, &gk, &gv)?;
        let (da, db, dc) = backward(gpu, g, &legacy, &gp, &a, &b, &c)?;
        let rope = Rope::new(gpu, &RopeFreqs::default(10000.0, rot), RopeLayout::half(rot), 64)?;
        let (a2, b2, c2) = forward_qkv(gpu, g, &rope, &gp, &gq, &gk, &gv)?;
        let (da2, db2, dc2) = backward_qkv(gpu, g, &rope, &gp, &a, &b, &c)?;
        let mut r = CheckReport::new(format!("general == legacy rot={rot} {dt} Hq=4 Hkv=2 Dh=64"));
        for (n, x, y) in [("Q", &a, &a2), ("K", &b, &b2), ("V", &c, &c2), ("dq", &da, &da2), ("dk", &db, &db2), ("dv", &dc, &dc2)] {
            r.compare(n, &gpu.to_vec_f32(y)?, &gpu.to_vec_f32(x)?, 0.0, 0.0);
        }
        out.push(r);
    }
    Ok(out)
}

fn check_legacy(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    for &(rot, dt) in &[(64usize, DType::F32), (32, DType::F32), (64, DType::BF16)] {
        let g = Heads { b: 2, s: 37, hq: 4, hkv: 2, dh: 64 };
        let t = g.b * g.s;
        let q = rand_vec(t * g.hq * g.dh, 1, 1.0);
        let k = rand_vec(t * g.hkv * g.dh, 2, 1.0);
        let v = rand_vec(t * g.hkv * g.dh, 3, 1.0);
        // Positions restart at a document boundary inside the second row.
        let pos: Vec<i32> = (0..t).map(|i| if i < g.s { i as i32 } else { ((i - g.s) % 20) as i32 }).collect();
        let table = RopeTable::new(gpu, 10000.0, rot, 64)?;
        let (cv, sv) = table_values(10000.0, rot, 64);
        let gq = gpu.upload(&q, &[t, g.hq * g.dh], dt)?;
        let gk = gpu.upload(&k, &[t, g.hkv * g.dh], dt)?;
        let gv = gpu.upload(&v, &[t, g.hkv * g.dh], dt)?;
        let gp = gpu.upload_i32(&pos, &[t])?;
        let (qq, kk, vv) = forward(gpu, g, &table, &gp, &gq, &gk, &gv)?;
        let (dq, dk, dv) = backward(gpu, g, &table, &gp, &qq, &kk, &vv)?;
        let rnd = |x: &[f32]| -> Vec<f32> {
            if dt == DType::BF16 { x.iter().map(|&v| crate::gpu::round_bf16(v)).collect() } else { x.to_vec() }
        };
        let (q, k, v) = (rnd(&q), rnd(&k), rnd(&v));
        let half = rot / 2;
        let mut want_q = vec![0f32; q.len()];
        let mut want_k = vec![0f32; k.len()];
        let mut want_v = vec![0f32; v.len()];
        for ti in 0..t {
            let (b, s) = (ti / g.s, ti % g.s);
            let p = pos[ti] as usize;
            let (c, sn) = (&cv[p * half..(p + 1) * half], &sv[p * half..(p + 1) * half]);
            for (src, dst, heads, r) in [(&q, &mut want_q, g.hq, rot), (&k, &mut want_k, g.hkv, rot), (&v, &mut want_v, g.hkv, 0)] {
                for h in 0..heads {
                    let x = &src[(ti * heads + h) * g.dh..(ti * heads + h + 1) * g.dh];
                    let y = cpu_rotate(x, c, sn, r, false);
                    let o = ((b * heads + h) * g.s + s) * g.dh;
                    dst[o..o + g.dh].copy_from_slice(&y);
                }
            }
        }
        let tol = if dt == DType::BF16 { 8e-3 } else { 1e-6 };
        let mut r = CheckReport::new(format!("rot={rot} {dt} Hq=4 Hkv=2 Dh=64"));
        r.compare("Q", &gpu.to_vec_f32(&qq)?, &want_q, 1e-6, tol);
        r.compare("K", &gpu.to_vec_f32(&kk)?, &want_k, 1e-6, tol);
        r.compare("V", &gpu.to_vec_f32(&vv)?, &want_v, 0.0, 0.0);
        // Rotation is orthogonal: backward(forward(x)) = x up to rounding.
        // The inverse rotation of a rounded rotation: two roundings of values up to |x|max,
        // so the absolute error is bounded by 2 ulps of the largest element.
        let (atol2, tol2) = if dt == DType::BF16 { (2.0 * 2f64.powi(-8) * 2.0, 1.6e-2) } else { (1e-5, 1e-5) };
        r.compare("bwd(fwd(q))", &gpu.to_vec_f32(&dq)?, &q, atol2, tol2);
        r.compare("bwd(fwd(k))", &gpu.to_vec_f32(&dk)?, &k, atol2, tol2);
        r.compare("bwd(fwd(v))", &gpu.to_vec_f32(&dv)?, &v, 0.0, 0.0);
        out.push(r);
    }
    Ok(out)
}

/// What the kernel computes for one head vector, from the layout (FP32, no FMA).
#[cfg(test)]
pub(crate) fn cpu_layout_apply(l: &RopeLayout, x: &[f32], c: &[f32], s: &[f32]) -> Vec<f32> {
    (0..x.len())
        .map(|i| match l.pair_of(i) {
            None => x[i],
            Some((p, j, true)) => x[i] * c[j] - x[p] * s[j],
            Some((p, j, false)) => x[i] * c[j] + x[p] * s[j],
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulps(a: f32, b: f32) -> u32 {
        if a == b {
            return 0;
        }
        (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs() as u32
    }

    #[test]
    fn inv_freq_matches_hf() {
        let (mut report, mut bad) = (Vec::new(), false);
        for h in hosts::with_variants() {
            if h.layout.pairs == 0 {
                continue;
            }
            let case = fixture::case(h.name);
            let ours = hf_inv_freq(&h);
            assert_eq!(ours.len(), case.inv_freq.len(), "{}", h.name);
            let worst = ours.iter().zip(&case.inv_freq).map(|(a, b)| ulps(*a, *b)).max().unwrap();
            let diff = ours.iter().zip(&case.inv_freq).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            report.push(format!("{}: {diff}/{} differ, worst {worst} ulp", h.name, ours.len()));
            assert_eq!(h.freqs.attention_scaling, case.scaling, "{}", h.name);
            bad |= worst > 1;
        }
        println!("{}", report.join("\n"));
        assert!(!bad, "inv_freq differs from HF by more than 1 ulp");
    }

    /// cos/sin agree with HF's to FP32 rounding (2 ulp), plus what a 1-ulp `inv_freq`
    /// difference contributes at that position (`p * |dinv|`).
    #[test]
    fn cos_sin_tables_match_hf() {
        let (mut report, mut bad) = (Vec::new(), false);
        for h in hosts::with_variants() {
            if h.layout.pairs == 0 {
                continue;
            }
            let case = fixture::case(h.name);
            let n = h.freqs.pairs();
            let inv = hf_inv_freq(&h);
            let max_pos = *case.positions.iter().max().unwrap() as usize + 1;
            let (tc, ts) = h.freqs.table(max_pos);
            let (mut worst, mut excess) = (0f32, 0f32);
            for (pi, &p) in case.positions.iter().enumerate() {
                let p = p as usize;
                for j in 0..case.cos[pi].len() {
                    let (c, s) = if j < n { (tc[p * n + j], ts[p * n + j]) } else { (1.0, 0.0) };
                    let d = (c - case.cos[pi][j]).abs().max((s - case.sin[pi][j]).abs());
                    let allowed = p as f32 * (inv[j] - case.inv_freq[j]).abs() + 2.5e-7;
                    worst = worst.max(d);
                    excess = excess.max(d - allowed);
                }
            }
            report.push(format!("{}: max |table - HF| {worst:.2e}", h.name));
            bad |= excess > 0.0;
        }
        println!("{}", report.join("\n"));
        assert!(!bad, "cos/sin table differs from HF beyond rounding");
    }

    #[test]
    fn hf_reference_reproduces_hf_outputs() {
        for h in hosts::with_variants() {
            if h.layout.pairs == 0 {
                continue;
            }
            let case = fixture::case(h.name);
            let fm = form(h.name);
            for pi in 0..case.positions.len() {
                let y = hf_apply(fm, &case.x[pi], &case.cos[pi], &case.sin[pi]);
                let bad = bit_mismatches(&y, &case.y[pi]);
                assert_eq!(bad, 0, "{} position {}: {bad} values differ from HF", h.name, case.positions[pi]);
            }
        }
    }

    #[test]
    fn layout_rotation_equals_hf_formula() {
        for h in hosts::with_variants() {
            let fm = form(h.name);
            let inv = hf_inv_freq(&h);
            let x = rand_vec(h.dh, 5, 2.0);
            for p in [0, 1, 7, 511, 8192, 32767] {
                let (c, s) = hf_cos_sin(&inv, h.freqs.attention_scaling, p);
                let want = hf_apply(fm, &x, &c, &s);
                let (lc, ls) = hf_cos_sin(&h.freqs.inv_freq, h.freqs.attention_scaling, p);
                let got = cpu_layout_apply(&h.layout, &x, &lc, &ls);
                assert_eq!(bit_mismatches(&got, &want), 0, "{} p={p}", h.name);
                // Transpose undoes the rotation up to rounding.
                let back = cpu_transpose(&h.layout, &got, &lc, &ls);
                for (a, b) in back.iter().zip(&x) {
                    assert!((a - b).abs() <= 1e-5, "{} p={p}", h.name);
                }
            }
        }
    }

    #[test]
    fn legacy_layout_matches_cpu_rotate() {
        let x = rand_vec(64, 9, 1.0);
        let (c, s) = table_values(10000.0, 32, 8);
        let l = RopeLayout::half(32);
        for p in 0..8 {
            let (cr, sr) = (&c[p * 16..(p + 1) * 16], &s[p * 16..(p + 1) * 16]);
            assert_eq!(cpu_layout_apply(&l, &x, cr, sr), cpu_rotate(&x, cr, sr, 32, false));
        }
    }

    #[test]
    fn vector_widths() {
        let w = |l: RopeLayout, dh, dt| l.vec_width(dh, dt, &[]);
        assert_eq!(w(RopeLayout::half(64), 256, DType::BF16), 8);
        assert_eq!(w(RopeLayout::proportional(512, 64), 512, DType::BF16), 8);
        assert_eq!(w(RopeLayout::interleaved_tail(512, 64), 512, DType::BF16), 8);
        assert_eq!(w(RopeLayout::interleaved(96), 96, DType::BF16), 8);
        assert_eq!(w(RopeLayout::interleaved(96), 96, DType::F32), 4);
        assert_eq!(w(RopeLayout::half(6), 10, DType::BF16), 1);
        assert_eq!(w(RopeLayout::interleaved(6), 10, DType::BF16), 2);
        assert_eq!(w(RopeLayout::NONE, 128, DType::BF16), 8);
        assert_eq!(RopeLayout::half(64).vec_width(256, DType::BF16, &[4]), 4);
    }

    /// Host emulation of `rope_general.cu`'s work decomposition (`rope_seg`/`rope_item`),
    /// element for element, to catch indexing errors without a GPU.
    #[allow(clippy::too_many_arguments)]
    fn emu_seg(idx: usize, x: &[f32], y: &mut [f32], xs: [usize; 3], ys: [usize; 3], c: &[f32], sn: &[f32], pos: &[i32], s: usize, heads: usize, r: usize, p: usize, l: &RopeLayout, v: usize, sg: f32) {
        let per_head = r + p;
        let per_tok = heads * per_head;
        let t = idx / per_tok;
        let rr = idx - t * per_tok;
        let (h, k) = (rr / per_head, rr % per_head);
        let (b, si) = (t / s, t % s);
        let xo = b * xs[0] + si * xs[1] + h * xs[2];
        let yo = b * ys[0] + si * ys[1] + h * ys[2];
        let (off, h2, pairs) = (l.offset, l.span / 2, l.pairs);
        if k < r {
            let row = pos[t] as usize * pairs;
            if l.pairing == Pairing::Half {
                let (e, j0) = (off + k * v, k * v);
                for i in 0..v {
                    let (a, bb) = (x[xo + e + i], x[xo + e + h2 + i]);
                    let (cc, ss) = (c[row + j0 + i], sg * sn[row + j0 + i]);
                    y[yo + e + i] = a * cc - bb * ss;
                    y[yo + e + h2 + i] = bb * cc + a * ss;
                }
            } else {
                let (e, j0) = (off + k * v, k * v / 2);
                for i in 0..v / 2 {
                    let (a, bb) = (x[xo + e + 2 * i], x[xo + e + 2 * i + 1]);
                    let (cc, ss) = (c[row + j0 + i], sg * sn[row + j0 + i]);
                    y[yo + e + 2 * i] = a * cc - bb * ss;
                    y[yo + e + 2 * i + 1] = bb * cc + a * ss;
                }
            }
        } else {
            // Pass-through chunk: skip the rotated chunk ranges, as rope_item does.
            let big = 1usize << 30;
            let a0 = if pairs > 0 { off / v } else { big };
            let a1 = if pairs > 0 && l.pairing == Pairing::Half { (off + h2) / v } else { big };
            let mut cc = k - r;
            if cc >= a0 {
                cc += r;
            }
            if cc >= a1 {
                cc += r;
            }
            let e = cc * v;
            assert!(y[yo + e..yo + e + v].iter().all(|f| f.is_nan()), "chunk written twice");
            y[yo + e..yo + e + v].copy_from_slice(&x[xo + e..xo + e + v]);
        }
    }

    #[test]
    fn emulated_kernel_matches_reference() {
        for h in hosts::with_variants() {
            for dt in [DType::BF16, DType::F32] {
                let (b, s) = (2usize, 6usize);
                let t = b * s;
                let pos: Vec<i32> = (0..t as i32).map(|i| (i * 977) % 4096).collect();
                let l = h.layout;
                let v = l.vec_width(h.dh, dt, &[]);
                let r = rot_items(&l, v);
                let (c, sn) = h.freqs.table(4096);
                let inv = hf_inv_freq(&h);
                let fm = form(h.name);
                let x = rand_vec(t * h.hq * h.dh, 3, 1.0);
                // Forward head split (as rope_qkv_impl's q segment), then backward merge.
                let fq = [s * h.hq * h.dh, h.hq * h.dh, h.dh];
                let sq = [h.hq * s * h.dh, h.dh, s * h.dh];
                let mut y = vec![f32::NAN; x.len()];
                let pc = pass_chunks(&l, h.dh, v);
                let n = t * h.hq * (r + pc);
                for idx in 0..n {
                    emu_seg(idx, &x, &mut y, fq, sq, &c, &sn, &pos, s, h.hq, r, pc, &l, v, 1.0);
                }
                let mut want = vec![0f32; x.len()];
                for ti in 0..t {
                    let (cc, ss) = hf_cos_sin(&inv, h.freqs.attention_scaling, pos[ti]);
                    for hh in 0..h.hq {
                        let xi = &x[(ti * h.hq + hh) * h.dh..(ti * h.hq + hh + 1) * h.dh];
                        let o = (((ti / s) * h.hq + hh) * s + ti % s) * h.dh;
                        want[o..o + h.dh].copy_from_slice(&hf_apply(fm, xi, &cc, &ss));
                    }
                }
                assert_eq!(bit_mismatches(&y, &want), 0, "{} {dt} forward", h.name);
                let mut back = vec![f32::NAN; x.len()];
                for idx in 0..n {
                    emu_seg(idx, &y, &mut back, sq, fq, &c, &sn, &pos, s, h.hq, r, pc, &l, v, -1.0);
                }
                for (a, bb) in back.iter().zip(&x) {
                    assert!((a - bb).abs() <= 1e-5, "{} {dt} backward", h.name);
                }
                // In place (no pass-through items): only pairs change.
                let mut z = x.clone();
                let fz = z.clone();
                let ni = t * h.hq * r;
                for idx in 0..ni {
                    emu_seg(idx, &fz, &mut z, fq, fq, &c, &sn, &pos, s, h.hq, r, 0, &l, v, 1.0);
                }
                let zs: Vec<f32> = (0..x.len()).map(|e| {
                    let (ti, rem) = (e / (h.hq * h.dh), e % (h.hq * h.dh));
                    y[(((ti / s) * h.hq + rem / h.dh) * s + ti % s) * h.dh + rem % h.dh]
                }).collect();
                assert_eq!(bit_mismatches(&z, &zs), 0, "{} {dt} in place", h.name);
            }
        }
    }

    #[test]
    fn host_layouts_fit() {
        for h in hosts::with_variants() {
            h.layout.validate(h.dh);
            assert_eq!(h.freqs.pairs(), h.layout.pairs, "{}", h.name);
        }
        let g = hosts::gemma_global();
        assert_eq!((g.layout.pairs, g.layout.span), (64, 512));
        let d = hosts::deepseek_main();
        assert_eq!(d.layout.pair_of(448), Some((449, 0, true)));
        assert_eq!(d.layout.pair_of(447), None);
    }
}

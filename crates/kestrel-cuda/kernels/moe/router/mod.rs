//! `moe/router`: router scores, top-k selection (k distinct experts), weight
//! normalisation and routed scale, and the gradient to the router logits.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `logits` (`x · W_rᵀ`, from `gemm/cublas`) | `[T, E]` | F32 or BF16 |
//! | in | `bias` (selection-only bias, DeepSeek/Nemotron `e_score_correction_bias`) | `[E]` | F32, optional |
//! | in | `fixed` (selection given, DeepSeek hash layers / fixed-selection checks) | `[T, k]` | I32, optional |
//! | out | `idx` (selection order, best first) | `[T, k]` | I32 |
//! | out | `w` (routing weights) | `[T, k]` | F32 |
//! | out | `scores` (probabilities for softmax; also the aux-loss input) | `[T, E]` | F32 |
//!
//! `w_j = scale · s(idx_j) / (Σ_j s(idx_j) + eps)` with normalisation, else `scale · s(idx_j)`.
//! The selection key is `s_e + bias_e` with a bias, else the logit (all score functions are
//! monotone, so this equals selecting on `s` but avoids FP32 saturation ties). Ties go to
//! the lower expert index; NaN keys rank as -inf; the k experts are always distinct.
//!
//! Backward: `dlogits` (F32 or BF16 `[T, E]`) from `dw` (`[T, k]`) plus an optional extra
//! gradient on `scores` (`[T, E]`, e.g. a load-balancing loss). The bias gets no gradient.
//! Saved state: `idx`, `scores`.

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "router.cu",
    source: include_str!("router.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "MoE top-k: softmax|sigmoid|sqrtsoftplus|identity scores, optional selection bias, k distinct experts (ties -> lower index), normalise, routed scale; bwd to logits (+extra dscores)",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

const WARPS: usize = 4;

/// Router score function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Score {
    /// Qwen MoE: softmax over all experts (FP32).
    Softmax,
    /// Nemotron-H, Llama 4: `sigmoid(logit)`.
    Sigmoid,
    /// DeepSeek-V4: `sqrt(softplus(logit))`.
    SqrtSoftplus,
    /// The logit itself.
    Identity,
}

impl Score {
    fn code(self) -> i32 {
        match self {
            Score::Softmax => 0,
            Score::Sigmoid => 1,
            Score::SqrtSoftplus => 2,
            Score::Identity => 3,
        }
    }
}

/// Routing rule of one model.
#[derive(Clone, Copy, Debug)]
pub struct RouterSpec {
    pub e: usize,
    pub k: usize,
    pub score: Score,
    /// Divide the selected scores by their sum (+ `eps`).
    pub norm: bool,
    pub eps: f32,
    /// Routed scaling factor applied to the routed experts' weights only.
    pub scale: f32,
}

impl RouterSpec {
    /// Qwen4-MoE (`Qwen4MoeTextTopKRouter`): softmax, top-8 of 256, `norm_topk_prob = true`
    /// (config default; the hub config omits it), no eps, no scale.
    pub fn qwen4() -> Self {
        RouterSpec { e: 256, k: 8, score: Score::Softmax, norm: true, eps: 0.0, scale: 1.0 }
    }
    /// DeepSeek-V4.1 (`DeepseekV4TopKRouter`): sqrt(softplus), selection bias, top-6 of 384,
    /// normalised with eps 1e-20, × 1.5.
    pub fn deepseek() -> Self {
        RouterSpec { e: 384, k: 6, score: Score::SqrtSoftplus, norm: true, eps: 1e-20, scale: 1.5 }
    }
    /// Nemotron-3 Super (`NemotronHTopkRouter`, n_group = topk_group = 1): sigmoid,
    /// selection bias, top-22 of 512, normalised with eps 1e-20, × 5.0. FP32 router.
    pub fn nemotron() -> Self {
        RouterSpec { e: 512, k: 22, score: Score::Sigmoid, norm: true, eps: 1e-20, scale: 5.0 }
    }
    /// Llama 4 Maverick (`Llama4Router`): top-1 of 128 on the logits, weight =
    /// sigmoid(logit), not normalised; the weight multiplies the expert *input*.
    pub fn maverick() -> Self {
        RouterSpec { e: 128, k: 1, score: Score::Sigmoid, norm: false, eps: 0.0, scale: 1.0 }
    }
}

/// Router outputs (also the saved state for [`backward`]).
pub struct RouterOut {
    pub idx: Tensor,
    pub w: Tensor,
    pub scores: Tensor,
}

/// Scores, top-k, weights. `fixed` (I32 `[T, k]`) replaces the selection.
pub fn forward(gpu: &Gpu, spec: &RouterSpec, logits: &Tensor, bias: Option<&Tensor>, fixed: Option<&Tensor>) -> Result<RouterOut> {
    let (t, e, k) = (logits.rows(), spec.e, spec.k);
    assert!(logits.dim(-1) == e && k >= 1 && k <= e, "router: logits {:?} E={e} k={k}", logits.shape());
    if let Some(b) = bias {
        assert!(b.dtype() == DType::F32 && b.numel() == e);
    }
    if let Some(f) = fixed {
        assert!(f.dtype() == DType::I32 && f.numel() == t * k);
    }
    let out = RouterOut { idx: gpu.empty(&[t, k], DType::I32)?, w: gpu.empty(&[t, k], DType::F32)?, scores: gpu.empty(&[t, e], DType::F32)? };
    let name = match logits.dtype() {
        DType::F32 => "moe_topk_f32",
        DType::BF16 => "moe_topk_bf16",
        d => panic!("router: {d}"),
    };
    let f = gpu.function(&MODULE, name)?;
    let smem = (WARPS * 2 * e * 4) as u32;
    if smem > 48 * 1024 {
        gpu.set_max_dynamic_smem(&f, smem)?;
    }
    gpu.launch(
        &f,
        (t.div_ceil(WARPS) as u32, 1, 1),
        ((WARPS * 32) as u32, 1, 1),
        smem,
        &Args::new()
            .ptr(logits)
            .ptr_opt(bias)
            .ptr_opt(fixed)
            .ptr(&out.idx)
            .ptr(&out.w)
            .ptr(&out.scores)
            .i32(t as i32)
            .i32(e as i32)
            .i32(k as i32)
            .i32(spec.score.code())
            .i32(spec.norm as i32)
            .f32(spec.eps)
            .f32(spec.scale),
    )?;
    Ok(out)
}

/// `dlogits = ∂/∂logits` of `Σ dw·w + Σ extra·scores`.
pub fn backward(gpu: &Gpu, spec: &RouterSpec, out: &RouterOut, dw: &Tensor, extra: Option<&Tensor>, dlogits: &Tensor) -> Result<()> {
    let (t, e, k) = (out.scores.rows(), spec.e, spec.k);
    assert!(dw.dtype() == DType::F32 && dw.numel() == t * k && dlogits.numel() == t * e);
    if let Some(x) = extra {
        assert!(x.dtype() == DType::F32 && x.numel() == t * e);
    }
    let name = match dlogits.dtype() {
        DType::F32 => "moe_topk_bwd_f32",
        DType::BF16 => "moe_topk_bwd_bf16",
        d => panic!("router: {d}"),
    };
    let f = gpu.function(&MODULE, name)?;
    let smem = (WARPS * e * 4) as u32;
    if smem > 48 * 1024 {
        gpu.set_max_dynamic_smem(&f, smem)?;
    }
    gpu.launch(
        &f,
        (t.div_ceil(WARPS) as u32, 1, 1),
        ((WARPS * 32) as u32, 1, 1),
        smem,
        &Args::new()
            .ptr(&out.scores)
            .ptr(&out.idx)
            .ptr(dw)
            .ptr_opt(extra)
            .ptr(dlogits)
            .i32(t as i32)
            .i32(e as i32)
            .i32(k as i32)
            .i32(spec.score.code())
            .i32(spec.norm as i32)
            .f32(spec.eps)
            .f32(spec.scale),
    )
}

// ----- f64 reference ------------------------------------------------------------------

fn score_f64(s: Score, l: &[f64]) -> Vec<f64> {
    match s {
        Score::Softmax => {
            let m = l.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let z: f64 = l.iter().map(|&x| (x - m).exp()).sum();
            l.iter().map(|&x| (x - m).exp() / z).collect()
        }
        Score::Sigmoid => l.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect(),
        Score::SqrtSoftplus => l.iter().map(|&x| (if x > 30.0 { x } else { x.exp().ln_1p() }).sqrt()).collect(),
        Score::Identity => l.to_vec(),
    }
}

/// Per-token f64 reference: `(idx, w, scores, keys)`; `fixed` overrides the selection.
pub fn reference_token(spec: &RouterSpec, logits: &[f64], bias: Option<&[f64]>, fixed: Option<&[i32]>) -> (Vec<i32>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let s = score_f64(spec.score, logits);
    let keys: Vec<f64> = (0..spec.e).map(|e| match bias {
        Some(b) => s[e] + b[e],
        None => logits[e],
    }).map(|k| if k.is_nan() { f64::NEG_INFINITY } else { k }).collect();
    let idx: Vec<i32> = match fixed {
        Some(f) => f.to_vec(),
        None => {
            let mut order: Vec<usize> = (0..spec.e).collect();
            order.sort_by(|&a, &b| keys[b].partial_cmp(&keys[a]).unwrap().then(a.cmp(&b)));
            order[..spec.k].iter().map(|&e| e as i32).collect()
        }
    };
    let sel: Vec<f64> = idx.iter().map(|&i| s[i as usize]).collect();
    let denom = if spec.norm { sel.iter().sum::<f64>() + spec.eps as f64 } else { 1.0 };
    let w = sel.iter().map(|&v| v / denom * spec.scale as f64).collect();
    (idx, w, s, keys)
}

/// Per-token f64 gradient of `Σ dw·w + Σ extra·scores` with respect to the logits.
pub fn reference_token_backward(spec: &RouterSpec, logits: &[f64], idx: &[i32], dw: &[f64], extra: Option<&[f64]>) -> Vec<f64> {
    let s = score_f64(spec.score, logits);
    let mut ds: Vec<f64> = extra.map_or(vec![0.0; spec.e], |x| x.to_vec());
    let sel: Vec<f64> = idx.iter().map(|&i| s[i as usize]).collect();
    let sc = spec.scale as f64;
    if spec.norm {
        let ssum = sel.iter().sum::<f64>() + spec.eps as f64;
        let gs: f64 = dw.iter().zip(&sel).map(|(g, v)| g * sc * v).sum();
        for (j, &i) in idx.iter().enumerate() {
            ds[i as usize] += dw[j] * sc / ssum - gs / (ssum * ssum);
        }
    } else {
        for (j, &i) in idx.iter().enumerate() {
            ds[i as usize] += dw[j] * sc;
        }
    }
    match spec.score {
        Score::Softmax => {
            let dot: f64 = ds.iter().zip(&s).map(|(a, b)| a * b).sum();
            (0..spec.e).map(|e| s[e] * (ds[e] - dot)).collect()
        }
        Score::Sigmoid => (0..spec.e).map(|e| ds[e] * s[e] * (1.0 - s[e])).collect(),
        Score::SqrtSoftplus => (0..spec.e)
            .map(|e| {
                let sig = 1.0 / (1.0 + (-logits[e]).exp());
                if s[e] > 0.0 { ds[e] * sig / (2.0 * s[e]) } else { 0.0 }
            })
            .collect(),
        Score::Identity => ds,
    }
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    let t = 300usize;
    let cases: [(&str, RouterSpec, bool); 5] = [
        ("qwen4", RouterSpec::qwen4(), false),
        ("deepseek", RouterSpec::deepseek(), true),
        ("nemotron", RouterSpec::nemotron(), true),
        ("maverick(top-1 sigmoid)", RouterSpec::maverick(), false),
        ("identity k=3 E=40 unnormalised", RouterSpec { e: 40, k: 3, score: Score::Identity, norm: false, eps: 0.0, scale: 2.0 }, false),
    ];
    for (name, spec, with_bias) in cases {
        let e = spec.e;
        for (variant, ldt) in [("f32 logits", DType::F32), ("bf16 logits", DType::BF16), ("ties (logits on 4 levels)", DType::F32), ("fixed selection + extra dscores", DType::F32)] {
            let ties = variant.starts_with("ties");
            let fixed_sel = variant.starts_with("fixed");
            let mut logits = rand_vec(t * e, 21 + e as u64, 4.0);
            if ties {
                for v in logits.iter_mut() {
                    *v = (*v).round().clamp(-1.0, 2.0); // 4 levels: many exact ties
                }
            }
            if ldt == DType::BF16 {
                logits = logits.into_iter().map(crate::gpu::round_bf16).collect();
            }
            let bias: Option<Vec<f32>> = with_bias.then(|| rand_vec(e, 5, 0.3));
            let fixed: Option<Vec<i32>> = fixed_sel.then(|| crate::ops::moe::dispatch::synthetic_idx(t, spec.k, e, 9, false));
            let extra: Option<Vec<f32>> = fixed_sel.then(|| rand_vec(t * e, 6, 1.0));
            let dw = rand_vec(t * spec.k, 7, 1.0);
            let gl = gpu.upload(&logits, &[t, e], ldt)?;
            let gb = bias.as_ref().map(|b| gpu.upload_f32(b, &[e])).transpose()?;
            let gf = fixed.as_ref().map(|f| gpu.upload_i32(f, &[t, spec.k])).transpose()?;
            let gx = extra.as_ref().map(|x| gpu.upload_f32(x, &[t, e])).transpose()?;
            let o = forward(gpu, &spec, &gl, gb.as_ref(), gf.as_ref())?;
            let gdw = gpu.upload_f32(&dw, &[t, spec.k])?;
            let dl = gpu.empty(&[t, e], DType::F32)?;
            backward(gpu, &spec, &o, &gdw, gx.as_ref(), &dl)?;
            let (gidx, gw, gsc, gdl) = (gpu.to_vec_i32(&o.idx)?, gpu.to_vec_f32(&o.w)?, gpu.to_vec_f32(&o.scores)?, gpu.to_vec_f32(&dl)?);
            let mut rep = CheckReport::new(format!("{name} E={e} k={} T={t} {variant}{}", spec.k, if with_bias { " +selection bias" } else { "" }));
            let (mut mismatched_sets, mut near_tie, mut bad) = (0usize, 0usize, 0usize);
            let (mut ww, mut wsc, mut wdl) = (Vec::new(), Vec::new(), Vec::new());
            let bias64: Option<Vec<f64>> = bias.as_ref().map(|b| b.iter().map(|&v| v as f64).collect());
            for ti in 0..t {
                let l: Vec<f64> = logits[ti * e..(ti + 1) * e].iter().map(|&v| v as f64).collect();
                let g = &gidx[ti * spec.k..(ti + 1) * spec.k];
                let fx = fixed.as_ref().map(|f| &f[ti * spec.k..(ti + 1) * spec.k]);
                let (ridx, _, rs, keys) = reference_token(&spec, &l, bias64.as_deref(), fx);
                // GPU selection must be k distinct experts; equal to the f64 selection, or
                // (BF16/f32 key rounding) within 1e-6 of the f64 k-th key.
                let distinct = (0..spec.k).all(|a| g[a] >= 0 && (g[a] as usize) < e && (a + 1..spec.k).all(|b| g[a] != g[b]));
                if !distinct {
                    bad += 1;
                }
                if g != ridx.as_slice() {
                    mismatched_sets += 1;
                    let kth = keys[ridx[spec.k - 1] as usize];
                    if g.iter().all(|&i| keys[i as usize] >= kth - 1e-6) {
                        near_tie += 1;
                    } else {
                        bad += 1;
                    }
                }
                // Downstream with the GPU's selection held fixed.
                let (_, rw, _, _) = reference_token(&spec, &l, bias64.as_deref(), Some(g));
                ww.extend(rw.iter().map(|&v| v as f32));
                wsc.extend(rs.iter().map(|&v| v as f32));
                let dwt: Vec<f64> = dw[ti * spec.k..(ti + 1) * spec.k].iter().map(|&v| v as f64).collect();
                let ex: Option<Vec<f64>> = extra.as_ref().map(|x| x[ti * e..(ti + 1) * e].iter().map(|&v| v as f64).collect());
                wdl.extend(reference_token_backward(&spec, &l, g, &dwt, ex.as_deref()).iter().map(|&v| v as f32));
            }
            rep.compare("weights", &gw, &ww, 1e-6, 2e-5);
            rep.compare("scores", &gsc, &wsc, 1e-7, 2e-5);
            rep.compare("dlogits", &gdl, &wdl, 1e-6, 1e-4);
            // Without a bias the key is the exact logit, so any mismatch is a failure.
            if bad > 0 || (!with_bias && mismatched_sets > 0) {
                rep.passed = false;
            }
            rep.note = format!("selection: {mismatched_sets} tokens differ from f64 ({near_tie} within 1e-6 of the k-th key), {bad} invalid");
            out.push(rep);
        }
    }
    // The f64 backward formulas against central finite differences of the f64 forward.
    let mut rep = CheckReport::new("f64 router backward vs finite differences (all score functions, norm on/off)");
    for spec in [RouterSpec { e: 24, k: 5, ..RouterSpec::qwen4() }, RouterSpec { e: 24, k: 5, ..RouterSpec::deepseek() }, RouterSpec { e: 24, k: 5, ..RouterSpec::nemotron() }, RouterSpec { e: 24, k: 1, ..RouterSpec::maverick() }, RouterSpec { e: 24, k: 3, score: Score::Softmax, norm: false, eps: 0.0, scale: 1.0 }] {
        let l: Vec<f64> = rand_vec(24, 77, 3.0).iter().map(|&v| v as f64).collect();
        let dw: Vec<f64> = rand_vec(spec.k, 78, 1.0).iter().map(|&v| v as f64).collect();
        let extra: Vec<f64> = rand_vec(24, 79, 1.0).iter().map(|&v| v as f64).collect();
        let (idx, _, _, _) = reference_token(&spec, &l, None, None);
        let f = |l: &[f64]| {
            let (_, w, s, _) = reference_token(&spec, l, None, Some(&idx));
            w.iter().zip(&dw).map(|(a, b)| a * b).sum::<f64>() + s.iter().zip(&extra).map(|(a, b)| a * b).sum::<f64>()
        };
        let an = reference_token_backward(&spec, &l, &idx, &dw, Some(&extra));
        let h = 1e-6;
        let fd: Vec<f32> = (0..24)
            .map(|i| {
                let (mut p, mut m) = (l.clone(), l.clone());
                p[i] += h;
                m[i] -= h;
                ((f(&p) - f(&m)) / (2.0 * h)) as f32
            })
            .collect();
        let an: Vec<f32> = an.iter().map(|&v| v as f32).collect();
        rep.compare(&format!("{:?} norm={} k={}", spec.score, spec.norm, spec.k), &an, &fd, 1e-6, 1e-5);
    }
    out.push(rep);
    Ok(out)
}

/// Dims: `T`, `E`, `K`, `S` (0 softmax, 1 sigmoid, 2 sqrtsoftplus), `BIAS=1`.
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let (t, e, k) = (args.get("T", 8192), args.get("E", 256), args.get("K", 8));
    let score = [Score::Softmax, Score::Sigmoid, Score::SqrtSoftplus, Score::Identity][args.get("S", 0).min(3)];
    let spec = RouterSpec { e, k, score, norm: true, eps: 1e-20, scale: 1.0 };
    let logits = gpu.upload_f32(&rand_vec(t * e, 1, 4.0), &[t, e])?;
    let bias = (args.get("BIAS", 0) == 1).then(|| gpu.upload_f32(&rand_vec(e, 2, 0.1), &[e])).transpose()?;
    let mut o = forward(gpu, &spec, &logits, bias.as_ref(), None)?;
    let fw = time_iters(gpu, args.warmup, args.iters, || {
        o = forward(gpu, &spec, &logits, bias.as_ref(), None)?;
        Ok(())
    })?;
    let dw = gpu.upload_f32(&rand_vec(t * k, 3, 1.0), &[t, k])?;
    let dl = gpu.empty(&[t, e], DType::F32)?;
    let bw = time_iters(gpu, args.warmup, args.iters, || backward(gpu, &spec, &o, &dw, None, &dl))?;
    let shape = format!("T={t} E={e} k={k} {score:?}");
    Ok(vec![
        BenchReport { name: "topk forward".into(), shape: shape.clone(), samples_ms: fw, flops: 0.0, bytes: 8.0 * (t * e) as f64 },
        BenchReport { name: "topk backward".into(), shape, samples_ms: bw, flops: 0.0, bytes: 8.0 * (t * e) as f64 },
    ])
}

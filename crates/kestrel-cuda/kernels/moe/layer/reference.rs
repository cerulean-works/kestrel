//! CPU f64 reference of the whole MoE block at each host's native E, k, D, Dx, F, SF
//! (T reduced), and the per-host benchmark.
//!
//! Weights are generated on the device by [`super::fill_hash`] and regenerated here per
//! expert from the same index hash, so only the experts a case touches are built on the
//! host. Expert weight gradients are compared for every expert through two statistics
//! (a random projection `Σ dW_i r_i` and `Σ dW_i²`, see [`super::proj_stats`]) and
//! elementwise for up to three experts (the hottest, a single-row one, the last hit).
//! Everything else (y, y_shared, dx, dxe, router weights, scores, router weight gradient,
//! shared-expert gradients) is compared elementwise.
//!
//! Selection: when the router chooses (not `fixed`), the GPU's choice must be k distinct
//! experts whose f64 keys are all within `key_tol` of the f64 k-th key (BF16 logits move
//! keys by up to ~0.4%); the f64 reference then uses the GPU's indices downstream (the
//! acceptance method's "fix the selection, compare downstream").

use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::gpu::round_bf16;
use crate::ops::moe::dispatch::synthetic_idx;
use crate::ops::moe::router::reference_token;
use crate::registry::BenchReport;

const GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
const PROJ_SEED: u64 = 0x5eed_0001;

/// `rand_vec(_, seed, scale)[i]` without generating the prefix.
pub fn hash_val(seed: u64, i: u64, scale: f32) -> f32 {
    let mut z = seed.wrapping_add((i + 1).wrapping_mul(GAMMA));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    ((z >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
}

/// A hash-filled tensor: element `i` is `hash_val(seed, i, scale)` (BF16-rounded if bf16).
#[derive(Clone, Copy)]
struct Gen {
    seed: u64,
    scale: f32,
    dt: DType,
}

impl Gen {
    fn val(&self, i: usize) -> f32 {
        let v = hash_val(self.seed, i as u64, self.scale);
        if self.dt == DType::BF16 { round_bf16(v) } else { v }
    }
    fn host(&self, n: usize) -> Vec<f64> {
        (0..n).map(|i| self.val(i) as f64).collect()
    }
    fn device(&self, gpu: &Gpu, shape: &[usize]) -> Result<Tensor> {
        let t = gpu.empty(shape, self.dt)?;
        fill_hash(gpu, &t, self.seed, self.scale)?;
        Ok(t)
    }
}

fn par_map<T: Send, F: Fn(usize) -> T + Sync>(n: usize, f: F) -> Vec<T> {
    let threads = std::thread::available_parallelism().map_or(4, |v| v.get()).clamp(1, 64).min(n.max(1));
    let next = AtomicUsize::new(0);
    let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
    std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut v = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        v.push((i, f(i)));
                    }
                    v
                })
            })
            .collect();
        for h in hs {
            for (i, v) in h.join().expect("reference worker panicked") {
                out[i] = Some(v);
            }
        }
    });
    out.into_iter().map(Option::unwrap).collect()
}

/// Relative L2 error `‖g − w‖ / ‖w‖` must be `<= tol` (recorded as `max_rel`; `max_abs`
/// is the largest elementwise difference). Non-finite values fail.
fn rel(rep: &mut CheckReport, what: &str, got: &[f32], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let (mut num, mut den, mut maxabs, mut finite) = (0f64, 0f64, 0f64, true);
    for (&g, &w) in got.iter().zip(want) {
        let g = g as f64;
        finite &= g.is_finite();
        let d = g - w;
        num += d * d;
        den += w * w;
        maxabs = maxabs.max(d.abs());
    }
    let e = if den > 0.0 { (num / den).sqrt() } else { num.sqrt() };
    let ok = finite && e <= tol;
    rep.errors.push((format!("{what} (relL2)"), if finite { maxabs } else { f64::INFINITY }, e, tol));
    rep.passed &= ok;
}

/// [`act::reference`] with the clamp decisions of clamped SwiGLU taken on the BF16-rounded
/// inputs: the GPU (and HF) store the gate_up output in BF16 before clamping, and near the
/// limit (BF16 spacing 0.0625 at 10) an f64 decision would flip whole gradient elements.
fn act_ref(a: Act, x: f64, v: f64, da: f64) -> (f64, f64, f64) {
    if let Act::SwiGluClamped(l) = a {
        let l = l as f64;
        let (xb, vb) = (round_bf16(x as f32) as f64, round_bf16(v as f32) as f64);
        let (xx, pg) = if xb > l { (l, 0.0) } else { (x.min(l), 1.0) };
        let (vv, pu) = if vb > l { (l, 0.0) } else if vb < -l { (-l, 0.0) } else { (v.clamp(-l, l), 1.0) };
        let (out, dg, du) = act::reference(Act::SwiGlu, xx, vv, da);
        return (out, pg * dg, pu * du);
    }
    act::reference(a, x, v, da)
}

fn fail(rep: &mut CheckReport, why: String) {
    rep.passed = false;
    if !rep.note.is_empty() {
        rep.note.push_str("; ");
    }
    rep.note.push_str(&why);
}

struct Gens {
    x: Gen,
    xe: Gen,
    router: Gen,
    bias: Gen,
    w1: Gen,
    w2: Gen,
    sg: Gen,
    su: Gen,
    sd: Gen,
    gate_w: Gen,
    dy: Gen,
    dys: Gen,
}

fn gens(spec: &MoeSpec, cd: DType) -> Gens {
    let s = |n: usize, c: f32| c / (n as f32).sqrt();
    let w1_boost = if matches!(spec.act, Act::SwiGluClamped(_)) { 4.0 } else { 1.0 }; // exercise the clamp
    Gens {
        x: Gen { seed: 101, scale: 1.0, dt: cd },
        xe: Gen { seed: 102, scale: 1.0, dt: cd },
        router: Gen { seed: 103, scale: s(spec.d, 6.0), dt: spec.router_dtype },
        bias: Gen { seed: 104, scale: 0.05, dt: DType::F32 },
        w1: Gen { seed: 105, scale: s(spec.dx, 4.5) * w1_boost, dt: cd },
        w2: Gen { seed: 106, scale: s(spec.f, 3.0), dt: cd },
        sg: Gen { seed: 107, scale: s(spec.d, 4.5), dt: cd },
        su: Gen { seed: 108, scale: s(spec.d, 4.5) * w1_boost, dt: cd },
        sd: Gen { seed: 109, scale: s(spec.shared_f.max(1), 3.0), dt: cd },
        gate_w: Gen { seed: 110, scale: s(spec.d, 6.0), dt: cd },
        dy: Gen { seed: 111, scale: 1.0, dt: cd },
        dys: Gen { seed: 112, scale: 1.0, dt: cd },
    }
}

/// Device parameters and gradients of one block.
struct Dev {
    router: Tensor,
    bias: Option<Tensor>,
    w1: Tensor,
    w2: Tensor,
    sg: Option<Tensor>,
    su: Option<Tensor>,
    sd: Option<Tensor>,
    gate_w: Option<Tensor>,
}

impl Dev {
    fn params(spec: &MoeSpec, gpu: &Gpu, g: &Gens) -> Result<Dev> {
        let (e, d, sf) = (spec.e(), spec.d, spec.shared_f);
        let sh = sf > 0;
        Ok(Dev {
            router: g.router.device(gpu, &[e, d])?,
            bias: spec.bias.then(|| g.bias.device(gpu, &[e])).transpose()?,
            w1: g.w1.device(gpu, &spec.w1_shape())?,
            w2: g.w2.device(gpu, &spec.w2_shape())?,
            sg: (sh && spec.shared_act.gated()).then(|| g.sg.device(gpu, &[sf, d])).transpose()?,
            su: sh.then(|| g.su.device(gpu, &[sf, d])).transpose()?,
            sd: sh.then(|| g.sd.device(gpu, &[d, sf])).transpose()?,
            gate_w: spec.shared_gate.then(|| g.gate_w.device(gpu, &[1, d])).transpose()?,
        })
    }
    fn grads(spec: &MoeSpec, gpu: &Gpu, p: &Dev) -> Result<Dev> {
        let z = |t: &Tensor| gpu.zeros(t.shape(), DType::F32);
        let zo = |t: &Option<Tensor>| t.as_ref().map(z).transpose();
        let _ = spec;
        Ok(Dev { router: z(&p.router)?, bias: None, w1: z(&p.w1)?, w2: z(&p.w2)?, sg: zo(&p.sg)?, su: zo(&p.su)?, sd: zo(&p.sd)?, gate_w: zo(&p.gate_w)? })
    }
    fn view(&self) -> MoeParams<'_> {
        MoeParams {
            router: &self.router,
            bias: self.bias.as_ref(),
            w1: &self.w1,
            w2: &self.w2,
            shared: self.su.as_ref().map(|up| SharedParams { gate: self.sg.as_ref(), up, down: self.sd.as_ref().unwrap(), gate_w: self.gate_w.as_ref() }),
        }
    }
    fn bytes(&self) -> usize {
        [Some(&self.router), self.bias.as_ref(), Some(&self.w1), Some(&self.w2), self.sg.as_ref(), self.su.as_ref(), self.sd.as_ref(), self.gate_w.as_ref()]
            .into_iter()
            .flatten()
            .map(Tensor::bytes)
            .sum()
    }
}

/// Result of one expert on the host.
struct ExpertRef {
    /// Slots handled, in row order.
    slots: Vec<usize>,
    /// Unweighted expert outputs per slot (`[Dx]`).
    yrow: Vec<Vec<f64>>,
    /// Gradient to the expert input per slot (already times `w` for input weighting).
    dxin: Vec<Vec<f64>>,
    /// Routing-weight gradient per slot.
    dw: Vec<f64>,
    /// `(Σ dW r, Σ dW²)` of w1 and w2 in the tensors' flat layout.
    stats: [(f64, f64); 2],
    /// Flat dW1, dW2 (layout of the parameters) when requested.
    full: Option<(Vec<f64>, Vec<f64>)>,
}

struct Ctx<'a> {
    spec: &'a MoeSpec,
    g: &'a Gens,
    k: usize,
    xin: &'a [f64],
    dy: &'a [f64],
    w: &'a [f64],
}

fn expert_ref(c: &Ctx<'_>, e: usize, slots: Vec<usize>, keep_full: bool) -> ExpertRef {
    let s = c.spec;
    let (dx, f, wf) = (s.dx, s.f, s.act.width() * s.f);
    let gated = s.act.gated();
    // Index of element (out o, in c) of W1_e and (out c, in i) of W2_e, local to the expert.
    let l1 = |o: usize, ci: usize| match s.layout {
        Layout::OutIn => o * dx + ci,
        Layout::InOut => ci * wf + o,
    };
    let l2 = |co: usize, i: usize| match s.layout {
        Layout::OutIn => co * f + i,
        Layout::InOut => i * dx + co,
    };
    let (b1, b2) = (e * wf * dx, e * dx * f);
    let mut w1 = vec![0f32; wf * dx]; // [o][c]
    for o in 0..wf {
        for ci in 0..dx {
            w1[o * dx + ci] = c.g.w1.val(b1 + l1(o, ci));
        }
    }
    let mut w2 = vec![0f32; dx * f]; // [c][i]
    for co in 0..dx {
        for i in 0..f {
            w2[co * f + i] = c.g.w2.val(b2 + l2(co, i));
        }
    }
    let mut dw1 = vec![0f64; wf * dx];
    let mut dw2 = vec![0f64; dx * f];
    let (mut yrows, mut dxins, mut dws) = (Vec::new(), Vec::new(), Vec::new());
    for &sl in &slots {
        let t = sl / c.k;
        let wt = c.w[sl];
        let xt = &c.xin[t * dx..(t + 1) * dx];
        let xin: Vec<f64> = if s.weight_at_input { xt.iter().map(|v| v * wt).collect() } else { xt.to_vec() };
        let h: Vec<f64> = (0..wf).map(|o| w1[o * dx..(o + 1) * dx].iter().zip(&xin).map(|(&a, b)| a as f64 * b).sum()).collect();
        let a: Vec<f64> = (0..f).map(|i| act_ref(s.act, h[i], if gated { h[f + i] } else { 0.0 }, 0.0).0).collect();
        let yrow: Vec<f64> = (0..dx).map(|co| w2[co * f..(co + 1) * f].iter().zip(&a).map(|(&w, v)| w as f64 * v).sum()).collect();
        let g = &c.dy[t * dx..(t + 1) * dx];
        let scale_out = if s.weight_at_input { 1.0 } else { wt };
        let dyrow: Vec<f64> = g.iter().map(|v| v * scale_out).collect();
        let mut da = vec![0f64; f];
        for co in 0..dx {
            let dv = dyrow[co];
            let row = &w2[co * f..(co + 1) * f];
            for i in 0..f {
                da[i] += row[i] as f64 * dv;
                dw2[co * f + i] += dv * a[i];
            }
        }
        let mut dh = vec![0f64; wf];
        for i in 0..f {
            let (_, dg, du) = act_ref(s.act, h[i], if gated { h[f + i] } else { 0.0 }, da[i]);
            dh[i] = dg;
            if gated {
                dh[f + i] = du;
            }
        }
        let mut dxin = vec![0f64; dx];
        for o in 0..wf {
            let d = dh[o];
            if d == 0.0 {
                continue;
            }
            let row = &w1[o * dx..(o + 1) * dx];
            let drow = &mut dw1[o * dx..(o + 1) * dx];
            for ci in 0..dx {
                dxin[ci] += row[ci] as f64 * d;
                drow[ci] += d * xin[ci];
            }
        }
        let dwv = if s.weight_at_input { dxin.iter().zip(xt).map(|(a, b)| a * b).sum::<f64>() } else { g.iter().zip(&yrow).map(|(a, b)| a * b).sum::<f64>() };
        if s.weight_at_input {
            dxin.iter_mut().for_each(|v| *v *= wt);
        }
        yrows.push(yrow);
        dxins.push(dxin);
        dws.push(dwv);
    }
    // Statistics and flat copies in the parameters' layout.
    let mut st = [(0f64, 0f64); 2];
    let mut flat1 = if keep_full { vec![0f64; wf * dx] } else { Vec::new() };
    let mut flat2 = if keep_full { vec![0f64; dx * f] } else { Vec::new() };
    for o in 0..wf {
        for ci in 0..dx {
            let (v, li) = (dw1[o * dx + ci], l1(o, ci));
            st[0].0 += v * hash_val(PROJ_SEED, li as u64, 1.0) as f64;
            st[0].1 += v * v;
            if keep_full {
                flat1[li] = v;
            }
        }
    }
    for co in 0..dx {
        for i in 0..f {
            let (v, li) = (dw2[co * f + i], l2(co, i));
            st[1].0 += v * hash_val(PROJ_SEED, li as u64, 1.0) as f64;
            st[1].1 += v * v;
            if keep_full {
                flat2[li] = v;
            }
        }
    }
    ExpertRef { slots, yrow: yrows, dxin: dxins, dw: dws, stats: st, full: keep_full.then_some((flat1, flat2)) }
}

/// Shared expert on the host: `(S [T·D], dWgate [SF·D], dWup [SF·D], dWdown [D·SF], dx [T·D])`
/// given `dS` computed by `ds_of(S)`.
#[allow(clippy::type_complexity)]
fn shared_ref(spec: &MoeSpec, g: &Gens, x: &[f64], t: usize, ds_of: &dyn Fn(&[f64]) -> Vec<f64>) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let (d, sf) = (spec.d, spec.shared_f);
    let gated = spec.shared_act.gated();
    let chunk = sf.div_ceil(64).max(1);
    let n = sf.div_ceil(chunk);
    let row = |gn: &Gen, u: usize| -> Vec<f64> { (0..d).map(|c| gn.val(u * d + c) as f64).collect() };
    let col = |u: usize| -> Vec<f64> { (0..d).map(|c| g.sd.val(c * sf + u) as f64).collect() };
    let pre = |wg: &Option<Vec<f64>>, wu: &[f64], ti: usize| -> (f64, f64) {
        let xt = &x[ti * d..(ti + 1) * d];
        let uu: f64 = wu.iter().zip(xt).map(|(a, b)| a * b).sum();
        let gg: f64 = wg.as_ref().map_or(0.0, |w| w.iter().zip(xt).map(|(a, b)| a * b).sum());
        if gated { (gg, uu) } else { (uu, 0.0) }
    };
    // Pass 1: S.
    let parts = par_map(n, |ci| {
        let mut sp = vec![0f64; t * d];
        for u in ci * chunk..((ci + 1) * chunk).min(sf) {
            let wg = gated.then(|| row(&g.sg, u));
            let wu = row(&g.su, u);
            let wd = col(u);
            for ti in 0..t {
                let (a0, a1) = pre(&wg, &wu, ti);
                let a = act_ref(spec.shared_act, a0, a1, 0.0).0;
                for c in 0..d {
                    sp[ti * d + c] += wd[c] * a;
                }
            }
        }
        sp
    });
    let mut s = vec![0f64; t * d];
    for p in parts {
        s.iter_mut().zip(p).for_each(|(a, b)| *a += b);
    }
    let ds = ds_of(&s);
    // Pass 2: gradients.
    let parts = par_map(n, |ci| {
        let lo = ci * chunk;
        let hi = ((ci + 1) * chunk).min(sf);
        let mut dxp = vec![0f64; t * d];
        let mut dwg = vec![0f64; (hi - lo) * d];
        let mut dwu = vec![0f64; (hi - lo) * d];
        let mut dwd = vec![0f64; (hi - lo) * d]; // [u][c], transposed on assembly
        for u in lo..hi {
            let wg = gated.then(|| row(&g.sg, u));
            let wu = row(&g.su, u);
            let wd = col(u);
            for ti in 0..t {
                let (a0, a1) = pre(&wg, &wu, ti);
                let a = act_ref(spec.shared_act, a0, a1, 0.0).0;
                let dst = &ds[ti * d..(ti + 1) * d];
                let dsa: f64 = wd.iter().zip(dst).map(|(a, b)| a * b).sum();
                for c in 0..d {
                    dwd[(u - lo) * d + c] += dst[c] * a;
                }
                let (_, dg, du) = act_ref(spec.shared_act, a0, a1, dsa);
                // For non-gated activations the input is `u` and its gradient comes back as dg.
                let (dgv, duv) = if gated { (dg, du) } else { (0.0, dg) };
                let xt = &x[ti * d..(ti + 1) * d];
                for c in 0..d {
                    dwu[(u - lo) * d + c] += duv * xt[c];
                    dxp[ti * d + c] += duv * wu[c];
                }
                if let Some(wg) = &wg {
                    for c in 0..d {
                        dwg[(u - lo) * d + c] += dgv * xt[c];
                        dxp[ti * d + c] += dgv * wg[c];
                    }
                }
            }
        }
        (dxp, dwg, dwu, dwd)
    });
    let mut dx = vec![0f64; t * d];
    let (mut dwg, mut dwu, mut dwd) = (vec![0f64; sf * d], vec![0f64; sf * d], vec![0f64; d * sf]);
    for (ci, (dxp, pg, pu, pd)) in parts.into_iter().enumerate() {
        let lo = ci * chunk;
        dx.iter_mut().zip(dxp).for_each(|(a, b)| *a += b);
        let hi = lo + pg.len() / d;
        dwg[lo * d..hi * d].copy_from_slice(&pg);
        dwu[lo * d..hi * d].copy_from_slice(&pu);
        for u in lo..hi {
            for c in 0..d {
                dwd[c * sf + u] = pd[(u - lo) * d + c];
            }
        }
    }
    (s, dwg, dwu, dwd, dx)
}

struct Case {
    spec: MoeSpec,
    t: usize,
    skew: bool,
    /// `overwrite_expert_grads`, with the gradient buffers pre-filled with garbage.
    overwrite: bool,
}

fn run_case(gpu: &Gpu, c: &Case) -> Result<Vec<CheckReport>> {
    let mut spec_v = c.spec;
    spec_v.overwrite_expert_grads = c.overwrite;
    let spec = &spec_v;
    let (t, k, e, d, dx, f, sf) = (c.t, spec.k(), spec.e(), spec.d, spec.dx, spec.f, spec.shared_f);
    let cd = DType::BF16;
    let g = gens(spec, cd);
    let p = Dev::params(spec, gpu, &g)?;
    let gr = Dev::grads(spec, gpu, &p)?;
    if c.overwrite {
        fill_hash(gpu, &gr.w1, 999, 7.0)?;
        fill_hash(gpu, &gr.w2, 998, 7.0)?;
    }
    let separate_xe = dx != d;
    let x = g.x.device(gpu, &[t, d])?;
    let xe = separate_xe.then(|| g.xe.device(gpu, &[t, dx])).transpose()?;
    let dy = g.dy.device(gpu, &[t, dx])?;
    let fused = spec.fused_shared();
    let dys = (sf > 0 && !fused).then(|| g.dys.device(gpu, &[t, d])).transpose()?;
    let fixed_host = c.skew.then(|| synthetic_idx(t, k, e, 17, true));
    let fixed = fixed_host.as_ref().map(|v| gpu.upload_i32(v, &[t, k])).transpose()?;
    let pv = p.view();
    let gv = gr.view();
    let (out, sv) = forward(gpu, spec, &pv, &x, xe.as_ref(), fixed.as_ref(), None)?;
    let gdx = gpu.empty(&[t, d], DType::F32)?;
    let gdxe = separate_xe.then(|| gpu.empty(&[t, dx], DType::F32)).transpose()?;
    backward(gpu, spec, &pv, &gv, &x, xe.as_ref(), &sv, &dy, dys.as_ref(), None, &gdx, gdxe.as_ref(), false, None)?;

    // ---- device results
    let idx = gpu.to_vec_i32(sv.idx())?;
    let gw = gpu.to_vec_f32(&sv.router.w)?;
    let counts = sv.counts_host();
    let y = gpu.to_vec_f32(&out.y)?;
    let ys = out.y_shared.as_ref().map(|v| gpu.to_vec_f32(v)).transpose()?;
    let gdx_h = gpu.to_vec_f32(&gdx)?;
    let gdxe_h = gdxe.as_ref().map(|v| gpu.to_vec_f32(v)).transpose()?;
    let gdwr = gpu.to_vec_f32(&gr.router)?;
    let st1 = proj_stats(gpu, &gr.w1, PROJ_SEED)?;
    let st2 = proj_stats(gpu, &gr.w2, PROJ_SEED)?;

    // ---- host reference
    let xh = g.x.host(t * d);
    let xeh = if separate_xe { g.xe.host(t * dx) } else { xh.clone() };
    let dyh = g.dy.host(t * dx);
    let wr = g.router.host(e * d);
    let bias = spec.bias.then(|| g.bias.host(e));
    // The BF16 router writes BF16 logits (as HF `F.linear` on BF16): the reference rounds
    // its f64 logits the same way; the F32 router (Nemotron) keeps them.
    let logits: Vec<f64> = (0..t * e)
        .map(|i| {
            let (ti, ei) = (i / e, i % e);
            let l: f64 = xh[ti * d..(ti + 1) * d].iter().zip(&wr[ei * d..(ei + 1) * d]).map(|(a, b)| a * b).sum();
            if spec.router_dtype == DType::BF16 { round_bf16(l as f32) as f64 } else { l }
        })
        .collect();
    let dist = match (c.skew, c.overwrite) {
        (true, true) => "skew (fixed selection: hot expert 0, 3/4 empty), expert dW overwritten over garbage",
        (true, false) => "skew (fixed selection: hot expert 0, 3/4 empty)",
        _ => "router selection",
    };
    let mut r19 = CheckReport::new(format!("C019 {} T={t} E={e} k={k} D={d} Dx={dx} F={f} {:?} {dist}", spec.name, spec.act));
    // Selection.
    let key_tol = if spec.router_dtype == DType::BF16 { 5e-2 } else { 1e-4 };
    let (mut differ, mut invalid) = (0usize, 0usize);
    let mut wref = vec![0f64; t * k];
    for ti in 0..t {
        let l = &logits[ti * e..(ti + 1) * e];
        let gi = &idx[ti * k..(ti + 1) * k];
        let distinct = (0..k).all(|a| (0..e as i32).contains(&gi[a]) && (a + 1..k).all(|b| gi[a] != gi[b]));
        if !distinct {
            invalid += 1;
            continue;
        }
        match &fixed_host {
            Some(fx) => {
                if gi != &fx[ti * k..(ti + 1) * k] {
                    invalid += 1;
                }
            }
            None => {
                let (ri, _, _, keys) = reference_token(&spec.router, l, bias.as_deref(), None);
                if gi != ri.as_slice() {
                    differ += 1;
                    let kth = keys[ri[k - 1] as usize];
                    if !gi.iter().all(|&i| keys[i as usize] >= kth - key_tol) {
                        invalid += 1;
                    }
                }
            }
        }
        let (_, w, _, _) = reference_token(&spec.router, l, bias.as_deref(), Some(gi));
        wref[ti * k..(ti + 1) * k].copy_from_slice(&w);
    }
    if invalid > 0 {
        fail(&mut r19, format!("{invalid} tokens with an invalid selection"));
    }
    if counts.iter().sum::<usize>() != t * k {
        fail(&mut r19, format!("rows {} != T*k {}", counts.iter().sum::<usize>(), t * k));
    }
    rel(&mut r19, "routing weights", &gw, &wref, 2e-2);
    // Experts.
    let mut per_expert: Vec<Vec<usize>> = vec![Vec::new(); e];
    for (s, &i) in idx.iter().enumerate() {
        if (0..e as i32).contains(&i) {
            per_expert[i as usize].push(s);
        }
    }
    let hit: Vec<usize> = (0..e).filter(|&i| !per_expert[i].is_empty()).collect();
    let hot = *hit.iter().max_by_key(|&&i| (per_expert[i].len(), usize::MAX - i)).unwrap();
    let mut full_set = vec![hot, *hit.last().unwrap()];
    if let Some(&single) = hit.iter().find(|&&i| per_expert[i].len() == 1) {
        full_set.push(single);
    }
    full_set.sort_unstable();
    full_set.dedup();
    let ctx = Ctx { spec, g: &g, k, xin: &xeh, dy: &dyh, w: &wref };
    let refs = par_map(hit.len(), |i| {
        let ex = hit[i];
        expert_ref(&ctx, ex, per_expert[ex].clone(), full_set.contains(&ex))
    });
    let mut yrout = vec![0f64; t * dx]; // routed part, slot order per token
    let mut dxe_ref = vec![0f64; t * dx];
    let mut dwref = vec![0f64; t * k];
    let mut row_y: Vec<Option<&Vec<f64>>> = vec![None; t * k];
    let mut row_dx: Vec<Option<&Vec<f64>>> = vec![None; t * k];
    for er in &refs {
        for (j, &s) in er.slots.iter().enumerate() {
            row_y[s] = Some(&er.yrow[j]);
            row_dx[s] = Some(&er.dxin[j]);
            dwref[s] = er.dw[j];
        }
    }
    for ti in 0..t {
        for j in 0..k {
            let s = ti * k + j;
            let wt = if spec.weight_at_input { 1.0 } else { wref[s] };
            for co in 0..dx {
                yrout[ti * dx + co] += wt * row_y[s].unwrap()[co];
                dxe_ref[ti * dx + co] += row_dx[s].unwrap()[co];
            }
        }
    }
    // Per-expert dW statistics (every expert) and full slices (a few).
    for (which, st, gst) in [("dW1", 0usize, &st1), ("dW2", 1, &st2)] {
        let (mut gp, mut wp, mut gq, mut wq) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut nonzero_empty = 0usize;
        for i in 0..e {
            if per_expert[i].is_empty() {
                if gst[i].1 != 0.0 {
                    nonzero_empty += 1;
                }
                continue;
            }
            let er = &refs[hit.binary_search(&i).unwrap()];
            let (rp, rq) = er.stats[st];
            let norm = rq.sqrt().max(1e-30);
            gp.push((gst[i].0 / norm) as f32);
            wp.push((rp / norm) as f32);
            gq.push((gst[i].1 / rq.max(1e-30)) as f32);
            wq.push(1.0f32);
        }
        r19.compare(&format!("{which} random projection / ‖dW_e‖, all {} hit experts", hit.len()), &gp, &wp, 2e-2, 0.0);
        r19.compare(&format!("{which} Σ dW² ratio, all hit experts"), &gq, &wq, 4e-2, 0.0);
        if nonzero_empty > 0 {
            fail(&mut r19, format!("{which}: {nonzero_empty} empty experts have non-zero gradients"));
        }
    }
    for &ex in &full_set {
        let er = &refs[hit.binary_search(&ex).unwrap()];
        let (f1, f2) = er.full.as_ref().unwrap();
        rel(&mut r19, &format!("dW1 expert {ex} ({} rows)", er.slots.len()), &gpu.to_vec_f32(&gr.w1.narrow0(ex, 1))?, f1, 2e-2);
        rel(&mut r19, &format!("dW2 expert {ex} ({} rows)", er.slots.len()), &gpu.to_vec_f32(&gr.w2.narrow0(ex, 1))?, f2, 2e-2);
    }
    // Router backward.
    let mut dlog = vec![0f64; t * e];
    for ti in 0..t {
        let l = &logits[ti * e..(ti + 1) * e];
        let gi = &idx[ti * k..(ti + 1) * k];
        let dl = router::reference_token_backward(&spec.router, l, gi, &dwref[ti * k..(ti + 1) * k], None);
        dlog[ti * e..(ti + 1) * e].copy_from_slice(&dl);
    }
    let dwr: Vec<f64> = (0..e * d)
        .map(|i| {
            let (ei, ci) = (i / d, i % d);
            (0..t).map(|ti| dlog[ti * e + ei] * xh[ti * d + ci]).sum()
        })
        .collect();
    let mut dx_ref: Vec<f64> = (0..t * d)
        .map(|i| {
            let (ti, ci) = (i / d, i % d);
            (0..e).map(|ei| dlog[ti * e + ei] * wr[ei * d + ci]).sum()
        })
        .collect();
    rel(&mut r19, "router dW", &gdwr, &dwr, 3e-2);
    if !separate_xe {
        dx_ref.iter_mut().zip(&dxe_ref).for_each(|(a, b)| *a += b);
    } else {
        rel(&mut r19, "dxe (expert input, latent)", gdxe_h.as_ref().unwrap(), &dxe_ref, 2e-2);
    }
    // Shared expert.
    let mut reports = Vec::new();
    let mut y_ref = yrout.clone();
    if sf > 0 {
        let mut r17 = CheckReport::new(format!("C017 {} T={t} D={d} SF={sf} {:?}{} {dist}", spec.name, spec.shared_act, if spec.shared_gate { " sigmoid shared_expert_gate" } else { "" }));
        let gate_w = spec.shared_gate.then(|| g.gate_w.host(d));
        let gl: Vec<f64> = (0..t).map(|ti| gate_w.as_ref().map_or(0.0, |w| w.iter().zip(&xh[ti * d..(ti + 1) * d]).map(|(a, b)| a * b).sum())).collect();
        let sig: Vec<f64> = gl.iter().map(|&v| if spec.shared_gate { 1.0 / (1.0 + (-v).exp()) } else { 1.0 }).collect();
        let dysh = (!fused).then(|| g.dys.host(t * d));
        let ds_of = |_s: &[f64]| -> Vec<f64> {
            match &dysh {
                Some(v) => v.clone(),
                None => (0..t * d).map(|i| sig[i / d] * dyh[i]).collect(),
            }
        };
        let (s, dwg, dwu, dwd, dxs) = shared_ref(spec, &g, &xh, t, &ds_of);
        dx_ref.iter_mut().zip(&dxs).for_each(|(a, b)| *a += b);
        if fused {
            y_ref.iter_mut().zip(&s).enumerate().for_each(|(i, (a, b))| *a += sig[i / d] * b);
        } else {
            rel(&mut r17, "y_shared", ys.as_ref().unwrap(), &s, 1e-2);
        }
        if let Some(gw_) = &gate_w {
            // d(gate logit) = σ(1-σ) <dy, S>; dW_gate = Σ_t dgl x_t; dx += dgl W_gate.
            let dgl: Vec<f64> = (0..t).map(|ti| sig[ti] * (1.0 - sig[ti]) * (0..d).map(|c| dyh[ti * d + c] * s[ti * d + c]).sum::<f64>()).collect();
            let dwgate: Vec<f64> = (0..d).map(|c| (0..t).map(|ti| dgl[ti] * xh[ti * d + c]).sum()).collect();
            for ti in 0..t {
                for c in 0..d {
                    dx_ref[ti * d + c] += dgl[ti] * gw_[c];
                }
            }
            rel(&mut r17, "shared_expert_gate dW", &gpu.to_vec_f32(gr.gate_w.as_ref().unwrap())?, &dwgate, 3e-2);
        }
        if let Some(t_) = &gr.sg {
            rel(&mut r17, "shared gate_proj dW", &gpu.to_vec_f32(t_)?, &dwg, 2e-2);
        }
        rel(&mut r17, "shared up_proj dW", &gpu.to_vec_f32(gr.su.as_ref().unwrap())?, &dwu, 2e-2);
        rel(&mut r17, "shared down_proj dW", &gpu.to_vec_f32(gr.sd.as_ref().unwrap())?, &dwd, 2e-2);
        rel(&mut r17, if fused { "y = routed + shared (merged)" } else { "y routed" }, &y, &y_ref, 1e-2);
        rel(&mut r17, "dx (router + routed + shared)", &gdx_h, &dx_ref, 2e-2);
        reports.push(r17);
    }
    rel(&mut r19, "y", &y, &y_ref, 1e-2);
    rel(&mut r19, "dx", &gdx_h, &dx_ref, 2e-2);
    let empty = counts.iter().filter(|&&v| v == 0).count();
    let note = format!(
        "rows={} (T*k={}), hit experts {}, empty {empty}/{e}, max rows {}, selection differs from f64 on {differ}/{t} tokens (allowed within key tol {key_tol}); grouped path {}",
        counts.iter().sum::<usize>(),
        t * k,
        hit.len(),
        counts.iter().max().unwrap(),
        if gpu.blas()?.grouped_rejected().is_empty() { "cublasGemmGroupedBatchedEx" } else { "loop for rejected dtype combos" },
    );
    r19.note = if r19.note.is_empty() { note } else { format!("{}; {note}", r19.note) };
    reports.insert(0, r19);
    drop((p, gr, out, sv));
    gpu.release_pool();
    Ok(reports)
}

pub fn check_all(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    // Hash fill equals rand_vec bitwise (the reference regenerates weights from it).
    let mut r = CheckReport::new("fill_hash == registry::rand_vec (f32, bf16)");
    for dt in [DType::F32, DType::BF16] {
        let n = 10_007;
        let t = gpu.empty(&[n], dt)?;
        fill_hash(gpu, &t, 42, 0.37)?;
        let want: Vec<f32> = crate::registry::rand_vec(n, 42, 0.37).into_iter().map(|v| if dt == DType::BF16 { round_bf16(v) } else { v }).collect();
        r.compare(&format!("{dt}"), &gpu.to_vec_f32(&t)?, &want, 0.0, 0.0);
    }
    out.push(r);
    let cases = [
        Case { spec: MoeSpec::qwen4(), t: 48, skew: false, overwrite: false },
        Case { spec: MoeSpec::qwen4(), t: 48, skew: true, overwrite: false },
        Case { spec: MoeSpec::qwen4(), t: 48, skew: true, overwrite: true },
        Case { spec: MoeSpec::deepseek(), t: 12, skew: false, overwrite: false },
        Case { spec: MoeSpec::deepseek(), t: 12, skew: true, overwrite: false },
        Case { spec: MoeSpec::nemotron(), t: 16, skew: false, overwrite: false },
        Case { spec: MoeSpec::nemotron(), t: 16, skew: true, overwrite: false },
        Case { spec: MoeSpec::nemotron(), t: 16, skew: true, overwrite: true },
        Case { spec: MoeSpec::maverick(), t: 16, skew: false, overwrite: false },
        Case { spec: MoeSpec::maverick(), t: 16, skew: true, overwrite: false },
    ];
    for c in &cases {
        out.extend(run_case(gpu, c)?);
    }
    Ok(out)
}

// ----- benchmark ----------------------------------------------------------------------

pub fn bench_host(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let mut spec = MoeSpec::hosts()[args.get("H", 0).min(3)];
    spec.grouped_loop = args.get("LOOP", 0) == 1;
    spec.overwrite_expert_grads = args.get("OVERWRITE", 0) == 1;
    let cases: Vec<(usize, bool)> = if args.dims.iter().any(|(k, _)| k == "T") {
        vec![(args.get("T", 8192), args.get("SKEW", 0) == 1)]
    } else {
        vec![(2048, false), (8192, false), (32768, false), (8192, true)]
    };
    let cd = args.dtype;
    let (k, e, d, dx, sf) = (spec.k(), spec.e(), spec.d, spec.dx, spec.shared_f);
    let g = gens(&spec, cd);
    let p = Dev::params(&spec, gpu, &g)?;
    let gr = Dev::grads(&spec, gpu, &p)?;
    let param_gib = p.bytes() as f64 / (1u64 << 30) as f64;
    let grad_gib = gr.bytes() as f64 / (1u64 << 30) as f64;
    let mut out = Vec::new();
    for (t, skew) in cases {
        let x = g.x.device(gpu, &[t, d])?;
        let xe = (dx != d).then(|| g.xe.device(gpu, &[t, dx])).transpose()?;
        let dy = g.dy.device(gpu, &[t, dx])?;
        let dys = (sf > 0 && !spec.fused_shared()).then(|| g.dys.device(gpu, &[t, d])).transpose()?;
        let idx = if skew {
            synthetic_idx(t, k, e, 5, true)
        } else if (t * k).is_multiple_of(e) {
            balanced_idx(t, k, e)
        } else {
            synthetic_idx(t, k, e, 5, false)
        };
        let fixed = gpu.upload_i32(&idx, &[t, k])?;
        let dxg = gpu.empty(&[t, d], DType::F32)?;
        let dxeg = (dx != d).then(|| gpu.empty(&[t, dx], DType::F32)).transpose()?;
        let (pv, gv) = (p.view(), gr.view());
        let step = |ph: Option<&mut Phases>| -> Result<Vec<usize>> {
            let mut ph = ph;
            let (o, sv) = forward(gpu, &spec, &pv, &x, xe.as_ref(), Some(&fixed), ph.as_deref_mut())?;
            backward(gpu, &spec, &pv, &gv, &x, xe.as_ref(), &sv, &dy, dys.as_ref(), None, &dxg, dxeg.as_ref(), false, ph)?;
            drop(o);
            Ok(sv.counts_host())
        };
        let mut counts = Vec::new();
        for _ in 0..args.warmup.max(1) {
            counts = step(None)?;
        }
        gpu.sync()?;
        gpu.reset_peak();
        let mut samples: Vec<(&'static str, Vec<f64>)> = Vec::new();
        let mut total = Vec::new();
        for _ in 0..args.iters {
            let mut ph = Phases::new(gpu)?;
            step(Some(&mut ph))?;
            let tot = ph.totals()?;
            total.push(tot.iter().filter(|(n, _)| *n != "backward_start").map(|(_, v)| v).sum::<f64>());
            for (n, v) in tot {
                match samples.iter_mut().find(|(m, _)| *m == n) {
                    Some(s) => s.1.push(v),
                    None => samples.push((n, vec![v])),
                }
            }
        }
        let peak = gpu.mem_stats().peak_allocated as f64 / (1u64 << 30) as f64;
        let r = t * k;
        let empty = counts.iter().filter(|&&c| c == 0).count();
        let dw_mode = if spec.overwrite_expert_grads { "expert dW overwrite (beta=0)" } else { "expert dW += (beta=1)" };
        let path = if spec.grouped_loop {
            "loop".to_string()
        } else if !gpu.blas()?.has_grouped() {
            "loop (no grouped symbol)".to_string()
        } else {
            let rej = gpu.blas()?.grouped_rejected();
            if rej.is_empty() { "grouped".to_string() } else { format!("grouped, loop for {rej:?}") }
        };
        let shape = format!(
            "{} T={t} {} E={e} k={k} D={d} Dx={dx} F={} SF={sf} R={r} rows/expert mean {:.1} max {} empty {empty}/{e}; params {param_gib:.1} GiB + F32 grads {grad_gib:.1} GiB, peak allocated {peak:.1} GiB; gemm path {path}; {dw_mode}",
            spec.name,
            if skew { "skew" } else { "balanced" },
            spec.f,
            r as f64 / e as f64,
            counts.iter().max().unwrap(),
        );
        let ef = spec.expert_flops(r);
        for (n, s) in samples {
            if n == "backward_start" {
                continue;
            }
            let flops = match n {
                "grouped_gemm_fwd" | "grouped_gemm_dX" | "grouped_gemm_dW" => ef,
                "shared_fwd" => spec.shared_flops(t),
                "shared_bwd" => 2.0 * spec.shared_flops(t),
                "router" => 2.0 * (t * d * e) as f64,
                "router_bwd" => 4.0 * (t * d * e) as f64,
                _ => 0.0,
            };
            out.push(BenchReport { name: n.into(), shape: shape.clone(), samples_ms: s, flops, bytes: 0.0 });
        }
        let all = 3.0 * (ef + spec.shared_flops(t)) + 6.0 * (t * d * e) as f64;
        out.push(BenchReport { name: "layer fwd+bwd".into(), shape, samples_ms: total, flops: all, bytes: 0.0 });
        gpu.release_pool();
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::hash_val;

    #[test]
    fn hash_matches_rand_vec() {
        let v = crate::registry::rand_vec(1000, 7, 0.3);
        for (i, &x) in v.iter().enumerate() {
            assert_eq!(hash_val(7, i as u64, 0.3).to_bits(), x.to_bits());
        }
    }
}

#[cfg(test)]
mod fd_tests {
    //! The f64 reference's gradients against central finite differences of its own
    //! forward (tiny shapes), so a GPU/reference mismatch on the H200 points at the GPU.
    use super::*;

    fn tiny(act: Act, layout: Layout, wai: bool, gated_shared: bool) -> MoeSpec {
        let mut s = MoeSpec::qwen4();
        s.router = RouterSpec { e: 5, k: 2, ..s.router };
        s.d = 7;
        s.dx = 6;
        s.f = 4;
        s.act = act;
        s.layout = layout;
        s.weight_at_input = wai;
        s.shared_f = 3;
        s.shared_act = if gated_shared { Act::SwiGlu } else { Act::Relu2 };
        s
    }

    fn loss(spec: &MoeSpec, g: &Gens, xin: &[f64], dy: &[f64], w: &[f64], slots: &[Vec<usize>]) -> f64 {
        let ctx = Ctx { spec, g, k: spec.k(), xin, dy, w };
        let mut l = 0.0;
        for (e, s) in slots.iter().enumerate() {
            let r = expert_ref(&ctx, e, s.clone(), false);
            for (j, &sl) in r.slots.iter().enumerate() {
                let t = sl / spec.k();
                let c = if spec.weight_at_input { 1.0 } else { w[sl] };
                l += c * r.yrow[j].iter().zip(&dy[t * spec.dx..(t + 1) * spec.dx]).map(|(a, b)| a * b).sum::<f64>();
            }
        }
        l
    }

    #[test]
    fn expert_reference_gradients_match_finite_differences() {
        for (act, layout, wai) in [(Act::SwiGlu, Layout::OutIn, false), (Act::SwiGluClamped(1.0), Layout::OutIn, false), (Act::Relu2, Layout::OutIn, false), (Act::SwiGlu, Layout::InOut, true)] {
            let spec = tiny(act, layout, wai, true);
            let g = gens(&spec, DType::F32);
            let (t, k, dx) = (3usize, 2usize, spec.dx);
            let xin: Vec<f64> = (0..t * dx).map(|i| hash_val(1, i as u64, 1.0) as f64).collect();
            let dy: Vec<f64> = (0..t * dx).map(|i| hash_val(2, i as u64, 1.0) as f64).collect();
            let w: Vec<f64> = (0..t * k).map(|i| 0.5 + 0.4 * hash_val(3, i as u64, 1.0) as f64).collect();
            let idx = [0usize, 3, 3, 1, 4, 0];
            let mut slots = vec![Vec::new(); spec.e()];
            for (s, &e) in idx.iter().enumerate() {
                slots[e].push(s);
            }
            let ctx = Ctx { spec: &spec, g: &g, k, xin: &xin, dy: &dy, w: &w };
            let mut dxin = vec![0f64; t * dx];
            let mut dw = vec![0f64; t * k];
            for (e, s) in slots.iter().enumerate() {
                let r = expert_ref(&ctx, e, s.clone(), false);
                for (j, &sl) in r.slots.iter().enumerate() {
                    for c in 0..dx {
                        dxin[(sl / k) * dx + c] += r.dxin[j][c];
                    }
                    dw[sl] = r.dw[j];
                }
            }
            let h = 1e-6;
            for i in 0..t * dx {
                let (mut p, mut m) = (xin.clone(), xin.clone());
                p[i] += h;
                m[i] -= h;
                let fd = (loss(&spec, &g, &p, &dy, &w, &slots) - loss(&spec, &g, &m, &dy, &w, &slots)) / (2.0 * h);
                assert!((fd - dxin[i]).abs() < 1e-6 * (1.0 + fd.abs()), "{act:?} {layout:?} dxin[{i}] {} vs fd {fd}", dxin[i]);
            }
            for i in 0..t * k {
                let (mut p, mut m) = (w.clone(), w.clone());
                p[i] += h;
                m[i] -= h;
                let fd = (loss(&spec, &g, &xin, &dy, &p, &slots) - loss(&spec, &g, &xin, &dy, &m, &slots)) / (2.0 * h);
                assert!((fd - dw[i]).abs() < 1e-6 * (1.0 + fd.abs()), "{act:?} {layout:?} dw[{i}] {} vs fd {fd}", dw[i]);
            }
        }
    }

    #[test]
    fn shared_reference_dx_matches_finite_differences() {
        for gated in [true, false] {
            let spec = tiny(Act::SwiGlu, Layout::OutIn, false, gated);
            let g = gens(&spec, DType::F32);
            let (t, d) = (3usize, spec.d);
            let x: Vec<f64> = (0..t * d).map(|i| hash_val(4, i as u64, 1.0) as f64).collect();
            let dsv: Vec<f64> = (0..t * d).map(|i| hash_val(5, i as u64, 1.0) as f64).collect();
            let ds_of = |_: &[f64]| dsv.clone();
            let (_, _, _, _, dx) = shared_ref(&spec, &g, &x, t, &ds_of);
            let l = |x: &[f64]| -> f64 {
                let (s, ..) = shared_ref(&spec, &g, x, t, &ds_of);
                s.iter().zip(&dsv).map(|(a, b)| a * b).sum()
            };
            let h = 1e-6;
            for i in 0..t * d {
                let (mut p, mut m) = (x.clone(), x.clone());
                p[i] += h;
                m[i] -= h;
                let fd = (l(&p) - l(&m)) / (2.0 * h);
                assert!((fd - dx[i]).abs() < 1e-6 * (1.0 + fd.abs()), "gated={gated} dx[{i}] {} vs fd {fd}", dx[i]);
            }
        }
    }
}

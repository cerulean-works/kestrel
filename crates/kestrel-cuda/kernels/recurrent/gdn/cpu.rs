//! CPU reference of the gated delta rule (f64), written from Hugging Face's
//! `torch_recurrent_gated_delta_rule` (Qwen3.5 / Qwen4), token by token, plus its
//! hand-derived backward (checked against finite differences in the tests).
//!
//! Per value head `h` (key head `h / (Hv/Hk)`), token `t`, state `S` `[dk, dv]`:
//! ```text
//! q^ = scale * l2norm(q), k^ = l2norm(k)          (l2norm(x) = x / sqrt(sum x^2 + 1e-6))
//! S~ = exp(g_t) * S_{t-1}                           (S_{t-1} = 0 at a document start)
//! delta = beta_t * (v_t - S~^T k^)                  (linear attention: beta_t * v_t)
//! S_t = S~ + k^ delta^T,   o_t = S_t^T q^
//! ```

use std::thread;

/// Head layout. `qkv` rows are `[q (hk*dk) | k (hk*dk) | v (hv*dv)]` (HF's `mixed_qkv`
/// after the convolution); `g`, `beta` are `[T, hv]`; `o` is `[T, hv*dv]`.
#[derive(Clone, Copy, Debug)]
pub struct Dims {
    pub b: usize,
    pub s: usize,
    pub hk: usize,
    pub hv: usize,
    pub dk: usize,
    pub dv: usize,
}

impl Dims {
    pub fn t(&self) -> usize {
        self.b * self.s
    }
    pub fn width(&self) -> usize {
        2 * self.hk * self.dk + self.hv * self.dv
    }
    pub fn group(&self) -> usize {
        self.hv / self.hk
    }
}

/// Formula switches shared with the GPU op.
#[derive(Clone, Copy, Debug)]
pub struct Rule {
    /// L2-normalise q and k (eps 1e-6) inside the op (HF `use_qk_l2norm_in_kernel=True`).
    pub l2norm: bool,
    /// Query scale; HF uses `dk^-0.5`.
    pub scale: f64,
    /// Delta rule (Gated DeltaNet); `false` is gated linear attention `S = e^g S + beta k v^T`.
    pub delta: bool,
}

const EPS: f64 = 1e-6;

/// Normalised and scaled q^, k^ of one key head at token t, with `1/||.||` (1 without l2norm).
fn qk_hat(dims: &Dims, rule: &Rule, qkv: &[f32], t: usize, kh: usize) -> (Vec<f64>, Vec<f64>, f64, f64) {
    let w = dims.width();
    let row = &qkv[t * w..(t + 1) * w];
    let q: Vec<f64> = row[kh * dims.dk..(kh + 1) * dims.dk].iter().map(|&v| v as f64).collect();
    let k0 = dims.hk * dims.dk + kh * dims.dk;
    let k: Vec<f64> = row[k0..k0 + dims.dk].iter().map(|&v| v as f64).collect();
    let rn = |x: &[f64]| if rule.l2norm { 1.0 / (x.iter().map(|v| v * v).sum::<f64>() + EPS).sqrt() } else { 1.0 };
    let (rq, rk) = (rn(&q), rn(&k));
    (
        q.iter().map(|v| v * rq * rule.scale).collect(),
        k.iter().map(|v| v * rk).collect(),
        rq,
        rk,
    )
}

/// One head's inputs over a row, in f64.
struct HeadInputs {
    q: Vec<Vec<f64>>,
    k: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
    g: Vec<f64>,
    beta: Vec<f64>,
}

fn head_inputs(dims: &Dims, rule: &Rule, qkv: &[f32], g: &[f32], beta: &[f32], b: usize, h: usize) -> HeadInputs {
    let (s, w) = (dims.s, dims.width());
    let kh = h / dims.group();
    let mut hi = HeadInputs { q: vec![], k: vec![], v: vec![], g: vec![], beta: vec![] };
    for i in 0..s {
        let t = b * s + i;
        let (q, k, _, _) = qk_hat(dims, rule, qkv, t, kh);
        hi.q.push(q);
        hi.k.push(k);
        let v0 = 2 * dims.hk * dims.dk + h * dims.dv;
        hi.v.push(qkv[t * w + v0..t * w + v0 + dims.dv].iter().map(|&x| x as f64).collect());
        hi.g.push(g[t * dims.hv + h] as f64);
        hi.beta.push(beta[t * dims.hv + h] as f64);
    }
    hi
}

/// One step: `S <- step(S)`, returns `(o, kv)` (`kv = S~^T k^`, needed by backward).
fn step(dims: &Dims, rule: &Rule, s: &mut [f64], hi: &HeadInputs, i: usize, reset: bool) -> Vec<f64> {
    let (dk, dv) = (dims.dk, dims.dv);
    let e = hi.g[i].exp();
    for x in s.iter_mut() {
        *x = if reset { 0.0 } else { *x * e };
    }
    let k = &hi.k[i];
    let mut delta = hi.v[i].clone();
    if rule.delta {
        for j in 0..dv {
            let kv: f64 = (0..dk).map(|a| s[a * dv + j] * k[a]).sum();
            delta[j] -= kv;
        }
    }
    for d in delta.iter_mut() {
        *d *= hi.beta[i];
    }
    for a in 0..dk {
        for j in 0..dv {
            s[a * dv + j] += k[a] * delta[j];
        }
    }
    (0..dv).map(|j| (0..dk).map(|a| s[a * dv + j] * hi.q[i][a]).sum()).collect()
}

/// Runs `f(b, h)` for every (row, value head) on all CPUs; results in `(b, h)` order.
fn par_heads<R: Send>(dims: &Dims, f: impl Fn(usize, usize) -> R + Sync) -> Vec<R> {
    let jobs: Vec<(usize, usize)> = (0..dims.b).flat_map(|b| (0..dims.hv).map(move |h| (b, h))).collect();
    let n = thread::available_parallelism().map_or(4, |n| n.get()).min(jobs.len().max(1));
    let mut out: Vec<Option<R>> = (0..jobs.len()).map(|_| None).collect();
    thread::scope(|sc| {
        let chunks: Vec<_> = out.chunks_mut(jobs.len().div_ceil(n)).collect();
        let per = jobs.len().div_ceil(n);
        for (ci, slot) in chunks.into_iter().enumerate() {
            let jobs = &jobs;
            let f = &f;
            sc.spawn(move || {
                for (k, o) in slot.iter_mut().enumerate() {
                    let (b, h) = jobs[ci * per + k];
                    *o = Some(f(b, h));
                }
            });
        }
    });
    out.into_iter().map(|o| o.unwrap()).collect()
}

/// Forward: `(o [T, hv*dv], final state [b, hv, dk, dv])`. `pos[t]` is the token's position
/// in its document (0 resets the state).
pub fn forward(dims: &Dims, rule: &Rule, qkv: &[f32], g: &[f32], beta: &[f32], pos: &[usize]) -> (Vec<f32>, Vec<f32>) {
    let (dk, dv, s) = (dims.dk, dims.dv, dims.s);
    let res = par_heads(dims, |b, h| {
        let hi = head_inputs(dims, rule, qkv, g, beta, b, h);
        let mut st = vec![0f64; dk * dv];
        let mut o = Vec::with_capacity(s * dv);
        for i in 0..s {
            o.extend(step(dims, rule, &mut st, &hi, i, pos[b * s + i] == 0));
        }
        (o, st)
    });
    let mut out = vec![0f32; dims.t() * dims.hv * dv];
    let mut fin = vec![0f32; dims.b * dims.hv * dk * dv];
    for (idx, (o, st)) in res.into_iter().enumerate() {
        let (b, h) = (idx / dims.hv, idx % dims.hv);
        for i in 0..s {
            for j in 0..dv {
                out[((b * s + i) * dims.hv + h) * dv + j] = o[i * dv + j] as f32;
            }
        }
        for (x, y) in fin[idx * dk * dv..(idx + 1) * dk * dv].iter_mut().zip(&st) {
            *x = *y as f32;
        }
    }
    (out, fin)
}

/// Backward of [`forward`] for output gradient `d_o` `[T, hv*dv]`: `(dqkv, dg, dbeta)`.
pub fn backward(
    dims: &Dims,
    rule: &Rule,
    qkv: &[f32],
    g: &[f32],
    beta: &[f32],
    pos: &[usize],
    d_o: &[f32],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (dk, dv, s) = (dims.dk, dims.dv, dims.s);
    const SEG: usize = 64;
    // Per head: dq^, dk^ (before l2norm/group sum), dv, dg, dbeta, each per token.
    let res = par_heads(dims, |b, h| {
        let hi = head_inputs(dims, rule, qkv, g, beta, b, h);
        let reset = |i: usize| pos[b * s + i] == 0;
        // Checkpoints: state before each segment of SEG tokens.
        let mut ckpt = Vec::new();
        let mut st = vec![0f64; dk * dv];
        for i in 0..s {
            if i % SEG == 0 {
                ckpt.push(st.clone());
            }
            step(dims, rule, &mut st, &hi, i, reset(i));
        }
        let mut dq = vec![vec![0f64; dk]; s];
        let mut dkk = vec![vec![0f64; dk]; s];
        let mut dvv = vec![vec![0f64; dv]; s];
        let mut dg = vec![0f64; s];
        let mut db = vec![0f64; s];
        let mut ds = vec![0f64; dk * dv]; // grad of the state after token i
        for seg in (0..s.div_ceil(SEG)).rev() {
            let (i0, i1) = (seg * SEG, ((seg + 1) * SEG).min(s));
            // states[k] = state before token i0+k.
            let mut states = vec![ckpt[seg].clone()];
            let mut st = ckpt[seg].clone();
            for i in i0..i1 {
                step(dims, rule, &mut st, &hi, i, reset(i));
                states.push(st.clone());
            }
            for i in (i0..i1).rev() {
                let prev = &states[i - i0];
                let cur = &states[i - i0 + 1];
                let (q, k, v) = (&hi.q[i], &hi.k[i], &hi.v[i]);
                let doi: Vec<f64> = (0..dv).map(|j| d_o[((b * s + i) * dims.hv + h) * dv + j] as f64).collect();
                // o = S_t^T q
                for a in 0..dk {
                    dq[i][a] = (0..dv).map(|j| cur[a * dv + j] * doi[j]).sum();
                    for j in 0..dv {
                        ds[a * dv + j] += q[a] * doi[j];
                    }
                }
                let e = if reset(i) { 0.0 } else { hi.g[i].exp() };
                let sd: Vec<f64> = prev.iter().map(|x| x * e).collect(); // S~
                let kv: Vec<f64> = (0..dv).map(|j| (0..dk).map(|a| sd[a * dv + j] * k[a]).sum()).collect();
                let resid: Vec<f64> = (0..dv).map(|j| if rule.delta { v[j] - kv[j] } else { v[j] }).collect();
                let delta: Vec<f64> = resid.iter().map(|r| r * hi.beta[i]).collect();
                // S_t = S~ + k delta^T
                let ddelta: Vec<f64> = (0..dv).map(|j| (0..dk).map(|a| ds[a * dv + j] * k[a]).sum()).collect();
                for a in 0..dk {
                    dkk[i][a] = (0..dv).map(|j| ds[a * dv + j] * delta[j]).sum();
                }
                db[i] = (0..dv).map(|j| ddelta[j] * resid[j]).sum();
                for j in 0..dv {
                    dvv[i][j] = hi.beta[i] * ddelta[j];
                }
                if rule.delta {
                    // delta = beta (v - S~^T k): dS~ += k dkv^T, dk += S~ dkv, dkv = -beta ddelta.
                    let dkv: Vec<f64> = ddelta.iter().map(|d| -hi.beta[i] * d).collect();
                    for a in 0..dk {
                        dkk[i][a] += (0..dv).map(|j| sd[a * dv + j] * dkv[j]).sum::<f64>();
                        for j in 0..dv {
                            ds[a * dv + j] += k[a] * dkv[j];
                        }
                    }
                }
                // ds is now dS~; S~ = e^g S_{t-1}.
                dg[i] = ds.iter().zip(&sd).map(|(x, y)| x * y).sum();
                for x in ds.iter_mut() {
                    *x *= e;
                }
            }
        }
        (dq, dkk, dvv, dg, db)
    });
    let w = dims.width();
    let mut dqkv = vec![0f32; dims.t() * w];
    let mut dg_out = vec![0f32; dims.t() * dims.hv];
    let mut db_out = vec![0f32; dims.t() * dims.hv];
    // Sum dq^, dk^ over each key head's value heads, then back through scale and l2norm.
    let mut dqh = vec![0f64; dims.t() * dims.hk * dk];
    let mut dkh = vec![0f64; dims.t() * dims.hk * dk];
    for (idx, (dq, dkk, dvv, dg, db)) in res.into_iter().enumerate() {
        let (b, h) = (idx / dims.hv, idx % dims.hv);
        let kh = h / dims.group();
        for i in 0..s {
            let t = b * s + i;
            for a in 0..dk {
                dqh[(t * dims.hk + kh) * dk + a] += dq[i][a];
                dkh[(t * dims.hk + kh) * dk + a] += dkk[i][a];
            }
            let v0 = 2 * dims.hk * dk + h * dv;
            for j in 0..dv {
                dqkv[t * w + v0 + j] = dvv[i][j] as f32;
            }
            dg_out[t * dims.hv + h] = dg[i] as f32;
            db_out[t * dims.hv + h] = db[i] as f32;
        }
    }
    for t in 0..dims.t() {
        for kh in 0..dims.hk {
            let (_, _, rq, rk) = qk_hat(dims, rule, qkv, t, kh);
            for (which, dh, r, scale) in [(0usize, &dqh, rq, rule.scale), (1, &dkh, rk, 1.0)] {
                let off = which * dims.hk * dk + kh * dk;
                let x: Vec<f64> = qkv[t * w + off..t * w + off + dk].iter().map(|&v| v as f64).collect();
                let du: Vec<f64> = (0..dk).map(|a| dh[(t * dims.hk + kh) * dk + a] * scale).collect();
                // u = x * r: dx = r (du - u (u . du)); without l2norm r = 1 and dx = du.
                let udu: f64 = if rule.l2norm { (0..dk).map(|a| x[a] * r * du[a]).sum() } else { 0.0 };
                for a in 0..dk {
                    dqkv[t * w + off + a] = (r * (du[a] - x[a] * r * udu)) as f32;
                }
            }
        }
    }
    (dqkv, dg_out, db_out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::rand_vec;

    fn setup(delta: bool, l2norm: bool) -> (Dims, Rule, Vec<f32>, Vec<f32>, Vec<f32>, Vec<usize>) {
        let dims = Dims { b: 2, s: 7, hk: 1, hv: 2, dk: 3, dv: 2 };
        let rule = Rule { l2norm, scale: 0.7, delta };
        let t = dims.t();
        let qkv = rand_vec(t * dims.width(), 1, 1.0);
        let g: Vec<f32> = rand_vec(t * dims.hv, 2, 1.0).iter().map(|v| -0.3 - 0.5 * v.abs()).collect();
        let beta: Vec<f32> = rand_vec(t * dims.hv, 3, 1.0).iter().map(|v| 0.5 + 0.4 * v).collect();
        // Row 0: documents of 3 and 4 tokens; row 1: one document.
        let pos = vec![0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6];
        (dims, rule, qkv, g, beta, pos)
    }

    fn fd_check(delta: bool, l2norm: bool) {
        let (dims, rule, qkv, g, beta, pos) = setup(delta, l2norm);
        let d_o = rand_vec(dims.t() * dims.hv * dims.dv, 4, 1.0);
        let (dqkv, dg, db) = backward(&dims, &rule, &qkv, &g, &beta, &pos, &d_o);
        let loss = |qkv: &[f32], g: &[f32], beta: &[f32]| -> f64 {
            let (o, _) = forward(&dims, &rule, qkv, g, beta, &pos);
            o.iter().zip(&d_o).map(|(a, b)| *a as f64 * *b as f64).sum()
        };
        let h = 1e-3f32;
        let fd = |f: &dyn Fn(f32) -> f64| (f(h) - f(-h)) / (2.0 * h as f64);
        for i in 0..qkv.len() {
            let n = fd(&|e| {
                let mut x = qkv.clone();
                x[i] += e;
                loss(&x, &g, &beta)
            });
            assert!((n - dqkv[i] as f64).abs() < 2e-3, "dqkv[{i}] fd {n} vs {}", dqkv[i]);
        }
        for i in 0..g.len() {
            let n = fd(&|e| {
                let mut x = g.clone();
                x[i] += e;
                loss(&qkv, &x, &beta)
            });
            assert!((n - dg[i] as f64).abs() < 2e-3, "dg[{i}] fd {n} vs {}", dg[i]);
            let n = fd(&|e| {
                let mut x = beta.clone();
                x[i] += e;
                loss(&qkv, &g, &x)
            });
            assert!((n - db[i] as f64).abs() < 2e-3, "dbeta[{i}] fd {n} vs {}", db[i]);
        }
    }

    #[test]
    fn backward_matches_finite_differences() {
        fd_check(true, true);
        fd_check(true, false);
        fd_check(false, true);
        fd_check(false, false);
    }

    #[test]
    fn documents_reset_the_state() {
        let (dims, rule, qkv, g, beta, pos) = setup(true, true);
        let (o, _) = forward(&dims, &rule, &qkv, &g, &beta, &pos);
        // Row 0's second document (tokens 3..7) alone as a 4-token row.
        let one = Dims { b: 1, s: 4, ..dims };
        let w = dims.width();
        let (o1, _) = forward(&one, &rule, &qkv[3 * w..7 * w], &g[3 * 2..7 * 2], &beta[3 * 2..7 * 2], &[0, 1, 2, 3]);
        let n = dims.hv * dims.dv;
        assert_eq!(&o[3 * n..7 * n], &o1[..]);
    }
    /// Values printed by Hugging Face's `torch_recurrent_gated_delta_rule` (transformers
    /// qwen3_5, float64, `use_qk_l2norm_in_kernel=True`; its chunked form agrees to 1e-12),
    /// run per document on the same `rand_vec` inputs (`hf_values.py`): b=1, s=6, documents [2, 4], 2 key
    /// heads, 4 value heads (grouped), dk=3, dv=2.
    #[test]
    fn forward_matches_hugging_face() {
        let dims = Dims { b: 1, s: 6, hk: 2, hv: 4, dk: 3, dv: 2 };
        let rule = Rule { l2norm: true, scale: 1.0 / 3f64.sqrt(), delta: true };
        let t = dims.t();
        let qkv = rand_vec(t * dims.width(), 1, 1.0);
        let g: Vec<f32> = rand_vec(t * dims.hv, 2, 1.0).iter().map(|v| -0.3 - 0.5 * v.abs()).collect();
        let beta: Vec<f32> = rand_vec(t * dims.hv, 3, 1.0).iter().map(|v| 0.5 + 0.4 * v).collect();
        let (o, _) = forward(&dims, &rule, &qkv, &g, &beta, &[0, 1, 0, 1, 2, 3]);
        let hf = [2.995702438056e-03, -1.999630127102e-03, 1.473372522742e-02, 7.661189883947e-02, 1.845257915556e-02, 4.003884643316e-02, 6.185659207404e-03, 1.308330148458e-02, 1.381948869675e-02, 3.466877387837e-03, 7.136096805334e-02, 8.458714187145e-02, -3.943734616041e-02, -1.139204353094e-01, -2.314891368151e-01, -1.267958581448e-01, 8.711610734463e-02, -2.199806421995e-01, 8.742984384298e-02, 3.389633297920e-01, -3.527081012726e-02, 1.135135143995e-01, -1.534782052040e-01, -1.257794201374e-01, 1.213988140225e-01, 1.821134984493e-01, -2.832851931453e-02, -1.861327886581e-01, -8.317864686251e-02, -2.285793423653e-01, -2.361174523830e-01, 2.664312124252e-01, -1.207758858800e-01, 1.973408311605e-01, 1.631340757012e-02, -1.091267317533e-01, 2.894722856581e-02, 3.626202791929e-02, -1.456850469112e-01, -7.307630777359e-02, -5.632959306240e-03, -1.505967974663e-02, -9.608022868633e-02, -8.408318459988e-02, -2.312082946301e-01, 7.295759022236e-02, 7.643626630306e-02, -4.155483841896e-02];
        for (i, (a, b)) in o.iter().zip(hf).enumerate() {
            assert!((*a as f64 - b).abs() < 1e-6 * (1.0 + b.abs()), "o[{i}] {a} vs HF {b}");
        }
    }
}

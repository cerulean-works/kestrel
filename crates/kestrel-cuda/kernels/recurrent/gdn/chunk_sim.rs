//! Host (f64) mirror of the GPU chunked algorithm in gdn.cu and `backward` in mod.rs: the
//! same segment codes, chunk matrices, scans and backward products, with a small chunk so
//! the tests can compare it with the token-by-token reference (`cpu.rs`) on any machine.
//! Test-only: it validates the chunk-form derivation, not the CUDA code.

use super::cpu::{Dims, Rule};

type M = Vec<f64>; // row-major

fn mm(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, ta: bool, tb: bool) -> M {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0;
            for l in 0..k {
                let x = if ta { a[l * m + i] } else { a[i * k + l] };
                let y = if tb { b[j * k + l] } else { b[l * n + j] };
                s += x * y;
            }
            c[i * n + j] = s;
        }
    }
    c
}

fn carry(code: i32) -> bool {
    code >> 8 != 0
}

pub struct SimOut {
    pub o: Vec<f32>,
    pub dqkv: Vec<f32>,
    pub dg: Vec<f32>,
    pub db: Vec<f32>,
}

/// Forward and backward via the chunk form with chunk length `c`.
#[allow(clippy::too_many_arguments)]
pub fn run(
    dims: &Dims,
    rule: &Rule,
    qkv: &[f32],
    g: &[f32],
    beta: &[f32],
    doc_start: &[i32],
    d_o: &[f32],
    c: usize,
) -> SimOut {
    let (b, s, hk, hv, d) = (dims.b, dims.s, dims.hk, dims.hv, dims.dk);
    assert_eq!(dims.dk, dims.dv);
    let w = dims.width();
    let gsz = hv / hk;
    let sp = s.div_ceil(c) * c;
    let nc = sp / c;
    let mut o = vec![0f32; dims.t() * hv * d];
    let mut dqkv = vec![0f32; dims.t() * w];
    let mut dg_out = vec![0f32; dims.t() * hv];
    let mut db_out = vec![0f32; dims.t() * hv];
    // per (b, kh, token): accumulated dq^, dk^
    let mut dqh = vec![0f64; b * hk * sp * d];
    let mut dkh = vec![0f64; b * hk * sp * d];
    for bi in 0..b {
        // codes
        let mut code = vec![0i32; sp];
        for n in 0..nc {
            let c0 = n * c;
            let mut prev = -1;
            for j in 0..c {
                let i = c0 + j;
                let cd = if i < s {
                    let ds = doc_start[bi * s + i] as usize;
                    ((ds.max(c0) - c0) as i32) | (((ds < c0) as i32) << 8)
                } else {
                    prev
                };
                code[i] = cd;
                prev = cd;
            }
        }
        for h in 0..hv {
            let kh = h / gsz;
            // head-major inputs
            let mut qh = vec![0f64; sp * d];
            let mut khm = vec![0f64; sp * d];
            let mut vh = vec![0f64; sp * d];
            let mut gc = vec![0f64; sp];
            let mut bt = vec![0f64; sp];
            for i in 0..s {
                let t = bi * s + i;
                let row = &qkv[t * w..(t + 1) * w];
                let q: Vec<f64> = (0..d).map(|a| row[kh * d + a] as f64).collect();
                let k: Vec<f64> = (0..d).map(|a| row[(hk + kh) * d + a] as f64).collect();
                let rn = |x: &[f64]| if rule.l2norm { 1.0 / (x.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt() } else { 1.0 };
                let (rq, rk) = (rn(&q), rn(&k));
                for a in 0..d {
                    qh[i * d + a] = q[a] * rq * rule.scale;
                    khm[i * d + a] = k[a] * rk;
                    vh[i * d + a] = row[2 * hk * d + h * d + a] as f64;
                }
                bt[i] = beta[t * hv + h] as f64;
            }
            for n in 0..nc {
                let mut acc = 0.0;
                for j in 0..c {
                    let i = n * c + j;
                    let gv = if i < s { g[(bi * s + i) * hv + h] as f64 } else { 0.0 };
                    acc = if j > 0 && code[i] == code[i - 1] { acc } else { 0.0 } + gv;
                    gc[i] = acc;
                }
            }
            // chunk matrices
            struct Ch {
                kk: M,
                p: M,
                t: M,
                tb: M,
                tw: M,
                u: M,
                w: M,
            }
            let sl = |v: &M, n: usize| v[n * c * d..(n + 1) * c * d].to_vec();
            let mut chs = Vec::new();
            for n in 0..nc {
                let (q, k, v) = (sl(&qh, n), sl(&khm, n), sl(&vh, n));
                let cd = &code[n * c..(n + 1) * c];
                let gcn = &gc[n * c..(n + 1) * c];
                let btn = &bt[n * c..(n + 1) * c];
                let kk = mm(&k, &k, c, d, c, false, true);
                let mut p = mm(&q, &k, c, d, c, false, true);
                let mut a = vec![0.0; c * c];
                for i in 0..c {
                    for j in 0..c {
                        let vis = cd[i] == cd[j] && j <= i;
                        let e = if vis { (gcn[i] - gcn[j]).exp() } else { 0.0 };
                        p[i * c + j] = if vis { p[i * c + j] * e } else { 0.0 };
                        a[i * c + j] = if rule.delta && vis && j < i { btn[i] * kk[i * c + j] * e } else { 0.0 };
                    }
                }
                let mut t = vec![0.0; c * c];
                for i in 0..c {
                    t[i * c + i] = 1.0;
                    for j in 0..i {
                        let mut acc = 0.0;
                        for m in j..i {
                            acc += a[i * c + m] * t[m * c + j];
                        }
                        t[i * c + j] = -acc;
                    }
                }
                let mut tb = vec![0.0; c * c];
                let mut tw = vec![0.0; c * c];
                for i in 0..c {
                    for j in 0..c {
                        tb[i * c + j] = t[i * c + j] * btn[j];
                        tw[i * c + j] = if rule.delta && carry(cd[j]) { t[i * c + j] * btn[j] * gcn[j].exp() } else { 0.0 };
                    }
                }
                let u = mm(&tb, &v, c, c, d, false, false);
                let wm = mm(&tw, &k, c, c, d, false, false);
                chs.push(Ch { kk, p, t, tb, tw, u, w: wm });
            }
            // scaled Qd, Kd and a per chunk
            let qd = |n: usize| -> M {
                let mut m = sl(&qh, n);
                for i in 0..c {
                    let sc = if carry(code[n * c + i]) { gc[n * c + i].exp() } else { 0.0 };
                    m[i * d..(i + 1) * d].iter_mut().for_each(|x| *x *= sc);
                }
                m
            };
            let kd = |n: usize| -> M {
                let mut m = sl(&khm, n);
                let (cl, gl) = (code[n * c + c - 1], gc[n * c + c - 1]);
                for i in 0..c {
                    let sc = if code[n * c + i] == cl { (gl - gc[n * c + i]).exp() } else { 0.0 };
                    m[i * d..(i + 1) * d].iter_mut().for_each(|x| *x *= sc);
                }
                m
            };
            let a_of = |n: usize| if carry(code[n * c + c - 1]) { gc[n * c + c - 1].exp() } else { 0.0 };
            // forward scan
            let mut st = vec![0.0; d * d];
            let mut states = Vec::new();
            let mut vns = Vec::new();
            for (n, ch) in chs.iter().enumerate() {
                states.push(st.clone());
                let ws = mm(&ch.w, &st, c, d, d, false, false);
                let vn: M = ch.u.iter().zip(&ws).map(|(x, y)| x - y).collect();
                let o1 = mm(&qd(n), &st, c, d, d, false, false);
                let o2 = mm(&ch.p, &vn, c, c, d, false, false);
                for i in 0..c {
                    let tok = n * c + i;
                    if tok < s {
                        for j in 0..d {
                            o[((bi * s + tok) * hv + h) * d + j] = (o1[i * d + j] + o2[i * d + j]) as f32;
                        }
                    }
                }
                let upd = mm(&kd(n), &vn, d, c, d, true, false);
                let a = a_of(n);
                for x in 0..d * d {
                    st[x] = a * st[x] + upd[x];
                }
                vns.push(vn);
            }
            // backward scan
            let mut doh = vec![0.0; sp * d];
            for i in 0..s {
                for j in 0..d {
                    doh[i * d + j] = d_o[((bi * s + i) * hv + h) * d + j] as f64;
                }
            }
            let mut ds = vec![0.0; d * d];
            let mut dstates = vec![vec![]; nc];
            let mut dvns = vec![vec![]; nc];
            let mut das = vec![0.0; nc];
            for n in (0..nc).rev() {
                dstates[n] = ds.clone();
                das[n] = ds.iter().zip(&states[n]).map(|(x, y)| x * y).sum();
                let dn = sl(&doh, n);
                let mut dvn = mm(&chs[n].p, &dn, c, c, d, true, false);
                let t2 = mm(&kd(n), &ds, c, d, d, false, false);
                dvn.iter_mut().zip(&t2).for_each(|(x, y)| *x += y);
                let a = a_of(n);
                let x1 = mm(&qd(n), &dn, d, c, d, true, false);
                let x2 = mm(&chs[n].w, &dvn, d, c, d, true, false);
                for x in 0..d * d {
                    ds[x] = a * ds[x] + x1[x] - x2[x];
                }
                dvns[n] = dvn;
            }
            // chunk-local backward
            for n in 0..nc {
                let ch = &chs[n];
                let cd = &code[n * c..(n + 1) * c];
                let gcn = &gc[n * c..(n + 1) * c];
                let btn = &bt[n * c..(n + 1) * c];
                let (q, k, v, dn) = (sl(&qh, n), sl(&khm, n), sl(&vh, n), sl(&doh, n));
                let (sn, dsn, vn, dvn) = (&states[n], &dstates[n], &vns[n], &dvns[n]);
                let dqd = mm(&dn, sn, c, d, d, false, true);
                let dkd = mm(vn, dsn, c, d, d, false, true);
                let dwm = mm(dvn, sn, c, d, d, false, true);
                let dp = mm(&dn, vn, c, d, c, false, true);
                let dv = mm(&ch.tb, dvn, c, c, d, true, false);
                let dtb = mm(dvn, &v, c, d, c, false, true);
                let dtwn = mm(&dwm, &k, c, d, c, false, true);
                // tri_bwd
                let wv: Vec<f64> = (0..c).map(|j| if carry(cd[j]) { btn[j] * gcn[j].exp() } else { 0.0 }).collect();
                let mut db_s = vec![0.0; c];
                let mut dgc_s = vec![0.0; c];
                for j in 0..c {
                    let (mut sb, mut sw) = (0.0, 0.0);
                    for i in 0..c {
                        sb += dtb[i * c + j] * ch.t[i * c + j];
                        sw += -dtwn[i * c + j] * ch.t[i * c + j];
                    }
                    let cj = if carry(cd[j]) { gcn[j].exp() } else { 0.0 };
                    db_s[j] = sb + if rule.delta { sw * cj } else { 0.0 };
                    dgc_s[j] = if rule.delta { sw * wv[j] } else { 0.0 };
                }
                let mut m2s = vec![0.0; c * c];
                if rule.delta {
                    let dt: M = (0..c * c).map(|e| dtb[e] * btn[e % c] - dtwn[e] * wv[e % c]).collect();
                    let x = mm(&dt, &ch.t, c, c, c, false, true);
                    let dl: M = mm(&ch.t, &x, c, c, c, true, false).iter().map(|v| -v).collect();
                    let mut y = vec![0.0; c * c];
                    let mut m2 = vec![0.0; c * c];
                    for i in 0..c {
                        for j in 0..i {
                            if cd[i] == cd[j] {
                                let e = (gcn[i] - gcn[j]).exp();
                                let da = dl[i * c + j];
                                let kk = ch.kk[i * c + j];
                                y[i * c + j] = da * btn[i] * kk * e;
                                db_s[i] += da * kk * e;
                                m2[i * c + j] = da * btn[i] * e;
                            }
                        }
                    }
                    for i in 0..c {
                        for j in 0..c {
                            m2s[i * c + j] = m2[i * c + j] + m2[j * c + i];
                            dgc_s[i] += y[i * c + j] - y[j * c + i];
                        }
                    }
                }
                let mut m1 = vec![0.0; c * c];
                for i in 0..c {
                    for j in 0..c {
                        if j <= i && cd[i] == cd[j] {
                            m1[i * c + j] = dp[i * c + j] * (gcn[i] - gcn[j]).exp();
                            let y = dp[i * c + j] * ch.p[i * c + j];
                            dgc_s[i] += y;
                            dgc_s[j] -= y;
                        }
                    }
                }
                let dq = mm(&m1, &k, c, c, d, false, false);
                let mut dk = mm(&m1, &q, c, c, d, true, false);
                let dk2 = mm(&m2s, &k, c, c, d, false, false);
                let dk3 = mm(&ch.tw, &dwm, c, c, d, true, false);
                for x in 0..c * d {
                    dk[x] += dk2[x] - dk3[x];
                }
                // chunk_final
                let (cl, gl) = (cd[c - 1], gcn[c - 1]);
                let mut dgc = vec![0.0; c];
                let mut xsum = 0.0;
                for i in 0..c {
                    let eq = if carry(cd[i]) { gcn[i].exp() } else { 0.0 };
                    let ek = if cd[i] == cl { (gl - gcn[i]).exp() } else { 0.0 };
                    let (mut s1, mut s2) = (0.0, 0.0);
                    let tok = n * c + i;
                    for a in 0..d {
                        s1 += q[i * d + a] * dqd[i * d + a];
                        s2 += k[i * d + a] * dkd[i * d + a];
                        let gq = dq[i * d + a] + eq * dqd[i * d + a];
                        let gk = dk[i * d + a] + ek * dkd[i * d + a];
                        dqh[((bi * hk + kh) * sp + tok) * d + a] += gq;
                        dkh[((bi * hk + kh) * sp + tok) * d + a] += gk;
                        if tok < s {
                            dqkv[(bi * s + tok) * w + 2 * hk * d + h * d + a] = dv[i * d + a] as f32;
                        }
                    }
                    dgc[i] = dgc_s[i] + eq * s1 - ek * s2;
                    xsum += ek * s2;
                }
                dgc[c - 1] += xsum + a_of(n) * das[n];
                let mut acc = 0.0;
                for i in (0..c).rev() {
                    if i == c - 1 || cd[i] != cd[i + 1] {
                        acc = 0.0;
                    }
                    acc += dgc[i];
                    let tok = n * c + i;
                    if tok < s {
                        dg_out[(bi * s + tok) * hv + h] = acc as f32;
                        db_out[(bi * s + tok) * hv + h] = db_s[i] as f32;
                    }
                }
            }
        }
        // qk_final
        for i in 0..s {
            let t = bi * s + i;
            for kh in 0..hk {
                for (which, dh, sc) in [(0usize, &dqh, rule.scale), (1, &dkh, 1.0)] {
                    let c0 = (which * hk + kh) * d;
                    let x: Vec<f64> = (0..d).map(|a| qkv[t * w + c0 + a] as f64).collect();
                    let du: Vec<f64> = (0..d).map(|a| dh[((bi * hk + kh) * sp + i) * d + a] * sc).collect();
                    let (rn, udu) = if rule.l2norm {
                        let rn = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
                        (rn, rn * x.iter().zip(&du).map(|(a, b)| a * b).sum::<f64>())
                    } else {
                        (1.0, 0.0)
                    };
                    for a in 0..d {
                        dqkv[t * w + c0 + a] = (rn * (du[a] - x[a] * rn * udu)) as f32;
                    }
                }
            }
        }
    }
    SimOut { o, dqkv, dg: dg_out, db: db_out }
}

#[cfg(test)]
mod tests {
    use super::super::cpu;
    use super::*;
    use crate::ops::conv::short_conv::doc_pos;
    use crate::registry::packed::DocLayout;
    use crate::registry::rand_vec;

    fn close(what: &str, a: &[f32], b: &[f32]) {
        let m = b.iter().fold(0f64, |m, &x| m.max((x as f64).abs()));
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(((x - y) as f64).abs() <= 1e-4 * m + 1e-5, "{what}[{i}] chunk {x} vs recurrent {y} (max {m})");
        }
    }

    #[test]
    fn chunk_form_matches_recurrent_reference() {
        // Chunk 4 over rows of 13 with documents that start mid-chunk, end on chunk edges,
        // span several chunks, and leave the last chunk unfilled.
        let layout = DocLayout::rows(&[1, 3, 2, 6, 1, 13, 5, 4, 4], 13);
        let dims = Dims { b: layout.b, s: layout.s, hk: 2, hv: 4, dk: 3, dv: 3 };
        let t = dims.t();
        let qkv = rand_vec(t * dims.width(), 1, 1.0);
        let g: Vec<f32> = rand_vec(t * dims.hv, 2, 1.0).iter().map(|v| -0.1 - 0.8 * v.abs()).collect();
        let beta: Vec<f32> = rand_vec(t * dims.hv, 3, 1.0).iter().map(|v| 0.5 + 0.45 * v).collect();
        let d_o = rand_vec(t * dims.hv * dims.dv, 4, 1.0);
        let pos = doc_pos(layout.s, Some(&layout.doc_start), t);
        for rule in [
            Rule { l2norm: true, scale: 0.6, delta: true },
            Rule { l2norm: true, scale: 0.6, delta: false },
            Rule { l2norm: false, scale: 0.6, delta: true },
        ] {
            let (o, _) = cpu::forward(&dims, &rule, &qkv, &g, &beta, &pos);
            let (dqkv, dg, db) = cpu::backward(&dims, &rule, &qkv, &g, &beta, &pos, &d_o);
            let sim = run(&dims, &rule, &qkv, &g, &beta, &layout.doc_start, &d_o, 4);
            close("o", &sim.o, &o);
            close("dqkv", &sim.dqkv, &dqkv);
            close("dg", &sim.dg, &dg);
            close("dbeta", &sim.db, &db);
        }
    }
}

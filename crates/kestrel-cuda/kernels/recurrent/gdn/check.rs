//! Checks of `recurrent/gdn` (run on the GPU by `kestrel op check recurrent/gdn`).
//!
//! - native heads (Qwen3.5 16/16, Qwen4 16/32, d = 128), delta rule (C013) and linear
//!   attention (C020), F32 and BF16 outputs: output, final state, dq, dk, dv, dg, dbeta
//!   against the f64 CPU reference (`cpu.rs`, the HF recurrent formula);
//! - chunk boundaries (C = 64): rows of 63, 64, 65 and documents that are short first/last,
//!   cross chunks and leave the last chunk unfilled;
//! - chunked vs token-by-token GPU kernel;
//! - packed YAML layout (T = 8192): CPU reference, each document alone = packed, and
//!   replacing previous documents leaves later outputs and gradients bit for bit (C154).

use super::cpu;
use super::*;
use crate::ops::conv::short_conv::doc_pos;
use crate::registry::CheckReport;
use crate::registry::packed::{DocLayout, YAML_DOC_LENGTHS};

/// Results of one forward + backward.
struct Out {
    o: Vec<f32>,
    fin: Vec<f32>,
    dqkv: Vec<f32>,
    dg: Vec<f32>,
    db: Vec<f32>,
}

struct Case<'a> {
    dims: Dims,
    rule: Rule,
    qkv: &'a [f32],
    g: &'a [f32],
    beta: &'a [f32],
    d_o: &'a [f32],
    layout: &'a DocLayout,
}

fn dims_of(layout: &DocLayout, hk: usize, hv: usize) -> Dims {
    Dims { b: layout.b, s: layout.s, hk, hv, dk: D, dv: D }
}

/// GPU chunked forward (with final state) and backward; `dt` is the dtype of `o` and `dqkv`.
fn run_gpu(gpu: &Gpu, c: &Case, dt: DType) -> Result<Out> {
    let d = &c.dims;
    let t = d.t();
    let qkv = gpu.upload(c.qkv, &[t, d.width()], DType::BF16)?;
    let g = gpu.upload_f32(c.g, &[t, d.hv])?;
    let beta = gpu.upload_f32(c.beta, &[t, d.hv])?;
    let ds = gpu.upload_i32(&c.layout.doc_start, &[t])?;
    let docs = Docs { s: d.s, doc_start: Some(&ds) };
    let o = gpu.empty(&[t, d.hv * D], dt)?;
    let fin = gpu.empty(&[d.b, d.hv, D, D], DType::F32)?;
    forward(gpu, d, &c.rule, &qkv, &g, &beta, docs, &o, Some(&fin))?;
    let d_o = gpu.upload(c.d_o, &[t, d.hv * D], dt)?;
    let dqkv = gpu.empty(&[t, d.width()], dt)?;
    let dg = gpu.empty(&[t, d.hv], DType::F32)?;
    let db = gpu.empty(&[t, d.hv], DType::F32)?;
    backward(gpu, d, &c.rule, &qkv, &g, &beta, docs, &d_o, &dqkv, &dg, &db)?;
    Ok(Out {
        o: gpu.to_vec_f32(&o)?,
        fin: gpu.to_vec_f32(&fin)?,
        dqkv: gpu.to_vec_f32(&dqkv)?,
        dg: gpu.to_vec_f32(&dg)?,
        db: gpu.to_vec_f32(&db)?,
    })
}

/// GPU token-by-token forward: `(o, final state)`.
fn run_recurrent(gpu: &Gpu, c: &Case, dt: DType) -> Result<(Vec<f32>, Vec<f32>)> {
    let d = &c.dims;
    let t = d.t();
    let qkv = gpu.upload(c.qkv, &[t, d.width()], DType::BF16)?;
    let g = gpu.upload_f32(c.g, &[t, d.hv])?;
    let beta = gpu.upload_f32(c.beta, &[t, d.hv])?;
    let ds = gpu.upload_i32(&c.layout.doc_start, &[t])?;
    let docs = Docs { s: d.s, doc_start: Some(&ds) };
    let o = gpu.empty(&[t, d.hv * D], dt)?;
    let fin = gpu.empty(&[d.b, d.hv, D, D], DType::F32)?;
    forward_recurrent(gpu, d, &c.rule, &qkv, &g, &beta, docs, &o, Some(&fin))?;
    Ok((gpu.to_vec_f32(&o)?, gpu.to_vec_f32(&fin)?))
}

fn run_cpu(c: &Case) -> Out {
    let pos = doc_pos(c.layout.s, Some(&c.layout.doc_start), c.dims.t());
    let (o, fin) = cpu::forward(&c.dims, &c.rule, c.qkv, c.g, c.beta, &pos);
    let (dqkv, dg, db) = cpu::backward(&c.dims, &c.rule, c.qkv, c.g, c.beta, &pos, c.d_o);
    Out { o, fin, dqkv, dg, db }
}

fn max_abs(v: &[f32]) -> f64 {
    v.iter().fold(0f64, |m, &x| m.max((x as f64).abs()))
}

/// Elementwise `|got - want| <= rel * max|want| + rtol * |want|`.
fn cmp(r: &mut CheckReport, what: &str, got: &[f32], want: &[f32], rel: f64, rtol: f64) {
    r.compare(what, got, want, rel * max_abs(want), rtol);
}

/// Tolerances. F32 results: FP32 chunked arithmetic against f64; observed errors are noted
/// in docs/common/recurrent.md. BF16 results add one rounding (relative 2^-9 = 0.002).
#[derive(Clone, Copy)]
struct Tol {
    rel: f64,
    rtol: f64,
}
const F32_TOL: Tol = Tol { rel: 2e-5, rtol: 1e-3 };
const BF16_TOL: Tol = Tol { rel: 1e-3, rtol: 8e-3 };
/// dg sums many terms of both signs (decay gradients); compared against its max.
const DG_TOL: Tol = Tol { rel: 1e-4, rtol: 1e-2 };

fn compare_all(r: &mut CheckReport, got: &Out, want: &Out, dims: &Dims, dt: DType) {
    let t = if dt == DType::BF16 { BF16_TOL } else { F32_TOL };
    cmp(r, "o", &got.o, &want.o, t.rel, t.rtol);
    cmp(r, "final_state", &got.fin, &want.fin, F32_TOL.rel, F32_TOL.rtol);
    // dqkv per part: dq, dk, dv have different scales.
    let w = dims.width();
    let qk = dims.hk * D;
    let part = |v: &[f32], a: usize, b: usize| -> Vec<f32> { v.chunks_exact(w).flat_map(|r| r[a..b].to_vec()).collect() };
    for (name, a, b) in [("dq", 0, qk), ("dk", qk, 2 * qk), ("dv", 2 * qk, w)] {
        cmp(r, name, &part(&got.dqkv, a, b), &part(&want.dqkv, a, b), t.rel, t.rtol);
    }
    cmp(r, "dg", &got.dg, &want.dg, DG_TOL.rel, DG_TOL.rtol);
    cmp(r, "dbeta", &got.db, &want.db, F32_TOL.rel * 5.0, F32_TOL.rtol);
}

fn rule_name(rule: &Rule) -> &'static str {
    if rule.delta { "delta (C013)" } else { "linear (C020)" }
}

pub fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut reports = Vec::new();
    // Native heads vs CPU f64: two rows of 150, documents [1, 70, 79 | 150].
    let layout = DocLayout::rows(&[1, 70, 79, 150], 150);
    for (host, hk, hv) in [("qwen35", 16, 16), ("qwen4", 16, 32)] {
        let dims = dims_of(&layout, hk, hv);
        let (qkv, g, beta) = model_inputs(&dims, 11);
        let d_o = bf16_vec(dims.t() * hv * D, 12);
        for rule in [Rule::qwen(), Rule { delta: false, ..Rule::qwen() }] {
            let c = Case { dims, rule, qkv: &qkv, g: &g, beta: &beta, d_o: &d_o, layout: &layout };
            let want = run_cpu(&c);
            for dt in [DType::F32, DType::BF16] {
                let got = run_gpu(gpu, &c, dt)?;
                let mut r = CheckReport::new(format!(
                    "{host} Hk={hk} Hv={hv} d=128 {} docs=[1,70,79|150] out={dt} vs CPU f64",
                    rule_name(&rule)
                ));
                compare_all(&mut r, &got, &want, &dims, dt);
                reports.push(r);
            }
        }
    }
    // Chunk boundaries (C = 64), Qwen4-style grouping at reduced head count.
    let boundary: [(&str, DocLayout); 4] = [
        ("S=63", DocLayout::single_row(&[63])),
        ("S=64", DocLayout::single_row(&[64])),
        ("S=65", DocLayout::single_row(&[65])),
        ("docs=[1,63,2,65,69|130,67,3] S=200", DocLayout::rows(&[1, 63, 2, 65, 69, 130, 67, 3], 200)),
    ];
    for (i, (name, layout)) in boundary.iter().enumerate() {
        let dims = dims_of(layout, 2, 4);
        let (qkv, g, beta) = model_inputs(&dims, 20 + i as u64);
        let d_o = bf16_vec(dims.t() * dims.hv * D, 30 + i as u64);
        let rules: &[Rule] = if i == 3 { &[Rule::qwen(), Rule { delta: false, ..Rule::qwen() }] } else { &[Rule::qwen()] };
        for &rule in rules {
            let c = Case { dims, rule, qkv: &qkv, g: &g, beta: &beta, d_o: &d_o, layout };
            let want = run_cpu(&c);
            let got = run_gpu(gpu, &c, DType::F32)?;
            let mut r = CheckReport::new(format!("chunk boundary {name} Hk=2 Hv=4 {} vs CPU f64", rule_name(&rule)));
            compare_all(&mut r, &got, &want, &dims, DType::F32);
            reports.push(r);
        }
    }
    // Chunked vs token-by-token GPU kernels at Qwen4 heads.
    let layout = DocLayout::rows(&[1, 500, 499, 1000], 1000);
    for (host, hk, hv) in [("qwen35", 16, 16), ("qwen4", 16, 32)] {
        let dims = dims_of(&layout, hk, hv);
        let (qkv, g, beta) = model_inputs(&dims, 40);
        for rule in [Rule::qwen(), Rule { delta: false, ..Rule::qwen() }] {
            let c = Case { dims, rule, qkv: &qkv, g: &g, beta: &beta, d_o: &[], layout: &layout };
            let (o_rec, fin_rec) = run_recurrent(gpu, &c, DType::F32)?;
            let t = dims.t();
            let gq = gpu.upload(&qkv, &[t, dims.width()], DType::BF16)?;
            let gg = gpu.upload_f32(&g, &[t, hv])?;
            let gb = gpu.upload_f32(&beta, &[t, hv])?;
            let ds = gpu.upload_i32(&layout.doc_start, &[t])?;
            let o = gpu.empty(&[t, hv * D], DType::F32)?;
            let fin = gpu.empty(&[dims.b, hv, D, D], DType::F32)?;
            forward(gpu, &dims, &rule, &gq, &gg, &gb, Docs { s: dims.s, doc_start: Some(&ds) }, &o, Some(&fin))?;
            let mut r = CheckReport::new(format!(
                "{host} Hk={hk} Hv={hv} {} docs=[1,500,499|1000]: chunked = token-by-token GPU",
                rule_name(&rule)
            ));
            cmp(&mut r, "o", &gpu.to_vec_f32(&o)?, &o_rec, F32_TOL.rel, F32_TOL.rtol);
            cmp(&mut r, "final_state", &gpu.to_vec_f32(&fin)?, &fin_rec, F32_TOL.rel, F32_TOL.rtol);
            reports.push(r);
        }
    }
    reports.extend(check_packed(gpu)?);
    Ok(reports)
}

fn bf16_vec(n: usize, seed: u64) -> Vec<f32> {
    rand_vec(n, seed, 1.0).iter().map(|&v| crate::gpu::round_bf16(v)).collect()
}

/// C154 on the YAML packed layout (T = 8192, 21 documents), 1 key head / 2 value heads.
fn check_packed(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let layout = DocLayout::single_row(&YAML_DOC_LENGTHS);
    let dims = dims_of(&layout, 1, 2);
    let t = dims.t();
    let (w, hv) = (dims.width(), dims.hv);
    let (qkv, g, beta) = model_inputs(&dims, 50);
    let d_o = bf16_vec(t * hv * D, 51);
    let rule = Rule::qwen();
    let c = Case { dims, rule, qkv: &qkv, g: &g, beta: &beta, d_o: &d_o, layout: &layout };
    let got = run_gpu(gpu, &c, DType::F32)?;
    let want = run_cpu(&c);
    let mut r = CheckReport::new("packed YAML T=8192 Hk=1 Hv=2 delta vs CPU f64");
    compare_all(&mut r, &got, &want, &dims, DType::F32);
    let mut reports = vec![r];

    // Each document alone.
    let (mut o_a, mut dqkv_a, mut dg_a, mut db_a) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (start, len) in layout.docs() {
        let one = DocLayout::single_row(&[len]);
        let sl = |v: &[f32], width: usize| v[start * width..(start + len) * width].to_vec();
        let (q1, g1, b1, do1) = (sl(&qkv, w), sl(&g, hv), sl(&beta, hv), sl(&d_o, hv * D));
        let c1 = Case { dims: dims_of(&one, 1, 2), rule, qkv: &q1, g: &g1, beta: &b1, d_o: &do1, layout: &one };
        let r1 = run_gpu(gpu, &c1, DType::F32)?;
        o_a.extend(r1.o);
        dqkv_a.extend(r1.dqkv);
        dg_a.extend(r1.dg);
        db_a.extend(r1.db);
    }
    let alone = Out { o: o_a, fin: got.fin.clone(), dqkv: dqkv_a, dg: dg_a, db: db_a };
    let mut r = CheckReport::new("packed YAML: each document alone = packed (o, dq, dk, dv, dg, dbeta)");
    compare_all(&mut r, &got, &alone, &dims, DType::F32);
    reports.push(r);

    // Replace every other document (inputs and output gradients): the others are unchanged
    // bit for bit.
    let replaced: Vec<bool> = (0..layout.lengths.len()).map(|d| d % 2 == 0).collect();
    let (mut q2, mut g2, mut b2, mut do2) = (qkv.clone(), g.clone(), beta.clone(), d_o.clone());
    let (rq, rg, rb) = model_inputs(&dims, 60);
    let rdo = bf16_vec(t * hv * D, 61);
    for (d, (start, len)) in layout.docs().enumerate() {
        if replaced[d] {
            let r = start..start + len;
            let span = |width: usize| r.start * width..r.end * width;
            q2[span(w)].copy_from_slice(&rq[span(w)]);
            g2[span(hv)].copy_from_slice(&rg[span(hv)]);
            b2[span(hv)].copy_from_slice(&rb[span(hv)]);
            do2[span(hv * D)].copy_from_slice(&rdo[span(hv * D)]);
        }
    }
    let c2 = Case { qkv: &q2, g: &g2, beta: &b2, d_o: &do2, ..c };
    let got2 = run_gpu(gpu, &c2, DType::F32)?;
    let keep = |v: &[f32], width: usize| -> Vec<f32> {
        layout
            .docs()
            .enumerate()
            .filter(|(d, _)| !replaced[*d])
            .flat_map(|(_, (s0, l))| v[s0 * width..(s0 + l) * width].to_vec())
            .collect()
    };
    let mut r = CheckReport::new("packed YAML: replace previous documents, later o/dqkv/dg/dbeta unchanged (bitwise)");
    r.compare("o", &keep(&got2.o, hv * D), &keep(&got.o, hv * D), 0.0, 0.0);
    r.compare("dqkv", &keep(&got2.dqkv, w), &keep(&got.dqkv, w), 0.0, 0.0);
    r.compare("dg", &keep(&got2.dg, hv), &keep(&got.dg, hv), 0.0, 0.0);
    r.compare("dbeta", &keep(&got2.db, hv), &keep(&got.db, hv), 0.0, 0.0);
    reports.push(r);
    Ok(reports)
}

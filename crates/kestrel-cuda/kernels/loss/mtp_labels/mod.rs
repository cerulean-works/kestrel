//! `loss/mtp_labels`: labels for the main head (depth 0, next token) and the multi-token
//! prediction heads (depth k predicts the token `1 + k` ahead), with an explicit document
//! policy (C089; the label part of C154), and the shared-head loop over depths.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `tokens` | `[B·S]` | I32 |
//! | in | `doc_start` (row-local start of each token's document, as `DeviceBatch`) | `[B·S]` | I32 |
//! | out | `labels` (`-1` = no target) | `[B·S]` | I32 |
//!
//! `labels[t] = tokens[t + 1 + depth]` when that position is in the same row and, under
//! [`Boundary::Document`], in the same document; else `-1`. No saved state.
//!
//! Policies:
//! - [`Boundary::Row`]: labels stop only at row ends. Depth 0 is exactly the trainer's
//!   default `HostBatch` targets (an end-of-document token predicts the next document's
//!   first token) and what HF `ForCausalLMLoss` computes for packed rows (labels shifted
//!   over the whole row; `position_ids` do not mask the loss). Matches HF for all seven hosts.
//! - [`Boundary::Document`]: no label crosses a document boundary (YAML
//!   `correctness.packing`: "labels do not cross boundaries"). The last `1 + depth` tokens
//!   of every document get no target.
//!
//! MTP module `k` (1-based, DeepSeek-V3 numbering) at position `t` combines the previous
//! depth's hidden state with the embedding of token `t + k` and predicts token `t + 1 + k`:
//! its input ids are `labels(depth k - 1)` (`-1` gives a zero embedding row and no
//! embedding gradient) and its targets are `labels(depth k)`. Each depth's loss is a mean
//! over its own valid labels times its weight: `scale_k = weight_k / count_k`
//! ([`depth_scales`]). The heads share one output weight (and the embedding): every depth
//! accumulates into the same F32 `dW` ([`heads_forward_backward`]), so the shared parameter
//! gets one gradient and one optimizer update.

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::ops::loss::linear_cross_entropy::{self as lce, Grads, HeadLoss, Variant, testdata};
use crate::registry::packed::{DocLayout, YAML_DOC_LENGTHS};
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "mtp_labels.cu",
    source: include_str!("mtp_labels.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "next-token / MTP labels tokens[t+1+depth] within row (and document); tokens, doc_start I32 [B*S] -> labels I32 [B*S]; shared-head loop over depths",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

/// Where labels stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// Only at row ends (HF and the trainer's default).
    Row,
    /// At document ends as well.
    Document,
}

impl Boundary {
    pub fn name(self) -> &'static str {
        match self {
            Boundary::Row => "row",
            Boundary::Document => "document",
        }
    }
    pub fn parse(s: &str) -> Option<Boundary> {
        [Boundary::Row, Boundary::Document].into_iter().find(|b| b.name() == s)
    }
}

/// Host labels (the data pipeline's path). `doc_start` as in `HostBatch`.
pub fn host_labels(tokens: &[i32], doc_start: &[i32], s: usize, depth: usize, policy: Boundary) -> Vec<i32> {
    assert_eq!(tokens.len(), doc_start.len());
    assert!(s > 0 && tokens.len().is_multiple_of(s));
    let shift = 1 + depth;
    (0..tokens.len())
        .map(|t| {
            let (row0, i) = (t - t % s, t % s);
            let j = i + shift;
            let ok = j < s && (policy == Boundary::Row || doc_start[row0 + j] == doc_start[t]);
            if ok { tokens[row0 + j] } else { -1 }
        })
        .collect()
}

/// Number of valid labels of a depth, from the row-local document lengths (`HostBatch::
/// doc_lengths`, `DocLayout::lengths`) of `b` rows of `s` tokens.
pub fn count(doc_lengths: &[usize], b: usize, s: usize, depth: usize, policy: Boundary) -> usize {
    let shift = 1 + depth;
    match policy {
        Boundary::Row => b * s.saturating_sub(shift),
        Boundary::Document => doc_lengths.iter().map(|&l| l.saturating_sub(shift)).sum(),
    }
}

/// Loss scale of each depth: `weights[k] / counts[k]` (0 when a depth has no labels).
pub fn depth_scales(weights: &[f32], counts: &[usize]) -> Vec<f32> {
    assert_eq!(weights.len(), counts.len());
    weights
        .iter()
        .zip(counts)
        .map(|(&w, &c)| if c == 0 { 0.0 } else { w / c as f32 })
        .collect()
}

/// Device labels into `out` (I32, same length as `tokens`).
pub fn build_into(gpu: &Gpu, tokens: &Tensor, doc_start: &Tensor, s: usize, depth: usize, policy: Boundary, out: &Tensor) -> Result<()> {
    let n = tokens.numel();
    assert_eq!((tokens.dtype(), doc_start.dtype(), out.dtype()), (DType::I32, DType::I32, DType::I32));
    assert_eq!((doc_start.numel(), out.numel()), (n, n));
    assert!(s > 0 && n.is_multiple_of(s));
    let f = gpu.function(&MODULE, "mtp_labels")?;
    let args = Args::new()
        .ptr(tokens)
        .ptr(doc_start)
        .ptr(out)
        .i64(n as i64)
        .i32(s as i32)
        .i32(1 + depth as i32)
        .i32((policy == Boundary::Document) as i32);
    gpu.launch(&f, (n.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, &args)
}

pub fn build(gpu: &Gpu, tokens: &Tensor, doc_start: &Tensor, s: usize, depth: usize, policy: Boundary) -> Result<Tensor> {
    let out = gpu.empty(&[tokens.numel()], DType::I32)?;
    build_into(gpu, tokens, doc_start, s, depth, policy, &out)?;
    Ok(out)
}

/// One prediction depth for [`heads_forward_backward`].
pub struct Depth<'a> {
    /// Hidden state fed to the shared head (after the depth's final norm), `[T, D]`.
    pub x: &'a Tensor,
    pub targets: &'a Tensor,
    /// `weight / count` ([`depth_scales`]).
    pub scale: f32,
    /// Gradient of `x` (overwritten), `[T, D]`.
    pub dx: &'a Tensor,
}

/// Runs the shared head + loss for every depth in order: `loss = Σ scale_k · Σ_t CE_k`,
/// one `dW` accumulated over the depths (`dw_accumulate` for the first). Each depth's
/// logits are released before the next depth starts (peak = one depth's working set).
/// Returns each depth's row losses (unscaled).
pub fn heads_forward_backward(
    gpu: &Gpu,
    hl: &HeadLoss,
    w: &Tensor,
    depths: &[Depth<'_>],
    loss: &Tensor,
    dw: &Tensor,
    dw_accumulate: bool,
) -> Result<Vec<Tensor>> {
    depths
        .iter()
        .enumerate()
        .map(|(k, d)| {
            let g = Grads {
                loss,
                loss_accumulate: k > 0,
                dx: d.dx,
                dx_accumulate: false,
                dw,
                dw_accumulate: dw_accumulate || k > 0,
            };
            lce::forward_backward(gpu, hl, d.x, w, d.targets, d.scale, &g)
        })
        .collect()
}

// ---- checks ----------------------------------------------------------------------------

/// Straightforward reference: walk the documents of the layout.
fn naive(tokens: &[i32], l: &DocLayout, depth: usize, policy: Boundary) -> Vec<i32> {
    let mut out = vec![-1; tokens.len()];
    let shift = 1 + depth;
    for (start, len) in l.docs() {
        let row = start / l.s;
        let row_end = (row + 1) * l.s;
        let end = if policy == Boundary::Document { start + len } else { row_end };
        for t in start..start + len {
            if t + shift < end {
                out[t] = tokens[t + shift];
            }
        }
    }
    out
}

fn layouts() -> Vec<(&'static str, DocLayout)> {
    vec![
        ("YAML packed, 1 row x 8192", DocLayout::single_row(&YAML_DOC_LENGTHS)),
        ("YAML packed, 4 rows x 2048 (documents cut at row ends)", DocLayout::rows(&YAML_DOC_LENGTHS, 2048)),
        ("unpacked 2 x 4096", DocLayout::unpacked(2, 4096)),
    ]
}

fn tokens_for(n: usize, v: usize, seed: u32) -> Vec<i32> {
    (0..n).map(|i| testdata::index(i, seed, v) as i32).collect()
}

fn check_labels(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    for (name, l) in layouts() {
        let n = l.b * l.s;
        let tokens = tokens_for(n, 262144, 17);
        let gt = gpu.upload_i32(&tokens, &[n])?;
        let gd = gpu.upload_i32(&l.doc_start, &[n])?;
        let mut r = CheckReport::new(format!("labels {name}, depths 0..=3, row and document policies"));
        let mut crossings = Vec::new();
        for policy in [Boundary::Row, Boundary::Document] {
            for depth in 0..=3 {
                let want = naive(&tokens, &l, depth, policy);
                let host = host_labels(&tokens, &l.doc_start, l.s, depth, policy);
                let dev = gpu.to_vec_i32(&build(gpu, &gt, &gd, l.s, depth, policy)?)?;
                let tag = format!("{} d{depth}", policy.name());
                let same = |a: &[i32]| a.iter().zip(&want).filter(|(x, y)| x != y).count();
                lce::require(&mut r, &format!("{tag} host == naive"), same(&host) == 0, same(&host) as f64);
                lce::require(&mut r, &format!("{tag} device == naive"), same(&dev) == 0, same(&dev) as f64);
                let valid = want.iter().filter(|&&x| x >= 0).count();
                let c = count(&l.lengths, l.b, l.s, depth, policy);
                lce::require(&mut r, &format!("{tag} count"), c == valid, c as f64);
                // Labels that cross a document boundary (document ids of t and t+shift differ).
                let crossing = want
                    .iter()
                    .enumerate()
                    .filter(|&(t, &x)| x >= 0 && l.doc_id[t] != l.doc_id[t + 1 + depth])
                    .count();
                if policy == Boundary::Document {
                    lce::require(&mut r, &format!("{tag} no label crosses a document"), crossing == 0, crossing as f64);
                } else {
                    crossings.push(format!("d{depth}: {crossing}"));
                }
            }
        }
        r.note = format!("row policy labels crossing documents: {}", crossings.join(", "));
        out.push(r);
    }
    // Replacing one document's tokens leaves every other document's labels unchanged
    // under the document policy; under the row policy the previous document's tail changes.
    let l = DocLayout::single_row(&YAML_DOC_LENGTHS);
    let n = l.s;
    let tokens = tokens_for(n, 262144, 23);
    let mut r = CheckReport::new("labels: replacing one document leaves the others unchanged (YAML packed)".to_string());
    let docs: Vec<(usize, usize)> = l.docs().collect();
    for di in [4usize, 5, 13, 17, 20] {
        let (start, len) = docs[di];
        let mut alt = tokens.clone();
        for x in &mut alt[start..start + len] {
            *x = (*x + 1) % 262144;
        }
        for depth in 0..=3 {
            for policy in [Boundary::Row, Boundary::Document] {
                let a = host_labels(&tokens, &l.doc_start, l.s, depth, policy);
                let b = host_labels(&alt, &l.doc_start, l.s, depth, policy);
                let outside = (0..n).filter(|&t| !(start..start + len).contains(&t) && a[t] != b[t]).count();
                let tag = format!("doc {di} (len {len}) {} d{depth}: labels changed outside", policy.name());
                match policy {
                    Boundary::Document => lce::require(&mut r, &tag, outside == 0, outside as f64),
                    // Control: the row policy reads across the boundary, so it must change.
                    Boundary::Row => lce::require(&mut r, &format!("{tag} > 0 (control)"), outside > 0, outside as f64),
                }
            }
        }
    }
    out.push(r);
    Ok(out)
}

/// Shared head over the main and MTP depths at a host's native (V, D): one `dW`, one loss.
fn check_shared_head(gpu: &Gpu, host: &lce::Host, weights: &[f32]) -> Result<CheckReport> {
    let (v, d) = (host.v, host.d);
    let depth = host.mtp_depth;
    assert_eq!(weights.len(), depth + 1);
    let lengths = &YAML_DOC_LENGTHS[..11]; // 1 .. 129: short documents around every depth
    let l = DocLayout::single_row(lengths);
    let t = l.s;
    let tokens = tokens_for(t, v, 31);
    let gt = gpu.upload_i32(&tokens, &[t])?;
    let gd = gpu.upload_i32(&l.doc_start, &[t])?;
    let w = testdata::device(gpu, &[v, d], 41, 2f32.powi(-((d as f64).sqrt().log2().round() as i32)))?;
    let policy = Boundary::Document;
    let labels: Vec<Tensor> = (0..=depth).map(|k| build(gpu, &gt, &gd, t, k, policy)).collect::<Result<_>>()?;
    let counts: Vec<usize> = (0..=depth).map(|k| count(&l.lengths, 1, t, k, policy)).collect();
    let scales = depth_scales(weights, &counts);
    let xs: Vec<Tensor> = (0..=depth).map(|k| testdata::device(gpu, &[t, d], 50 + k as u32, 1.0)).collect::<Result<_>>()?;
    let dxs: Vec<Tensor> = (0..=depth).map(|_| gpu.zeros(&[t, d], DType::F32)).collect::<Result<_>>()?;
    let hl = HeadLoss::new(Variant::Fused).softcap(host.softcap);
    let mut r = CheckReport::new(format!(
        "shared head {} V={v} D={d} main + MTP depth {depth}, weights {weights:?}, T={t} ({} documents)",
        host.name,
        l.lengths.len()
    ));
    // Shared: one dW and one loss over all depths.
    let loss = gpu.zeros(&[1], DType::F32)?;
    let dw = gpu.zeros(&[v, d], DType::F32)?;
    let depths: Vec<Depth<'_>> = (0..=depth)
        .map(|k| Depth { x: &xs[k], targets: &labels[k], scale: scales[k], dx: &dxs[k] })
        .collect();
    let (_, peak_all) = lce::peak_extra(gpu, || heads_forward_backward(gpu, &hl, &w, &depths, &loss, &dw, false))?;
    // Each depth alone.
    let rows: Vec<usize> = {
        let mut rws: Vec<usize> = tokens.iter().map(|&x| x as usize).take(64).collect();
        rws.extend((0..64).map(|i| testdata::index(i, 77, v)));
        rws.sort_unstable();
        rws.dedup();
        rws
    };
    let mut sum_rows = vec![0f32; rows.len() * d];
    let mut sum_loss = 0f64;
    let mut peak_one = 0usize;
    for k in 0..=depth {
        let lk = gpu.zeros(&[1], DType::F32)?;
        let dwk = gpu.zeros(&[v, d], DType::F32)?;
        let dxk = gpu.zeros(&[t, d], DType::F32)?;
        let g = Grads { loss: &lk, loss_accumulate: false, dx: &dxk, dx_accumulate: false, dw: &dwk, dw_accumulate: false };
        let (_, p) = lce::peak_extra(gpu, || lce::forward_backward(gpu, &hl, &xs[k], &w, &labels[k], scales[k], &g))?;
        peak_one = peak_one.max(p);
        sum_loss += gpu.to_vec_f32(&lk)?[0] as f64;
        for (i, &j) in rows.iter().enumerate() {
            for (o, a) in sum_rows[i * d..(i + 1) * d].iter_mut().zip(gpu.to_vec_f32(&dwk.narrow0(j, 1))?) {
                *o += a;
            }
        }
        r.compare(&format!("depth {k} dx (shared run == alone)"), &gpu.to_vec_f32(&dxs[k])?, &gpu.to_vec_f32(&dxk)?, 0.0, 0.0);
        let valid = gpu.to_vec_i32(&labels[k])?.iter().filter(|&&x| x >= 0).count();
        lce::require(&mut r, &format!("depth {k} label count {}", counts[k]), valid == counts[k], valid as f64);
    }
    let mut got = Vec::with_capacity(rows.len() * d);
    for &j in &rows {
        got.extend(gpu.to_vec_f32(&dw.narrow0(j, 1))?);
    }
    let want: Vec<f64> = sum_rows.iter().map(|&x| x as f64).collect();
    lce::compare_norm(&mut r, "shared dW == sum of per-depth dW (sampled rows)", &got, &want, 1e-6);
    lce::compare_scalar(&mut r, "shared loss == sum of weighted depth losses", gpu.to_vec_f32(&loss)?[0] as f64, sum_loss, 1e-6);
    lce::require(&mut r, "peak over all depths <= one depth's peak (+1 MiB): logits released per depth", peak_all <= peak_one + (1 << 20), peak_all as f64);
    r.note = format!("peak extra all depths {} B, one depth {} B; labels: document policy", peak_all, peak_one);
    Ok(r)
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = check_labels(gpu)?;
    for h in lce::HOSTS.iter().filter(|h| h.mtp_depth > 0) {
        // Main head weight 1; MTP weight λ / depth per depth (λ = 0.3, DeepSeek-V3).
        let mut w = vec![1.0f32];
        w.extend(std::iter::repeat_n(0.3 / h.mtp_depth as f32, h.mtp_depth));
        out.push(check_shared_head(gpu, h, &w)?);
        gpu.release_pool();
    }
    Ok(out)
}

/// Label build at `T` (dims `T`, `depth`), and every MTP host's heads (main + depths,
/// fused) at T = 8192 with their peak extra memory.
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let mut out = Vec::new();
    let t = args.get("T", 8192);
    let l = DocLayout::rows(&YAML_DOC_LENGTHS, 8192.min(t));
    let reps = t.div_ceil(l.s);
    let doc_start: Vec<i32> = (0..reps).flat_map(|_| l.doc_start.iter().copied()).take(t).collect();
    let tokens = tokens_for(t, 262144, 5);
    let (gt, gd) = (gpu.upload_i32(&tokens, &[t])?, gpu.upload_i32(&doc_start, &[t])?);
    let lab = gpu.empty(&[t], DType::I32)?;
    let depth = args.get("depth", 3);
    let s = time_iters(gpu, args.warmup, args.iters, || build_into(gpu, &gt, &gd, t.min(8192), depth, Boundary::Document, &lab))?;
    out.push(BenchReport {
        name: "labels".into(),
        shape: format!("T={t} depth={depth} document"),
        samples_ms: s,
        flops: 0.0,
        bytes: (t * 12) as f64,
    });
    for h in lce::HOSTS.iter().filter(|h| h.mtp_depth > 0) {
        let (v, d) = (h.v, h.d);
        let w = testdata::device(gpu, &[v, d], 7, 2f32.powi(-((d as f64).sqrt().log2().round() as i32)))?;
        let xs: Vec<Tensor> = (0..=h.mtp_depth).map(|k| testdata::device(gpu, &[t, d], 60 + k as u32, 1.0)).collect::<Result<_>>()?;
        let dxs: Vec<Tensor> = (0..=h.mtp_depth).map(|_| gpu.zeros(&[t, d], DType::F32)).collect::<Result<_>>()?;
        let tok = gpu.upload_i32(&tokens_for(t, v, 6), &[t])?;
        let labels: Vec<Tensor> = (0..=h.mtp_depth).map(|k| build(gpu, &tok, &gd, t.min(8192), k, Boundary::Document)).collect::<Result<_>>()?;
        let loss = gpu.zeros(&[1], DType::F32)?;
        let dw = gpu.zeros(&[v, d], DType::F32)?;
        let hl = HeadLoss::new(Variant::Fused).softcap(h.softcap);
        let depths: Vec<Depth<'_>> = (0..=h.mtp_depth)
            .map(|k| Depth { x: &xs[k], targets: &labels[k], scale: 1.0 / t as f32, dx: &dxs[k] })
            .collect();
        let (_, peak) = lce::peak_extra(gpu, || heads_forward_backward(gpu, &hl, &w, &depths, &loss, &dw, true))?;
        let s = time_iters(gpu, args.warmup, args.iters, || heads_forward_backward(gpu, &hl, &w, &depths, &loss, &dw, true).map(|_| ()))?;
        out.push(BenchReport {
            name: format!("heads main+{}", h.mtp_depth),
            shape: format!("{} T={t} V={v} D={d} fused peak_extra_MiB={:.0}", h.name, peak as f64 / (1u64 << 20) as f64),
            samples_ms: s,
            flops: 6.0 * (t * v * d * (h.mtp_depth + 1)) as f64,
            bytes: 0.0,
        });
        drop((w, xs, dxs, labels, dw));
        gpu.release_pool();
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_matches_naive_on_yaml_layouts() {
        for (_, l) in layouts() {
            let tokens = tokens_for(l.b * l.s, 1000, 3);
            for depth in 0..=3 {
                for policy in [Boundary::Row, Boundary::Document] {
                    let h = host_labels(&tokens, &l.doc_start, l.s, depth, policy);
                    assert_eq!(h, naive(&tokens, &l, depth, policy));
                    let valid = h.iter().filter(|&&x| x >= 0).count();
                    assert_eq!(valid, count(&l.lengths, l.b, l.s, depth, policy));
                }
            }
        }
    }

    #[test]
    fn small_example() {
        // Documents [a b c | d e | f] in one row of 6.
        let l = DocLayout::single_row(&[3, 2, 1]);
        let tok = vec![10, 11, 12, 20, 21, 30];
        assert_eq!(host_labels(&tok, &l.doc_start, 6, 0, Boundary::Row), vec![11, 12, 20, 21, 30, -1]);
        assert_eq!(host_labels(&tok, &l.doc_start, 6, 0, Boundary::Document), vec![11, 12, -1, 21, -1, -1]);
        assert_eq!(host_labels(&tok, &l.doc_start, 6, 1, Boundary::Document), vec![12, -1, -1, -1, -1, -1]);
        assert_eq!(host_labels(&tok, &l.doc_start, 6, 2, Boundary::Row), vec![20, 21, 30, -1, -1, -1]);
        assert_eq!(depth_scales(&[1.0, 0.1], &[4, 0]), vec![0.25, 0.0]);
        assert_eq!(Boundary::parse("document"), Some(Boundary::Document));
    }
}

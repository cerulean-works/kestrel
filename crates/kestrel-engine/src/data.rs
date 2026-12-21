//! Batches: next-token targets, per-token positions and document starts, built on the
//! host from a token stream and uploaded once per step.
//!
//! Token directories (`kestrel data synth`, or any tokenizer pipeline) hold
//! `tokens.bin` (little-endian i32, `rows * seq_len`) and `meta.yaml`
//! (`rows`, `seq_len`, `vocab`, `generator`). Row `r` of batch `i` is row
//! `(i * batch_size + r) mod rows`, so every consumer (Rust, the HF reference) reads
//! the same batches in the same order. With gradient accumulation, update `u` consumes
//! batches `u * grad_accum .. (u + 1) * grad_accum` (HF Trainer's sequential order).

use std::fs;
use std::path::Path;

use kestrel_cuda::ops::embedding::lookup::TokenGroups;
use kestrel_cuda::ops::loss::mtp_labels::{self, Boundary};
use kestrel_cuda::{DType, Gpu, Tensor};

use crate::config::{DataConfig, TrainConfig};
use crate::error::{Error, Result};
use crate::obj;
use crate::rng::Rng;
use crate::value::{Value, parse_yaml};

/// One batch on the host.
#[derive(Clone, Debug)]
pub struct HostBatch {
    pub index: u64,
    pub b: usize,
    pub s: usize,
    pub tokens: Vec<i32>,
    /// Next token of each position within its row; `-1` = no target (last position).
    pub targets: Vec<i32>,
    /// Position of each token within its document (RoPE input).
    pub positions: Vec<i32>,
    /// Index (within the row) of the first token of each token's document.
    pub doc_start: Vec<i32>,
    /// Lengths of all documents in the batch (for attention FLOPs).
    pub doc_lengths: Vec<usize>,
    pub n_targets: usize,
}

impl HostBatch {
    /// Builds targets, positions and document starts for `rows` of `s` tokens.
    pub fn from_rows(
        index: u64,
        b: usize,
        s: usize,
        tokens: Vec<i32>,
        eos: Option<i32>,
        doc_masking: bool,
    ) -> HostBatch {
        assert_eq!(tokens.len(), b * s);
        let mut targets = vec![-1i32; b * s];
        let mut positions = vec![0i32; b * s];
        let mut doc_start = vec![0i32; b * s];
        let mut doc_lengths = Vec::new();
        for r in 0..b {
            let row = &tokens[r * s..(r + 1) * s];
            let mut start = 0usize;
            for i in 0..s {
                if i + 1 < s {
                    targets[r * s + i] = row[i + 1];
                }
                positions[r * s + i] = (i - start) as i32;
                doc_start[r * s + i] = start as i32;
                let boundary = doc_masking && eos.is_some_and(|e| row[i] == e);
                if boundary || i + 1 == s {
                    doc_lengths.push(i + 1 - start);
                    start = i + 1;
                }
            }
        }
        let n_targets = count_targets(&targets);
        HostBatch {
            index,
            b,
            s,
            tokens,
            targets,
            positions,
            doc_start,
            doc_lengths,
            n_targets,
        }
    }
}

fn count_targets(targets: &[i32]) -> usize {
    targets.iter().filter(|&&t| t >= 0).count()
}

impl HostBatch {
    /// Re-derives the targets under `policy` (`loss/mtp_labels`, depth 0). `Row` is what
    /// [`HostBatch::from_rows`] builds; `Document` drops the target of each document's last
    /// token (with `eos`, the end-of-document token's target).
    pub fn apply_label_boundary(&mut self, policy: Boundary) {
        self.targets = mtp_labels::host_labels(&self.tokens, &self.doc_start, self.s, 0, policy);
        self.n_targets = count_targets(&self.targets);
    }
}

/// A batch on the device. Buffers are reused across steps.
pub struct DeviceBatch {
    pub b: usize,
    pub s: usize,
    pub vocab: usize,
    pub tokens: Tensor,
    pub targets: Tensor,
    pub positions: Tensor,
    pub doc_start: Tensor,
    pub doc_lengths: Vec<usize>,
    pub n_targets: usize,
    /// Token positions grouped by id (`embedding/lookup::TokenGroups`), for the
    /// deterministic embedding backward: `tok_uniq[..n_uniq]`, `tok_offsets[..n_uniq+1]`,
    /// `tok_order[..]`.
    pub tok_uniq: Tensor,
    pub tok_offsets: Tensor,
    pub tok_order: Tensor,
    pub n_uniq: usize,
}

impl DeviceBatch {
    pub fn new(gpu: &Gpu, b: usize, s: usize, vocab: usize) -> Result<DeviceBatch> {
        let n = b * s;
        Ok(DeviceBatch {
            b,
            s,
            vocab,
            tok_uniq: gpu.zeros(&[n], DType::I32)?,
            tok_offsets: gpu.zeros(&[n + 1], DType::I32)?,
            tok_order: gpu.zeros(&[n], DType::I32)?,
            n_uniq: 0,
            tokens: gpu.zeros(&[n], DType::I32)?,
            targets: gpu.zeros(&[n], DType::I32)?,
            positions: gpu.zeros(&[n], DType::I32)?,
            doc_start: gpu.zeros(&[n], DType::I32)?,
            doc_lengths: vec![s; b],
            n_targets: 0,
        })
    }
    pub fn upload(&mut self, gpu: &Gpu, h: &HostBatch) -> Result<()> {
        assert_eq!((h.b, h.s), (self.b, self.s));
        gpu.write_i32(&self.tokens, &h.tokens)?;
        gpu.write_i32(&self.targets, &h.targets)?;
        gpu.write_i32(&self.positions, &h.positions)?;
        gpu.write_i32(&self.doc_start, &h.doc_start)?;
        self.doc_lengths.clone_from(&h.doc_lengths);
        self.n_targets = h.n_targets;
        let g = TokenGroups::new(&h.tokens, self.vocab);
        self.n_uniq = g.uniq.len();
        if self.n_uniq > 0 {
            gpu.write_i32(&self.tok_uniq.narrow0(0, g.uniq.len()), &g.uniq)?;
            gpu.write_i32(&self.tok_offsets.narrow0(0, g.offsets.len()), &g.offsets)?;
            gpu.write_i32(&self.tok_order.narrow0(0, g.order.len()), &g.order)?;
        }
        Ok(())
    }
    pub fn tokens_total(&self) -> usize {
        self.b * self.s
    }
}

pub trait BatchSource {
    fn next_batch(&mut self) -> Result<HostBatch>;
    fn describe(&self) -> Value;
}

/// Sequential batches over a token matrix (`rows x seq_len`).
pub struct TokenRows {
    tokens: Vec<i32>,
    rows: usize,
    seq: usize,
    b: usize,
    s: usize,
    next: u64,
    eos: Option<i32>,
    doc_masking: bool,
    label_boundary: Boundary,
    desc: Value,
}

impl TokenRows {
    pub fn new(
        tokens: Vec<i32>,
        rows: usize,
        seq: usize,
        train: &TrainConfig,
        data: &DataConfig,
        desc: Value,
    ) -> Result<TokenRows> {
        if train.seq_len > seq {
            return Err(Error::Config(format!(
                "train.seq_len {} > data row length {seq}",
                train.seq_len
            )));
        }
        if rows == 0 {
            return Err(Error::Config("data has no rows".into()));
        }
        Ok(TokenRows {
            tokens,
            rows,
            seq,
            b: train.batch_size,
            s: train.seq_len,
            next: 0,
            eos: data.eos,
            doc_masking: data.doc_masking,
            label_boundary: data.label_boundary,
            desc,
        })
    }
}

impl BatchSource for TokenRows {
    fn next_batch(&mut self) -> Result<HostBatch> {
        let i = self.next;
        self.next += 1;
        let mut toks = Vec::with_capacity(self.b * self.s);
        for r in 0..self.b {
            let row = (i as usize * self.b + r) % self.rows;
            toks.extend_from_slice(&self.tokens[row * self.seq..row * self.seq + self.s]);
        }
        let mut hb = HostBatch::from_rows(i, self.b, self.s, toks, self.eos, self.doc_masking);
        if self.label_boundary != Boundary::Row {
            hb.apply_label_boundary(self.label_boundary);
        }
        Ok(hb)
    }
    fn describe(&self) -> Value {
        self.desc.clone()
    }
}

/// Synthetic token stream: a sparse Markov chain (each token has 8 successors with
/// geometric weights), so the loss falls quickly and a broken update path shows.
pub fn synth_tokens(vocab: usize, rows: usize, seq: usize, seed: u64) -> Vec<i32> {
    const K: usize = 8;
    let mut succ = vec![0i32; vocab * K];
    let mut table_rng = Rng::derive(seed, 0xD47A);
    for x in succ.iter_mut() {
        *x = table_rng.below(vocab as u64) as i32;
    }
    let mut out = Vec::with_capacity(rows * seq);
    for r in 0..rows {
        let mut rng = Rng::derive(seed, 1 + r as u64);
        let mut cur = rng.below(vocab as u64) as usize;
        for _ in 0..seq {
            out.push(cur as i32);
            // Geometric choice among successors: P(j) ~ 2^-(j+1).
            let mut j = 0;
            while j + 1 < K && rng.uniform() < 0.5 {
                j += 1;
            }
            // 2% uniform noise keeps every token reachable.
            cur = if rng.uniform() < 0.02 {
                rng.below(vocab as u64) as usize
            } else {
                succ[cur * K + j] as usize
            };
        }
    }
    out
}

/// [`synth_tokens`] with documents: with `eos`, each token is replaced by `eos` with
/// probability `1 / mean_doc` (its own stream per row, so rows stay independent),
/// giving geometric document lengths. Without `eos` this is `synth_tokens`.
pub fn synth_docs(
    vocab: usize,
    rows: usize,
    seq: usize,
    seed: u64,
    eos: Option<i32>,
    mean_doc: usize,
) -> Vec<i32> {
    let mut out = synth_tokens(vocab, rows, seq, seed);
    if let Some(e) = eos {
        let p = 1.0 / mean_doc.max(1) as f64;
        for (r, row) in out.chunks_mut(seq).enumerate() {
            let mut rng = Rng::derive(seed, 0xE0_5000 + r as u64);
            for t in row.iter_mut() {
                if rng.uniform() < p {
                    *t = e;
                }
            }
        }
    }
    out
}

pub fn write_token_dir(
    dir: &Path,
    tokens: &[i32],
    rows: usize,
    seq: usize,
    vocab: usize,
    generator: &str,
) -> Result<()> {
    fs::create_dir_all(dir)?;
    let mut bytes = Vec::with_capacity(tokens.len() * 4);
    for t in tokens {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    fs::write(dir.join("tokens.bin"), bytes)?;
    fs::write(
        dir.join("meta.yaml"),
        format!(
            "rows: {rows}\nseq_len: {seq}\nvocab: {vocab}\ndtype: int32\ngenerator: \"{generator}\"\n"
        ),
    )?;
    Ok(())
}

pub fn read_token_dir(dir: &Path) -> Result<(Vec<i32>, usize, usize, Value)> {
    let meta_text = fs::read_to_string(dir.join("meta.yaml"))
        .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    let meta = parse_yaml(&meta_text).map_err(Error::Io)?;
    let rows = meta.usize_req("rows")?;
    let seq = meta.usize_req("seq_len")?;
    let bytes = fs::read(dir.join("tokens.bin"))?;
    if bytes.len() != rows * seq * 4 {
        return Err(Error::Io(format!(
            "{}: tokens.bin has {} bytes, meta says {rows}x{seq} int32",
            dir.display(),
            bytes.len()
        )));
    }
    let tokens = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect();
    Ok((tokens, rows, seq, meta))
}

/// Opens the configured data source. `vocab` is the model's vocabulary size.
pub fn open(train: &TrainConfig, data: &DataConfig, vocab: usize) -> Result<Box<dyn BatchSource>> {
    match data.kind.as_str() {
        "synthetic" => {
            // Enough rows for the whole schedule without repeats.
            let rows = train.batch_size * train.grad_accum * train.steps.max(1);
            let toks = synth_docs(
                vocab,
                rows,
                train.seq_len,
                data.seed,
                data.eos,
                data.mean_doc,
            );
            let desc = obj! {"kind" => "synthetic", "vocab" => vocab, "rows" => rows, "seq_len" => train.seq_len, "seed" => data.seed};
            Ok(Box::new(TokenRows::new(
                toks,
                rows,
                train.seq_len,
                train,
                data,
                desc,
            )?))
        }
        "tokens" => {
            let dir = data
                .path
                .as_ref()
                .ok_or_else(|| Error::Config("data.path is required for kind tokens".into()))?;
            let (toks, rows, seq, meta) = read_token_dir(dir)?;
            if let Some(v) = meta.get("vocab").and_then(Value::as_i64)
                && v as usize > vocab
            {
                return Err(Error::Config(format!(
                    "data vocab {v} > model vocab {vocab}"
                )));
            }
            let desc = obj! {"kind" => "tokens", "path" => dir.display().to_string(), "rows" => rows, "seq_len" => seq, "meta" => meta};
            Ok(Box::new(TokenRows::new(
                toks, rows, seq, train, data, desc,
            )?))
        }
        other => Err(Error::Config(format!(
            "data.kind: synthetic or tokens, got {other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targets_positions_and_docs() {
        let b = HostBatch::from_rows(0, 1, 6, vec![5, 6, 0, 7, 8, 0], Some(0), true);
        assert_eq!(b.targets, vec![6, 0, 7, 8, 0, -1]);
        assert_eq!(b.positions, vec![0, 1, 2, 0, 1, 2]);
        assert_eq!(b.doc_start, vec![0, 0, 0, 3, 3, 3]);
        assert_eq!(b.doc_lengths, vec![3, 3]);
        assert_eq!(b.n_targets, 5);
        let nb = HostBatch::from_rows(0, 2, 3, vec![1, 0, 2, 3, 4, 5], Some(0), false);
        assert_eq!(nb.doc_lengths, vec![3, 3]);
        assert_eq!(nb.doc_start, vec![0; 6]);
    }

    #[test]
    fn label_boundaries() {
        // Rows [5 6 0 | 7 8 0] with eos 0: the row policy is from_rows' targets.
        let mut b = HostBatch::from_rows(0, 1, 6, vec![5, 6, 0, 7, 8, 0], Some(0), true);
        let row = b.targets.clone();
        b.apply_label_boundary(Boundary::Row);
        assert_eq!(b.targets, row);
        b.apply_label_boundary(Boundary::Document);
        assert_eq!(b.targets, vec![6, 0, -1, 8, 0, -1]);
        assert_eq!(b.n_targets, 4);
        // The YAML packed layout, as the trainer would see it with eos-terminated documents.
        use kestrel_cuda::registry::packed::{DocLayout, YAML_DOC_LENGTHS};
        let l = DocLayout::single_row(&YAML_DOC_LENGTHS);
        let eos = 0;
        let toks: Vec<i32> = (0..l.s)
            .map(|t| {
                if l.is_doc_end(t) {
                    eos
                } else {
                    1 + (t as i32 * 7919) % 1000
                }
            })
            .collect();
        let mut hb = HostBatch::from_rows(0, 1, l.s, toks, Some(eos), true);
        assert_eq!(hb.doc_start, l.doc_start);
        assert_eq!(hb.doc_lengths, l.lengths);
        assert_eq!(hb.n_targets, l.s - 1);
        hb.apply_label_boundary(Boundary::Document);
        assert_eq!(hb.n_targets, l.s - YAML_DOC_LENGTHS.len());
        assert!((0..l.s).all(|t| (hb.targets[t] < 0) == l.is_doc_end(t)));
    }

    #[test]
    fn synth_is_deterministic() {
        assert_eq!(synth_tokens(100, 2, 50, 7), synth_tokens(100, 2, 50, 7));
        assert_eq!(
            synth_docs(100, 2, 50, 7, None, 8),
            synth_tokens(100, 2, 50, 7)
        );
        let d = synth_docs(100, 4, 512, 7, Some(0), 16);
        let n = d.iter().filter(|&&t| t == 0).count();
        assert!((40..300).contains(&n), "eos count {n}");
        assert_ne!(synth_tokens(100, 2, 50, 7), synth_tokens(100, 2, 50, 8));
        assert!(
            synth_tokens(100, 4, 64, 1)
                .iter()
                .all(|&t| (0..100).contains(&t))
        );
    }
}

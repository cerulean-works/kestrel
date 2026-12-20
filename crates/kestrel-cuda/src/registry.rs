//! What every op directory under `kernels/{family}/{op}/` registers: its kernel
//! modules, numerical checks against a CPU reference, and benchmarks. `build.rs` finds
//! the directories and lists their `ENTRY` constants in [`crate::kernels::OPS`], so adding
//! an op never touches a shared list.

use crate::gpu::{Gpu, KernelModule, Result};

/// Result of one numerical check.
#[derive(Clone, Debug)]
pub struct CheckReport {
    pub name: String,
    pub passed: bool,
    /// `(quantity, max abs error, max rel error, tolerance)` per compared output.
    pub errors: Vec<(String, f64, f64, f64)>,
    pub note: String,
}

impl CheckReport {
    pub fn new(name: impl Into<String>) -> Self {
        CheckReport {
            name: name.into(),
            passed: true,
            errors: Vec::new(),
            note: String::new(),
        }
    }

    /// Compares `got` with `want`: passes when `max|got-want| <= atol + rtol*max|want|`
    /// elementwise, and records the maximum errors.
    pub fn compare(&mut self, what: &str, got: &[f32], want: &[f32], atol: f64, rtol: f64) {
        assert_eq!(got.len(), want.len(), "{what}: length mismatch");
        let mut max_abs = 0f64;
        let mut max_rel = 0f64;
        let mut ok = true;
        for (&g, &w) in got.iter().zip(want) {
            let (g, w) = (g as f64, w as f64);
            let err = if g == w { 0.0 } else { (g - w).abs() };
            if !err.is_finite() || err > atol + rtol * w.abs() {
                ok = false;
            }
            max_abs = max_abs.max(if err.is_finite() { err } else { f64::INFINITY });
            if w.abs() > 1e-6 {
                max_rel = max_rel.max(err / w.abs());
            }
        }
        self.errors.push((what.to_string(), max_abs, max_rel, atol));
        self.passed &= ok;
    }
}

/// Shape and repetition options of a benchmark run.
#[derive(Clone, Debug)]
pub struct BenchArgs {
    /// Named dimensions such as `T=8192,D=2048` (op-specific; empty for defaults).
    pub dims: Vec<(String, usize)>,
    pub dtype: crate::gpu::DType,
    pub warmup: usize,
    pub iters: usize,
}

impl BenchArgs {
    pub fn get(&self, name: &str, default: usize) -> usize {
        self.dims
            .iter()
            .find(|(k, _)| k == name)
            .map_or(default, |(_, v)| *v)
    }
}

/// Result of one benchmark: per-iteration GPU time samples and work done.
#[derive(Clone, Debug)]
pub struct BenchReport {
    pub name: String,
    pub shape: String,
    /// Milliseconds per iteration, one sample per timed iteration.
    pub samples_ms: Vec<f64>,
    /// FLOPs per iteration (0 when not meaningful).
    pub flops: f64,
    /// Bytes moved per iteration, counting each input read and output written once.
    pub bytes: f64,
}

pub type CheckFn = fn(&Gpu) -> Result<Vec<CheckReport>>;
pub type BenchFn = fn(&Gpu, &BenchArgs) -> Result<Vec<BenchReport>>;

/// What an op directory exports as `pub const ENTRY: OpEntry`.
pub struct OpEntry {
    /// `family/op`, the directory under `kernels/`.
    pub name: &'static str,
    /// One-line description: what it computes, inputs, outputs, saved state.
    pub summary: &'static str,
    pub modules: &'static [&'static KernelModule],
    pub check: Option<CheckFn>,
    pub bench: Option<BenchFn>,
}

/// Finds a registered op by `family/op` name.
pub fn find(name: &str) -> Option<&'static OpEntry> {
    crate::kernels::OPS.iter().copied().find(|e| e.name == name)
}

/// Times `f` with CUDA events: `warmup` untimed calls, then `iters` timed ones.
pub fn time_iters(
    gpu: &Gpu,
    warmup: usize,
    iters: usize,
    mut f: impl FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    for _ in 0..warmup {
        f()?;
    }
    gpu.sync()?;
    let mut samples = Vec::with_capacity(iters);
    let start = gpu.event()?;
    let end = gpu.event()?;
    for _ in 0..iters {
        start.record()?;
        f()?;
        end.record()?;
        end.synchronize()?;
        samples.push(end.elapsed_since(&start)? as f64);
    }
    Ok(samples)
}

/// Deterministic pseudo-random values in `[-scale, scale)` (SplitMix64).
pub fn rand_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

/// Packed documents for checks and benchmarks (C154, shared by every op that must not
/// cross a document boundary: attention, short convolution, recurrent state, n-gram ids,
/// labels). The layout matches `kestrel_engine::data::HostBatch`: within a row of `s`
/// tokens, `positions` restart at 0 per document and `doc_start[t]` is the row-local index
/// of the first token of `t`'s document.
pub mod packed {
    /// `inputs.packed.document_lengths` of the Pretraining-Shape-Matrix YAML: boundary and
    /// tail-block stress lengths summing to `T = 8192`.
    pub const YAML_DOC_LENGTHS: [usize; 21] = [
        1, 2, 3, 4, 5, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1026, 168, 2051,
        2052,
    ];

    /// Per-token document metadata of `b` rows of `s` tokens.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct DocLayout {
        pub b: usize,
        pub s: usize,
        /// Document lengths in order, row by row (a document never spans two rows).
        pub lengths: Vec<usize>,
        /// Position of each token within its document, `[b*s]`.
        pub positions: Vec<i32>,
        /// Row-local index of the first token of each token's document, `[b*s]`.
        pub doc_start: Vec<i32>,
        /// Global token offsets of document starts plus the total, `[docs+1]`
        /// (flash-attention `cu_seqlens`).
        pub cu_seqlens: Vec<i32>,
        /// Document index of each token, `[b*s]`.
        pub doc_id: Vec<i32>,
    }

    impl DocLayout {
        /// One row holding all `lengths` back to back (`s = sum(lengths)`).
        pub fn single_row(lengths: &[usize]) -> DocLayout {
            Self::rows(lengths, lengths.iter().sum())
        }

        /// Fills rows of `s` tokens with `lengths` in order; a document that does not fit
        /// in the rest of a row is cut there and continues as a new document in the next
        /// row (as the trainer's batches do). Rows must be exactly filled by the lengths.
        pub fn rows(lengths: &[usize], s: usize) -> DocLayout {
            assert!(s > 0 && lengths.iter().all(|&l| l > 0));
            let total: usize = lengths.iter().sum();
            assert!(
                total.is_multiple_of(s),
                "lengths sum {total} is not a multiple of s={s}"
            );
            let mut cut = Vec::new();
            let mut used = 0usize;
            for &l in lengths {
                let mut left = l;
                while left > 0 {
                    let take = left.min(s - used);
                    cut.push(take);
                    left -= take;
                    used = (used + take) % s;
                }
            }
            let b = total / s;
            let (mut positions, mut doc_start, mut doc_id) = (Vec::new(), Vec::new(), Vec::new());
            let mut cu = vec![0i32];
            let mut row_pos = 0usize;
            for (d, &l) in cut.iter().enumerate() {
                for i in 0..l {
                    positions.push(i as i32);
                    doc_start.push(row_pos as i32);
                    doc_id.push(d as i32);
                }
                cu.push(cu.last().unwrap() + l as i32);
                row_pos = (row_pos + l) % s;
            }
            DocLayout {
                b,
                s,
                lengths: cut,
                positions,
                doc_start,
                cu_seqlens: cu,
                doc_id,
            }
        }

        /// Equal documents of length `s` (no packing): `b` rows.
        pub fn unpacked(b: usize, s: usize) -> DocLayout {
            Self::rows(&vec![s; b], s)
        }

        /// `(global start, length)` of each document.
        pub fn docs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
            self.cu_seqlens
                .windows(2)
                .map(|w| (w[0] as usize, (w[1] - w[0]) as usize))
        }

        /// Whether token `t` is the last of its document (its next-token label, if any,
        /// would cross a boundary).
        pub fn is_doc_end(&self, t: usize) -> bool {
            self.cu_seqlens[1..]
                .binary_search(&((t + 1) as i32))
                .is_ok()
        }

        /// Documents of `b` rows of `s` tokens split the way the trainer splits them
        /// (`kestrel_engine::data::HostBatch::from_rows`): with `eos`, a document ends
        /// *after* each `eos` token (the `eos` belongs to the document it closes, as in
        /// HF Qwen4's n-gram segments); every row end also ends a document. Without
        /// `eos` each row is one document.
        pub fn from_tokens(tokens: &[i32], b: usize, s: usize, eos: Option<i32>) -> DocLayout {
            assert_eq!(
                tokens.len(),
                b * s,
                "tokens {} != b*s = {b}*{s}",
                tokens.len()
            );
            let mut lengths = Vec::new();
            for row in tokens.chunks_exact(s) {
                let mut start = 0usize;
                for (i, &tok) in row.iter().enumerate() {
                    if eos == Some(tok) || i + 1 == s {
                        lengths.push(i + 1 - start);
                        start = i + 1;
                    }
                }
            }
            Self::rows(&lengths, s)
        }

        /// Number of documents (after cutting at row ends).
        pub fn n_docs(&self) -> usize {
            self.lengths.len()
        }

        /// Global token range of document `d`.
        pub fn doc_range(&self, d: usize) -> std::ops::Range<usize> {
            self.cu_seqlens[d] as usize..self.cu_seqlens[d + 1] as usize
        }

        /// Per token: 1 if it is the last token of its document, else 0 (`[b*s]`). A
        /// next-token label at such a token would cross a boundary (C154 labels).
        pub fn doc_end_mask(&self) -> Vec<i32> {
            let mut m = vec![0i32; self.b * self.s];
            for w in self.cu_seqlens[1..].iter() {
                m[*w as usize - 1] = 1;
            }
            m
        }

        /// Next-token targets that never cross a document boundary: `targets[t] =
        /// tokens[t+1]` inside a document, `ignore` at each document's last token.
        pub fn targets(&self, tokens: &[i32], ignore: i32) -> Vec<i32> {
            assert_eq!(tokens.len(), self.b * self.s);
            let end = self.doc_end_mask();
            (0..tokens.len())
                .map(|t| if end[t] == 1 { ignore } else { tokens[t + 1] })
                .collect()
        }

        /// Global index of the first token of each token's document (`[b*s]`; the row
        /// offset plus `doc_start`), for kernels that index a flat `[b*s]` buffer.
        pub fn global_doc_start(&self) -> Vec<i32> {
            self.doc_start
                .iter()
                .enumerate()
                .map(|(t, &d)| ((t / self.s) * self.s) as i32 + d)
                .collect()
        }

        /// Copies the per-token metadata to the GPU (all I32).
        pub fn upload(&self, gpu: &crate::gpu::Gpu) -> crate::gpu::Result<DeviceDocLayout> {
            let n = self.b * self.s;
            Ok(DeviceDocLayout {
                positions: gpu.upload_i32(&self.positions, &[n])?,
                doc_start: gpu.upload_i32(&self.doc_start, &[n])?,
                cu_seqlens: gpu.upload_i32(&self.cu_seqlens, &[self.cu_seqlens.len()])?,
                doc_id: gpu.upload_i32(&self.doc_id, &[n])?,
                doc_end: gpu.upload_i32(&self.doc_end_mask(), &[n])?,
                n_docs: self.n_docs(),
                max_len: self.lengths.iter().copied().max().unwrap_or(0),
            })
        }
    }

    /// Device copy of a [`DocLayout`]: the same arrays as I32 tensors.
    pub struct DeviceDocLayout {
        /// `[b*s]` position within the document.
        pub positions: crate::gpu::Tensor,
        /// `[b*s]` row-local index of the document's first token.
        pub doc_start: crate::gpu::Tensor,
        /// `[docs+1]` global document offsets (flash-attention varlen `cu_seqlens`).
        pub cu_seqlens: crate::gpu::Tensor,
        /// `[b*s]` document index.
        pub doc_id: crate::gpu::Tensor,
        /// `[b*s]` 1 at each document's last token.
        pub doc_end: crate::gpu::Tensor,
        pub n_docs: usize,
        /// Longest document (flash-attention varlen `max_seqlen`).
        pub max_len: usize,
    }

    /// Document-isolation harness (C154) for any op that must not let one document
    /// influence another: attention, RoPE positions, short convolution, recurrent state,
    /// n-gram contexts, labels.
    ///
    /// The op is wrapped in a closure that runs it on a [`Run`]: a layout plus the
    /// global token indices it covers (the closure gathers its per-token inputs from
    /// those indices) and, per run token, whether to use *alternative* inputs (a second,
    /// different set of per-token inputs the closure also holds). It returns named
    /// outputs: [`Output::per_token`] rows (`len = run tokens × width`, outputs or
    /// per-token gradients) or [`Output::summed`] tensors (parameter gradients summed
    /// over tokens). [`check`] then verifies:
    ///
    /// 1. **isolated = packed**: each document run alone (a one-row layout of its
    ///    length) gives the same per-token rows as the packed run, and the summed
    ///    outputs of the per-document runs add up to the packed summed outputs;
    /// 2. **replace previous document**: swapping document `d`'s inputs for the
    ///    alternative ones leaves every other document's per-token rows unchanged (for
    ///    each `d` in `replace`, by default every document but the last).
    pub mod isolation {
        use super::DocLayout;
        use crate::registry::CheckReport;

        /// One execution of the op under test.
        pub struct Run {
            pub layout: DocLayout,
            /// Global token index (in the packed layout) of each run token.
            pub tokens: Vec<usize>,
            /// Per run token: use the alternative inputs.
            pub alt: Vec<bool>,
        }

        pub struct Output {
            pub name: String,
            pub summed: bool,
            pub data: Vec<f32>,
        }

        impl Output {
            /// Rows per token (`data.len()` must be a multiple of the run's tokens).
            pub fn per_token(name: impl Into<String>, data: Vec<f32>) -> Output {
                Output {
                    name: name.into(),
                    summed: false,
                    data,
                }
            }
            /// A tensor summed over tokens (compared as a sum over per-document runs).
            pub fn summed(name: impl Into<String>, data: Vec<f32>) -> Output {
                Output {
                    name: name.into(),
                    summed: true,
                    data,
                }
            }
        }

        /// Tolerances: `per_token` for isolated-vs-packed rows (0 for bitwise),
        /// `summed` for sums of per-document summed outputs, `replace` for rows after
        /// replacing another document.
        #[derive(Clone, Copy, Debug)]
        pub struct Tolerance {
            pub per_token: (f64, f64),
            pub summed: (f64, f64),
            pub replace: (f64, f64),
        }

        impl Tolerance {
            /// Bitwise per-token and replacement comparisons; `summed` as given.
            pub fn exact(summed_atol: f64, summed_rtol: f64) -> Tolerance {
                Tolerance {
                    per_token: (0.0, 0.0),
                    summed: (summed_atol, summed_rtol),
                    replace: (0.0, 0.0),
                }
            }
        }

        /// Runs the checks described in the module docs and returns one report.
        /// `replace`: documents whose inputs are swapped (`None` = all but the last).
        pub fn check<E>(
            name: impl Into<String>,
            layout: &DocLayout,
            tol: Tolerance,
            replace: Option<&[usize]>,
            mut run: impl FnMut(&Run) -> Result<Vec<Output>, E>,
        ) -> Result<CheckReport, E> {
            let n = layout.b * layout.s;
            let full = Run {
                layout: layout.clone(),
                tokens: (0..n).collect(),
                alt: vec![false; n],
            };
            let packed = run(&full)?;
            let mut rep = CheckReport::new(name);
            let mut sums: Vec<Vec<f64>> = packed
                .iter()
                .map(|o| {
                    if o.summed {
                        vec![0.0; o.data.len()]
                    } else {
                        Vec::new()
                    }
                })
                .collect();
            // Per-token rows of every document run alone, stitched back together.
            let mut stitched: Vec<Vec<f32>> = packed
                .iter()
                .map(|o| {
                    if o.summed {
                        Vec::new()
                    } else {
                        vec![f32::NAN; o.data.len()]
                    }
                })
                .collect();
            for d in 0..layout.n_docs() {
                let range = layout.doc_range(d);
                let one = Run {
                    layout: DocLayout::single_row(&[range.len()]),
                    tokens: range.clone().collect(),
                    alt: vec![false; range.len()],
                };
                let outs = run(&one)?;
                assert_eq!(outs.len(), packed.len(), "isolation: output count changed");
                for (i, o) in outs.iter().enumerate() {
                    if o.summed {
                        for (s, &v) in sums[i].iter_mut().zip(&o.data) {
                            *s += v as f64;
                        }
                    } else {
                        let w = packed[i].data.len() / n;
                        assert_eq!(o.data.len(), w * range.len(), "{}: width", o.name);
                        stitched[i][range.start * w..range.end * w].copy_from_slice(&o.data);
                    }
                }
            }
            for (i, o) in packed.iter().enumerate() {
                if o.summed {
                    let s: Vec<f32> = sums[i].iter().map(|&v| v as f32).collect();
                    rep.compare(
                        &format!("sum of docs = packed: {}", o.name),
                        &s,
                        &o.data,
                        tol.summed.0,
                        tol.summed.1,
                    );
                } else {
                    let (a, r) = tol.per_token;
                    rep.compare(
                        &format!("isolated = packed: {}", o.name),
                        &stitched[i],
                        &o.data,
                        a,
                        r,
                    );
                }
            }
            // Replace one document at a time; all other documents must not change.
            let all: Vec<usize> = (0..layout.n_docs().saturating_sub(1)).collect();
            let replace = replace.unwrap_or(&all);
            let mut worst: Vec<(f32, f32)> = vec![(0.0, 0.0); packed.len()];
            let mut ok = vec![true; packed.len()];
            for &d in replace {
                let range = layout.doc_range(d);
                let mut alt = vec![false; n];
                alt[range.clone()].iter_mut().for_each(|a| *a = true);
                let outs = run(&Run {
                    layout: layout.clone(),
                    tokens: (0..n).collect(),
                    alt,
                })?;
                for (i, o) in outs.iter().enumerate() {
                    if o.summed {
                        continue;
                    }
                    let w = o.data.len() / n;
                    let (atol, rtol) = tol.replace;
                    for t in (0..n).filter(|t| !range.contains(t)) {
                        for j in t * w..(t + 1) * w {
                            let (g, want) = (o.data[j], packed[i].data[j]);
                            let err = if g == want { 0.0 } else { (g - want).abs() };
                            if err.is_nan() || err as f64 > atol + rtol * want.abs() as f64 {
                                ok[i] = false;
                            }
                            if err.is_nan() || err > worst[i].0 {
                                worst[i] = (if err.is_nan() { f32::INFINITY } else { err }, want);
                            }
                        }
                    }
                }
            }
            for (i, o) in packed.iter().enumerate() {
                if o.summed || replace.is_empty() {
                    continue;
                }
                let (abs, want) = worst[i];
                let rel = if want.abs() > 1e-6 {
                    abs as f64 / want.abs() as f64
                } else {
                    0.0
                };
                rep.errors.push((
                    format!(
                        "replace doc, others unchanged: {} ({} docs)",
                        o.name,
                        replace.len()
                    ),
                    abs as f64,
                    rel,
                    tol.replace.0,
                ));
                rep.passed &= ok[i];
            }
            Ok(rep)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn yaml_lengths_fill_8192() {
            let l = DocLayout::single_row(&YAML_DOC_LENGTHS);
            assert_eq!((l.b, l.s), (1, 8192));
            assert_eq!(l.positions[15], 0); // first token of the 63-token document
            assert_eq!(l.doc_start[15 + 62], 15);
            assert!(l.is_doc_end(14) && !l.is_doc_end(15));
            assert_eq!(*l.cu_seqlens.last().unwrap(), 8192);
        }

        #[test]
        fn rows_cut_documents_at_row_ends() {
            let l = DocLayout::rows(&[3, 4, 1], 4);
            assert_eq!(l.lengths, vec![3, 1, 3, 1]);
            assert_eq!(l.positions, vec![0, 1, 2, 0, 0, 1, 2, 0]);
            assert_eq!(l.doc_start, vec![0, 0, 0, 3, 0, 0, 0, 3]);
            assert_eq!(l.doc_id, vec![0, 0, 0, 1, 2, 2, 2, 3]);
        }

        #[test]
        fn from_tokens_matches_trainer_rule() {
            // Same case as kestrel_engine::data's test: eos=0 ends a document.
            let l = DocLayout::from_tokens(&[5, 6, 0, 7, 8, 0], 1, 6, Some(0));
            assert_eq!(l.positions, vec![0, 1, 2, 0, 1, 2]);
            assert_eq!(l.doc_start, vec![0, 0, 0, 3, 3, 3]);
            assert_eq!(l.lengths, vec![3, 3]);
            let l = DocLayout::from_tokens(&[1, 0, 2, 3, 4, 5], 2, 3, Some(0));
            assert_eq!(l.lengths, vec![2, 1, 3]);
            assert_eq!(l.global_doc_start(), vec![0, 0, 2, 3, 3, 3]);
            assert_eq!(l.doc_end_mask(), vec![0, 1, 1, 0, 0, 1]);
            assert_eq!(
                l.targets(&[1, 0, 2, 3, 4, 5], -1),
                vec![0, -1, -1, 4, 5, -1]
            );
            let nb = DocLayout::from_tokens(&[1, 0, 2, 3, 4, 5], 2, 3, None);
            assert_eq!(nb, DocLayout::unpacked(2, 3));
            assert_eq!(nb.doc_range(1), 3..6);
        }

        /// A causal running sum within documents passes; one that leaks across a
        /// boundary fails both the isolation and the replacement check.
        #[test]
        fn isolation_harness_catches_leaks() {
            use super::isolation::{Output, Tolerance, check};
            let layout = DocLayout::rows(&[3, 1, 5, 4, 2, 1], 8);
            let n = layout.b * layout.s;
            let a: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
            let b: Vec<f32> = (0..n).map(|i| (i as f32 * 1.91).cos() + 2.0).collect();
            for leak in [false, true] {
                let rep = check::<()>(
                    "cumsum",
                    &layout,
                    Tolerance::exact(1e-6, 1e-6),
                    None,
                    |run| {
                        let x: Vec<f32> = run
                            .tokens
                            .iter()
                            .zip(&run.alt)
                            .map(|(&t, &alt)| if alt { b[t] } else { a[t] })
                            .collect();
                        let gs = run.layout.global_doc_start();
                        let mut y = vec![0f32; x.len()];
                        let mut acc = 0f32;
                        for t in 0..x.len() {
                            if !leak && gs[t] as usize == t {
                                acc = 0.0;
                            }
                            acc += x[t];
                            y[t] = acc;
                        }
                        let total = vec![x.iter().sum::<f32>()];
                        Ok(vec![
                            Output::per_token("y", y),
                            Output::summed("sum x", total),
                        ])
                    },
                )
                .unwrap();
                assert_eq!(rep.passed, !leak, "{rep:?}");
            }
        }
    }
}

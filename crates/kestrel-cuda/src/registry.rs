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
    }
}

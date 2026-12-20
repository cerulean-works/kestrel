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

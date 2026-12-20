//! Abstraction-cost experiment for one kernel launch: the framework path
//! (`ops::elementwise::residual_add::forward_into`: shape checks, kernel cache lookup,
//! argument builder, counters, profiler hook) against a direct `cuLaunchKernel` of the
//! same `CUfunction` with a prebuilt parameter array.
//!
//! Method (the project's abstraction-cost protocol):
//! 1. Same inputs, device, release build; both paths launch the identical function
//!    handle (checked), and the framework path's counters show 1 launch, 0 allocations,
//!    0 syncs per call.
//! 2. A/A: run the direct path twice per round to measure noise; the equivalence
//!    margin is fixed from it before any A/B data exists (or given explicitly).
//! 3. A/B: interleave the paths (ABBA order) per round; the per-round difference
//!    (framework − direct, µs per launch) gets a 95% t confidence interval.
//! 4. "no detectable loss" only if that interval lies inside ±margin.

use std::time::Instant;

use crate::gpu::{Counters, DType, Gpu, Result, Tensor};
use crate::ops::elementwise::residual_add;

#[derive(Clone, Debug)]
pub struct Config {
    /// Elements per launch (small = launch-bound, large = GPU-bound).
    pub n: usize,
    pub launches_per_trial: usize,
    pub rounds: usize,
    pub warmup_trials: usize,
    /// Equivalence margin in µs per launch; `None` derives it from the A/A phase.
    pub margin_us: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Interval {
    pub mean: f64,
    pub sd: f64,
    pub lo: f64,
    pub hi: f64,
    pub n: usize,
}

#[derive(Clone, Debug)]
pub struct Report {
    pub n: usize,
    pub launches_per_trial: usize,
    pub rounds: usize,
    pub same_function: bool,
    /// Counters of one framework call.
    pub framework_counters: Counters,
    pub direct_us: Interval,
    pub framework_us: Interval,
    /// A/A differences (direct − direct).
    pub aa_diff_us: Interval,
    pub margin_us: f64,
    pub margin_source: &'static str,
    /// A/B differences (framework − direct).
    pub ab_diff_us: Interval,
    pub verdict: &'static str,
    pub outputs_equal: bool,
    /// Host cost of the framework's per-launch steps measured alone, ns per call:
    /// function lookup, argument building, profiler hooks (off), shape checks.
    pub host_ns: Vec<(&'static str, f64)>,
    /// Whole host path per launch with a stub `cuLaunchKernel` (no GPU work, no
    /// driver time): direct, framework, and framework − direct over interleaved rounds.
    pub host_direct_ns: Interval,
    pub host_framework_ns: Interval,
    pub host_diff_ns: Interval,
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn stub_launch(
    _f: crate::driver::CuFunction,
    _gx: std::ffi::c_uint,
    _gy: std::ffi::c_uint,
    _gz: std::ffi::c_uint,
    _bx: std::ffi::c_uint,
    _by: std::ffi::c_uint,
    _bz: std::ffi::c_uint,
    _smem: std::ffi::c_uint,
    _stream: crate::driver::CuStream,
    params: *mut *mut std::ffi::c_void,
    _extra: *mut *mut std::ffi::c_void,
) -> crate::driver::CuResult {
    // Read the first parameter like the driver would, so the arguments stay live.
    std::hint::black_box(unsafe { *params });
    0
}

/// Mean host time of `f` in ns over `iters` calls (no GPU work).
fn host_ns(iters: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..iters / 10 {
        f();
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    t0.elapsed().as_secs_f64() * 1e9 / iters as f64
}

/// Two-sided 95% Student t quantile.
pub fn t95(df: usize) -> f64 {
    const T: [f64; 30] = [
        12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
        2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
        2.052, 2.048, 2.045, 2.042,
    ];
    match df {
        0 => f64::INFINITY,
        1..=30 => T[df - 1],
        31..=60 => 2.000 + (2.042 - 2.000) * (60 - df) as f64 / 30.0,
        61..=120 => 1.980 + (2.000 - 1.980) * (120 - df) as f64 / 60.0,
        _ => 1.960,
    }
}

pub fn interval(x: &[f64]) -> Interval {
    let n = x.len();
    let mean = x.iter().sum::<f64>() / n.max(1) as f64;
    let sd = if n > 1 {
        (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt()
    } else {
        0.0
    };
    let half = t95(n.saturating_sub(1)) * sd / (n as f64).sqrt();
    Interval {
        mean,
        sd,
        lo: mean - half,
        hi: mean + half,
        n,
    }
}

struct Direct {
    raw: crate::driver::CuFunction,
    grid: u32,
    vals: [u64; 4],
}

impl Direct {
    fn launch(&mut self, gpu: &Gpu) {
        let mut params: [*mut std::ffi::c_void; 4] = [std::ptr::null_mut(); 4];
        for (p, v) in params.iter_mut().zip(self.vals.iter_mut()) {
            *p = (v as *mut u64).cast();
        }
        // SAFETY: the function is residual_add_f32(const float*, const float*, float*, i64)
        // and the four slots hold exactly those values.
        let r = unsafe {
            (gpu.api().launch)(
                self.raw,
                self.grid,
                1,
                1,
                256,
                1,
                1,
                0,
                gpu.stream_raw(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        assert_eq!(r, 0, "cuLaunchKernel failed");
    }
}

fn trial(gpu: &Gpu, launches: usize, mut f: impl FnMut()) -> Result<f64> {
    gpu.sync()?;
    let t0 = Instant::now();
    for _ in 0..launches {
        f();
    }
    gpu.sync()?;
    Ok(t0.elapsed().as_secs_f64() * 1e6 / launches as f64)
}

pub fn run(gpu: &Gpu, cfg: &Config) -> Result<Report> {
    let n = cfg.n;
    let h = gpu.upload_f32(&crate::registry::rand_vec(n, 1, 1.0), &[n])?;
    let r = gpu.upload_f32(&crate::registry::rand_vec(n, 2, 1.0), &[n])?;
    let out_fw = gpu.zeros(&[n], DType::F32)?;
    let out_direct = gpu.zeros(&[n], DType::F32)?;
    let func = gpu.function(&residual_add::MODULE, "residual_add_f32")?;
    let mut direct = Direct {
        raw: func.raw(),
        grid: residual_add::grid_for(gpu, n),
        vals: [h.ptr(), r.ptr(), out_direct.ptr(), n as u64],
    };
    let framework =
        |out: &Tensor| residual_add::forward_into(gpu, &h, &r, out).expect("framework launch");

    // Equivalence of what runs: same handle, same output, no hidden work.
    let same_function = gpu
        .function(&residual_add::MODULE, "residual_add_f32")?
        .raw()
        == direct.raw;
    gpu.sync()?;
    let c0 = gpu.counters();
    framework(&out_fw);
    let framework_counters = gpu.counters().delta(&c0);
    direct.launch(gpu);
    gpu.sync()?;
    let outputs_equal = gpu.to_vec_f32(&out_fw)? == gpu.to_vec_f32(&out_direct)?;

    let l = cfg.launches_per_trial;
    for _ in 0..cfg.warmup_trials {
        trial(gpu, l, || direct.launch(gpu))?;
        trial(gpu, l, || framework(&out_fw))?;
    }
    // A/A.
    let mut aa = Vec::with_capacity(cfg.rounds);
    let mut d_all = Vec::new();
    for _ in 0..cfg.rounds {
        let a1 = trial(gpu, l, || direct.launch(gpu))?;
        let a2 = trial(gpu, l, || direct.launch(gpu))?;
        aa.push(a2 - a1);
        d_all.push(a1);
        d_all.push(a2);
    }
    let aa_i = interval(&aa);
    let direct_mean = d_all.iter().sum::<f64>() / d_all.len().max(1) as f64;
    let (margin, source) = match cfg.margin_us {
        Some(m) => (m, "given"),
        // Two A/A standard deviations, but never tighter than 1% of the launch time.
        None => (
            (2.0 * aa_i.sd).max(0.01 * direct_mean),
            "2 x sd(A/A diff), floor 1% of direct",
        ),
    };
    // A/B, ABBA.
    let mut ab = Vec::with_capacity(cfg.rounds);
    let mut dir = Vec::new();
    let mut fw = Vec::new();
    for i in 0..cfg.rounds {
        let (a, b) = if i % 2 == 0 {
            let a = trial(gpu, l, || direct.launch(gpu))?;
            let b = trial(gpu, l, || framework(&out_fw))?;
            (a, b)
        } else {
            let b = trial(gpu, l, || framework(&out_fw))?;
            let a = trial(gpu, l, || direct.launch(gpu))?;
            (a, b)
        };
        ab.push(b - a);
        dir.push(a);
        fw.push(b);
    }
    let ab_i = interval(&ab);
    let verdict = if ab_i.lo >= -margin && ab_i.hi <= margin {
        "no detectable loss"
    } else if ab_i.lo > margin {
        "loss detected"
    } else if ab_i.hi < -margin {
        "framework faster"
    } else {
        "inconclusive"
    };
    let iters = 200_000;
    let host = vec![
        (
            "function lookup",
            host_ns(iters, || {
                std::hint::black_box(gpu.function(&residual_add::MODULE, "residual_add_f32").ok());
            }),
        ),
        (
            "args build",
            host_ns(iters, || {
                std::hint::black_box(
                    crate::gpu::Args::new()
                        .ptr(&h)
                        .ptr(&r)
                        .ptr(&out_fw)
                        .i64(n as i64),
                );
            }),
        ),
        (
            "profiler hooks (off)",
            host_ns(iters, || {
                let p = gpu.profile_begin();
                gpu.profile_end(std::hint::black_box(p), "x");
            }),
        ),
        (
            "grid + checks",
            host_ns(iters, || {
                std::hint::black_box((
                    residual_add::grid_for(gpu, h.numel()),
                    h.numel() == r.numel(),
                ));
            }),
        ),
    ];
    // Whole host path with the driver's launch replaced by a stub.
    let real = gpu.api();
    let mut stub = *real;
    stub.launch = stub_launch;
    let stub: &'static crate::driver::DriverApi = Box::leak(Box::new(stub));
    let prev = gpu.swap_api(stub);
    let (mut hd, mut hf, mut hdiff) = (Vec::new(), Vec::new(), Vec::new());
    for round in 0..cfg.rounds.max(10) {
        let mut d = || host_ns(iters, || direct.launch(gpu));
        let f = || host_ns(iters, || framework(&out_fw));
        let (a, b) = if round % 2 == 0 {
            let a = d();
            (a, f())
        } else {
            let b = f();
            (d(), b)
        };
        hd.push(a);
        hf.push(b);
        hdiff.push(b - a);
    }
    gpu.swap_api(prev);
    Ok(Report {
        host_direct_ns: interval(&hd),
        host_framework_ns: interval(&hf),
        host_diff_ns: interval(&hdiff),
        host_ns: host,
        n,
        launches_per_trial: l,
        rounds: cfg.rounds,
        same_function,
        framework_counters,
        direct_us: interval(&dir),
        framework_us: interval(&fw),
        aa_diff_us: aa_i,
        margin_us: margin,
        margin_source: source,
        ab_diff_us: ab_i,
        verdict,
        outputs_equal,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intervals() {
        let i = interval(&[1.0, 2.0, 3.0]);
        assert_eq!(i.mean, 2.0);
        assert!((i.sd - 1.0).abs() < 1e-12);
        assert!((i.hi - (2.0 + 4.303 / 3f64.sqrt())).abs() < 1e-9);
        assert_eq!(t95(1000), 1.96);
    }
}

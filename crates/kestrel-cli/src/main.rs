//! `kestrel`: command-line entry point of the Kestrel engine.
//!
//! Today it only carries the toolchain smoke test that the Nest bootstrap job runs on
//! the H200. The framework work (00) grows it into the training entry point.
//!
//! ```text
//! kestrel info                      build facts as JSON
//! kestrel smoke [--backend nvcc|nvrtc] [--n N] [--seed S] [--require-cuda]
//!                                   SAXPY on the GPU vs the CPU reference, one JSON line
//! ```
//!
//! Backends run the same kernel source: `nvcc` (default) was compiled ahead of time and
//! linked in (feature `cuda`); `nvrtc` compiles it at run time and needs no compiler.
//!
//! ```text
//! ```
//!
//! Exit status: 0 pass (or CPU-only run without `--require-cuda`), 1 GPU/CPU mismatch,
//! 2 usage error, 3 CUDA required but unavailable or failing.

use std::process::ExitCode;

use kestrel_cuda::{CudaError, build_info, device_info, nvrtc, saxpy, saxpy_cpu};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Backend {
    Nvcc,
    Nvrtc,
}

impl Backend {
    fn name(self) -> &'static str {
        match self {
            Backend::Nvcc => "nvcc",
            Backend::Nvrtc => "nvrtc",
        }
    }
}

const USAGE: &str = "usage: kestrel info | kestrel smoke [--backend nvcc|nvrtc] [--n N] [--seed S] [--require-cuda]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("info") if args.len() == 1 => {
            println!("{}", info_json());
            ExitCode::SUCCESS
        }
        Some("smoke") => match SmokeArgs::parse(&args[1..]) {
            Ok(smoke) => smoke.run(),
            Err(message) => usage_error(&message),
        },
        Some("-h" | "--help") => {
            println!("{USAGE}");
            ExitCode::SUCCESS
        }
        _ => usage_error("expected a command"),
    }
}

fn usage_error(message: &str) -> ExitCode {
    eprintln!("kestrel: {message}\n{USAGE}");
    ExitCode::from(2)
}

fn info_json() -> String {
    let b = build_info();
    format!(
        "{{\"version\":{},\"cuda\":{},\"cuda_arch\":{},\"nvcc_version\":{},\"cuda_home\":{}}}",
        json_str(env!("CARGO_PKG_VERSION")),
        b.cuda,
        json_str(b.cuda_arch),
        json_str(b.nvcc_version),
        json_str(b.cuda_home),
    )
}

#[derive(Debug, PartialEq)]
struct SmokeArgs {
    backend: Backend,
    n: usize,
    seed: u64,
    require_cuda: bool,
}

impl SmokeArgs {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut parsed = SmokeArgs {
            backend: Backend::Nvcc,
            n: 1 << 20,
            seed: 0x5eed,
            require_cuda: false,
        };
        let mut it = args.iter();
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--n" => parsed.n = parse_value(it.next(), "--n")?,
                "--seed" => parsed.seed = parse_value(it.next(), "--seed")?,
                "--require-cuda" => parsed.require_cuda = true,
                "--backend" => {
                    parsed.backend = match it.next().map(String::as_str) {
                        Some("nvcc") => Backend::Nvcc,
                        Some("nvrtc") => Backend::Nvrtc,
                        _ => return Err("--backend needs `nvcc` or `nvrtc`".into()),
                    }
                }
                other => return Err(format!("unknown argument {other:?}")),
            }
        }
        Ok(parsed)
    }

    fn run(&self) -> ExitCode {
        let a = 1.5f32;
        let x = pseudo_random(self.n, self.seed);
        let y = pseudo_random(self.n, self.seed.wrapping_add(1));
        let expected = saxpy_cpu(a, &x, &y);

        let mut fields = vec![
            ("backend", json_str(self.backend.name())),
            ("n", self.n.to_string()),
            ("seed", self.seed.to_string()),
            ("build", info_json()),
        ];
        let (device, gpu) = match self.backend {
            Backend::Nvcc => {
                let device = device_info();
                let gpu = device.clone().and_then(|_| saxpy(a, &x, &y));
                (device, gpu)
            }
            Backend::Nvrtc => match nvrtc::saxpy(a, &x, &y) {
                Ok(r) => {
                    fields.push(("nvrtc_version", json_str(&r.nvrtc_version)));
                    fields.push(("compile_target", json_str(&r.target)));
                    fields.push(("compile_ms", format!("{:.2}", r.compile_ms)));
                    (Ok(r.device), Ok(r.run))
                }
                Err(e) => (Err(e.clone()), Err(e)),
            },
        };

        let code = match (&device, &gpu) {
            (Ok(dev), Ok(run)) => {
                let cmp = compare(&expected, &run.output);
                fields.push(("device", device_json(dev)));
                fields.push(("kernel_ms", format!("{:.4}", run.kernel_ms)));
                fields.push(("max_abs_err", format!("{:e}", cmp.max_abs_err)));
                fields.push(("mismatches", cmp.mismatches.to_string()));
                fields.push(("first_mismatch", option_json(cmp.first_mismatch)));
                let pass = cmp.mismatches == 0;
                fields.push(("status", json_str(if pass { "pass" } else { "mismatch" })));
                if pass { 0 } else { 1 }
            }
            (Err(CudaError::NotBuilt), _) if !self.require_cuda => {
                fields.push(("status", json_str("cpu_only")));
                fields.push(("error", json_str(&CudaError::NotBuilt.to_string())));
                0
            }
            (Err(e), _) | (Ok(_), Err(e)) => {
                fields.push(("status", json_str("cuda_error")));
                fields.push(("error", json_str(&e.to_string())));
                3
            }
        };
        fields.push((
            "checksum_cpu",
            format!("{:e}", expected.iter().map(|&v| v as f64).sum::<f64>()),
        ));
        println!("{}", json_object(&fields));
        ExitCode::from(code)
    }
}

fn parse_value<T: std::str::FromStr>(value: Option<&String>, flag: &str) -> Result<T, String> {
    value
        .ok_or_else(|| format!("{flag} needs a value"))?
        .parse()
        .map_err(|_| format!("{flag} needs a non-negative integer"))
}

/// Deterministic inputs in [-1, 1) from a 64-bit LCG (no RNG dependency).
fn pseudo_random(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

#[derive(Debug, PartialEq)]
struct Comparison {
    max_abs_err: f32,
    mismatches: usize,
    first_mismatch: Option<usize>,
}

/// Exact comparison: CPU and GPU both use a single fused multiply-add per element.
fn compare(expected: &[f32], actual: &[f32]) -> Comparison {
    let mut cmp = Comparison {
        max_abs_err: 0.0,
        mismatches: 0,
        first_mismatch: None,
    };
    if expected.len() != actual.len() {
        cmp.mismatches = expected.len().max(actual.len());
        cmp.first_mismatch = Some(expected.len().min(actual.len()));
        cmp.max_abs_err = f32::INFINITY;
        return cmp;
    }
    for (i, (&e, &a)) in expected.iter().zip(actual).enumerate() {
        if e.to_bits() != a.to_bits() {
            cmp.mismatches += 1;
            cmp.first_mismatch.get_or_insert(i);
            let err = (e - a).abs();
            cmp.max_abs_err = if err.is_nan() {
                f32::INFINITY
            } else {
                cmp.max_abs_err.max(err)
            };
        }
    }
    cmp
}

fn device_json(d: &kestrel_cuda::DeviceInfo) -> String {
    json_object(&[
        ("name", json_str(&d.name)),
        ("device_count", d.device_count.to_string()),
        ("device", d.device.to_string()),
        (
            "compute_capability",
            json_str(&format!(
                "{}.{}",
                d.compute_capability.0, d.compute_capability.1
            )),
        ),
        ("multiprocessors", d.multiprocessors.to_string()),
        ("total_global_mem", d.total_global_mem.to_string()),
        ("driver_api_version", d.driver_version.to_string()),
        ("runtime_version", d.runtime_version.to_string()),
    ])
}

fn option_json(v: Option<usize>) -> String {
    v.map_or_else(|| "null".to_string(), |i| i.to_string())
}

fn json_object(fields: &[(&str, String)]) -> String {
    let body: Vec<String> = fields
        .iter()
        .map(|(k, v)| format!("{}:{v}", json_str(k)))
        .collect();
    format!("{{{}}}", body.join(","))
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parses_smoke_args() {
        let parsed = SmokeArgs::parse(&args(&["--n", "16", "--require-cuda"])).unwrap();
        assert_eq!(parsed.n, 16);
        assert!(parsed.require_cuda);
        assert_eq!(parsed.backend, Backend::Nvcc);
        let parsed = SmokeArgs::parse(&args(&["--backend", "nvrtc"])).unwrap();
        assert_eq!(parsed.backend, Backend::Nvrtc);
        assert!(SmokeArgs::parse(&args(&["--backend", "cpu"])).is_err());
        assert!(SmokeArgs::parse(&args(&["--n"])).is_err());
        assert!(SmokeArgs::parse(&args(&["--bogus"])).is_err());
    }

    #[test]
    fn inputs_are_deterministic_and_bounded() {
        let a = pseudo_random(1000, 7);
        assert_eq!(a, pseudo_random(1000, 7));
        assert_ne!(a, pseudo_random(1000, 8));
        assert!(a.iter().all(|v| (-1.0..1.0).contains(v)));
    }

    #[test]
    fn compare_counts_mismatches() {
        let cmp = compare(&[1.0, 2.0, 3.0], &[1.0, 2.5, 3.0]);
        assert_eq!(cmp.mismatches, 1);
        assert_eq!(cmp.first_mismatch, Some(1));
        assert_eq!(cmp.max_abs_err, 0.5);
        assert_eq!(compare(&[1.0], &[1.0]).mismatches, 0);
    }

    #[test]
    fn json_escapes() {
        assert_eq!(json_str("a\"b\\c\n"), "\"a\\\"b\\\\c\\u000a\"");
    }
}

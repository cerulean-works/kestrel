//! `kestrel`: command-line entry point of the Kestrel engine. Every command prints JSON
//! (one object per line) on stdout; progress goes to stderr.
//!
//! ```text
//! kestrel info                                   build facts
//! kestrel smoke [--backend nvcc|nvrtc] [--n N] [--seed S] [--require-cuda]
//! kestrel models                                 registered model keys
//! kestrel op list                                registered kernel ops
//! kestrel op compile [--target sm_90] [OP...]    NVRTC-compile kernels (no GPU needed)
//! kestrel op check [OP...]                       numerical checks vs CPU references
//! kestrel op bench OP [--dims K=V,..] [--dtype bf16|f32] [--warmup N] [--iters N]
//! kestrel init  --config FILE [--set k=v].. --out DIR
//! kestrel train --config FILE [--set k=v].. [--steps N] [--init DIR] [--out DIR]
//!               [--dump] [--fault skip-update:N|drop-row:N] [--profile A:B] [--quiet]
//! kestrel overhead [--n N] [--launches L] [--rounds R] [--margin-us M]
//! kestrel data synth --vocab V --rows R --seq S [--seed X] --out DIR
//! ```
//!
//! Exit status: 0 ok, 1 check failed / mismatch, 2 usage, 3 CUDA or runtime error.

mod smoke;

use std::path::PathBuf;
use std::process::ExitCode;

use kestrel_cuda::registry::BenchArgs;
use kestrel_cuda::{DType, Gpu, kernels, nvrtc, overhead};
use kestrel_engine::config::RunConfig;
use kestrel_engine::train::{Fault, TrainOptions, train};
use kestrel_engine::{BuildContext, Value, checkpoint, data, obj};

const USAGE: &str = "usage: kestrel info | smoke | models | op list|compile|check|bench | init | train | overhead | data synth  (see `kestrel --help`)";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rest = args.get(1..).unwrap_or(&[]);
    let r = match args.first().map(String::as_str) {
        Some("info") => {
            println!("{}", smoke::info_json());
            Ok(ExitCode::SUCCESS)
        }
        Some("smoke") => match smoke::SmokeArgs::parse(rest) {
            Ok(s) => Ok(s.run()),
            Err(m) => return usage(&m),
        },
        Some("models") => models(),
        Some("op") => op(rest),
        Some("init") => init(rest),
        Some("train") => train_cmd(rest),
        Some("overhead") => overhead_cmd(rest),
        Some("data") => data_cmd(rest),
        Some("-h" | "--help") => {
            println!(
                "{}",
                include_str!("main.rs")
                    .lines()
                    .take_while(|l| l.starts_with("//!"))
                    .map(|l| l.trim_start_matches("//!").strip_prefix(' ').unwrap_or(""))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
            Ok(ExitCode::SUCCESS)
        }
        _ => return usage("expected a command"),
    };
    match r {
        Ok(code) => code,
        Err(CliError::Usage(m)) => usage(&m),
        Err(CliError::Run(m)) => {
            eprintln!("kestrel: {m}");
            println!("{}", obj! {"status" => "error", "error" => m});
            ExitCode::from(3)
        }
    }
}

fn usage(m: &str) -> ExitCode {
    eprintln!("kestrel: {m}\n{USAGE}");
    ExitCode::from(2)
}

enum CliError {
    Usage(String),
    Run(String),
}

impl<E: std::fmt::Display> From<E> for CliError {
    fn from(e: E) -> Self {
        CliError::Run(e.to_string())
    }
}

type CliResult = Result<ExitCode, CliError>;

/// `--flag value` / `--switch` / positional parser.
struct Flags {
    pairs: Vec<(String, Option<String>)>,
    positional: Vec<String>,
}

impl Flags {
    fn parse(args: &[String], switches: &[&str], valued: &[&str]) -> Result<Flags, CliError> {
        let mut pairs = Vec::new();
        let mut positional = Vec::new();
        let mut it = args.iter();
        while let Some(a) = it.next() {
            if switches.contains(&a.as_str()) {
                pairs.push((a.clone(), None));
            } else if valued.contains(&a.as_str()) {
                let v = it
                    .next()
                    .ok_or_else(|| CliError::Usage(format!("{a} needs a value")))?;
                pairs.push((a.clone(), Some(v.clone())));
            } else if a.starts_with("--") {
                return Err(CliError::Usage(format!("unknown flag {a}")));
            } else {
                positional.push(a.clone());
            }
        }
        Ok(Flags { pairs, positional })
    }
    fn get(&self, k: &str) -> Option<&str> {
        self.pairs
            .iter()
            .rev()
            .find(|(f, _)| f == k)
            .and_then(|(_, v)| v.as_deref())
    }
    fn all(&self, k: &str) -> Vec<String> {
        self.pairs
            .iter()
            .filter(|(f, _)| f == k)
            .filter_map(|(_, v)| v.clone())
            .collect()
    }
    fn has(&self, k: &str) -> bool {
        self.pairs.iter().any(|(f, _)| f == k)
    }
    fn num<T: std::str::FromStr>(&self, k: &str, default: T) -> Result<T, CliError> {
        match self.get(k) {
            None => Ok(default),
            Some(v) => v
                .parse()
                .map_err(|_| CliError::Usage(format!("{k}: bad number {v:?}"))),
        }
    }
    fn req(&self, k: &str) -> Result<&str, CliError> {
        self.get(k)
            .ok_or_else(|| CliError::Usage(format!("{k} is required")))
    }
}

fn models() -> CliResult {
    for m in kestrel_models::MODELS {
        println!("{}", obj! {"key" => m.key, "summary" => m.summary});
    }
    Ok(ExitCode::SUCCESS)
}

fn selected_ops(
    names: &[String],
) -> Result<Vec<&'static kestrel_cuda::registry::OpEntry>, CliError> {
    if names.is_empty() {
        return Ok(kernels::OPS.to_vec());
    }
    names
        .iter()
        .map(|n| {
            kestrel_cuda::registry::find(n)
                .ok_or_else(|| CliError::Usage(format!("unknown op {n:?} (see `kestrel op list`)")))
        })
        .collect()
}

fn op(args: &[String]) -> CliResult {
    let sub = args.first().map(String::as_str).unwrap_or("");
    let rest = args.get(1..).unwrap_or(&[]);
    match sub {
        "list" => {
            for e in kernels::OPS {
                let modules: Vec<String> = e.modules.iter().map(|m| m.path()).collect();
                println!(
                    "{}",
                    obj! {"op" => e.name, "summary" => e.summary, "modules" => modules, "check" => e.check.is_some(), "bench" => e.bench.is_some()}
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        "compile" => {
            let f = Flags::parse(rest, &[], &["--target"])?;
            let target = f.get("--target").unwrap_or("sm_90");
            let mut failed = 0;
            let mut seen = std::collections::BTreeSet::new();
            for e in selected_ops(&f.positional)? {
                for m in e.modules {
                    if !seen.insert(m.path()) {
                        continue;
                    }
                    let t0 = std::time::Instant::now();
                    let target = kestrel_cuda::gpu::module_target(m.source, target);
                    let target = target.as_str();
                    let r = nvrtc::compile(m.source, &m.path(), kernels::HEADERS, target, &[]);
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    match r {
                        Ok(cubin) => println!(
                            "{}",
                            obj! {"module" => m.path(), "target" => target, "status" => "ok", "cubin_bytes" => cubin.len(), "ms" => ms}
                        ),
                        Err(e) => {
                            failed += 1;
                            println!(
                                "{}",
                                obj! {"module" => m.path(), "target" => target, "status" => "error", "error" => e.to_string()}
                            );
                        }
                    }
                }
            }
            Ok(if failed == 0 {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            })
        }
        "check" => {
            let f = Flags::parse(rest, &[], &[])?;
            let gpu = Gpu::open(0)?;
            let mut failed = 0;
            for e in selected_ops(&f.positional)? {
                let Some(check) = e.check else { continue };
                let t0 = std::time::Instant::now();
                match check(&gpu) {
                    Ok(reports) => {
                        for r in reports {
                            failed += usize::from(!r.passed);
                            let errs: Vec<Value> = r
                                .errors
                                .iter()
                                .map(|(w, a, rel, tol)| obj! {"what" => w.as_str(), "max_abs" => *a, "max_rel" => *rel, "atol" => *tol})
                                .collect();
                            println!(
                                "{}",
                                obj! {"op" => e.name, "case" => r.name, "passed" => r.passed, "errors" => Value::List(errs), "note" => r.note, "ms" => t0.elapsed().as_secs_f64() * 1e3}
                            );
                        }
                    }
                    Err(err) => {
                        failed += 1;
                        println!(
                            "{}",
                            obj! {"op" => e.name, "passed" => false, "error" => err.to_string()}
                        );
                    }
                }
            }
            eprintln!("kestrel op check: {failed} failing case(s)");
            Ok(if failed == 0 {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            })
        }
        "bench" => {
            let f = Flags::parse(rest, &[], &["--dims", "--dtype", "--warmup", "--iters"])?;
            let name = f
                .positional
                .first()
                .ok_or_else(|| CliError::Usage("op bench needs an op name".into()))?;
            let e = kestrel_cuda::registry::find(name)
                .ok_or_else(|| CliError::Usage(format!("unknown op {name}")))?;
            let bench = e
                .bench
                .ok_or_else(|| CliError::Usage(format!("{name} has no benchmark")))?;
            let dims = f
                .get("--dims")
                .unwrap_or("")
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|kv| {
                    let (k, v) = kv
                        .split_once('=')
                        .ok_or_else(|| CliError::Usage(format!("--dims: {kv:?}")))?;
                    Ok((
                        k.to_string(),
                        v.parse::<usize>()
                            .map_err(|_| CliError::Usage(format!("--dims: {kv:?}")))?,
                    ))
                })
                .collect::<Result<Vec<_>, CliError>>()?;
            let dtype = DType::parse(f.get("--dtype").unwrap_or("bf16"))
                .ok_or_else(|| CliError::Usage("--dtype".into()))?;
            let ba = BenchArgs {
                dims,
                dtype,
                warmup: f.num("--warmup", 5)?,
                iters: f.num("--iters", 20)?,
            };
            let gpu = Gpu::open(0)?;
            for r in bench(&gpu, &ba)? {
                let st = kestrel_engine::mfu::stats(&r.samples_ms);
                let s = st.median / 1e3;
                println!(
                    "{}",
                    obj! {
                        "op" => e.name, "bench" => r.name, "shape" => r.shape, "ms" => st.to_value(),
                        "tflops" => if r.flops > 0.0 { Value::from(r.flops / s / 1e12) } else { Value::Null },
                        "gbps" => if r.bytes > 0.0 { Value::from(r.bytes / s / 1e9) } else { Value::Null },
                        "device" => gpu.info().name.as_str(),
                    }
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        _ => Err(CliError::Usage("op list|compile|check|bench".into())),
    }
}

fn load_config(f: &Flags) -> Result<RunConfig, CliError> {
    let path = PathBuf::from(f.req("--config")?);
    Ok(RunConfig::load(&path, &f.all("--set"))?)
}

fn build_model(gpu: &Gpu, cfg: &RunConfig) -> Result<Box<dyn kestrel_engine::Model>, CliError> {
    let ctx = BuildContext {
        compute: cfg.train.precision,
        batch_size: cfg.train.batch_size,
        seq_len: cfg.train.seq_len,
    };
    Ok(kestrel_models::build(
        gpu,
        &cfg.model,
        &cfg.model_config,
        &ctx,
    )?)
}

fn init(args: &[String]) -> CliResult {
    let f = Flags::parse(args, &[], &["--config", "--set", "--out"])?;
    let cfg = load_config(&f)?;
    let out = PathBuf::from(f.req("--out")?);
    let gpu = Gpu::open(0)?;
    let model = build_model(&gpu, &cfg)?;
    model.params().initialize(&gpu, cfg.train.seed)?;
    checkpoint::save(
        &out,
        &model
            .params()
            .snapshot(&gpu, kestrel_engine::params::Which::Master)?,
    )?;
    let desc = model.describe();
    std::fs::write(out.join("model.json"), desc.to_json() + "\n")?;
    println!(
        "{}",
        obj! {"status" => "ok", "out" => out.display().to_string(), "params" => model.params().numel(), "model" => desc}
    );
    Ok(ExitCode::SUCCESS)
}

fn train_cmd(args: &[String]) -> CliResult {
    let f = Flags::parse(
        args,
        &["--dump", "--quiet"],
        &[
            "--config",
            "--set",
            "--steps",
            "--init",
            "--out",
            "--fault",
            "--profile",
        ],
    )?;
    let cfg = load_config(&f)?;
    let opts = TrainOptions {
        steps: f
            .get("--steps")
            .map(|s| s.parse())
            .transpose()
            .map_err(|_| CliError::Usage("--steps".into()))?,
        out: f.get("--out").map(PathBuf::from),
        dump: f.has("--dump"),
        fault: f.get("--fault").map(Fault::parse).transpose()?,
        profile: match f.get("--profile") {
            None => None,
            Some(p) => {
                let (a, b) = p
                    .split_once(':')
                    .ok_or_else(|| CliError::Usage("--profile A:B".into()))?;
                Some((
                    a.parse().map_err(|_| CliError::Usage("--profile".into()))?,
                    b.parse().map_err(|_| CliError::Usage("--profile".into()))?,
                ))
            }
        },
        verbose: !f.has("--quiet"),
    };
    let gpu = Gpu::open(0)?;
    let mut model = build_model(&gpu, &cfg)?;
    match f.get("--init") {
        Some(dir) => model
            .params()
            .load(&gpu, &checkpoint::load(std::path::Path::new(dir))?)?,
        None => model.params().initialize(&gpu, cfg.train.seed)?,
    }
    let mut source = data::open(&cfg.train, &cfg.data, model.vocab())?;
    let summary = train(&gpu, model.as_mut(), source.as_mut(), &cfg, &opts)?;
    let mut rec = summary.record;
    if let Value::Map(entries) = &mut rec {
        entries.retain(|(k, _)| k != "config" && k != "profile");
    }
    rec.set("status", "ok");
    println!("{}", rec.to_json());
    Ok(ExitCode::SUCCESS)
}

fn overhead_cmd(args: &[String]) -> CliResult {
    let f = Flags::parse(
        args,
        &[],
        &["--n", "--launches", "--rounds", "--margin-us", "--warmup"],
    )?;
    let gpu = Gpu::open(0)?;
    let sizes: Vec<usize> = match f.get("--n") {
        Some(v) => v
            .split(',')
            .map(|s| s.parse().map_err(|_| CliError::Usage("--n".into())))
            .collect::<Result<_, _>>()?,
        None => vec![4096, 8192 * 256, 8192 * 2048],
    };
    for n in sizes {
        let cfg = overhead::Config {
            n,
            launches_per_trial: f.num("--launches", 2000)?,
            rounds: f.num("--rounds", 30)?,
            warmup_trials: f.num("--warmup", 3)?,
            margin_us: f
                .get("--margin-us")
                .map(|v| v.parse())
                .transpose()
                .map_err(|_| CliError::Usage("--margin-us".into()))?,
        };
        let r = overhead::run(&gpu, &cfg)?;
        let iv = |i: &overhead::Interval| obj! {"mean" => i.mean, "sd" => i.sd, "ci95" => vec![i.lo, i.hi], "n" => i.n};
        let c = r.framework_counters;
        println!(
            "{}",
            obj! {
                "kind" => "overhead", "kernel" => "elementwise/residual_add residual_add_f32", "n" => r.n,
                "launches_per_trial" => r.launches_per_trial, "rounds" => r.rounds,
                "same_function" => r.same_function, "outputs_equal" => r.outputs_equal,
                "framework_call" => obj! {"launches" => c.launches, "device_allocs" => c.device_allocs, "syncs" => c.syncs, "memsets" => c.memsets, "h2d" => c.h2d, "d2h" => c.d2h},
                "direct_us_per_launch" => iv(&r.direct_us), "framework_us_per_launch" => iv(&r.framework_us),
                "aa_diff_us" => iv(&r.aa_diff_us), "margin_us" => r.margin_us, "margin_source" => r.margin_source,
                "ab_diff_us" => iv(&r.ab_diff_us), "verdict" => r.verdict,
                "host_path_ns" => obj! {"direct" => iv(&r.host_direct_ns), "framework" => iv(&r.host_framework_ns), "diff" => iv(&r.host_diff_ns)},
                "host_ns" => kestrel_engine::Value::Map(r.host_ns.iter().map(|(k, v)| (k.to_string(), kestrel_engine::Value::from(*v))).collect()),
                "device" => gpu.info().name.as_str(), "commit" => kestrel_engine::record::commit(),
            }
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn data_cmd(args: &[String]) -> CliResult {
    if args.first().map(String::as_str) != Some("synth") {
        return Err(CliError::Usage(
            "data synth --vocab V --rows R --seq S [--seed X] [--eos E --mean-doc L] --out DIR"
                .into(),
        ));
    }
    let f = Flags::parse(
        &args[1..],
        &[],
        &[
            "--vocab",
            "--rows",
            "--seq",
            "--seed",
            "--out",
            "--eos",
            "--mean-doc",
        ],
    )?;
    let (vocab, rows, seq): (usize, usize, usize) = (
        f.num("--vocab", 0)?,
        f.num("--rows", 0)?,
        f.num("--seq", 0)?,
    );
    if vocab == 0 || rows == 0 || seq == 0 {
        return Err(CliError::Usage(
            "--vocab, --rows and --seq are required".into(),
        ));
    }
    let seed: u64 = f.num("--seed", 1234)?;
    let out = PathBuf::from(f.req("--out")?);
    let eos: Option<i32> = f
        .get("--eos")
        .map(|v| v.parse())
        .transpose()
        .map_err(|_| CliError::Usage("--eos takes an integer".into()))?;
    let mean_doc: usize = f.num("--mean-doc", 512)?;
    let toks = data::synth_docs(vocab, rows, seq, seed, eos, mean_doc);
    data::write_token_dir(
        &out,
        &toks,
        rows,
        seq,
        vocab,
        &match eos {
            Some(e) => format!("kestrel synth markov8 seed={seed} eos={e} mean_doc={mean_doc}"),
            None => format!("kestrel synth markov8 seed={seed}"),
        },
    )?;
    println!(
        "{}",
        obj! {"status" => "ok", "out" => out.display().to_string(), "rows" => rows, "seq_len" => seq, "vocab" => vocab, "seed" => seed}
    );
    Ok(ExitCode::SUCCESS)
}

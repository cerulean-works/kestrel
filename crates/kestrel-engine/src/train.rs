//! The shared training step and loop: `train.grad_accum` batches → forward/backward
//! (gradients accumulate) → grad norm and clip → AdamW → records, once per update.
//! Models never see the optimizer, the schedule or the records.

use std::path::PathBuf;
use std::time::Instant;

use kestrel_cuda::ops::optim::adamw::{self, Hyper, ParamRef, ParamSet};
use kestrel_cuda::{DType, Gpu, Tensor};

use crate::checkpoint;
use crate::config::RunConfig;
use crate::data::{BatchSource, DeviceBatch, HostBatch};
use crate::error::{Error, Result};
use crate::mfu::{self, Stats};
use crate::model::Model;
use crate::obj;
use crate::params::Which;
use crate::record::{self, RunDir};
use crate::value::Value;

/// Deliberate faults for negative controls: the parity check must catch them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// Compute everything at update `n` but do not apply the update.
    SkipUpdate(usize),
    /// At update `n`, drop the loss of row 0 of its first microbatch (still dividing by
    /// the full count).
    DropRow(usize),
}

impl Fault {
    pub fn parse(s: &str) -> Result<Fault> {
        let (kind, n) = s
            .split_once(':')
            .ok_or_else(|| Error::Config(format!("fault {s:?}: expected kind:step")))?;
        let n: usize = n
            .parse()
            .map_err(|_| Error::Config(format!("fault {s:?}: bad step")))?;
        match kind {
            "skip-update" => Ok(Fault::SkipUpdate(n)),
            "drop-row" => Ok(Fault::DropRow(n)),
            _ => Err(Error::Config(format!(
                "fault {s:?}: kinds are skip-update, drop-row"
            ))),
        }
    }
    pub fn describe(&self) -> String {
        match self {
            Fault::SkipUpdate(n) => format!("skip-update:{n}"),
            Fault::DropRow(n) => format!("drop-row:{n}"),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct TrainOptions {
    /// Updates to run (defaults to `train.steps`).
    pub steps: Option<usize>,
    pub out: Option<PathBuf>,
    /// Write W0, step-1 gradients, final weights and optimizer state for parity.
    pub dump: bool,
    pub fault: Option<Fault>,
    /// Per-kernel timing of updates `a..=b`.
    pub profile: Option<(usize, usize)>,
    /// Print one line per logged step to stderr.
    pub verbose: bool,
}

pub struct StepRecord {
    pub step: usize,
    pub loss: f32,
    pub grad_norm: f32,
    pub lr: f64,
    pub ms: f64,
    pub issue_ms: f64,
}

pub struct Summary {
    pub steps: Vec<StepRecord>,
    pub timing: Stats,
    pub tokens_per_s: f64,
    /// Model FLOPs of one update (summed over its microbatches).
    pub flops_per_step: f64,
    pub mfu: Option<f64>,
    pub peak_bytes: usize,
    pub record: Value,
}

/// Runs `opts.steps` updates of `model` on `data`. The model's parameters must already
/// be initialised (or loaded).
pub fn train(
    gpu: &Gpu,
    model: &mut dyn Model,
    data: &mut dyn BatchSource,
    cfg: &RunConfig,
    opts: &TrainOptions,
) -> Result<Summary> {
    let tc = &cfg.train;
    let steps = opts.steps.unwrap_or(tc.steps);
    if steps > tc.total_steps {
        return Err(Error::Config(format!(
            "{steps} steps > train.total_steps {}",
            tc.total_steps
        )));
    }
    let mut run = match &opts.out {
        Some(p) => Some(RunDir::create(p)?),
        None => None,
    };
    model.params_mut().pack_grads(gpu)?;
    let set = {
        let ps = model.params();
        let refs: Vec<ParamRef<'_>> = ps
            .params
            .iter()
            .map(|p| ParamRef {
                p: &p.master,
                g: &p.grad,
                m: &p.m,
                v: &p.v,
                low_precision: p.low.as_ref(),
                decay: p.decay,
            })
            .collect();
        ParamSet::new(gpu, &refs)?
    };
    if opts.dump
        && let Some(r) = &run
    {
        checkpoint::save(
            &r.sub("dump/w0"),
            &model.params().snapshot(gpu, Which::Master)?,
        )?;
    }

    let mut dev = DeviceBatch::new(gpu, tc.batch_size, tc.seq_len, model.vocab())?;
    let accum = tc.grad_accum;
    // Loss of each microbatch of an update (already scaled by 1 / update targets).
    let losses = gpu.zeros(&[accum], DType::F32)?;
    let peak = mfu::peak_flops(&gpu.info().name);
    let mut records = Vec::with_capacity(steps);
    let mut flops_per_step = 0.0;
    gpu.sync()?;
    gpu.reset_peak();
    let wall0 = Instant::now();

    for step in 1..=steps {
        let profiling = opts.profile.is_some_and(|(a, b)| (a..=b).contains(&step));
        gpu.set_profiling(profiling);
        let c0 = gpu.counters();
        let t0 = Instant::now();

        // One update = `accum` microbatches. The loss scale is 1 / (targets over the whole
        // update), as HF Trainer's `num_items_in_batch`, so the accumulated gradient is
        // that of the token-mean loss over the update.
        let mut hbs: Vec<HostBatch> = (0..accum)
            .map(|_| data.next_batch())
            .collect::<Result<_>>()?;
        let n_targets: usize = hbs.iter().map(|h| h.n_targets).sum();
        let scale = 1.0 / n_targets.max(1) as f32;
        if opts.fault == Some(Fault::DropRow(step)) {
            let s = hbs[0].s;
            for t in &mut hbs[0].targets[..s] {
                *t = -1;
            }
        }
        flops_per_step = 0.0;
        for (k, hb) in hbs.iter().enumerate() {
            // Stream-ordered: the upload waits for the previous microbatch's kernels.
            dev.upload(gpu, hb)?;
            flops_per_step += model.flops(hb.b, hb.s, &hb.doc_lengths).step();
            if k == 0 {
                model.params().zero_grads(gpu)?;
            }
            model.forward_backward(gpu, &dev, scale, &losses.narrow0(k, 1))?;
        }
        if step == 1
            && opts.dump
            && let Some(r) = &run
        {
            checkpoint::save(
                &r.sub("dump/grad1"),
                &model.params().snapshot(gpu, Which::Grad)?,
            )?;
        }
        adamw::grad_norm(gpu, &set, tc.grad_clip as f32)?;
        let lr = tc.schedule.lr(tc.lr, step, tc.warmup_steps, tc.total_steps);
        adamw::step(
            gpu,
            &set,
            &Hyper {
                lr,
                beta1: tc.beta1,
                beta2: tc.beta2,
                eps: tc.eps,
                weight_decay: tc.weight_decay,
                step: step as u64,
                clip: tc.grad_clip > 0.0,
                skip: opts.fault == Some(Fault::SkipUpdate(step)),
            },
        )?;
        // Host time to issue the whole step (batch, forward, backward, optimizer). When
        // it is well below the step time, launch and framework overhead is hidden
        // behind GPU execution.
        let issue_ms = t0.elapsed().as_secs_f64() * 1e3;
        // Update loss = sum of the scaled microbatch losses, summed in order in F32 as HF
        // Trainer accumulates `tr_loss` (one microbatch: exactly its loss).
        let l = {
            let v = gpu.to_vec_f32(&losses)?;
            v[1..].iter().fold(v[0], |a, &x| a + x)
        };
        let norm = gpu.to_vec_f32(&set.norm)?[0];
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let dc = gpu.counters().delta(&c0);
        if profiling {
            gpu.profile_collect()?;
        }
        if !l.is_finite() || !norm.is_finite() {
            return Err(Error::Numerics(format!(
                "step {step}: loss {l}, grad norm {norm}"
            )));
        }
        let tokens: usize = hbs.iter().map(|h| h.b * h.s).sum();
        let mfu_step = peak.map(|p| mfu::mfu_percent(flops_per_step, ms / 1e3, 1, p));
        if let Some(r) = &mut run {
            r.step(&obj! {
                "step" => step, "loss" => l, "grad_norm" => norm, "lr" => lr, "ms" => ms, "issue_ms" => issue_ms,
                "tokens" => tokens, "tokens_per_s" => tokens as f64 / (ms / 1e3), "mfu" => mfu_step,
                "launches" => dc.launches, "gemms" => dc.gemms, "allocs" => dc.device_allocs,
                "syncs" => dc.syncs, "h2d" => dc.h2d, "d2h" => dc.d2h, "compiles" => dc.compiles,
                "batch" => hbs[0].index, "targets" => n_targets,
            })?;
        }
        if opts.verbose && (step % tc.log_every == 0 || step == 1 || step == steps) {
            eprintln!(
                "step {step:>5} loss {l:.5} gnorm {norm:.4} lr {lr:.3e} {ms:8.2} ms{}",
                mfu_step.map_or(String::new(), |m| format!(" mfu {m:.2}%"))
            );
        }
        records.push(StepRecord {
            step,
            loss: l,
            grad_norm: norm,
            lr,
            ms,
            issue_ms,
        });
    }
    gpu.set_profiling(false);
    let wall = wall0.elapsed().as_secs_f64();

    let skip = tc.timing_warmup.min(records.len().saturating_sub(1));
    let timed: Vec<f64> = records[skip..].iter().map(|r| r.ms).collect();
    let timing = mfu::stats(&timed);
    let issue = mfu::stats(
        &records[skip..]
            .iter()
            .map(|r| r.issue_ms)
            .collect::<Vec<_>>(),
    );
    let tokens = tc.batch_size * tc.seq_len * accum;
    let tokens_per_s = tokens as f64 / (timing.median / 1e3);
    let mfu_v = peak.map(|p| mfu::mfu_percent(flops_per_step, timing.median / 1e3, 1, p));
    let mem = gpu.mem_stats();

    if opts.dump
        && let Some(r) = &run
    {
        let ps = model.params();
        checkpoint::save(&r.sub("dump/w_final"), &ps.snapshot(gpu, Which::Master)?)?;
        checkpoint::save(&r.sub("dump/adam_m"), &ps.snapshot(gpu, Which::M)?)?;
        checkpoint::save(&r.sub("dump/adam_v"), &ps.snapshot(gpu, Which::V)?)?;
    }
    let profile: Vec<Value> = {
        let mut p = gpu.profile_take();
        p.sort_by(|a, b| b.2.total_cmp(&a.2));
        p.into_iter()
            .map(|(k, n, ms)| obj! {"kernel" => k, "launches" => n, "ms" => ms})
            .collect()
    };
    let info = gpu.info();
    let (_, started) = record::now();
    let record = obj! {
        "kind" => "train",
        "model" => cfg.model.as_str(),
        "experiment" => cfg.experiment.as_str(),
        "commit" => record::commit(),
        "finished_utc" => started,
        "config" => cfg.raw.clone(),
        "config_path" => cfg.source.as_ref().map(|p| p.display().to_string()),
        "model_describe" => model.describe(),
        "data" => data.describe(),
        "device" => obj! {"name" => info.name.as_str(), "sm" => format!("{}.{}", info.compute_capability.0, info.compute_capability.1), "target" => gpu.target(), "peak_bf16_tflops" => peak.map(|p| p / 1e12)},
        "kernel_backend" => kestrel_cuda::kernel_backend(),
        "params" => model.params().numel(),
        "steps" => steps,
        "fault" => opts.fault.map(|f| f.describe()),
        "grad_accum" => accum,
        "tokens_per_step" => tokens,
        "flops_per_step" => flops_per_step,
        "timing_ms" => timing.to_value(),
        "host_issue_ms" => issue.to_value(),
        "timing_warmup_steps" => skip,
        "tokens_per_s" => tokens_per_s,
        "mfu_percent" => mfu_v,
        "peak_allocated_gib" => mem.peak_allocated as f64, "peak_reserved_gib" => mem.peak_reserved as f64 / (1u64 << 30) as f64, "allocated_after_gib" => mem.allocated as f64 / (1u64 << 30) as f64,
        "wall_s" => wall,
        "compile_ms" => gpu.compile_ms(),
        "final_loss" => records.last().map(|r| r.loss),
        "profile" => Value::List(profile),
    };
    if let Some(r) = &run {
        r.write("run.json", &record)?;
    }
    Ok(Summary {
        steps: records,
        timing,
        tokens_per_s,
        flops_per_step,
        mfu: mfu_v,
        peak_bytes: mem.peak_reserved,
        record,
    })
}

/// Convenience used by tests and the CLI: the loss of a single batch without updating.
pub fn loss_only(gpu: &Gpu, model: &mut dyn Model, batch: &HostBatch) -> Result<f32> {
    let mut dev = DeviceBatch::new(gpu, batch.b, batch.s, model.vocab())?;
    dev.upload(gpu, batch)?;
    let loss: Tensor = gpu.zeros(&[1], DType::F32)?;
    model.params().zero_grads(gpu)?;
    model.forward_backward(gpu, &dev, 1.0 / batch.n_targets.max(1) as f32, &loss)?;
    Ok(gpu.to_vec_f32(&loss)?[0])
}

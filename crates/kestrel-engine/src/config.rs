//! Run configuration: one YAML file per run (`configs/{model}/{name}.yaml`) with
//!
//! ```yaml
//! extends: base.yaml        # optional, merged first (relative to this file)
//! model: tiny               # model key (crates/kestrel-models/src/{key}/)
//! experiment: 00-framework  # experiments/{experiment}/ receives the records
//! model_config: {...}       # free-form, read by the model only
//! train: {...}              # TrainConfig
//! data: {...}               # DataConfig
//! ```
//!
//! `--set train.lr=1.0e-3` style overrides apply last.

use std::path::{Path, PathBuf};

use kestrel_cuda::DType;
use kestrel_cuda::ops::loss::mtp_labels::Boundary;

use crate::error::{Error, Result};
use crate::schedule::Schedule;
use crate::value::{Value, parse_yaml};

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub precision: DType,
    pub seed: u64,
    pub batch_size: usize,
    pub seq_len: usize,
    /// Microbatches (of `batch_size` rows each) per optimizer update (HF
    /// `gradient_accumulation_steps`). The loss of every microbatch is scaled by
    /// 1 / (targets over the whole update); gradients accumulate across them.
    pub grad_accum: usize,
    /// Updates to run (the CLI may override).
    pub steps: usize,
    /// Updates the LR schedule is laid out for (>= steps; HF `max_steps`).
    pub total_steps: usize,
    pub warmup_steps: usize,
    pub schedule: Schedule,
    pub lr: f64,
    pub weight_decay: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    /// Max gradient norm (<= 0 disables clipping; the norm is still computed).
    pub grad_clip: f64,
    pub log_every: usize,
    /// Steps excluded from the timing summary (compilation, allocator warm-up).
    pub timing_warmup: usize,
}

#[derive(Clone, Debug)]
pub struct DataConfig {
    /// `synthetic` (generated in process) or `tokens` (a directory written by
    /// `kestrel data synth` or a tokenizer pipeline).
    pub kind: String,
    pub path: Option<PathBuf>,
    pub seed: u64,
    /// End-of-document token: with `doc_masking`, attention never crosses it.
    pub eos: Option<i32>,
    pub doc_masking: bool,
    /// Mean document length of synthetic data when `eos` is set.
    pub mean_doc: usize,
    /// Where next-token targets stop (`loss/mtp_labels`): `row` (default; an `eos` token
    /// predicts the next document's first token, as HF does) or `document` (no target
    /// crosses a document; needs `eos` and `doc_masking`).
    pub label_boundary: Boundary,
}

#[derive(Clone, Debug)]
pub struct RunConfig {
    pub model: String,
    pub experiment: String,
    pub model_config: Value,
    pub train: TrainConfig,
    pub data: DataConfig,
    /// The merged document, recorded with every run.
    pub raw: Value,
    pub source: Option<PathBuf>,
}

fn merge(base: &mut Value, over: Value) {
    match (base, over) {
        (Value::Map(b), Value::Map(o)) => {
            for (k, v) in o {
                if let Some(slot) = b.iter_mut().find(|(bk, _)| *bk == k) {
                    merge(&mut slot.1, v);
                } else {
                    b.push((k, v));
                }
            }
        }
        (b, o) => *b = o,
    }
}

/// Reads a config file, following `extends`.
pub fn load_value(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
    let mut v = parse_yaml(&text).map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
    if let Some(Value::Str(parent)) = v.get("extends").cloned() {
        let parent_path = path.parent().unwrap_or(Path::new(".")).join(parent);
        let mut base = load_value(&parent_path)?;
        if let Value::Map(entries) = &mut v {
            entries.retain(|(k, _)| k != "extends");
        }
        merge(&mut base, v);
        v = base;
    }
    Ok(v)
}

/// Applies `a.b.c=value` overrides (the value parsed as a YAML scalar).
pub fn apply_overrides(v: &mut Value, overrides: &[String]) -> Result<()> {
    for o in overrides {
        let (k, val) = o
            .split_once('=')
            .ok_or_else(|| Error::Config(format!("override {o:?}: expected key=value")))?;
        let parsed = parse_yaml(&format!("v: {val}")).map_err(Error::Config)?;
        let parsed = parsed.get("v").cloned().unwrap_or(Value::Null);
        v.set_path(k.trim(), parsed).map_err(Error::Config)?;
    }
    Ok(())
}

impl RunConfig {
    pub fn load(path: &Path, overrides: &[String]) -> Result<RunConfig> {
        let mut v = load_value(path)?;
        apply_overrides(&mut v, overrides)?;
        let mut rc = RunConfig::from_value(v)?;
        rc.source = Some(path.to_path_buf());
        Ok(rc)
    }

    pub fn from_value(v: Value) -> Result<RunConfig> {
        let model = v.str_or("model", "")?.to_string();
        if model.is_empty() {
            return Err(Error::Config("`model` (the model key) is required".into()));
        }
        let t = |k: &str| format!("train.{k}");
        let precision = match v.str_or("train.precision", "bf16")? {
            "bf16" => DType::BF16,
            "fp32" => DType::F32,
            other => {
                return Err(Error::Config(format!(
                    "train.precision: bf16 or fp32, got {other}"
                )));
            }
        };
        let steps = v.usize_or(&t("steps"), 50)?;
        let train = TrainConfig {
            precision,
            seed: v.usize_or(&t("seed"), 0)? as u64,
            batch_size: v.usize_req(&t("batch_size"))?,
            seq_len: v.usize_req(&t("seq_len"))?,
            grad_accum: v.usize_or(&t("grad_accum"), 1)?,
            steps,
            total_steps: v.usize_or(&t("total_steps"), steps)?,
            warmup_steps: v.usize_or(&t("warmup_steps"), 0)?,
            schedule: Schedule::parse(
                v.str_or(&t("schedule"), "cosine")?,
                v.f64_or(&t("min_lr_ratio"), 0.0)?,
            )?,
            lr: v.f64_or(&t("lr"), 3e-4)?,
            weight_decay: v.f64_or(&t("weight_decay"), 0.0)?,
            beta1: v.f64_or(&t("beta1"), 0.9)?,
            beta2: v.f64_or(&t("beta2"), 0.999)?,
            eps: v.f64_or(&t("eps"), 1e-8)?,
            grad_clip: v.f64_or(&t("grad_clip"), 1.0)?,
            log_every: v.usize_or(&t("log_every"), 1)?.max(1),
            timing_warmup: v.usize_or(&t("timing_warmup"), 5)?,
        };
        if train.grad_accum == 0 {
            return Err(Error::Config("train.grad_accum must be >= 1".into()));
        }
        if train.total_steps < train.steps {
            return Err(Error::Config(format!(
                "train.total_steps {} < train.steps {}",
                train.total_steps, train.steps
            )));
        }
        let data = DataConfig {
            kind: v.str_or("data.kind", "synthetic")?.to_string(),
            path: v
                .get("data.path")
                .and_then(Value::as_str)
                .map(PathBuf::from),
            seed: v.usize_or("data.seed", 1234)? as u64,
            eos: v.get("data.eos").and_then(Value::as_i64).map(|x| x as i32),
            doc_masking: v.bool_or("data.doc_masking", false)?,
            mean_doc: v.usize_or("data.mean_doc", 512)?,
            label_boundary: {
                let b = v.str_or("data.label_boundary", "row")?;
                Boundary::parse(b).ok_or_else(|| {
                    Error::Config(format!("data.label_boundary: row or document, got {b}"))
                })?
            },
        };
        if data.label_boundary == Boundary::Document && (data.eos.is_none() || !data.doc_masking) {
            return Err(Error::Config(
                "data.label_boundary: document needs data.eos and data.doc_masking".into(),
            ));
        }
        Ok(RunConfig {
            model,
            experiment: v.str_or("experiment", "scratch")?.to_string(),
            model_config: v.get("model_config").cloned().unwrap_or_else(Value::map),
            train,
            data,
            raw: v,
            source: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every config in the repository parses and validates.
    #[test]
    fn repository_configs_load() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs");
        let mut n = 0;
        for model in std::fs::read_dir(&root).unwrap() {
            for f in std::fs::read_dir(model.unwrap().path()).unwrap() {
                let p = f.unwrap().path();
                if p.extension().is_some_and(|e| e == "yaml") {
                    let c =
                        RunConfig::load(&p, &[]).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
                    assert!(!c.model.is_empty());
                    n += 1;
                }
            }
        }
        assert!(n >= 1);
    }

    #[test]
    fn extends_and_overrides() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/tiny/unfused.yaml");
        let c = RunConfig::load(&p, &["train.lr=2.0e-3".into(), "train.steps=7".into()]).unwrap();
        assert_eq!(
            c.model_config.get("fused_add_rmsnorm"),
            Some(&Value::Bool(false))
        );
        assert_eq!(
            c.model_config.get("hidden").and_then(Value::as_i64),
            Some(256)
        );
        assert_eq!(c.train.lr, 2e-3);
        assert_eq!(c.train.steps, 7);
        assert_eq!(c.train.total_steps, 1000);
    }

    #[test]
    fn grad_accum() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/tiny");
        assert_eq!(
            RunConfig::load(&root.join("base.yaml"), &[])
                .unwrap()
                .train
                .grad_accum,
            1
        );
        let c = RunConfig::load(&root.join("accum.yaml"), &[]).unwrap();
        assert_eq!((c.train.grad_accum, c.train.batch_size), (4, 1));
        assert!(RunConfig::load(&root.join("base.yaml"), &["train.grad_accum=0".into()]).is_err());
    }
}

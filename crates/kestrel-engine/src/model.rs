//! The model interface. A model owns its parameters and runs forward + backward for
//! one batch; the engine owns everything else (data, optimizer, schedule, timing,
//! records). A model lives in `crates/kestrel-models/src/{key}/mod.rs` and exports
//! `KEY`, `SUMMARY` and `build`; `kestrel-models/build.rs` registers it.

use kestrel_cuda::{DType, Gpu, Tensor};

use crate::data::DeviceBatch;
use crate::error::Result;
use crate::params::ParamStore;
use crate::value::Value;

/// What a model needs to know when it is built.
#[derive(Clone, Debug)]
pub struct BuildContext {
    /// GEMM operand dtype (BF16 with FP32 master weights, or F32).
    pub compute: DType,
    pub batch_size: usize,
    pub seq_len: usize,
}

/// Effective model FLOPs of one forward pass, split for reporting. MFU counts
/// `3 x total` per step (forward + backward), excluding recompute, padding and the
/// optimizer, as the project's MFU definition requires.
#[derive(Clone, Copy, Debug, Default)]
pub struct Flops {
    /// Dense matmuls (projections, MLP, LM head): `2 * tokens * params_in_matmuls`.
    pub dense: f64,
    /// Attention scores and values over the visible (causal, same-document) pairs.
    pub attention: f64,
}

impl Flops {
    pub fn forward(&self) -> f64 {
        self.dense + self.attention
    }
    pub fn step(&self) -> f64 {
        3.0 * self.forward()
    }
}

pub trait Model {
    /// Parameters, by Hugging Face state-dict name.
    fn params(&self) -> &ParamStore;
    fn params_mut(&mut self) -> &mut ParamStore;

    /// Runs forward and backward on `batch`: writes the loss (`sum of token losses *
    /// loss_scale`) into `loss` (F32 `[1]`) and accumulates parameter gradients
    /// (gradients are zeroed by the engine before each step).
    fn forward_backward(
        &mut self,
        gpu: &Gpu,
        batch: &DeviceBatch,
        loss_scale: f32,
        loss: &Tensor,
    ) -> Result<()>;

    /// Effective forward FLOPs for a batch of the given shape and documents.
    fn flops(&self, b: usize, s: usize, doc_lengths: &[usize]) -> Flops;

    /// Vocabulary size (for data checks).
    fn vocab(&self) -> usize;

    /// Architecture summary recorded with each run (and read by the HF reference).
    fn describe(&self) -> Value;
}

/// One registered model.
pub struct ModelEntry {
    pub key: &'static str,
    pub summary: &'static str,
    pub build: fn(&Gpu, &Value, &BuildContext) -> Result<Box<dyn Model>>,
}

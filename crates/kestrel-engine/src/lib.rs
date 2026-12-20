//! Kestrel's shared training engine.
//!
//! Every model trains through the same step ([`train::train`]): one batch is uploaded,
//! the model runs forward and backward, the gradient norm is taken and clipped on the
//! device, AdamW updates the FP32 masters (refreshing BF16 copies), and one JSON line
//! per update is recorded with loss, pre-clip gradient norm, learning rate, time, MFU
//! and runtime counters. Models (`kestrel-models`) only implement [`model::Model`].

pub mod checkpoint;
pub mod config;
pub mod data;
pub mod error;
pub mod mfu;
pub mod model;
pub mod params;
pub mod record;
pub mod rng;
pub mod schedule;
pub mod train;
pub mod value;

pub use config::{DataConfig, RunConfig, TrainConfig};
pub use error::{Error, Result};
pub use model::{BuildContext, Flops, Model, ModelEntry};
pub use params::{Init, P, ParamStore};
pub use value::Value;

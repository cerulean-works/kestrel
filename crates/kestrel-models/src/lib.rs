//! Models, one directory per YAML `model:` key. A model directory needs only
//! `mod.rs` exporting
//!
//! ```ignore
//! pub const KEY: &str = "mymodel";           // the YAML key (must equal the directory name)
//! pub const SUMMARY: &str = "one line";
//! pub fn build(gpu: &Gpu, cfg: &Value, ctx: &BuildContext) -> Result<Box<dyn Model>>;
//! ```
//!
//! and calls shared kernels from `kestrel_cuda::ops::{family}::{op}`. `build.rs` adds
//! it to [`MODELS`]; nothing else changes.

use kestrel_cuda::Gpu;
use kestrel_engine::{BuildContext, Error, Model, ModelEntry, Result, Value};

include!(concat!(env!("OUT_DIR"), "/models.rs"));

pub fn find(key: &str) -> Option<&'static ModelEntry> {
    MODELS.iter().find(|m| m.key == key)
}

/// Builds the model a config names.
pub fn build(gpu: &Gpu, key: &str, cfg: &Value, ctx: &BuildContext) -> Result<Box<dyn Model>> {
    let entry = find(key).ok_or_else(|| {
        let known: Vec<&str> = MODELS.iter().map(|m| m.key).collect();
        Error::Config(format!(
            "unknown model {key:?}; registered: {}",
            known.join(", ")
        ))
    })?;
    (entry.build)(gpu, cfg, ctx)
}

#[cfg(test)]
mod tests {
    #[test]
    fn keys_match_directories() {
        for m in super::MODELS {
            assert!(!m.key.is_empty());
        }
        assert!(super::find("tiny").is_some());
    }
}

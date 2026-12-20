//! Learning-rate schedules, written to match `transformers.get_scheduler` exactly
//! (`LambdaLR`; the rate of update `k` (1-based) is `lr * lambda(k - 1)`).

use crate::error::{Error, Result};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Schedule {
    Constant,
    /// `get_constant_schedule_with_warmup`.
    ConstantWithWarmup,
    /// `get_linear_schedule_with_warmup`.
    Linear,
    /// `get_cosine_schedule_with_warmup` (0.5 cycles); `min_ratio` > 0 gives
    /// `cosine_with_min_lr` (`min_lr_rate`).
    Cosine {
        min_ratio: f64,
    },
}

impl Schedule {
    pub fn parse(name: &str, min_ratio: f64) -> Result<Schedule> {
        Ok(match name {
            "constant" => Schedule::Constant,
            "constant_with_warmup" => Schedule::ConstantWithWarmup,
            "linear" => Schedule::Linear,
            "cosine" => Schedule::Cosine { min_ratio },
            other => return Err(Error::Config(format!("unknown schedule {other}"))),
        })
    }
    pub fn hf_name(&self) -> &'static str {
        match self {
            Schedule::Constant => "constant",
            Schedule::ConstantWithWarmup => "constant_with_warmup",
            Schedule::Linear => "linear",
            Schedule::Cosine { min_ratio } if *min_ratio > 0.0 => "cosine_with_min_lr",
            Schedule::Cosine { .. } => "cosine",
        }
    }

    /// The multiplier at scheduler step `step` (0-based).
    pub fn lambda(&self, step: usize, warmup: usize, total: usize) -> f64 {
        let s = step as f64;
        let w = warmup as f64;
        let t = total as f64;
        match self {
            Schedule::Constant => 1.0,
            Schedule::ConstantWithWarmup => {
                if step < warmup {
                    s / w.max(1.0)
                } else {
                    1.0
                }
            }
            Schedule::Linear => {
                if step < warmup {
                    s / w.max(1.0)
                } else {
                    ((t - s) / (t - w).max(1.0)).max(0.0)
                }
            }
            Schedule::Cosine { min_ratio } => {
                if step < warmup {
                    return s / w.max(1.0);
                }
                let progress = (s - w) / (t - w).max(1.0);
                let c = 0.5 * (1.0 + (std::f64::consts::PI * 0.5 * 2.0 * progress).cos());
                if *min_ratio > 0.0 {
                    (c * (1.0 - min_ratio) + min_ratio).max(0.0)
                } else {
                    c.max(0.0)
                }
            }
        }
    }

    /// Learning rate of update `update` (1-based).
    pub fn lr(&self, base: f64, update: usize, warmup: usize, total: usize) -> f64 {
        base * self.lambda(update - 1, warmup, total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_matches_hf_shape() {
        let s = Schedule::Cosine { min_ratio: 0.0 };
        assert_eq!(s.lr(1.0, 1, 10, 1000), 0.0); // HF's first update runs at lr 0 with warmup
        assert!((s.lr(1.0, 6, 10, 1000) - 0.5).abs() < 1e-12);
        assert!((s.lr(1.0, 11, 10, 1000) - 1.0).abs() < 1e-12);
        assert!(s.lr(1.0, 1001, 10, 1000).abs() < 1e-12);
        let mid = 10 + (1000 - 10) / 2;
        assert!((s.lr(1.0, mid + 1, 10, 1000) - 0.5).abs() < 1e-9);
    }
}

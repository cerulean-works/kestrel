//! Peak throughput for MFU and step statistics.
//!
//! MFU = 100 x effective model FLOPs per step / (step seconds x GPUs x peak dense BF16
//! FLOP/s). Peak is the vendor dense BF16 number (no sparsity), whatever the run's
//! precision, so FP32 runs are comparable on the same scale.

/// Dense BF16 tensor-core peak of a device, from its name. `KESTREL_PEAK_TFLOPS`
/// overrides (for parts not in the table).
pub fn peak_flops(device_name: &str) -> Option<f64> {
    if let Ok(v) = std::env::var("KESTREL_PEAK_TFLOPS")
        && let Ok(t) = v.parse::<f64>()
    {
        return Some(t * 1e12);
    }
    let n = device_name.to_ascii_uppercase();
    let table: &[(&str, f64)] = &[
        ("H200", 989.5),
        ("H100 PCIE", 756.0),
        ("H100", 989.5),
        ("H800", 989.5),
        ("GH200", 989.5),
        ("B200", 2250.0),
        ("B300", 2250.0),
        ("A100", 312.0),
        ("L40S", 362.05),
        ("RTX 4090", 165.2),
    ];
    table
        .iter()
        .find(|(k, _)| n.contains(k))
        .map(|(_, t)| t * 1e12)
}

pub fn mfu_percent(flops_per_step: f64, step_s: f64, gpus: usize, peak: f64) -> f64 {
    100.0 * flops_per_step / (step_s * gpus as f64 * peak)
}

/// Summary statistics of a sample (milliseconds).
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub n: usize,
    pub mean: f64,
    pub median: f64,
    pub min: f64,
    pub max: f64,
    pub stdev: f64,
    pub p10: f64,
    pub p90: f64,
}

pub fn stats(samples: &[f64]) -> Stats {
    if samples.is_empty() {
        return Stats::default();
    }
    let mut v = samples.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    let mean = v.iter().sum::<f64>() / n as f64;
    let var = if n > 1 {
        v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64
    } else {
        0.0
    };
    let q = |p: f64| {
        let pos = p * (n - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        v[lo] + (v[hi] - v[lo]) * (pos - lo as f64)
    };
    Stats {
        n,
        mean,
        median: q(0.5),
        min: v[0],
        max: v[n - 1],
        stdev: var.sqrt(),
        p10: q(0.1),
        p90: q(0.9),
    }
}

impl Stats {
    pub fn to_value(&self) -> crate::value::Value {
        crate::obj! {
            "n" => self.n, "mean" => self.mean, "median" => self.median, "min" => self.min,
            "max" => self.max, "stdev" => self.stdev, "p10" => self.p10, "p90" => self.p90,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peak_and_mfu() {
        assert_eq!(peak_flops("NVIDIA H200"), Some(989.5e12));
        assert!(peak_flops("NVIDIA H100 PCIe").unwrap() < 989e12);
        assert!((mfu_percent(989.5e12, 1.0, 1, 989.5e12) - 100.0).abs() < 1e-9);
        let s = stats(&[3.0, 1.0, 2.0, 4.0]);
        assert_eq!(s.median, 2.5);
        assert_eq!(s.min, 1.0);
    }
}

//! `elementwise/cast`: dtype conversion between F32 and BF16 (round to nearest even).
//!
//! In `x` `[n]`, out `y` `[n]` of the other dtype. No state.

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::ops::elementwise::residual_add::grid_for;
use crate::registry::{CheckReport, OpEntry, rand_vec};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "cast.cu",
    source: include_str!("cast.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "y = cast(x) between F32 and BF16 (RNE); same shape; no state",
    modules: &[&MODULE],
    check: Some(check),
    bench: None,
};

/// Writes `x` converted to `y`'s dtype. Same dtype: a device copy.
pub fn cast_into(gpu: &Gpu, x: &Tensor, y: &Tensor) -> Result<()> {
    assert_eq!(x.numel(), y.numel());
    let name = match (x.dtype(), y.dtype()) {
        (a, b) if a == b => return gpu.copy(y, x),
        (DType::F32, DType::BF16) => "cast_f32_bf16",
        (DType::BF16, DType::F32) => "cast_bf16_f32",
        (a, b) => panic!("cast {a} -> {b} unsupported"),
    };
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(
        &f,
        (grid_for(gpu, x.numel()), 1, 1),
        (256, 1, 1),
        0,
        &Args::new().ptr(x).ptr(y).i64(x.numel() as i64),
    )
}

pub fn cast(gpu: &Gpu, x: &Tensor, to: DType) -> Result<Tensor> {
    let y = gpu.empty(x.shape(), to)?;
    cast_into(gpu, x, &y)?;
    Ok(y)
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let n = 77_777;
    let mut x = rand_vec(n, 9, 100.0);
    x[0] = f32::INFINITY;
    x[1] = -0.0;
    x[2] = 1.0 + 1.0 / 256.0; // a tie: rounds to even
    let gx = gpu.upload_f32(&x, &[n])?;
    let gy = cast(gpu, &gx, DType::BF16)?;
    let back = cast(gpu, &gy, DType::F32)?;
    let want: Vec<f32> = x.iter().map(|&v| crate::gpu::round_bf16(v)).collect();
    let mut r = CheckReport::new("f32 -> bf16 -> f32");
    r.compare("y", &gpu.to_vec_f32(&back)?, &want, 0.0, 0.0);
    Ok(vec![r])
}

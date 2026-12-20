//! `embedding/lookup`: token embedding gather and its scatter-add gradient.
//!
//! In `ids` I32 `[T]`, `table` F32 `[V, D]`; out `[T, D]` F32 (the residual stream),
//! optionally scaled (Gemma multiplies by sqrt(D)). Backward accumulates into
//! `dtable` F32 `[V, D]` (zero it first). No saved state beyond `ids`.

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::registry::{CheckReport, OpEntry, rand_vec};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "lookup.cu",
    source: include_str!("lookup.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "out[t] = scale*table[ids[t]]; ids I32 [T], table F32 [V,D] -> F32 [T,D]; bwd scatter-adds into dtable",
    modules: &[&MODULE],
    check: Some(check),
    bench: None,
};

fn threads(d: usize) -> u32 {
    (d.div_ceil(32) * 32).clamp(32, 512) as u32
}

pub fn forward_into(gpu: &Gpu, ids: &Tensor, table: &Tensor, scale: f32, out: &Tensor) -> Result<()> {
    assert_eq!(ids.dtype(), DType::I32);
    assert_eq!(table.dtype(), DType::F32);
    let (v, d) = (table.dim(0), table.dim(1));
    assert_eq!(out.numel(), ids.numel() * d);
    let f = gpu.function(&MODULE, "embed_fwd")?;
    gpu.launch(
        &f,
        (ids.numel() as u32, 1, 1),
        (threads(d), 1, 1),
        0,
        &Args::new().ptr(ids).ptr(table).ptr(out).i32(d as i32).i32(v as i32).f32(scale),
    )
}

pub fn forward(gpu: &Gpu, ids: &Tensor, table: &Tensor, scale: f32) -> Result<Tensor> {
    let out = gpu.empty(&[ids.numel(), table.dim(1)], DType::F32)?;
    forward_into(gpu, ids, table, scale, &out)?;
    Ok(out)
}

/// `dtable[ids[t]] += scale * dout[t]`.
pub fn backward(gpu: &Gpu, ids: &Tensor, dout: &Tensor, scale: f32, dtable: &Tensor) -> Result<()> {
    let (v, d) = (dtable.dim(0), dtable.dim(1));
    assert_eq!(dout.dtype(), DType::F32);
    let f = gpu.function(&MODULE, "embed_bwd")?;
    gpu.launch(
        &f,
        (ids.numel() as u32, 1, 1),
        (threads(d), 1, 1),
        0,
        &Args::new().ptr(ids).ptr(dout).ptr(dtable).i32(d as i32).i32(v as i32).f32(scale),
    )
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let (v, d, t) = (50usize, 96usize, 300usize);
    let table = rand_vec(v * d, 1, 1.0);
    let ids: Vec<i32> = (0..t).map(|i| ((i * 7919) % (v + 3)) as i32 - 1).collect(); // includes -1 and >= V
    let dout = rand_vec(t * d, 2, 1.0);
    let gt = gpu.upload_f32(&table, &[v, d])?;
    let gi = gpu.upload_i32(&ids, &[t])?;
    let out = forward(gpu, &gi, &gt, 2.0)?;
    let dtab = gpu.zeros(&[v, d], DType::F32)?;
    let gdo = gpu.upload_f32(&dout, &[t, d])?;
    backward(gpu, &gi, &gdo, 2.0, &dtab)?;
    let mut want = vec![0f32; t * d];
    let mut dwant = vec![0f64; v * d];
    for (ti, &id) in ids.iter().enumerate() {
        if id >= 0 && (id as usize) < v {
            for i in 0..d {
                want[ti * d + i] = table[id as usize * d + i] * 2.0;
                dwant[id as usize * d + i] += dout[ti * d + i] as f64 * 2.0;
            }
        }
    }
    let dwant: Vec<f32> = dwant.into_iter().map(|x| x as f32).collect();
    let mut r = CheckReport::new(format!("V={v} D={d} T={t} scale=2"));
    r.compare("out", &gpu.to_vec_f32(&out)?, &want, 0.0, 0.0);
    r.compare("dtable", &gpu.to_vec_f32(&dtab)?, &dwant, 1e-5, 1e-5);
    Ok(vec![r])
}

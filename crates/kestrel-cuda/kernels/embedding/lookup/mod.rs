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
    summary: "out[t] = scale*table[ids[t]]; ids I32 [T], table F32 [V,D] -> F32 [T,D]; bwd scatter-add (atomic or deterministic sorted)",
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

/// Positions grouped by token id, built on the host for [`backward_sorted`]:
/// `order` lists positions sorted by (id, position); `offsets[u]..offsets[u+1]` are
/// the positions of distinct id `uniq[u]`. Out-of-range ids are dropped.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TokenGroups {
    pub uniq: Vec<i32>,
    pub offsets: Vec<i32>,
    pub order: Vec<i32>,
}

impl TokenGroups {
    /// Counting sort, O(T + V): positions come out in increasing order within an id.
    pub fn new(ids: &[i32], vocab: usize) -> TokenGroups {
        let mut start = vec![0i32; vocab + 1];
        for &id in ids {
            if (0..vocab as i32).contains(&id) {
                start[id as usize + 1] += 1;
            }
        }
        let mut uniq = Vec::new();
        let mut offsets = Vec::new();
        for v in 0..vocab {
            if start[v + 1] > 0 {
                uniq.push(v as i32);
                offsets.push(start[v]);
            }
            start[v + 1] += start[v];
        }
        let total = start[vocab];
        offsets.push(total);
        let mut order = vec![0i32; total as usize];
        for (t, &id) in ids.iter().enumerate() {
            if (0..vocab as i32).contains(&id) {
                let slot = &mut start[id as usize];
                order[*slot as usize] = t as i32;
                *slot += 1;
            }
        }
        TokenGroups { uniq, offsets, order }
    }
}

/// Deterministic `dtable[id] += scale * sum of dout rows of id` (rows summed in
/// position order). `uniq`, `offsets`, `order` are device copies of [`TokenGroups`]
/// (I32; `n_uniq` distinct ids, `offsets` has `n_uniq + 1` entries).
#[allow(clippy::too_many_arguments)]
pub fn backward_sorted(gpu: &Gpu, uniq: &Tensor, offsets: &Tensor, order: &Tensor, n_uniq: usize, dout: &Tensor, scale: f32, dtable: &Tensor) -> Result<()> {
    let d = dtable.dim(1);
    assert_eq!(dout.dtype(), DType::F32);
    let f = gpu.function(&MODULE, "embed_bwd_sorted")?;
    gpu.launch(
        &f,
        (n_uniq as u32, 1, 1),
        (threads(d), 1, 1),
        0,
        &Args::new().ptr(uniq).ptr(offsets).ptr(order).ptr(dout).ptr(dtable).i32(d as i32).f32(scale),
    )
}

/// [`backward`] / [`backward_sorted`] with a padding row: `padding_idx` (HF
/// `nn.Embedding(padding_idx=...)`; Gemma 4 `pad_token_id = 0`) receives no gradient; every
/// other row gets bitwise the same sums. `sorted = None` uses atomics over `ids`.
#[allow(clippy::too_many_arguments)]
pub fn backward_padded(
    gpu: &Gpu,
    ids: &Tensor,
    sorted: Option<(&Tensor, &Tensor, &Tensor, usize)>,
    dout: &Tensor,
    scale: f32,
    padding_idx: Option<usize>,
    dtable: &Tensor,
) -> Result<()> {
    let (v, d) = (dtable.dim(0), dtable.dim(1));
    assert_eq!(dout.dtype(), DType::F32);
    let pad = padding_idx.map_or(-1, |p| p as i32);
    match sorted {
        Some((uniq, offsets, order, n_uniq)) => {
            let f = gpu.function(&MODULE, "embed_bwd_sorted_pad")?;
            gpu.launch(
                &f,
                (n_uniq as u32, 1, 1),
                (threads(d), 1, 1),
                0,
                &Args::new().ptr(uniq).ptr(offsets).ptr(order).ptr(dout).ptr(dtable).i32(d as i32).f32(scale).i32(pad),
            )
        }
        None => {
            let f = gpu.function(&MODULE, "embed_bwd_pad")?;
            gpu.launch(
                &f,
                (ids.numel() as u32, 1, 1),
                (threads(d), 1, 1),
                0,
                &Args::new().ptr(ids).ptr(dout).ptr(dtable).i32(d as i32).i32(v as i32).f32(scale).i32(pad),
            )
        }
    }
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
    // Deterministic variant: same values, and bitwise equal across repeated runs.
    let groups = TokenGroups::new(&ids, v);
    let gu = gpu.upload_i32(&groups.uniq, &[groups.uniq.len()])?;
    let go = gpu.upload_i32(&groups.offsets, &[groups.offsets.len()])?;
    let gord = gpu.upload_i32(&groups.order, &[groups.order.len()])?;
    let mut runs = Vec::new();
    for _ in 0..2 {
        let dt = gpu.zeros(&[v, d], DType::F32)?;
        backward_sorted(gpu, &gu, &go, &gord, groups.uniq.len(), &gdo, 2.0, &dt)?;
        runs.push(gpu.to_vec_f32(&dt)?);
    }
    r.compare("dtable (sorted)", &runs[0], &dwant, 1e-5, 1e-5);
    r.compare("sorted run-to-run", &runs[1], &runs[0], 0.0, 0.0);
    // Padding row (Gemma 4 `padding_idx = 0`; id 0 occurs in `ids`): row `pad` keeps its old
    // value, every other row equals the unpadded result bitwise (sorted and atomic).
    let pad = ids.iter().copied().find(|&i| i >= 0 && (i as usize) < v).unwrap() as usize;
    let mut want_pad = runs[0].clone();
    want_pad[pad * d..(pad + 1) * d].fill(0.0);
    let dt = gpu.zeros(&[v, d], DType::F32)?;
    backward_padded(gpu, &gi, Some((&gu, &go, &gord, groups.uniq.len())), &gdo, 2.0, Some(pad), &dt)?;
    r.compare(&format!("sorted padding_idx={pad}"), &gpu.to_vec_f32(&dt)?, &want_pad, 0.0, 0.0);
    let dt = gpu.zeros(&[v, d], DType::F32)?;
    backward_padded(gpu, &gi, Some((&gu, &go, &gord, groups.uniq.len())), &gdo, 2.0, None, &dt)?;
    r.compare("sorted padding_idx=None", &gpu.to_vec_f32(&dt)?, &runs[0], 0.0, 0.0);
    let dt = gpu.zeros(&[v, d], DType::F32)?;
    backward_padded(gpu, &gi, None, &gdo, 2.0, Some(pad), &dt)?;
    let mut want_atomic = dwant.clone();
    want_atomic[pad * d..(pad + 1) * d].fill(0.0);
    r.compare(&format!("atomic padding_idx={pad}"), &gpu.to_vec_f32(&dt)?, &want_atomic, 1e-5, 1e-5);
    Ok(vec![r])
}

#[cfg(test)]
mod tests {
    use super::TokenGroups;

    #[test]
    fn groups_match_sort() {
        let ids: Vec<i32> = (0..500).map(|i| (i * 7919) % 53 - 1).collect();
        let g = TokenGroups::new(&ids, 50);
        let mut want: Vec<i32> = (0..ids.len() as i32).filter(|&t| (0..50).contains(&ids[t as usize])).collect();
        want.sort_by_key(|&t| (ids[t as usize], t));
        assert_eq!(g.order, want);
        for (u, &id) in g.uniq.iter().enumerate() {
            for j in g.offsets[u]..g.offsets[u + 1] {
                assert_eq!(ids[g.order[j as usize] as usize], id);
            }
        }
        assert_eq!(*g.offsets.last().unwrap() as usize, want.len());
    }
}

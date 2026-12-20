//! `moe/dispatch`: permutes tokens into expert-contiguous rows and combines expert rows
//! back into tokens, with both backward passes. No atomics on data, so every output is
//! run-to-run identical.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `idx` (top-k experts per token, distinct, in `[0, E)`) | `[T, k]` | I32 |
//! | out | [`Routing`]: `counts` `[E]`, `offsets` `[E+1]`, `row_of_slot` / `slot_of_row` `[T·k]` | | I32 |
//! | gather | `x` `[T, D]` → `xp` `[T·k, D]` (optionally `× w`, Llama 4 input weighting) | | T |
//! | combine | `yp` `[T·k, D]`, `w` `[T, k]` F32 → `y` `[T, D]` (+ `σ(gate)·s` shared branch) | | T |
//!
//! Row order is a stable counting sort of slots `s = t·k + j` by expert: expert `e` owns rows
//! `offsets[e]..offsets[e+1]` in token order, then selection order. The total is exactly
//! `T·k` (no capacity, no dropped tokens). [`Routing::build`] copies `offsets` to the host
//! (one sync) because the grouped GEMM takes host group sizes.
//!
//! Saved state for backward: the [`Routing`], `w`, `yp` (for `dw` with output weighting)
//! or `x` (for `dw` with input weighting), the shared output `s` and gate logits when gated.

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::ops::moe::grouped_gemm::Groups;
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "dispatch.cu",
    source: include_str!("dispatch.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "stable expert-contiguous dispatch of top-k slots (counts, offsets, row maps; T*k rows), gather/combine (+shared, sigmoid gate) and backward; deterministic",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

const CHUNK: usize = 512;

/// Token-to-row maps of one routing decision.
pub struct Routing {
    pub t: usize,
    pub k: usize,
    pub e: usize,
    /// Selected experts `[T, k]` I32 (the input).
    pub idx: Tensor,
    /// Rows per expert `[E]` I32.
    pub counts: Tensor,
    /// Exclusive prefix of `counts`, `[E+1]` I32.
    pub offsets: Tensor,
    /// Row of slot `t·k + j`, `[T·k]` I32.
    pub row_of_slot: Tensor,
    /// Slot of row `r`, `[T·k]` I32.
    pub slot_of_row: Tensor,
    /// `offsets` on the host.
    pub offsets_host: Vec<usize>,
}

impl Routing {
    /// Runs the counting sort (3 launches) and copies `offsets` to the host.
    pub fn build(gpu: &Gpu, idx: &Tensor, e: usize) -> Result<Routing> {
        let r = Self::build_async(gpu, idx, e)?;
        r.finish(gpu)
    }

    /// The device part of [`Routing::build`]; call [`Routing::finish`] for the host offsets.
    pub fn build_async(gpu: &Gpu, idx: &Tensor, e: usize) -> Result<Routing> {
        assert_eq!(idx.dtype(), DType::I32);
        assert_eq!(idx.shape().len(), 2, "idx is [T, k]");
        let (t, k) = (idx.dim(0), idx.dim(1));
        assert!(k >= 1 && k <= e && e <= 8192, "k={k} E={e}");
        let n = t * k;
        let chunks = n.div_ceil(CHUNK).max(1);
        let base = gpu.empty(&[chunks * e], DType::I32)?;
        let counts = gpu.empty(&[e], DType::I32)?;
        let offsets = gpu.empty(&[e + 1], DType::I32)?;
        let row_of_slot = gpu.empty(&[n], DType::I32)?;
        let slot_of_row = gpu.empty(&[n], DType::I32)?;
        let smem = (e * 4) as u32;
        let f = gpu.function(&MODULE, "moe_hist")?;
        if n == 0 {
            gpu.zero(&base)?;
        }
        gpu.launch(&f, (chunks as u32, 1, 1), (256, 1, 1), smem, &Args::new().ptr(idx).ptr(&base).i32(n as i32).i32(e as i32))?;
        let f = gpu.function(&MODULE, "moe_scan")?;
        gpu.launch(&f, (1, 1, 1), (1024, 1, 1), 0, &Args::new().ptr(&base).ptr(&counts).ptr(&offsets).i32(chunks as i32).i32(e as i32))?;
        let f = gpu.function(&MODULE, "moe_place")?;
        gpu.launch(
            &f,
            (chunks as u32, 1, 1),
            (32, 1, 1),
            smem,
            &Args::new().ptr(idx).ptr(&base).ptr(&offsets).ptr(&row_of_slot).ptr(&slot_of_row).i32(n as i32).i32(e as i32),
        )?;
        Ok(Routing { t, k, e, idx: idx.clone(), counts, offsets, row_of_slot, slot_of_row, offsets_host: Vec::new() })
    }

    /// Copies `offsets` to the host (synchronises the stream) and checks the row total.
    pub fn finish(mut self, gpu: &Gpu) -> Result<Routing> {
        let off = gpu.to_vec_i32(&self.offsets)?;
        self.offsets_host = off.iter().map(|&v| v as usize).collect();
        assert_eq!(*self.offsets_host.last().unwrap(), self.t * self.k, "dispatch rows != T*k (expert index out of range?)");
        Ok(self)
    }

    pub fn rows(&self) -> usize {
        self.t * self.k
    }

    /// Host rows per expert.
    pub fn counts_host(&self) -> Vec<usize> {
        self.offsets_host.windows(2).map(|w| w[1] - w[0]).collect()
    }

    /// Group sizes for `moe/grouped_gemm`.
    pub fn groups(&self, gpu: &Gpu) -> Result<Groups> {
        Groups::from_offsets(gpu, self.offsets_host.clone())
    }
}

fn threads(d: usize) -> u32 {
    (d.div_ceil(32) * 32).clamp(32, 256) as u32
}

thread_local! {
    static FORCE_SCALAR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Use the scalar kernels even where the 16-byte BF16 ones apply (benchmark baseline).
pub fn set_force_scalar(on: bool) {
    FORCE_SCALAR.with(|c| c.set(on));
}

/// Whether the 16-byte BF16 kernels apply: BF16, `D % 8 == 0`, 16-byte aligned tensors.
fn vec8(d: usize, ts: &[Option<&Tensor>]) -> bool {
    !FORCE_SCALAR.with(|c| c.get())
        && d.is_multiple_of(8)
        && ts.iter().flatten().all(|t| t.dtype() == DType::BF16 && t.ptr().is_multiple_of(16))
}

fn launch_threads(d: usize, v8: bool) -> u32 {
    if v8 { threads(d / 8) } else { threads(d) }
}

/// `xp[r] = x[token(r)]`, times `w[slot(r)]` when `w` is given (input weighting).
pub fn gather(gpu: &Gpu, rt: &Routing, x: &Tensor, w: Option<&Tensor>, xp: &Tensor) -> Result<()> {
    let d = x.dim(-1);
    assert!(x.rows() == rt.t && xp.numel() == rt.rows() * d && x.dtype() == xp.dtype());
    let v8 = vec8(d, &[Some(x), Some(xp)]);
    let name = if v8 { "moe_gather_v8" } else if x.dtype() == DType::F32 { "moe_gather_f32" } else { "moe_gather_bf16" };
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(
        &f,
        (rt.rows() as u32, 1, 1),
        (launch_threads(d, v8), 1, 1),
        0,
        &Args::new().ptr(x).ptr(&rt.slot_of_row).ptr_opt(w).ptr(xp).i32(rt.rows() as i32).i32(rt.k as i32).i32(d as i32),
    )
}

/// `dx[t] (+)= Σ_j c_j dxp[row(t,j)]` (F32 `dx`), `c = w` when given; with `w` also writes
/// `dw[t,j] = <dxp[row], x[t]>` (input weighting).
#[allow(clippy::too_many_arguments)]
pub fn gather_backward(gpu: &Gpu, rt: &Routing, dxp: &Tensor, w: Option<(&Tensor, &Tensor, &Tensor)>, dx: &Tensor, accumulate: bool) -> Result<()> {
    let d = dxp.dim(-1);
    assert!(dx.dtype() == DType::F32 && dx.numel() == rt.t * d && dxp.numel() == rt.rows() * d);
    let (wt, x, dw) = match w {
        Some((w, x, dw)) => (Some(w), Some(x), Some(dw)),
        None => (None, None, None),
    };
    let v8 = vec8(d, &[Some(dxp), x]) && dx.ptr().is_multiple_of(16);
    let name = if v8 { "moe_gather_bwd_v8" } else if dxp.dtype() == DType::F32 { "moe_gather_bwd_f32" } else { "moe_gather_bwd_bf16" };
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(
        &f,
        (rt.t as u32, 1, 1),
        (launch_threads(d, v8), 1, 1),
        0,
        &Args::new()
            .ptr(dxp)
            .ptr(&rt.row_of_slot)
            .ptr_opt(wt)
            .ptr_opt(x)
            .ptr_opt(dw)
            .ptr(dx)
            .i32(rt.t as i32)
            .i32(rt.k as i32)
            .i32(d as i32)
            .i32(accumulate as i32),
    )
}

/// `y[t] = Σ_j c_j yp[row(t,j)] (+ g_t s[t])`, `c = w` when given (output weighting),
/// `g_t = sigmoid(gate[t])` when `gate` (F32 `[T]`) is given, else 1.
pub fn combine(gpu: &Gpu, rt: &Routing, yp: &Tensor, w: Option<&Tensor>, shared: Option<(&Tensor, Option<&Tensor>)>, y: &Tensor) -> Result<()> {
    let d = yp.dim(-1);
    assert!(y.numel() == rt.t * d && yp.numel() == rt.rows() * d && y.dtype() == yp.dtype());
    let (s, gate) = match shared {
        Some((s, g)) => {
            assert!(s.numel() == rt.t * d && s.dtype() == y.dtype());
            if let Some(g) = g {
                assert!(g.dtype() == DType::F32 && g.numel() == rt.t);
            }
            (Some(s), g)
        }
        None => (None, None),
    };
    let v8 = vec8(d, &[Some(yp), s, Some(y)]);
    let name = if v8 { "moe_combine_v8" } else if y.dtype() == DType::F32 { "moe_combine_f32" } else { "moe_combine_bf16" };
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(
        &f,
        (rt.t as u32, 1, 1),
        (launch_threads(d, v8), 1, 1),
        0,
        &Args::new().ptr(yp).ptr(&rt.row_of_slot).ptr_opt(w).ptr_opt(s).ptr_opt(gate).ptr(y).i32(rt.t as i32).i32(rt.k as i32).i32(d as i32),
    )
}

/// `dyp[r] = c dy[token(r)]`; with `w` (output weighting) `c = w[slot(r)]` and
/// `dw[slot(r)] = <dy[token(r)], yp[r]>` (F32 `[T, k]`).
pub fn combine_backward(gpu: &Gpu, rt: &Routing, dy: &Tensor, yp: &Tensor, w: Option<(&Tensor, &Tensor)>, dyp: &Tensor) -> Result<()> {
    let d = dy.dim(-1);
    assert!(dy.numel() == rt.t * d && dyp.numel() == rt.rows() * d && dy.dtype() == dyp.dtype());
    let (wt, dw) = match w {
        Some((w, dw)) => (Some(w), Some(dw)),
        None => (None, None),
    };
    let v8 = vec8(d, &[Some(dy), Some(yp), Some(dyp)]);
    let name = if v8 { "moe_combine_bwd_v8" } else if dy.dtype() == DType::F32 { "moe_combine_bwd_f32" } else { "moe_combine_bwd_bf16" };
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(
        &f,
        (rt.rows() as u32, 1, 1),
        (launch_threads(d, v8), 1, 1),
        0,
        &Args::new().ptr(dy).ptr(yp).ptr(&rt.slot_of_row).ptr_opt(wt).ptr(dyp).ptr_opt(dw).i32(rt.rows() as i32).i32(rt.k as i32).i32(d as i32),
    )
}

/// Gated shared branch backward: `ds = σ(gate) dy`, `dgate = σ(1-σ) <dy, s>` (dtype of `dy`).
pub fn shared_gate_backward(gpu: &Gpu, dy: &Tensor, s: &Tensor, gate: &Tensor, ds: &Tensor, dgate: &Tensor) -> Result<()> {
    let (t, d) = (dy.rows(), dy.dim(-1));
    assert!(s.numel() == t * d && ds.numel() == t * d && gate.numel() == t && dgate.numel() == t && dgate.dtype() == dy.dtype());
    let f = gpu.function(&MODULE, if dy.dtype() == DType::F32 { "moe_shared_bwd_f32" } else { "moe_shared_bwd_bf16" })?;
    gpu.launch(&f, (t as u32, 1, 1), (threads(d), 1, 1), 0, &Args::new().ptr(dy).ptr(s).ptr(gate).ptr(ds).ptr(dgate).i32(t as i32).i32(d as i32))
}

// ----- host reference and test data ---------------------------------------------------

/// Stable counting sort on the host: `(offsets, row_of_slot, slot_of_row)`.
pub fn reference_dispatch(idx: &[i32], e: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut off = vec![0usize; e + 1];
    for &i in idx {
        off[i as usize + 1] += 1;
    }
    for i in 0..e {
        off[i + 1] += off[i];
    }
    let mut next = off.clone();
    let mut ros = vec![0usize; idx.len()];
    let mut sor = vec![0usize; idx.len()];
    for (s, &i) in idx.iter().enumerate() {
        let r = next[i as usize];
        next[i as usize] += 1;
        ros[s] = r;
        sor[r] = s;
    }
    (off, ros, sor)
}

/// Deterministic test routing: `t` tokens, `k` distinct experts each from `[0, e)`.
/// `skew`: expert 0 is chosen by every token ("hot"), the other picks come from the
/// first quarter of experts, so the upper three quarters stay empty.
pub fn synthetic_idx(t: usize, k: usize, e: usize, seed: u64, skew: bool) -> Vec<i32> {
    let r = rand_vec(t * k * 4 + 16, seed, 1.0);
    let mut out = Vec::with_capacity(t * k);
    let pool = if skew { (e / 4).max(k + 1).min(e) } else { e };
    let mut c = 0usize;
    for _ in 0..t {
        let mut chosen: Vec<i32> = Vec::with_capacity(k);
        if skew {
            chosen.push(0);
        }
        while chosen.len() < k {
            let u = (r[c % r.len()] * 0.5 + 0.5).clamp(0.0, 0.999_999);
            c += 1;
            let mut cand = (u * pool as f32) as usize % pool;
            while chosen.contains(&(cand as i32)) {
                cand = (cand + 1) % pool;
            }
            chosen.push(cand as i32);
        }
        out.extend(chosen);
    }
    out
}

fn round(v: Vec<f32>, dt: DType) -> Vec<f32> {
    if dt == DType::BF16 { v.into_iter().map(crate::gpu::round_bf16).collect() } else { v }
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    // Routing structure at the hosts' native E and k (T reduced), balanced and skewed, plus
    // a T*k that is not a multiple of the 512-slot chunk.
    for (name, t, k, e) in [("qwen4", 1000usize, 8usize, 256usize), ("deepseek", 777, 6, 384), ("nemotron", 300, 22, 512), ("maverick", 513, 1, 128)] {
        for skew in [false, true] {
            let idx = synthetic_idx(t, k, e, 11 + t as u64, skew);
            let gi = gpu.upload_i32(&idx, &[t, k])?;
            let rt = Routing::build(gpu, &gi, e)?;
            let (off, ros, sor) = reference_dispatch(&idx, e);
            let mut rep = CheckReport::new(format!("routing {name} T={t} k={k} E={e} {}", if skew { "skew(hot expert 0, 3/4 empty)" } else { "balanced" }));
            let as_f = |v: &[usize]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
            rep.compare("offsets", &as_f(&rt.offsets_host), &as_f(&off), 0.0, 0.0);
            rep.compare("row_of_slot", &gpu.to_vec_f32(&rt.row_of_slot)?, &as_f(&ros), 0.0, 0.0);
            rep.compare("slot_of_row", &gpu.to_vec_f32(&rt.slot_of_row)?, &as_f(&sor), 0.0, 0.0);
            let counts = gpu.to_vec_i32(&rt.counts)?;
            let empty = counts.iter().filter(|&&c| c == 0).count();
            let distinct = idx.chunks(k).all(|c| (0..k).all(|a| (a + 1..k).all(|b| c[a] != c[b])));
            if rt.rows() != t * k || !distinct {
                rep.passed = false;
            }
            rep.note = format!("rows={} (T*k={}), empty experts {empty}/{e}, max rows/expert {}", rt.offsets_host[e], t * k, counts.iter().max().unwrap());
            out.push(rep);
        }
    }
    // Data movement, both weightings, shared branch with and without gate, both dtypes.
    let (t, k, e, d) = (203usize, 6usize, 40usize, 160usize);
    for dt in [DType::F32, DType::BF16] {
        for skew in [false, true] {
            let idx = synthetic_idx(t, k, e, 5, skew);
            let gi = gpu.upload_i32(&idx, &[t, k])?;
            let rt = Routing::build(gpu, &gi, e)?;
            let (_, ros, sor) = reference_dispatch(&idx, e);
            let r = t * k;
            let x = round(rand_vec(t * d, 1, 1.0), dt);
            let w = rand_vec(t * k, 2, 1.0);
            let yp = round(rand_vec(r * d, 3, 1.0), dt);
            let dy = round(rand_vec(t * d, 4, 1.0), dt);
            let dxp = round(rand_vec(r * d, 6, 1.0), dt);
            let s = round(rand_vec(t * d, 7, 1.0), dt);
            let gate = rand_vec(t, 8, 3.0);
            let (gx, gw, gyp, gdy, gdxp, gs, gg) = (
                gpu.upload(&x, &[t, d], dt)?,
                gpu.upload_f32(&w, &[t, k])?,
                gpu.upload(&yp, &[r, d], dt)?,
                gpu.upload(&dy, &[t, d], dt)?,
                gpu.upload(&dxp, &[r, d], dt)?,
                gpu.upload(&s, &[t, d], dt)?,
                gpu.upload_f32(&gate, &[t])?,
            );
            let tol = if dt == DType::BF16 { (1e-2, 8e-3) } else { (1e-5, 1e-5) };
            let mut rep = CheckReport::new(format!("gather/combine T={t} k={k} E={e} D={d} {dt} {}", if skew { "skew" } else { "balanced" }));
            // gather (plain and input-weighted)
            let xp = gpu.empty(&[r, d], dt)?;
            gather(gpu, &rt, &gx, None, &xp)?;
            let want: Vec<f32> = (0..r).flat_map(|row| (0..d).map(move |i| (row, i))).map(|(row, i)| x[(sor[row] / k) * d + i]).collect();
            rep.compare("gather", &gpu.to_vec_f32(&xp)?, &want, 0.0, 0.0);
            gather(gpu, &rt, &gx, Some(&gw), &xp)?;
            let want: Vec<f32> = (0..r).flat_map(|row| (0..d).map(move |i| (row, i))).map(|(row, i)| x[(sor[row] / k) * d + i] * w[sor[row]]).collect();
            rep.compare("gather(x*w)", &gpu.to_vec_f32(&xp)?, &want, tol.0, tol.1);
            // combine variants
            let y = gpu.empty(&[t, d], dt)?;
            for (label, use_w, sh, use_gate) in [("combine(w)", true, false, false), ("combine(no w)", false, false, false), ("combine(w)+shared", true, true, false), ("combine(w)+sigmoid-gated shared", true, true, true)] {
                combine(gpu, &rt, &gyp, use_w.then_some(&gw), sh.then_some((&gs, use_gate.then_some(&gg))), &y)?;
                let mut want = vec![0f32; t * d];
                for ti in 0..t {
                    let g = if use_gate { 1.0 / (1.0 + (-(gate[ti] as f64)).exp()) } else { 1.0 };
                    for i in 0..d {
                        let mut a = 0f64;
                        for j in 0..k {
                            let v = yp[ros[ti * k + j] * d + i] as f64;
                            a += if use_w { w[ti * k + j] as f64 * v } else { v };
                        }
                        if sh {
                            a += g * s[ti * d + i] as f64;
                        }
                        want[ti * d + i] = a as f32;
                    }
                }
                rep.compare(label, &gpu.to_vec_f32(&y)?, &want, tol.0, tol.1);
            }
            if dt == DType::BF16 {
                // 16-byte kernels (used above) against the scalar ones: bitwise equal.
                let (yv, xv) = (gpu.empty(&[t, d], dt)?, gpu.empty(&[r, d], dt)?);
                combine(gpu, &rt, &gyp, Some(&gw), Some((&gs, Some(&gg))), &yv)?;
                gather(gpu, &rt, &gx, Some(&gw), &xv)?;
                set_force_scalar(true);
                let (ys, xs) = (gpu.empty(&[t, d], dt)?, gpu.empty(&[r, d], dt)?);
                combine(gpu, &rt, &gyp, Some(&gw), Some((&gs, Some(&gg))), &ys)?;
                gather(gpu, &rt, &gx, Some(&gw), &xs)?;
                set_force_scalar(false);
                rep.compare("combine 16B == scalar (bitwise)", &gpu.to_vec_f32(&yv)?, &gpu.to_vec_f32(&ys)?, 0.0, 0.0);
                rep.compare("gather(x*w) 16B == scalar (bitwise)", &gpu.to_vec_f32(&xv)?, &gpu.to_vec_f32(&xs)?, 0.0, 0.0);
            }
            // combine backward
            let dyp = gpu.empty(&[r, d], dt)?;
            let dw = gpu.zeros(&[t, k], DType::F32)?;
            combine_backward(gpu, &rt, &gdy, &gyp, Some((&gw, &dw)), &dyp)?;
            let mut want = vec![0f32; r * d];
            let mut wdw = vec![0f32; t * k];
            for row in 0..r {
                let sl = sor[row];
                let mut p = 0f64;
                for i in 0..d {
                    let g = dy[(sl / k) * d + i] as f64;
                    want[row * d + i] = (g * w[sl] as f64) as f32;
                    p += g * yp[row * d + i] as f64;
                }
                wdw[sl] = p as f32;
            }
            rep.compare("combine_bwd dyp", &gpu.to_vec_f32(&dyp)?, &want, tol.0, tol.1);
            rep.compare("combine_bwd dw", &gpu.to_vec_f32(&dw)?, &wdw, 1e-4, 1e-4);
            // gather backward (plain, accumulate; input-weighted with dw)
            let base = rand_vec(t * d, 9, 1.0);
            let dx = gpu.upload_f32(&base, &[t, d])?;
            gather_backward(gpu, &rt, &gdxp, None, &dx, true)?;
            let mut want = vec![0f32; t * d];
            for ti in 0..t {
                for i in 0..d {
                    let a: f64 = (0..k).map(|j| dxp[ros[ti * k + j] * d + i] as f64).sum::<f64>() + base[ti * d + i] as f64;
                    want[ti * d + i] = a as f32;
                }
            }
            rep.compare("gather_bwd(+=)", &gpu.to_vec_f32(&dx)?, &want, 1e-5, 1e-5);
            let dw2 = gpu.zeros(&[t, k], DType::F32)?;
            gather_backward(gpu, &rt, &gdxp, Some((&gw, &gx, &dw2)), &dx, false)?;
            let mut wdw = vec![0f32; t * k];
            for ti in 0..t {
                for i in 0..d {
                    let a: f64 = (0..k).map(|j| w[ti * k + j] as f64 * dxp[ros[ti * k + j] * d + i] as f64).sum();
                    want[ti * d + i] = a as f32;
                }
                for j in 0..k {
                    wdw[ti * k + j] = (0..d).map(|i| dxp[ros[ti * k + j] * d + i] as f64 * x[ti * d + i] as f64).sum::<f64>() as f32;
                }
            }
            rep.compare("gather_bwd(w) dx", &gpu.to_vec_f32(&dx)?, &want, 1e-5, 1e-5);
            rep.compare("gather_bwd(w) dw", &gpu.to_vec_f32(&dw2)?, &wdw, 1e-4, 1e-4);
            // shared gate backward
            let ds = gpu.empty(&[t, d], dt)?;
            let dg = gpu.empty(&[t], dt)?;
            shared_gate_backward(gpu, &gdy, &gs, &gg, &ds, &dg)?;
            let mut wds = vec![0f32; t * d];
            let mut wdg = vec![0f32; t];
            for ti in 0..t {
                let g = 1.0 / (1.0 + (-(gate[ti] as f64)).exp());
                let mut p = 0f64;
                for i in 0..d {
                    wds[ti * d + i] = (g * dy[ti * d + i] as f64) as f32;
                    p += dy[ti * d + i] as f64 * s[ti * d + i] as f64;
                }
                wdg[ti] = (p * g * (1.0 - g)) as f32;
            }
            rep.compare("shared ds", &gpu.to_vec_f32(&ds)?, &wds, tol.0, tol.1);
            rep.compare("shared dgate", &gpu.to_vec_f32(&dg)?, &wdg, if dt == DType::BF16 { 2e-2 } else { 1e-4 }, tol.1);
            // determinism: rebuild and compare maps bitwise
            let rt2 = Routing::build(gpu, &gi, e)?;
            rep.compare("rebuild row_of_slot (bitwise)", &gpu.to_vec_f32(&rt2.row_of_slot)?, &gpu.to_vec_f32(&rt.row_of_slot)?, 0.0, 0.0);
            out.push(rep);
        }
    }
    Ok(out)
}

/// Dims: `T`, `K`, `E`, `D`, `SKEW=1`, `SCALAR=1` (scalar kernels instead of 16-byte BF16). Times routing build (incl. host copy), gather,
/// combine and their backward passes.
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    let (t, k, e, d) = (args.get("T", 8192), args.get("K", 8), args.get("E", 256), args.get("D", 2048));
    let skew = args.get("SKEW", 0) == 1;
    set_force_scalar(args.get("SCALAR", 0) == 1);
    let dt = args.dtype;
    let idx = synthetic_idx(t, k, e, 3, skew);
    let gi = gpu.upload_i32(&idx, &[t, k])?;
    let r = t * k;
    let mut rt = Routing::build(gpu, &gi, e)?;
    let x = gpu.upload(&rand_vec(t * d, 1, 1.0), &[t, d], dt)?;
    let w = gpu.upload_f32(&rand_vec(t * k, 2, 1.0), &[t, k])?;
    let xp = gpu.empty(&[r, d], dt)?;
    let y = gpu.empty(&[t, d], dt)?;
    let dw = gpu.empty(&[t, k], DType::F32)?;
    let dx = gpu.empty(&[t, d], DType::F32)?;
    let build = time_iters(gpu, args.warmup, args.iters, || {
        rt = Routing::build(gpu, &gi, e)?;
        Ok(())
    })?;
    let ga = time_iters(gpu, args.warmup, args.iters, || gather(gpu, &rt, &x, None, &xp))?;
    let co = time_iters(gpu, args.warmup, args.iters, || combine(gpu, &rt, &xp, Some(&w), None, &y))?;
    let dyp = gpu.empty(&[r, d], dt)?;
    let cb = time_iters(gpu, args.warmup, args.iters, || combine_backward(gpu, &rt, &y, &xp, Some((&w, &dw)), &dyp))?;
    let gb = time_iters(gpu, args.warmup, args.iters, || gather_backward(gpu, &rt, &xp, None, &dx, false))?;
    let es = dt.size() as f64;
    let shape = format!("T={t} k={k} E={e} D={d} {dt} {} {}", if skew { "skew" } else { "balanced" }, if args.get("SCALAR", 0) == 1 { "scalar" } else { "16B" });
    set_force_scalar(false);
    let mk = |name: &str, s: Vec<f64>, bytes: f64| BenchReport { name: name.into(), shape: shape.clone(), samples_ms: s, flops: 0.0, bytes };
    Ok(vec![
        mk("routing build (3 launches + D2H offsets)", build, 4.0 * 3.0 * r as f64),
        mk("gather", ga, es * 2.0 * (r * d) as f64),
        mk("combine (weighted)", co, es * (r * d + t * d) as f64),
        mk("combine_bwd (dyp, dw)", cb, es * (2 * r * d + t * d) as f64),
        mk("gather_bwd (f32 dx)", gb, es * (r * d) as f64 + 4.0 * (t * d) as f64),
    ])
}

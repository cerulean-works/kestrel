//! `embedding/ngram`: document-aware hashed n-gram lookups (C018), shared by Qwen4's PLE
//! n-gram embedding (16 lookups of 128 per token) and DeepSeek's Engram (24 lookups of
//! 256 per token and layer).
//!
//! Both models hash the current token and the previous `N-1` tokens by multiply-XOR and
//! reduce the running value modulo one prime per (n-gram order, head), then add per-head
//! offsets into one table (HF `Qwen4MoeTextNGramEmbedding`, DeepSeek `engram.py`). The
//! *parameters* (multipliers, primes, offsets, pad id, DeepSeek's compressed-token map) are
//! the models'; this op evaluates the rule on the GPU (or host) with document boundaries
//! from [`crate::registry::packed::DocLayout`] `positions`: slots before a document's
//! first token hold the pad id, so no hash crosses a boundary (C154).
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `tokens`, `positions` | `[T]` | I32 (`tokens >= 0`) |
//! | in | `map` (optional token → compressed id) | `[V_tok]` | I32 |
//! | out | `ctx` ([`contexts`]) | `[T, N]` (`k`-th previous token) | I32 |
//! | out | `ids` ([`hash`]) | `[T, L]`, `L = (N-1)·H` | I32 |
//! | in | `table` | `[V, W]`, `W % 4 = 0`, `W ≤ 512` | F32 or BF16 |
//! | out | [`gather`] | `[T, L·W]` concat or `[T, W]` sum | F32 or BF16 |
//! | grad | `dout` | as out | F32 or BF16 |
//! | grad | dense `dtable` (accumulated) or sparse `rows` (`[U, W]`, one per distinct id) | | F32 |
//!
//! Backward is deterministic: positions `p = t·L + l` grouped by id on the host
//! ([`IdGroups`], sorted by `(id, p)`, O(n log n), any table size), one warp per id
//! summing in position order; ids with more than `chunk` positions (hot rows) are split
//! into chunks summed in parallel and combined in chunk order. Saved state: `ids` (or
//! the [`IdGroups`]). Sparse output suits huge tables (Engram 393 GB BF16) whose dense
//! gradient cannot exist; sharded / offloaded full tables are not covered here.

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry, rand_vec, time_iters};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "ngram.cu",
    source: include_str!("ngram.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "doc-aware n-gram contexts + multiply-XOR-mod hash -> ids I32 [T,L]; gather table F32|BF16 [V,W] -> [T,L*W] concat or [T,W] sum; deterministic sorted (hot-row chunked) scatter-add bwd, dense or sparse rows",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

/// Default positions per warp before a hot id is split into chunks.
pub const DEFAULT_CHUNK: usize = 64;

/// The hash rule's parameters (the model's). Lookup `j = (n-2)·heads + h` of n-gram order
/// `n ∈ 2..=N` is `(XOR_{k<n} ctx[k]·mult[k]) % modulus[j] + offset[j]`, with `ctx[0]` the
/// token itself, `ctx[k]` the `k`-th previous token of the same document or `pad`.
#[derive(Clone, Debug, PartialEq)]
pub struct NgramHash {
    /// `N`: longest n-gram (contexts per token).
    pub n: usize,
    /// Heads per n-gram order.
    pub heads: usize,
    /// Fill for slots before the document start (after `map`, if any).
    pub pad: i32,
    /// `[N]` odd multipliers, bounded so `token · mult` does not overflow (both models).
    pub mult: Vec<u64>,
    /// `[L]` per-lookup moduli (primes).
    pub modulus: Vec<u64>,
    /// `[L]` per-lookup row offsets into the table.
    pub offset: Vec<u64>,
}

impl NgramHash {
    /// Lookups per token, `L = (N-1)·heads`.
    pub fn lookups(&self) -> usize {
        (self.n - 1) * self.heads
    }

    /// Table rows the ids address (`max(offset + modulus)`).
    pub fn rows(&self) -> u64 {
        self.offset.iter().zip(&self.modulus).map(|(o, m)| o + m).max().unwrap_or(0)
    }

    fn validate(&self) {
        assert!(self.n >= 2 && self.heads >= 1, "ngram: N >= 2 and heads >= 1");
        assert_eq!(self.mult.len(), self.n, "ngram: mult needs N entries");
        assert_eq!(self.modulus.len(), self.lookups(), "ngram: modulus needs L entries");
        assert_eq!(self.offset.len(), self.lookups(), "ngram: offset needs L entries");
        assert!(self.modulus.iter().all(|&m| m > 0), "ngram: zero modulus");
        assert!(self.rows() <= i32::MAX as u64, "ngram: ids must fit in I32");
    }

    /// `ctx[t, k]` on the host (`[T, N]`): see [`contexts`].
    pub fn host_contexts(&self, tokens: &[i32], positions: &[i32], map: Option<&[i32]>) -> Vec<i32> {
        assert_eq!(tokens.len(), positions.len());
        let mut out = Vec::with_capacity(tokens.len() * self.n);
        for t in 0..tokens.len() {
            for k in 0..self.n {
                out.push(if (positions[t] as i64) < k as i64 {
                    self.pad
                } else {
                    let v = tokens[t - k];
                    map.map_or(v, |m| m[v as usize])
                });
            }
        }
        out
    }

    /// Ids on the host (`[T, L]`), identical to [`hash`].
    pub fn host_ids(&self, tokens: &[i32], positions: &[i32], map: Option<&[i32]>) -> Vec<i32> {
        self.validate();
        let ctx = self.host_contexts(tokens, positions, map);
        let l = self.lookups();
        let mut ids = vec![0i32; tokens.len() * l];
        for (t, c) in ctx.chunks_exact(self.n).enumerate() {
            let mut m = (c[0] as i64 as u64).wrapping_mul(self.mult[0]);
            for n in 2..=self.n {
                m ^= (c[n - 1] as i64 as u64).wrapping_mul(self.mult[n - 1]);
                for h in 0..self.heads {
                    let j = (n - 2) * self.heads + h;
                    ids[t * l + j] = (m % self.modulus[j] + self.offset[j]) as i32;
                }
            }
        }
        ids
    }

    /// Device copy of the parameters for [`hash`].
    pub fn upload(&self, gpu: &Gpu) -> Result<DeviceHash> {
        self.validate();
        let u64s = |v: &[u64]| -> Result<Tensor> {
            let w: Vec<i32> = v.iter().flat_map(|&x| [(x & 0xffff_ffff) as u32 as i32, (x >> 32) as u32 as i32]).collect();
            gpu.upload_i32(&w, &[w.len()])
        };
        Ok(DeviceHash {
            n: self.n,
            heads: self.heads,
            pad: self.pad,
            mult: u64s(&self.mult)?,
            modulus: u64s(&self.modulus)?,
            offset: u64s(&self.offset)?,
        })
    }
}

/// [`NgramHash`] on the device (u64 arrays stored as pairs of I32).
pub struct DeviceHash {
    pub n: usize,
    pub heads: usize,
    pub pad: i32,
    mult: Tensor,
    modulus: Tensor,
    offset: Tensor,
}

fn grid(gpu: &Gpu, n: usize) -> u32 {
    let cap = gpu.info().multiprocessors.max(1) as usize * 16;
    n.div_ceil(256).clamp(1, cap) as u32
}

fn ints(t: &Tensor, n: usize, what: &str) {
    assert_eq!(t.dtype(), DType::I32, "ngram: {what} must be I32");
    assert_eq!(t.numel(), n, "ngram: {what} has {} elements, want {n}", t.numel());
}

/// `ctx[t, k]` (`[T, N]` I32): the `k`-th previous token of `t`'s document (`k = 0` is the
/// token), through `map` if given, or `pad` before the document start.
pub fn contexts(gpu: &Gpu, tokens: &Tensor, positions: &Tensor, map: Option<&Tensor>, n: usize, pad: i32, ctx: &Tensor) -> Result<()> {
    let t = tokens.numel();
    ints(positions, t, "positions");
    ints(ctx, t * n, "ctx");
    let f = gpu.function(&MODULE, "ngram_contexts")?;
    gpu.launch(
        &f,
        (grid(gpu, t * n), 1, 1),
        (256, 1, 1),
        0,
        &Args::new().ptr(tokens).ptr(positions).ptr_opt(map).ptr(ctx).i64(t as i64).i32(n as i32).i32(pad),
    )
}

/// N-gram ids (`[T, L]` I32) of every token, document-aware via `positions`.
pub fn hash(gpu: &Gpu, tokens: &Tensor, positions: &Tensor, map: Option<&Tensor>, h: &DeviceHash, ids: &Tensor) -> Result<()> {
    let t = tokens.numel();
    ints(positions, t, "positions");
    ints(ids, t * (h.n - 1) * h.heads, "ids");
    let f = gpu.function(&MODULE, "ngram_hash")?;
    gpu.launch(
        &f,
        (grid(gpu, t), 1, 1),
        (256, 1, 1),
        0,
        &Args::new()
            .ptr(tokens)
            .ptr(positions)
            .ptr_opt(map)
            .ptr(&h.mult)
            .ptr(&h.modulus)
            .ptr(&h.offset)
            .ptr(ids)
            .i64(t as i64)
            .i32(h.n as i32)
            .i32(h.heads as i32)
            .i32(h.pad),
    )
}

/// How the `L` rows of a token are combined.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Combine {
    /// `[T, L·W]` (Qwen4 `.flatten(-2)`, Engram `embed(hash_ids).flatten(-2)`).
    Concat,
    /// `[T, W]`, rows summed in lookup order.
    Sum,
}

fn table_dims(table: &Tensor) -> (usize, usize) {
    assert_eq!(table.shape().len(), 2, "ngram: table must be [V, W]");
    let (v, w) = (table.dim(0), table.dim(1));
    assert!(w.is_multiple_of(4) && w <= 512, "ngram: W={w} must be a multiple of 4 and <= 512");
    (v, w)
}

fn sfx(t: &Tensor, what: &str) -> &'static str {
    match t.dtype() {
        DType::F32 => "f32",
        DType::BF16 => "bf16",
        d => panic!("ngram: {what} has unsupported dtype {d}"),
    }
}

/// `out = scale · table[ids]`, concatenated or summed per token. `ids` `[T, L]`.
pub fn gather(gpu: &Gpu, ids: &Tensor, lookups: usize, table: &Tensor, combine: Combine, scale: f32, out: &Tensor) -> Result<()> {
    let (v, w) = table_dims(table);
    let t = ids.numel() / lookups;
    ints(ids, t * lookups, "ids");
    let want = match combine {
        Combine::Concat => t * lookups * w,
        Combine::Sum => t * w,
    };
    assert_eq!(out.numel(), want, "ngram: out has {} elements, want {want}", out.numel());
    let name = match (sfx(table, "table"), sfx(out, "out")) {
        ("f32", "f32") => "ngram_gather_f32_f32",
        ("f32", _) => "ngram_gather_f32_bf16",
        (_, "f32") => "ngram_gather_bf16_f32",
        _ => "ngram_gather_bf16_bf16",
    };
    let rows = if combine == Combine::Sum { t } else { t * lookups };
    let f = gpu.function(&MODULE, name)?;
    gpu.launch(
        &f,
        (grid(gpu, rows * w / 4), 1, 1),
        (256, 1, 1),
        0,
        &Args::new()
            .ptr(ids)
            .ptr(table)
            .ptr(out)
            .i64(t as i64)
            .i32(lookups as i32)
            .i32(w as i32)
            .i64(v as i64)
            .i32((combine == Combine::Sum) as i32)
            .f32(scale),
    )
}

/// Flat positions `p = t·L + l` grouped by id (host side, deterministic), with the hot-id
/// chunk plan and duplicate statistics.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IdGroups {
    /// Distinct in-range ids, ascending.
    pub uniq: Vec<i32>,
    /// `offsets[u]..offsets[u+1]` index `order` for `uniq[u]`.
    pub offsets: Vec<i32>,
    /// Positions sorted by `(id, p)`.
    pub order: Vec<i32>,
    /// Chunk length (0: never split).
    pub chunk: usize,
    /// Groups longer than `chunk`: indices into `uniq`.
    pub hot: Vec<i32>,
    /// `hot_chunks[h]..hot_chunks[h+1]` index `chunk_lo`/`chunk_hi` for `hot[h]`.
    pub hot_chunks: Vec<i32>,
    pub chunk_lo: Vec<i32>,
    pub chunk_hi: Vec<i32>,
    /// All ids, including out-of-range ones (dropped).
    pub n_ids: usize,
    /// Positions of the most frequent id and that id.
    pub hottest: (usize, i32),
}

impl IdGroups {
    /// Groups `ids` (flat, any shape) whose valid range is `0..rows`.
    pub fn new(ids: &[i32], rows: usize, chunk: usize) -> IdGroups {
        // Sorting (id, p) keys: pdqsort measured as fast as an 11-bit LSD radix sort here
        // (~3-6 ms for 196k ids on one core; the batch loader can overlap it).
        let mut keys: Vec<u64> = ids
            .iter()
            .enumerate()
            .filter(|(_, id)| **id >= 0 && (**id as usize) < rows)
            .map(|(p, &id)| ((id as u64) << 32) | p as u64)
            .collect();
        keys.sort_unstable();
        let mut g = IdGroups { chunk, n_ids: ids.len(), hot_chunks: vec![0], ..Default::default() };
        g.order = keys.iter().map(|&k| (k & 0xffff_ffff) as i32).collect();
        for (i, &k) in keys.iter().enumerate() {
            let id = (k >> 32) as i32;
            if g.uniq.last() != Some(&id) {
                g.uniq.push(id);
                g.offsets.push(i as i32);
            }
        }
        g.offsets.push(keys.len() as i32);
        for u in 0..g.uniq.len() {
            let (lo, hi) = (g.offsets[u] as usize, g.offsets[u + 1] as usize);
            if hi - lo > g.hottest.0 {
                g.hottest = (hi - lo, g.uniq[u]);
            }
            if chunk > 0 && hi - lo > chunk {
                g.hot.push(u as i32);
                for c in (lo..hi).step_by(chunk) {
                    g.chunk_lo.push(c as i32);
                    g.chunk_hi.push((c + chunk).min(hi) as i32);
                }
                g.hot_chunks.push(g.chunk_lo.len() as i32);
            }
        }
        g
    }

    /// Distinct ids over valid ids (1 = no duplicates).
    pub fn unique_ratio(&self) -> f64 {
        self.uniq.len() as f64 / self.order.len().max(1) as f64
    }

    pub fn upload(&self, gpu: &Gpu) -> Result<DeviceGroups> {
        let up = |v: &[i32]| -> Result<Tensor> {
            if v.is_empty() { gpu.zeros(&[1], DType::I32) } else { gpu.upload_i32(v, &[v.len()]) }
        };
        Ok(DeviceGroups {
            uniq: up(&self.uniq)?,
            offsets: up(&self.offsets)?,
            order: up(&self.order)?,
            hot: up(&self.hot)?,
            hot_chunks: up(&self.hot_chunks)?,
            chunk_lo: up(&self.chunk_lo)?,
            chunk_hi: up(&self.chunk_hi)?,
            n_uniq: self.uniq.len(),
            n_hot: self.hot.len(),
            n_chunks: self.chunk_lo.len(),
            chunk: self.chunk,
            n_ids: self.n_ids,
        })
    }
}

/// Device copy of [`IdGroups`].
pub struct DeviceGroups {
    uniq: Tensor,
    offsets: Tensor,
    order: Tensor,
    hot: Tensor,
    hot_chunks: Tensor,
    chunk_lo: Tensor,
    chunk_hi: Tensor,
    pub n_uniq: usize,
    pub n_hot: usize,
    pub n_chunks: usize,
    pub chunk: usize,
    pub n_ids: usize,
}

/// Where [`backward`] puts the table gradient.
#[derive(Clone, Copy)]
pub enum GradTarget<'a> {
    /// `[V, W]` F32, accumulated (`+=`).
    Dense(&'a Tensor),
    /// `[U, W]` F32 (`U = n_uniq`), overwritten; row `u` is the gradient of `uniq[u]`.
    Sparse(&'a Tensor),
}

const WARPS: usize = 8;
/// Warps of the hot-id combine block (`NG_HOT_WARPS`).
const HOT_WARPS: usize = 16;

/// Deterministic `dtable[id] += scale · Σ dout rows of id`: the gradient of [`gather`].
/// `dout` is `[T, L·W]` (concat) or `[T, W]` (sum), F32 or BF16.
#[allow(clippy::too_many_arguments)]
pub fn backward(gpu: &Gpu, groups: &DeviceGroups, dout: &Tensor, lookups: usize, w: usize, combine: Combine, scale: f32, target: GradTarget) -> Result<()> {
    assert!(w.is_multiple_of(4) && w <= 512);
    let t = groups.n_ids / lookups;
    let want = match combine {
        Combine::Concat => t * lookups * w,
        Combine::Sum => t * w,
    };
    assert_eq!(dout.numel(), want, "ngram: dout has {} elements, want {want}", dout.numel());
    let (dst, sparse) = match target {
        GradTarget::Dense(d) => {
            assert!(d.dtype() == DType::F32 && d.shape().len() == 2 && d.dim(1) == w, "ngram: dense grad must be F32 [V, W]");
            (d, 0)
        }
        GradTarget::Sparse(r) => {
            assert!(r.dtype() == DType::F32 && r.numel() == groups.n_uniq * w, "ngram: sparse grad must be F32 [U, W]");
            (r, 1)
        }
    };
    let g = sfx(dout, "dout");
    let sum = (combine == Combine::Sum) as i32;
    let blocks = |n: usize| n.div_ceil(WARPS) as u32;
    let threads = (32 * WARPS) as u32;
    let f = gpu.function(&MODULE, if g == "f32" { "ngram_bwd_direct_f32" } else { "ngram_bwd_direct_bf16" })?;
    gpu.launch(
        &f,
        (blocks(groups.n_uniq), 1, 1),
        (threads, 1, 1),
        0,
        &Args::new()
            .ptr(&groups.uniq)
            .ptr(&groups.offsets)
            .ptr(&groups.order)
            .ptr(dout)
            .ptr(dst)
            .i32(sparse)
            .i32(groups.n_uniq as i32)
            .i32(w as i32)
            .i32(lookups as i32)
            .i32(sum)
            .i32(groups.chunk as i32)
            .f32(scale),
    )?;
    if groups.n_hot == 0 {
        return Ok(());
    }
    let partial = gpu.empty(&[groups.n_chunks, w], DType::F32)?;
    let f = gpu.function(&MODULE, if g == "f32" { "ngram_bwd_chunks_f32" } else { "ngram_bwd_chunks_bf16" })?;
    gpu.launch(
        &f,
        (blocks(groups.n_chunks), 1, 1),
        (threads, 1, 1),
        0,
        &Args::new()
            .ptr(&groups.chunk_lo)
            .ptr(&groups.chunk_hi)
            .ptr(&groups.order)
            .ptr(dout)
            .ptr(&partial)
            .i32(groups.n_chunks as i32)
            .i32(w as i32)
            .i32(lookups as i32)
            .i32(sum),
    )?;
    let f = gpu.function(&MODULE, "ngram_bwd_hot")?;
    gpu.launch(
        &f,
        (groups.n_hot as u32, 1, 1),
        ((32 * HOT_WARPS) as u32, 1, 1),
        0,
        &Args::new()
            .ptr(&groups.hot)
            .ptr(&groups.hot_chunks)
            .ptr(&groups.uniq)
            .ptr(&partial)
            .ptr(dst)
            .i32(sparse)
            .i32(groups.n_hot as i32)
            .i32(w as i32)
            .f32(scale),
    )
}

// ------------------------------------------------------------------ test inputs

/// Qwen4-style hash parameters transcribed from HF `Qwen4MoeTextNGramEmbedding` (for the
/// checks; the model group owns the real one): per-layer splitmix64 multipliers, the
/// `(g+1)`-th prime after `base - 1` for global head `g`, offsets = running sum.
pub fn qwen4_like(vocab: u64, n: usize, heads: usize, base: u64, layer: u64, seed: u64, pad: i32) -> NgramHash {
    const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
    let splitmix = |mut v: u64| {
        v = v.wrapping_add(GAMMA);
        v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        v ^ (v >> 31)
    };
    let half = ((i64::MAX as u64) / vocab.max(1) / 2).max(1);
    let base_seed = seed.wrapping_add(10007u64.wrapping_mul(layer));
    let mult = (0..n).map(|i| 2 * (splitmix(base_seed.wrapping_add(GAMMA.wrapping_mul(i as u64 + 1))) % half) + 1).collect();
    let is_prime = |v: u64| v >= 2 && (v == 2 || (v % 2 == 1 && (3..).step_by(2).take_while(|d| d * d <= v).all(|d| !v.is_multiple_of(d))));
    let l = (n - 1) * heads;
    let (mut modulus, mut offset) = (Vec::new(), Vec::new());
    let mut total = 0u64;
    for h in 0..l {
        let g = layer as usize * l + h;
        let mut p = base - 1;
        for _ in 0..=g {
            p += 1;
            while !is_prime(p) {
                p += 1;
            }
        }
        modulus.push(p);
        offset.push(total);
        total += p;
    }
    NgramHash { n, heads, pad, mult, modulus, offset }
}

/// Token streams for checks and benches: Zipf-like corpus tokens (`s ≈ 1.1` over `vocab`).
pub fn corpus_tokens(n: usize, vocab: usize, seed: u64) -> Vec<i32> {
    let u = rand_vec(n, seed, 1.0);
    // Inverse CDF of a continuous Zipf on [1, vocab]: rank = vocab^x, x uniform in [0, 1).
    u.iter().map(|&x| (((vocab as f64).powf((x as f64 + 1.0) / 2.0)) as usize).clamp(1, vocab) as i32 - 1).collect()
}

/// Id patterns of the YAML `embeddings.id_patterns`: `corpus` (hashes of Zipf tokens in
/// packed documents), `uniform` (ids uniform over the table) and `hot` (uniform, but 30%
/// of lookups hit one row and 10% one of 16 rows).
pub fn id_pattern(pattern: &str, h: &NgramHash, t: usize, positions: &[i32], seed: u64) -> Vec<i32> {
    let rows = h.rows() as usize;
    let l = h.lookups();
    match pattern {
        "corpus" => h.host_ids(&corpus_tokens(t, 248_320, seed), positions, None),
        "uniform" | "hot" => {
            let u = rand_vec(t * l, seed, 1.0);
            let mut ids: Vec<i32> = u.iter().map(|&x| (((x as f64 + 1.0) / 2.0 * rows as f64) as usize).min(rows - 1) as i32).collect();
            if pattern == "hot" {
                let v = rand_vec(t * l, seed + 1, 1.0);
                for (i, id) in ids.iter_mut().enumerate() {
                    let p = (v[i] + 1.0) / 2.0;
                    if p < 0.3 {
                        *id = (rows / 2) as i32;
                    } else if p < 0.4 {
                        *id = ((i % 16) * (rows / 17)) as i32;
                    }
                }
            }
            ids
        }
        p => panic!("unknown id pattern {p}"),
    }
}

// ------------------------------------------------------------------ checks

fn cpu_gather(ids: &[i32], l: usize, table: &[f32], w: usize, combine: Combine, scale: f64) -> Vec<f32> {
    let v = table.len() / w;
    let t = ids.len() / l;
    let mut out = vec![0f64; if combine == Combine::Sum { t * w } else { t * l * w }];
    for (p, &id) in ids.iter().enumerate() {
        if id < 0 || id as usize >= v {
            continue;
        }
        let row = if combine == Combine::Sum { p / l } else { p };
        for c in 0..w {
            out[row * w + c] += scale * table[id as usize * w + c] as f64;
        }
    }
    out.iter().map(|&x| x as f32).collect()
}

/// Dense f64 reference gradient `[V, W]`.
fn cpu_backward(ids: &[i32], l: usize, dout: &[f32], w: usize, v: usize, combine: Combine, scale: f64) -> Vec<f64> {
    let mut g = vec![0f64; v * w];
    for (p, &id) in ids.iter().enumerate() {
        if id < 0 || id as usize >= v {
            continue;
        }
        let row = if combine == Combine::Sum { p / l } else { p };
        for c in 0..w {
            g[id as usize * w + c] += scale * dout[row * w + c] as f64;
        }
    }
    g
}

fn q(v: &[f32], dt: DType) -> Vec<f32> {
    match dt {
        DType::BF16 => v.iter().map(|&x| crate::gpu::round_bf16(x)).collect(),
        _ => v.to_vec(),
    }
}

/// A hash with small primes (reduced table) of the given geometry.
fn reduced(n: usize, heads: usize, base: u64, pad: i32) -> NgramHash {
    qwen4_like(248_320, n, heads, base, 0, 1234, pad)
}

fn hf_ids(gpu: &Gpu) -> Result<CheckReport> {
    use crate::ops::residual::streams::fixture::Fixture;
    use crate::registry::packed::DocLayout;
    let f = Fixture::parse(include_str!("hf_qwen4_ids.txt"));
    let tokens = f.i32("tokens");
    let s = tokens.len();
    let layout = DocLayout::from_tokens(&tokens, 1, s, Some(7));
    let lens: Vec<usize> = f.get("lengths").iter().map(|&v| v as usize).collect();
    let mut rep = CheckReport::new(format!("HF Qwen4MoeTextNGramEmbedding ids: vocab 248320, N=3, 8 heads, base 2e7, eos docs {lens:?}"));
    rep.passed &= layout.lengths == lens;
    let gt = gpu.upload_i32(&tokens, &[s])?;
    let gp = gpu.upload_i32(&layout.positions, &[s])?;
    for layer in 0..2u64 {
        let want = f.i32(&format!("ids{layer}"));
        let h = qwen4_like(248_320, 3, 8, 20_000_000, layer, 1234, 7);
        let fixture_params = NgramHash {
            n: 3,
            heads: 8,
            pad: 7,
            mult: f.u64(&format!("mult{layer}")),
            modulus: f.u64(&format!("mod{layer}")),
            offset: f.u64(&format!("off{layer}")),
        };
        rep.passed &= h == fixture_params;
        let host = h.host_ids(&tokens, &layout.positions, None);
        let ids = gpu.empty(&[s, 16], DType::I32)?;
        hash(gpu, &gt, &gp, None, &h.upload(gpu)?, &ids)?;
        let dev = gpu.to_vec_i32(&ids)?;
        // Compare as f32 of the exact difference (ids exceed f32's exact range).
        let diff = |a: &[i32]| a.iter().zip(&want).map(|(x, y)| (*x as i64 - *y as i64) as f32).collect::<Vec<_>>();
        let zeros = vec![0f32; want.len()];
        rep.compare(&format!("layer {layer} host ids - HF"), &diff(&host), &zeros, 0.0, 0.0);
        rep.compare(&format!("layer {layer} device ids - HF"), &diff(&dev), &zeros, 0.0, 0.0);
    }
    rep.note = "hash parameters (multipliers, primes, offsets) equal HF buffers".into();
    Ok(rep)
}

fn contexts_case(gpu: &Gpu) -> Result<CheckReport> {
    use crate::registry::packed::{DocLayout, YAML_DOC_LENGTHS};
    let layout = DocLayout::single_row(&YAML_DOC_LENGTHS);
    let t = layout.s;
    let tokens = corpus_tokens(t, 1000, 5);
    let map: Vec<i32> = (0..1000).map(|i| (i * 7 + 3) % 500).collect();
    let mut rep = CheckReport::new("contexts + hash vs host, YAML packed docs, N=4, H=8, token map (Engram-style)");
    let h = NgramHash { n: 4, ..reduced(4, 8, 10_007, 499) };
    let gt = gpu.upload_i32(&tokens, &[t])?;
    let gp = gpu.upload_i32(&layout.positions, &[t])?;
    let gm = gpu.upload_i32(&map, &[1000])?;
    let ctx = gpu.empty(&[t, 4], DType::I32)?;
    contexts(gpu, &gt, &gp, Some(&gm), 4, 499, &ctx)?;
    let want = h.host_contexts(&tokens, &layout.positions, Some(&map));
    let to_f = |v: Vec<i32>| v.into_iter().map(|x| x as f32).collect::<Vec<_>>();
    rep.compare("ctx", &to_f(gpu.to_vec_i32(&ctx)?), &to_f(want.clone()), 0.0, 0.0);
    // No context slot reaches before its document start.
    let gs = layout.global_doc_start();
    let mut ok = true;
    for tt in 0..t {
        for k in 0..4 {
            let inside = tt >= k && tt - k >= gs[tt] as usize;
            ok &= inside || want[tt * 4 + k] == 499;
        }
    }
    rep.passed &= ok;
    let ids = gpu.empty(&[t, h.lookups()], DType::I32)?;
    hash(gpu, &gt, &gp, Some(&gm), &h.upload(gpu)?, &ids)?;
    rep.compare("ids", &to_f(gpu.to_vec_i32(&ids)?), &to_f(h.host_ids(&tokens, &layout.positions, Some(&map))), 0.0, 0.0);
    Ok(rep)
}

/// Gather + backward vs CPU f64 for one geometry, id pattern and dtype.
#[allow(clippy::too_many_arguments)]
fn lookup_case(gpu: &Gpu, label: &str, t: usize, n: usize, heads: usize, w: usize, base: u64, pattern: &str, tdt: DType, gdt: DType, combine: Combine) -> Result<CheckReport> {
    use crate::registry::packed::{DocLayout, YAML_DOC_LENGTHS};
    let h = reduced(n, heads, base, 0);
    let l = h.lookups();
    let v = h.rows() as usize;
    // Packed YAML documents repeated to fill T.
    let mut lens = Vec::new();
    while lens.iter().sum::<usize>() < t {
        lens.extend(YAML_DOC_LENGTHS.iter().copied());
    }
    let layout = DocLayout::rows(&lens, lens.iter().sum());
    let mut ids = id_pattern(pattern, &h, t, &layout.positions[..t], 31 + t as u64);
    ids[0] = -1; // out of range: zero row, no gradient
    ids[l + 1] = v as i32;
    let groups = IdGroups::new(&ids, v, DEFAULT_CHUNK);
    let mut rep = CheckReport::new(format!(
        "{label} {pattern} T={t} L={l} W={w} V={v} table={tdt} grad={gdt} {combine:?}: unique {:.3}, hottest {} updates, {} hot ids",
        groups.unique_ratio(),
        groups.hottest.0,
        groups.hot.len()
    ));
    let table = q(&rand_vec(v * w, 41, 1.0), tdt);
    let gtab = gpu.upload(&table, &[v, w], tdt)?;
    let gids = gpu.upload_i32(&ids, &[t, l])?;
    let scale = 0.5f32;
    let ow = if combine == Combine::Sum { t * w } else { t * l * w };
    for od in [DType::F32, DType::BF16] {
        let out = gpu.empty(&[ow], od)?;
        gather(gpu, &gids, l, &gtab, combine, scale, &out)?;
        let want = cpu_gather(&ids, l, &table, w, combine, scale as f64);
        let rtol = if od == DType::BF16 { 8e-3 } else { 1e-6 };
        rep.compare(&format!("out {od}"), &gpu.to_vec_f32(&out)?, &want, 1e-6, rtol);
    }
    let dout = q(&rand_vec(ow, 42, 1.0), gdt);
    let gdo = gpu.upload(&dout, &[ow], gdt)?;
    let want = cpu_backward(&ids, l, &dout, w, v, combine, scale as f64);
    let base_g = rand_vec(v * w, 43, 0.1);
    let dg = gpu.upload_f32(&base_g, &[v, w])?;
    let dgroups = groups.upload(gpu)?;
    backward(gpu, &dgroups, &gdo, l, w, combine, scale, GradTarget::Dense(&dg))?;
    let wd: Vec<f32> = want.iter().zip(&base_g).map(|(a, b)| (a + *b as f64) as f32).collect();
    let got = gpu.to_vec_f32(&dg)?;
    rep.compare("dtable dense (+=, chunked hot rows)", &got, &wd, 2e-3, 1e-4);
    // Sparse rows equal the dense gradient's rows of the distinct ids.
    let rows = gpu.empty(&[groups.uniq.len().max(1), w], DType::F32)?;
    let rows = if groups.uniq.is_empty() { rows } else { rows.narrow0(0, groups.uniq.len()) };
    backward(gpu, &dgroups, &gdo, l, w, combine, scale, GradTarget::Sparse(&rows))?;
    let ws: Vec<f32> = groups.uniq.iter().flat_map(|&id| want[id as usize * w..(id as usize + 1) * w].iter().map(|&x| x as f32)).collect();
    rep.compare("rows sparse", &gpu.to_vec_f32(&rows)?, &ws, 2e-3, 1e-4);
    // Without chunking (one warp per id): same values; repeated runs are bitwise equal.
    let plain = IdGroups::new(&ids, v, 0).upload(gpu)?;
    let mut runs = Vec::new();
    for g in [&plain, &plain, &dgroups] {
        let d = gpu.zeros(&[v, w], DType::F32)?;
        backward(gpu, g, &gdo, l, w, combine, scale, GradTarget::Dense(&d))?;
        runs.push(gpu.to_vec_f32(&d)?);
    }
    // One warp sums up to ~59k hot-row positions sequentially in F32: looser bound.
    rep.compare("unchunked dense", &runs[0], &want.iter().map(|&x| x as f32).collect::<Vec<_>>(), 1e-2, 1e-4);
    rep.compare("unchunked run-to-run", &runs[1], &runs[0], 0.0, 0.0);
    let d2 = gpu.upload_f32(&base_g, &[v, w])?;
    backward(gpu, &dgroups, &gdo, l, w, combine, scale, GradTarget::Dense(&d2))?;
    rep.compare("chunked run-to-run", &gpu.to_vec_f32(&d2)?, &got, 0.0, 0.0);
    Ok(rep)
}

/// C154: hashes, rows and gradients of each document alone equal the packed run, and
/// replacing a document's tokens leaves every other document's ids and rows unchanged.
fn isolation_case(gpu: &Gpu, n: usize, heads: usize, w: usize) -> Result<CheckReport> {
    use crate::registry::packed::{DocLayout, YAML_DOC_LENGTHS, isolation};
    let layout = DocLayout::single_row(&YAML_DOC_LENGTHS);
    let t = layout.s;
    let h = reduced(n, heads, 1009, 0);
    let (l, v) = (h.lookups(), h.rows() as usize);
    let ta = corpus_tokens(t, 248_320, 61);
    let tb = corpus_tokens(t, 248_320, 62);
    let table = rand_vec(v * w, 63, 1.0);
    let gtab = gpu.upload_f32(&table, &[v, w])?;
    let dh = h.upload(gpu)?;
    let dout = rand_vec(t * l * w, 64, 1.0);
    let name = format!("isolation: hash + gather + bwd, YAML packed docs T={t}, N={n} H={heads} W={w}");
    isolation::check(&name, &layout, isolation::Tolerance::exact(1e-4, 1e-5), None, |run| {
        let m = run.tokens.len();
        let toks: Vec<i32> = run.tokens.iter().zip(&run.alt).map(|(&i, &a)| if a { tb[i] } else { ta[i] }).collect();
        let gt = gpu.upload_i32(&toks, &[m])?;
        let gp = gpu.upload_i32(&run.layout.positions, &[m])?;
        let ids = gpu.empty(&[m, l], DType::I32)?;
        hash(gpu, &gt, &gp, None, &dh, &ids)?;
        let out = gpu.empty(&[m * l * w], DType::F32)?;
        gather(gpu, &ids, l, &gtab, Combine::Concat, 1.0, &out)?;
        let idv = gpu.to_vec_i32(&ids)?;
        let dsub: Vec<f32> = run.tokens.iter().flat_map(|&i| dout[i * l * w..(i + 1) * l * w].iter().copied()).collect();
        let gdo = gpu.upload_f32(&dsub, &[m * l * w])?;
        let dg = gpu.zeros(&[v, w], DType::F32)?;
        backward(gpu, &IdGroups::new(&idv, v, DEFAULT_CHUNK).upload(gpu)?, &gdo, l, w, Combine::Concat, 1.0, GradTarget::Dense(&dg))?;
        // Ids exceed f32's exact range: split into 16-bit halves.
        let idf: Vec<f32> = idv.iter().flat_map(|&x| [(x >> 16) as f32, (x & 0xffff) as f32]).collect();
        Ok(vec![
            isolation::Output::per_token("ids", idf),
            isolation::Output::per_token("rows", gpu.to_vec_f32(&out)?),
            isolation::Output::summed("dtable", gpu.to_vec_f32(&dg)?),
        ])
    })
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    use DType::{BF16, F32};
    let mut reps = vec![hf_ids(gpu)?, contexts_case(gpu)?];
    // Qwen4: N=3, 8 heads -> 16 lookups of 128; DeepSeek Engram: N=3, 12 heads -> 24 of 256
    // (head split assumed; the table width and lookups per token are the YAML's).
    for &(label, t, n, heads, w, base) in &[("qwen4", 2048usize, 3usize, 8usize, 128usize, 20_011u64), ("deepseek", 2048, 3, 12, 256, 10_007)] {
        for pattern in ["corpus", "uniform", "hot"] {
            reps.push(lookup_case(gpu, label, t, n, heads, w, base, pattern, BF16, BF16, Combine::Concat)?);
        }
        reps.push(lookup_case(gpu, label, t, n, heads, w, base, "hot", F32, F32, Combine::Sum)?);
    }
    reps.push(lookup_case(gpu, "qwen4", 8192, 3, 8, 128, 20_011, "corpus", BF16, F32, Combine::Concat)?);
    reps.push(lookup_case(gpu, "deepseek", 8192, 3, 12, 256, 10_007, "hot", BF16, BF16, Combine::Concat)?);
    reps.push(lookup_case(gpu, "odd", 37, 4, 3, 12, 101, "uniform", F32, BF16, Combine::Sum)?);
    reps.push(isolation_case(gpu, 3, 8, 16)?);
    reps.push(isolation_case(gpu, 4, 6, 8)?);
    Ok(reps)
}

// ------------------------------------------------------------------ bench

/// Hash, gather and backward of the Qwen4 (16×128) and DeepSeek Engram (24×256) shapes on
/// a reduced local table (`P` rows per head, default 1 000 003 → 16M / 24M rows), at
/// `T` ∈ {2048, 8192} (or `T=`), id patterns corpus / uniform / hot, BF16 table and
/// gradients. The shape string carries the unique-row ratio and hottest-row count.
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    use crate::registry::packed::{DocLayout, YAML_DOC_LENGTHS};
    let ts: Vec<usize> = match args.get("T", 0) {
        0 => vec![2048, 8192],
        t => vec![t],
    };
    let per_head = args.get("P", 1_000_003) as u64;
    let models: Vec<(&str, usize, usize)> = match args.get("M", 0) {
        1 => vec![("qwen4", 8, 128)],
        2 => vec![("deepseek", 12, 256)],
        _ => vec![("qwen4", 8, 128), ("deepseek", 12, 256)],
    };
    let mut out = Vec::new();
    for (model, heads, w) in models {
        let h = reduced(3, heads, per_head, 0);
        let (l, v) = (h.lookups(), h.rows() as usize);
        let table = gpu.zeros(&[v, w], DType::BF16)?;
        let dtab = gpu.zeros(&[v, w], DType::F32)?;
        let dh = h.upload(gpu)?;
        for &t in &ts {
            let mut lens = Vec::new();
            while lens.iter().sum::<usize>() < t {
                lens.extend(YAML_DOC_LENGTHS.iter().copied());
            }
            let layout = DocLayout::rows(&lens, lens.iter().sum());
            let pos = &layout.positions[..t];
            let tokens = corpus_tokens(t, 248_320, 7);
            let gt = gpu.upload_i32(&tokens, &[t])?;
            let gp = gpu.upload_i32(pos, &[t])?;
            let ids = gpu.empty(&[t, l], DType::I32)?;
            let (wu, it) = (args.warmup, args.iters);
            let shape = format!("{model} T={t} L={l} W={w} V={v} (reduced: {per_head}/head)");
            out.push(BenchReport { name: "hash (contexts + ids)".into(), shape: shape.clone(), samples_ms: time_iters(gpu, wu, it, || hash(gpu, &gt, &gp, None, &dh, &ids))?, flops: 0.0, bytes: (t * 8 + t * l * 4) as f64 });
            let o = gpu.empty(&[t * l * w], DType::BF16)?;
            let gout = gpu.upload(&rand_vec(t * l * w, 9, 1.0), &[t * l * w], DType::BF16)?;
            for pattern in ["corpus", "uniform", "hot"] {
                let idv = id_pattern(pattern, &h, t, pos, 11);
                let gids = gpu.upload_i32(&idv, &[t, l])?;
                let t0 = std::time::Instant::now();
                let groups = IdGroups::new(&idv, v, DEFAULT_CHUNK);
                let host_ms = t0.elapsed().as_secs_f64() * 1e3;
                let plain = IdGroups::new(&idv, v, 0);
                let shape = format!("{shape} {pattern}: unique {:.4} hottest {} hot_ids {}", groups.unique_ratio(), groups.hottest.0, groups.hot.len());
                let nl = (t * l) as f64;
                let row = (w * 2) as f64;
                out.push(BenchReport { name: format!("gather concat {pattern}"), shape: shape.clone(), samples_ms: time_iters(gpu, wu, it, || gather(gpu, &gids, l, &table, Combine::Concat, 1.0, &o))?, flops: 0.0, bytes: nl * (4.0 + 2.0 * row) });
                let dg = groups.upload(gpu)?;
                let dp = plain.upload(gpu)?;
                let u = groups.uniq.len() as f64;
                let bwd_bytes = nl * (4.0 + row) + u * (w * 8) as f64 + u * 8.0;
                out.push(BenchReport { name: format!("bwd dense chunked {pattern}"), shape: shape.clone(), samples_ms: time_iters(gpu, wu, it, || backward(gpu, &dg, &gout, l, w, Combine::Concat, 1.0, GradTarget::Dense(&dtab)))?, flops: 0.0, bytes: bwd_bytes });
                out.push(BenchReport { name: format!("bwd dense one-warp-per-id {pattern}"), shape: shape.clone(), samples_ms: time_iters(gpu, wu, it, || backward(gpu, &dp, &gout, l, w, Combine::Concat, 1.0, GradTarget::Dense(&dtab)))?, flops: 0.0, bytes: bwd_bytes });
                let rows = gpu.empty(&[groups.uniq.len(), w], DType::F32)?;
                out.push(BenchReport { name: format!("bwd sparse rows {pattern}"), shape: shape.clone(), samples_ms: time_iters(gpu, wu, it, || backward(gpu, &dg, &gout, l, w, Combine::Concat, 1.0, GradTarget::Sparse(&rows)))?, flops: 0.0, bytes: nl * (4.0 + row) + u * (w * 4) as f64 + u * 8.0 });
                out.push(BenchReport { name: format!("host grouping (sort) {pattern}"), shape, samples_ms: vec![host_ms], flops: 0.0, bytes: 0.0 });
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::residual::streams::fixture::Fixture;
    use crate::registry::packed::DocLayout;

    #[test]
    fn host_hash_matches_hf_fixture() {
        let f = Fixture::parse(include_str!("hf_qwen4_ids.txt"));
        let tokens = f.i32("tokens");
        let layout = DocLayout::from_tokens(&tokens, 1, tokens.len(), Some(7));
        for layer in 0..2 {
            let h = qwen4_like(248_320, 3, 8, 20_000_000, layer, 1234, 7);
            assert_eq!(h.mult, f.u64(&format!("mult{layer}")));
            assert_eq!(h.modulus, f.u64(&format!("mod{layer}")));
            assert_eq!(h.offset, f.u64(&format!("off{layer}")));
            assert_eq!(h.host_ids(&tokens, &layout.positions, None), f.i32(&format!("ids{layer}")));
        }
    }

    #[test]
    fn grouping_matches_definition() {
        for (n, rows) in [(5000usize, 3usize), (20000, 70_000), (30000, 24_003_916), (0, 10), (7, 1)] {
            let ids: Vec<i32> = rand_vec(n, n as u64 + 1, 1.0).iter().map(|&x| (((x + 1.0) * 0.5 * rows as f32) as i32).min(rows as i32 - 1) - (n % 3 == 0) as i32).collect();
            let g = IdGroups::new(&ids, rows, 8);
            let mut want: Vec<i32> = (0..n as i32).filter(|&p| (0..rows as i32).contains(&ids[p as usize])).collect();
            want.sort_by_key(|&p| (ids[p as usize], p));
            assert_eq!(g.order, want, "n={n} rows={rows}");
            let mut u: Vec<i32> = want.iter().map(|&p| ids[p as usize]).collect();
            u.dedup();
            assert_eq!(g.uniq, u);
        }
    }

    #[test]
    fn groups_sorted_and_chunked() {
        let ids: Vec<i32> = (0..1000).map(|i| if i % 3 == 0 { 5 } else { (i * 7919) % 97 - 1 }).collect();
        let g = IdGroups::new(&ids, 90, 16);
        let mut want: Vec<i32> = (0..ids.len() as i32).filter(|&p| (0..90).contains(&ids[p as usize])).collect();
        want.sort_by_key(|&p| (ids[p as usize], p));
        assert_eq!(g.order, want);
        assert_eq!(g.hottest.1, 5);
        for (h, &u) in g.hot.iter().enumerate() {
            let (lo, hi) = (g.offsets[u as usize], g.offsets[u as usize + 1]);
            let cs = g.hot_chunks[h] as usize..g.hot_chunks[h + 1] as usize;
            assert_eq!(g.chunk_lo[cs.start], lo);
            assert_eq!(g.chunk_hi[cs.end - 1], hi);
            assert!(cs.clone().all(|c| g.chunk_hi[c] - g.chunk_lo[c] <= 16));
        }
        assert!(g.unique_ratio() < 1.0);
    }

    #[test]
    fn contexts_stay_in_documents() {
        let layout = DocLayout::single_row(&[1, 2, 5]);
        let h = NgramHash { n: 3, heads: 1, pad: -9, mult: vec![1, 3, 5], modulus: vec![7, 11], offset: vec![0, 7] };
        let toks: Vec<i32> = (10..18).collect();
        let c = h.host_contexts(&toks, &layout.positions, None);
        assert_eq!(&c[..3], &[10, -9, -9]);
        assert_eq!(&c[3..9], &[11, -9, -9, 12, 11, -9]);
        assert_eq!(&c[21..24], &[17, 16, 15]);
    }
}

#[cfg(test)]
mod timing {
    /// `cargo test --release -p kestrel-cuda grouping_time -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn grouping_time() {
        use super::*;
        let h = reduced(3, 12, 1_000_003, 0);
        let pos: Vec<i32> = (0..8192).map(|i| i % 512).collect();
        for pat in ["corpus", "uniform", "hot"] {
            let ids = id_pattern(pat, &h, 8192, &pos, 11);
            let t0 = std::time::Instant::now();
            let g = IdGroups::new(&ids, h.rows() as usize, DEFAULT_CHUNK);
            let radix = t0.elapsed();
            let t0 = std::time::Instant::now();
            let mut k: Vec<u64> = ids.iter().enumerate().map(|(p, &id)| ((id as u64) << 32) | p as u64).collect();
            k.sort_unstable();
            println!("{pat}: radix grouping {:?}, sort_unstable alone {:?}, uniq {}", radix, t0.elapsed(), g.uniq.len());
        }
    }
}

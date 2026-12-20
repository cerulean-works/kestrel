//! `position/rope`: rotary position embedding on q and k, fused with the head split.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `q` | `[B*S, Hq*Dh]` | T |
//! | in | `k`, `v` | `[B*S, Hkv*Dh]` | T |
//! | in | `pos` (position of each token, reset per document) | `[B*S]` | I32 |
//! | in | [`RopeTable`] cos/sin | `[max_pos, rot/2]` | F32 |
//! | out | `Q` | `[B, Hq, S, Dh]` | T |
//! | out | `K`, `V` | `[B, Hkv, S, Dh]` | T |
//!
//! `rot` rotated dims (`rot = Dh` full RoPE; less for partial RoPE). No saved state:
//! backward needs only `pos` and the table.

use crate::gpu::{Args, DType, Gpu, KernelModule, Result, Tensor};
use crate::registry::{CheckReport, OpEntry, rand_vec};

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "rope.cu",
    source: include_str!("rope.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "RoPE on q,k + split heads: [B*S,H*Dh] T -> [B,H,S,Dh] T; pos I32 [B*S]; cos/sin F32 [max_pos,rot/2]",
    modules: &[&MODULE],
    check: Some(check),
    bench: None,
};

/// Precomputed cos/sin of `pos * inv_freq[j]`, `inv_freq[j] = 1 / theta^(2j/rot)`,
/// evaluated as Hugging Face does (FP32 inverse frequencies and products).
pub struct RopeTable {
    pub cos: Tensor,
    pub sin: Tensor,
    pub rot: usize,
    pub max_pos: usize,
}

/// Host values of the table, `(cos, sin)`, each `[max_pos, rot/2]`.
pub fn table_values(theta: f64, rot: usize, max_pos: usize) -> (Vec<f32>, Vec<f32>) {
    let half = rot / 2;
    let inv: Vec<f32> = (0..half)
        .map(|j| 1.0f32 / (theta as f32).powf((2 * j) as f32 / rot as f32))
        .collect();
    let mut c = Vec::with_capacity(max_pos * half);
    let mut s = Vec::with_capacity(max_pos * half);
    for p in 0..max_pos {
        for &f in &inv {
            let a = (p as f32 * f) as f64;
            c.push(a.cos() as f32);
            s.push(a.sin() as f32);
        }
    }
    (c, s)
}

impl RopeTable {
    pub fn new(gpu: &Gpu, theta: f64, rot: usize, max_pos: usize) -> Result<RopeTable> {
        assert!(rot.is_multiple_of(2), "rot must be even");
        let (c, s) = table_values(theta, rot, max_pos);
        Ok(RopeTable {
            cos: gpu.upload_f32(&c, &[max_pos, rot / 2])?,
            sin: gpu.upload_f32(&s, &[max_pos, rot / 2])?,
            rot,
            max_pos,
        })
    }
}

fn name(fwd: bool, dt: DType) -> &'static str {
    match (fwd, dt) {
        (true, DType::F32) => "rope_qkv_fwd_f32",
        (true, DType::BF16) => "rope_qkv_fwd_bf16",
        (false, DType::F32) => "rope_qkv_bwd_f32",
        (false, DType::BF16) => "rope_qkv_bwd_bf16",
        _ => panic!("rope: unsupported dtype {dt}"),
    }
}

/// Head geometry: `(batch, seq, q heads, kv heads, head dim)`.
#[derive(Clone, Copy, Debug)]
pub struct Heads {
    pub b: usize,
    pub s: usize,
    pub hq: usize,
    pub hkv: usize,
    pub dh: usize,
}

#[allow(clippy::too_many_arguments)]
fn run(gpu: &Gpu, fwd: bool, g: Heads, table: &RopeTable, pos: &Tensor, ins: [&Tensor; 3], outs: [&Tensor; 3]) -> Result<()> {
    let dt = ins[0].dtype();
    assert_eq!(ins[0].numel(), g.b * g.s * g.hq * g.dh);
    assert_eq!(ins[1].numel(), g.b * g.s * g.hkv * g.dh);
    assert_eq!(pos.numel(), g.b * g.s);
    assert!(table.rot <= g.dh);
    let f = gpu.function(&MODULE, name(fwd, dt))?;
    let threads = ((g.hq * g.dh).div_ceil(32) * 32).clamp(64, 256) as u32;
    gpu.launch(
        &f,
        ((g.b * g.s) as u32, 1, 1),
        (threads, 1, 1),
        0,
        &Args::new()
            .ptr(ins[0])
            .ptr(ins[1])
            .ptr(ins[2])
            .ptr(&table.cos)
            .ptr(&table.sin)
            .ptr(pos)
            .ptr(outs[0])
            .ptr(outs[1])
            .ptr(outs[2])
            .i32(g.s as i32)
            .i32(g.hq as i32)
            .i32(g.hkv as i32)
            .i32(g.dh as i32)
            .i32(table.rot as i32),
    )
}

/// Returns `(Q, K, V)` in `[B, H, S, Dh]`.
pub fn forward(gpu: &Gpu, g: Heads, table: &RopeTable, pos: &Tensor, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
    let dt = q.dtype();
    let qq = gpu.empty(&[g.b, g.hq, g.s, g.dh], dt)?;
    let kk = gpu.empty(&[g.b, g.hkv, g.s, g.dh], dt)?;
    let vv = gpu.empty(&[g.b, g.hkv, g.s, g.dh], dt)?;
    run(gpu, true, g, table, pos, [q, k, v], [&qq, &kk, &vv])?;
    Ok((qq, kk, vv))
}

/// Returns `(dq, dk, dv)` in `[B*S, H*Dh]` from gradients in `[B, H, S, Dh]`.
pub fn backward(gpu: &Gpu, g: Heads, table: &RopeTable, pos: &Tensor, dq_h: &Tensor, dk_h: &Tensor, dv_h: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
    let dt = dq_h.dtype();
    let dq = gpu.empty(&[g.b * g.s, g.hq * g.dh], dt)?;
    let dk = gpu.empty(&[g.b * g.s, g.hkv * g.dh], dt)?;
    let dv = gpu.empty(&[g.b * g.s, g.hkv * g.dh], dt)?;
    run(gpu, false, g, table, pos, [dq_h, dk_h, dv_h], [&dq, &dk, &dv])?;
    Ok((dq, dk, dv))
}

/// CPU reference of the rotation of one head vector at position `p`.
pub fn cpu_rotate(x: &[f32], c: &[f32], s: &[f32], rot: usize, inverse: bool) -> Vec<f32> {
    let half = rot / 2;
    (0..x.len())
        .map(|i| {
            if i >= rot {
                x[i]
            } else if i < half {
                if inverse { x[i] * c[i] + x[i + half] * s[i] } else { x[i] * c[i] - x[i + half] * s[i] }
            } else if inverse {
                x[i] * c[i - half] - x[i - half] * s[i - half]
            } else {
                x[i] * c[i - half] + x[i - half] * s[i - half]
            }
        })
        .collect()
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    let mut out = Vec::new();
    for &(rot, dt) in &[(64usize, DType::F32), (32, DType::F32), (64, DType::BF16)] {
        let g = Heads { b: 2, s: 37, hq: 4, hkv: 2, dh: 64 };
        let t = g.b * g.s;
        let q = rand_vec(t * g.hq * g.dh, 1, 1.0);
        let k = rand_vec(t * g.hkv * g.dh, 2, 1.0);
        let v = rand_vec(t * g.hkv * g.dh, 3, 1.0);
        // Positions restart at a document boundary inside the second row.
        let pos: Vec<i32> = (0..t).map(|i| if i < g.s { i as i32 } else { ((i - g.s) % 20) as i32 }).collect();
        let table = RopeTable::new(gpu, 10000.0, rot, 64)?;
        let (cv, sv) = table_values(10000.0, rot, 64);
        let gq = gpu.upload(&q, &[t, g.hq * g.dh], dt)?;
        let gk = gpu.upload(&k, &[t, g.hkv * g.dh], dt)?;
        let gv = gpu.upload(&v, &[t, g.hkv * g.dh], dt)?;
        let gp = gpu.upload_i32(&pos, &[t])?;
        let (qq, kk, vv) = forward(gpu, g, &table, &gp, &gq, &gk, &gv)?;
        let (dq, dk, dv) = backward(gpu, g, &table, &gp, &qq, &kk, &vv)?;
        let rnd = |x: &[f32]| -> Vec<f32> {
            if dt == DType::BF16 { x.iter().map(|&v| crate::gpu::round_bf16(v)).collect() } else { x.to_vec() }
        };
        let (q, k, v) = (rnd(&q), rnd(&k), rnd(&v));
        let half = rot / 2;
        let mut want_q = vec![0f32; q.len()];
        let mut want_k = vec![0f32; k.len()];
        let mut want_v = vec![0f32; v.len()];
        for ti in 0..t {
            let (b, s) = (ti / g.s, ti % g.s);
            let p = pos[ti] as usize;
            let (c, sn) = (&cv[p * half..(p + 1) * half], &sv[p * half..(p + 1) * half]);
            for (src, dst, heads, r) in [(&q, &mut want_q, g.hq, rot), (&k, &mut want_k, g.hkv, rot), (&v, &mut want_v, g.hkv, 0)] {
                for h in 0..heads {
                    let x = &src[(ti * heads + h) * g.dh..(ti * heads + h + 1) * g.dh];
                    let y = cpu_rotate(x, c, sn, r, false);
                    let o = ((b * heads + h) * g.s + s) * g.dh;
                    dst[o..o + g.dh].copy_from_slice(&y);
                }
            }
        }
        let tol = if dt == DType::BF16 { 8e-3 } else { 1e-6 };
        let mut r = CheckReport::new(format!("rot={rot} {dt} Hq=4 Hkv=2 Dh=64"));
        r.compare("Q", &gpu.to_vec_f32(&qq)?, &want_q, 1e-6, tol);
        r.compare("K", &gpu.to_vec_f32(&kk)?, &want_k, 1e-6, tol);
        r.compare("V", &gpu.to_vec_f32(&vv)?, &want_v, 0.0, 0.0);
        // Rotation is orthogonal: backward(forward(x)) = x up to rounding.
        // The inverse rotation of a rounded rotation: two roundings of values up to |x|max,
        // so the absolute error is bounded by 2 ulps of the largest element.
        let (atol2, tol2) = if dt == DType::BF16 { (2.0 * 2f64.powi(-8) * 2.0, 1.6e-2) } else { (1e-5, 1e-5) };
        r.compare("bwd(fwd(q))", &gpu.to_vec_f32(&dq)?, &q, atol2, tol2);
        r.compare("bwd(fwd(k))", &gpu.to_vec_f32(&dk)?, &k, atol2, tol2);
        r.compare("bwd(fwd(v))", &gpu.to_vec_f32(&dv)?, &v, 0.0, 0.0);
        out.push(r);
    }
    Ok(out)
}

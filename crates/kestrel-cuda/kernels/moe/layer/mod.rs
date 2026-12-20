//! `moe/layer`: a whole MoE block from the shared pieces — router GEMM, `moe/router`,
//! `moe/dispatch`, two `moe/grouped_gemm` projections around `moe/expert_act`, combine —
//! plus the shared-expert branch (C017), forward and backward. Model groups call
//! [`forward`] / [`backward`] with a [`MoeSpec`] (presets for the four hosts) or compose
//! the ops themselves.
//!
//! | | tensor | shape | dtype |
//! |---|---|---|---|
//! | in | `x` (router and shared-expert input) | `[T, D]` | T (cd) |
//! | in | `xe` (expert input when it differs, Nemotron LatentMoE `fc1_latent_proj(x)`) | `[T, Dx]` | cd, optional |
//! | param | `router` (`gate.weight`) | `[E, D]` | `spec.router_dtype` (BF16, or F32 for Nemotron) |
//! | param | `bias` (`e_score_correction_bias`, selection only) | `[E]` | F32, optional |
//! | param | `w1` (`experts.gate_up_proj`, or `experts.up_proj` for ReLU²) | OutIn `[E, wF, Dx]` / InOut `[E, Dx, wF]` | cd |
//! | param | `w2` (`experts.down_proj`) | OutIn `[E, Dx, F]` / InOut `[E, F, Dx]` | cd |
//! | param | shared `gate_proj`, `up_proj` `[SF, D]`, `down_proj` `[D, SF]`, `shared_expert_gate` `[1, D]` | | cd |
//! | out | `y` = routed (+ gated shared when `Dx == D`) | `[T, Dx]` | cd |
//! | out | `y_shared` (only when `Dx != D`, Nemotron) | `[T, D]` | cd |
//!
//! `w = 2` for gated activations, else 1. Backward takes `dy` (and `dy_shared`), an optional
//! extra gradient on the router scores (aux loss), accumulates parameter gradients into
//! F32 tensors and writes/accumulates `dx` (F32 `[T, D]`) and `dxe` (F32 `[T, Dx]`).
//! Saved state ([`MoeSaved`]): router outputs (`idx`, `w`, `scores`), the routing maps,
//! the F32 router input (Nemotron), `xp`, `h`, `a`, `yp`, and the shared branch's
//! `g`, `u`, `a`, `s`, gate logits. Single GPU: expert parallelism is out of scope.

use crate::gpu::{Args, DType, Event, Gpu, KernelModule, Result, Tensor};
use crate::ops::elementwise::cast;
use crate::ops::elementwise::residual_add::grid_for;
use crate::ops::gemm::cublas as linear;
use crate::ops::moe::dispatch::{self, Routing};
use crate::ops::moe::expert_act::{self as act, Act, ActIn};
use crate::ops::moe::grouped_gemm::{self as gg, Groups, Layout};
use crate::ops::moe::router::{self, RouterOut, RouterSpec};
use crate::registry::{BenchArgs, BenchReport, CheckReport, OpEntry};

mod reference;

pub const MODULE: KernelModule = KernelModule {
    dir: super::DIR,
    file: "layer.cu",
    source: include_str!("layer.cu"),
};

pub const ENTRY: OpEntry = OpEntry {
    name: super::DIR,
    summary: "whole MoE block (router GEMM, top-k, dispatch, grouped expert FFN, combine) + shared expert (C017), fwd/bwd; presets qwen4/deepseek/nemotron/maverick; CPU f64 reference at native E,k,D,F",
    modules: &[&MODULE],
    check: Some(check),
    bench: Some(bench),
};

/// Shape and rules of one MoE block.
#[derive(Clone, Copy, Debug)]
pub struct MoeSpec {
    pub name: &'static str,
    pub router: RouterSpec,
    /// Router / shared-expert width (the residual width).
    pub d: usize,
    /// Routed-expert width (`D`, or Nemotron's latent 1024).
    pub dx: usize,
    /// Routed-expert intermediate width.
    pub f: usize,
    pub act: Act,
    pub layout: Layout,
    /// Multiply the routing weight into the expert input (Llama 4) instead of the output.
    pub weight_at_input: bool,
    /// Shared-expert intermediate width (0: no shared expert).
    pub shared_f: usize,
    pub shared_act: Act,
    /// `sigmoid(x · shared_expert_gate)` scales the shared output (Qwen MoE).
    pub shared_gate: bool,
    /// Whether the router has a selection-only bias.
    pub bias: bool,
    /// Router GEMM dtype (and logits dtype): BF16 as HF `F.linear` on BF16, F32 for
    /// Nemotron's FP32 router.
    pub router_dtype: DType,
    /// Run the expert GEMMs as one `cublasGemmEx` per expert (benchmark baseline).
    pub grouped_loop: bool,
    /// Write the routed experts' F32 weight gradients with `beta = 0` (empty experts
    /// zeroed) instead of accumulating. Valid when the block's backward runs once per
    /// optimizer step; saves reading the whole F32 gradient, which dominates `dW` when
    /// experts get few rows (see docs/common/experts.md).
    pub overwrite_expert_grads: bool,
}

impl MoeSpec {
    /// Qwen4-35B-A3B: softmax top-8 of 256, D 2048, F 512, SwiGLU; shared SwiGLU 512 with
    /// a sigmoid `shared_expert_gate`.
    pub fn qwen4() -> Self {
        MoeSpec {
            name: "qwen4",
            router: RouterSpec::qwen4(),
            d: 2048,
            dx: 2048,
            f: 512,
            act: Act::SwiGlu,
            layout: Layout::OutIn,
            weight_at_input: false,
            shared_f: 512,
            shared_act: Act::SwiGlu,
            shared_gate: true,
            bias: false,
            router_dtype: DType::BF16,
            grouped_loop: false,
            overwrite_expert_grads: false,
        }
    }
    /// DeepSeek-V4.1-Flash: sqrt-softplus top-6 of 384 with selection bias, normalised ×1.5,
    /// D 5120, F 2304, SwiGLU clamped at `swiglu_limit` 10 (routed and shared), one shared
    /// expert of 2304, no gate.
    pub fn deepseek() -> Self {
        MoeSpec {
            name: "deepseek",
            router: RouterSpec::deepseek(),
            d: 5120,
            dx: 5120,
            f: 2304,
            act: Act::SwiGluClamped(10.0),
            layout: Layout::OutIn,
            weight_at_input: false,
            shared_f: 2304,
            shared_act: Act::SwiGluClamped(10.0),
            shared_gate: false,
            bias: true,
            router_dtype: DType::BF16,
            grouped_loop: false,
            overwrite_expert_grads: false,
        }
    }
    /// Nemotron-3 Super: sigmoid top-22 of 512 with selection bias, normalised ×5.0, FP32
    /// router at D 4096; routed experts at the latent width 1024 (the model's
    /// `fc1/fc2_latent_proj` stay outside), F 2688, ReLU²; shared ReLU² MLP 5376 at 4096.
    pub fn nemotron() -> Self {
        MoeSpec {
            name: "nemotron",
            router: RouterSpec::nemotron(),
            d: 4096,
            dx: 1024,
            f: 2688,
            act: Act::Relu2,
            layout: Layout::OutIn,
            weight_at_input: false,
            shared_f: 5376,
            shared_act: Act::Relu2,
            shared_gate: false,
            bias: true,
            router_dtype: DType::F32,
            grouped_loop: false,
            overwrite_expert_grads: false,
        }
    }
    /// Llama 4 Maverick: top-1 of 128 on the logits, weight = sigmoid applied to the expert
    /// input, D 5120, F 8192, SwiGLU, `[E, in, out]` expert layout; shared SwiGLU 8192.
    pub fn maverick() -> Self {
        MoeSpec {
            name: "maverick",
            router: RouterSpec::maverick(),
            d: 5120,
            dx: 5120,
            f: 8192,
            act: Act::SwiGlu,
            layout: Layout::InOut,
            weight_at_input: true,
            shared_f: 8192,
            shared_act: Act::SwiGlu,
            shared_gate: false,
            bias: false,
            router_dtype: DType::BF16,
            grouped_loop: false,
            overwrite_expert_grads: false,
        }
    }
    pub fn hosts() -> [MoeSpec; 4] {
        [Self::qwen4(), Self::deepseek(), Self::nemotron(), Self::maverick()]
    }
    pub fn e(&self) -> usize {
        self.router.e
    }
    pub fn k(&self) -> usize {
        self.router.k
    }
    pub fn w1_shape(&self) -> [usize; 3] {
        let wf = self.act.width() * self.f;
        match self.layout {
            Layout::OutIn => [self.e(), wf, self.dx],
            Layout::InOut => [self.e(), self.dx, wf],
        }
    }
    pub fn w2_shape(&self) -> [usize; 3] {
        match self.layout {
            Layout::OutIn => [self.e(), self.dx, self.f],
            Layout::InOut => [self.e(), self.f, self.dx],
        }
    }
    /// Whether the shared output is added inside combine (`Dx == D`).
    pub fn fused_shared(&self) -> bool {
        self.shared_f > 0 && self.dx == self.d
    }
    /// Routed-expert FLOPs of one forward over `rows` dispatched rows.
    pub fn expert_flops(&self, rows: usize) -> f64 {
        2.0 * rows as f64 * (self.dx * self.act.width() * self.f + self.f * self.dx) as f64
    }
    /// Shared-expert FLOPs of one forward over `t` tokens.
    pub fn shared_flops(&self, t: usize) -> f64 {
        2.0 * t as f64 * (self.d * self.shared_act.width() * self.shared_f + self.shared_f * self.d) as f64
    }
}

/// Shared-expert tensors (parameters, or their F32 gradients).
#[derive(Clone, Copy)]
pub struct SharedParams<'a> {
    /// `gate_proj` `[SF, D]` (gated activations only).
    pub gate: Option<&'a Tensor>,
    /// `up_proj` `[SF, D]`.
    pub up: &'a Tensor,
    /// `down_proj` `[D, SF]`.
    pub down: &'a Tensor,
    /// `shared_expert_gate` `[1, D]` (Qwen).
    pub gate_w: Option<&'a Tensor>,
}

/// Parameters (or, for [`MoeGrads`], their F32 gradients).
#[derive(Clone, Copy)]
pub struct MoeParams<'a> {
    pub router: &'a Tensor,
    pub bias: Option<&'a Tensor>,
    pub w1: &'a Tensor,
    pub w2: &'a Tensor,
    pub shared: Option<SharedParams<'a>>,
}

/// F32 gradients, accumulated (`+=`; routed experts overwritten with
/// [`MoeSpec::overwrite_expert_grads`]). `bias` is ignored (no gradient).
pub type MoeGrads<'a> = MoeParams<'a>;

pub struct MoeOut {
    pub y: Tensor,
    pub y_shared: Option<Tensor>,
}

pub struct SharedSaved {
    pub g: Option<Tensor>,
    pub u: Tensor,
    pub a: Tensor,
    pub s: Tensor,
    pub gate_logits: Option<Tensor>,
}

pub struct MoeSaved {
    pub router: RouterOut,
    pub routing: Routing,
    pub groups: Groups,
    pub xr: Option<Tensor>,
    pub xp: Tensor,
    pub h: Tensor,
    pub a: Tensor,
    pub yp: Tensor,
    pub shared: Option<SharedSaved>,
}

impl MoeSaved {
    /// Router scores `[T, E]` F32 (softmax probabilities for Qwen): the aux-loss input.
    pub fn scores(&self) -> &Tensor {
        &self.router.scores
    }
    /// Selected experts `[T, k]` I32.
    pub fn idx(&self) -> &Tensor {
        &self.router.idx
    }
    /// Rows per expert `[E]` I32 on the device (aux-loss `f_i` numerator).
    pub fn counts(&self) -> &Tensor {
        &self.routing.counts
    }
    /// Rows per expert on the host.
    pub fn counts_host(&self) -> Vec<usize> {
        self.routing.counts_host()
    }
}

/// Phase timer for benchmarks: CUDA events at phase boundaries.
pub struct Phases {
    gpu: Gpu,
    marks: Vec<(&'static str, Event)>,
}

impl Phases {
    pub fn new(gpu: &Gpu) -> Result<Phases> {
        let e = gpu.event()?;
        e.record()?;
        Ok(Phases { gpu: gpu.clone(), marks: vec![("start", e)] })
    }
    pub fn mark(&mut self, name: &'static str) -> Result<()> {
        let e = self.gpu.event()?;
        e.record()?;
        self.marks.push((name, e));
        Ok(())
    }
    /// Milliseconds per phase name (summed), in first-seen order. Synchronises.
    pub fn totals(&self) -> Result<Vec<(&'static str, f64)>> {
        self.marks.last().unwrap().1.synchronize()?;
        let mut out: Vec<(&'static str, f64)> = Vec::new();
        for w in self.marks.windows(2) {
            let ms = w[1].1.elapsed_since(&w[0].1)? as f64;
            match out.iter_mut().find(|(n, _)| *n == w[1].0) {
                Some(slot) => slot.1 += ms,
                None => out.push((w[1].0, ms)),
            }
        }
        Ok(out)
    }
}

fn mark(ph: &mut Option<&mut Phases>, name: &'static str) -> Result<()> {
    match ph {
        Some(p) => p.mark(name),
        None => Ok(()),
    }
}

/// Forward of the block. `fixed` (I32 `[T, k]`) holds the selection fixed (hash routing,
/// checks). Synchronises once (routing offsets to the host).
pub fn forward(gpu: &Gpu, spec: &MoeSpec, p: &MoeParams<'_>, x: &Tensor, xe: Option<&Tensor>, fixed: Option<&Tensor>, mut ph: Option<&mut Phases>) -> Result<(MoeOut, MoeSaved)> {
    let (t, d, dx, e, f) = (x.rows(), spec.d, spec.dx, spec.e(), spec.f);
    let cd = x.dtype();
    assert_eq!(x.dim(-1), d, "{}: x {:?}", spec.name, x.shape());
    assert_eq!(p.router.shape(), &[e, d]);
    assert_eq!(p.router.dtype(), spec.router_dtype);
    assert_eq!(p.w1.shape(), &spec.w1_shape());
    assert_eq!(p.w2.shape(), &spec.w2_shape());
    assert_eq!(spec.bias, p.bias.is_some(), "{}: bias", spec.name);
    assert!(!spec.shared_gate || spec.fused_shared(), "a gated shared expert needs Dx == D");
    match xe {
        Some(v) => assert!(v.rows() == t && v.dim(-1) == dx && v.dtype() == cd),
        None => assert_eq!(dx, d, "{}: Dx != D needs xe", spec.name),
    }
    // Router.
    let xr = if spec.router_dtype != cd {
        let c = gpu.empty(&[t, d], spec.router_dtype)?;
        cast::cast_into(gpu, x, &c)?;
        Some(c)
    } else {
        None
    };
    let logits = gpu.empty(&[t, e], spec.router_dtype)?;
    linear::forward(gpu, "moe.router.fwd", xr.as_ref().unwrap_or(x), p.router, &logits)?;
    let ro = router::forward(gpu, &spec.router, &logits, p.bias, fixed)?;
    drop(logits);
    mark(&mut ph, "router")?;
    // Dispatch.
    let routing = Routing::build(gpu, &ro.idx, e)?;
    let mut groups = routing.groups(gpu)?;
    groups.force_loop = spec.grouped_loop;
    let r = routing.rows();
    let xin = xe.unwrap_or(x);
    let xp = gpu.empty(&[r, dx], cd)?;
    dispatch::gather(gpu, &routing, xin, spec.weight_at_input.then_some(&ro.w), &xp)?;
    mark(&mut ph, "dispatch")?;
    // Routed experts.
    let h = gpu.empty(&[r, spec.act.width() * f], cd)?;
    gg::forward(gpu, "moe.experts.w1.fwd", &groups, &xp, p.w1, spec.layout, &h)?;
    mark(&mut ph, "grouped_gemm_fwd")?;
    let a = gpu.empty(&[r, f], cd)?;
    act::forward(gpu, spec.act, ActIn::Fused(&h), &a)?;
    mark(&mut ph, "act")?;
    let yp = gpu.empty(&[r, dx], cd)?;
    gg::forward(gpu, "moe.experts.w2.fwd", &groups, &a, p.w2, spec.layout, &yp)?;
    mark(&mut ph, "grouped_gemm_fwd")?;
    // Shared expert.
    let shared = match (spec.shared_f, p.shared) {
        (0, _) => None,
        (sf, Some(sp)) => {
            let u = gpu.empty(&[t, sf], cd)?;
            linear::forward(gpu, "moe.shared.up.fwd", x, sp.up, &u)?;
            let g = if spec.shared_act.gated() {
                let g = gpu.empty(&[t, sf], cd)?;
                linear::forward(gpu, "moe.shared.gate.fwd", x, sp.gate.expect("shared gate_proj"), &g)?;
                Some(g)
            } else {
                None
            };
            let sa = gpu.empty(&[t, sf], cd)?;
            let input = match &g {
                Some(g) => ActIn::Split(g, &u),
                None => ActIn::Fused(&u),
            };
            act::forward(gpu, spec.shared_act, input, &sa)?;
            let s = gpu.empty(&[t, d], cd)?;
            linear::forward(gpu, "moe.shared.down.fwd", &sa, sp.down, &s)?;
            let gate_logits = if spec.shared_gate {
                let gl = gpu.empty(&[t, 1], DType::F32)?;
                linear::forward(gpu, "moe.shared.gate_w.fwd", x, sp.gate_w.expect("shared_expert_gate"), &gl)?;
                Some(gl)
            } else {
                None
            };
            Some(SharedSaved { g, u, a: sa, s, gate_logits })
        }
        (_, None) => panic!("{}: shared_f > 0 needs shared params", spec.name),
    };
    mark(&mut ph, "shared_fwd")?;
    // Combine.
    let y = gpu.empty(&[t, dx], cd)?;
    let fused = spec.fused_shared();
    let sh = if fused { shared.as_ref().map(|s| (&s.s, s.gate_logits.as_ref())) } else { None };
    dispatch::combine(gpu, &routing, &yp, (!spec.weight_at_input).then_some(&ro.w), sh, &y)?;
    mark(&mut ph, "combine")?;
    let y_shared = if fused { None } else { shared.as_ref().map(|s| s.s.clone()) };
    Ok((MoeOut { y, y_shared }, MoeSaved { router: ro, routing, groups, xr, xp, h, a, yp, shared }))
}

/// Backward of the block. Parameter gradients accumulate into `g` (F32); `dx` (F32
/// `[T, D]`) and `dxe` (F32 `[T, Dx]`, when `xe` was given) are overwritten, or accumulated
/// when `accumulate`. `extra_dscores` (F32 `[T, E]`) adds a gradient on the router scores.
#[allow(clippy::too_many_arguments)]
pub fn backward(
    gpu: &Gpu,
    spec: &MoeSpec,
    p: &MoeParams<'_>,
    g: &MoeGrads<'_>,
    x: &Tensor,
    xe: Option<&Tensor>,
    sv: &MoeSaved,
    dy: &Tensor,
    dy_shared: Option<&Tensor>,
    extra_dscores: Option<&Tensor>,
    dx: &Tensor,
    dxe: Option<&Tensor>,
    accumulate: bool,
    mut ph: Option<&mut Phases>,
) -> Result<()> {
    let (t, d, dx_w, e, f) = (x.rows(), spec.d, spec.dx, spec.e(), spec.f);
    let cd = x.dtype();
    let r = sv.routing.rows();
    assert!(dy.dtype() == cd && dy.numel() == t * dx_w, "{}: dy {:?}", spec.name, dy.shape());
    assert!(dx.dtype() == DType::F32 && dx.numel() == t * d);
    let wt = &sv.router.w;
    let dw = gpu.empty(&[t, spec.k()], DType::F32)?;
    if ph.is_some() {
        mark(&mut ph, "backward_start")?;
    }
    // Combine.
    let dyp = gpu.empty(&[r, dx_w], cd)?;
    dispatch::combine_backward(gpu, &sv.routing, dy, &sv.yp, (!spec.weight_at_input).then_some((wt, &dw)), &dyp)?;
    mark(&mut ph, "combine_bwd")?;
    // Down projection.
    let da = gpu.empty(&[r, f], cd)?;
    gg::backward_input(gpu, "moe.experts.w2.dx", &sv.groups, &dyp, p.w2, spec.layout, &da, false)?;
    mark(&mut ph, "grouped_gemm_dX")?;
    let acc_w = !spec.overwrite_expert_grads;
    gg::backward_weight(gpu, "moe.experts.w2.dw", &sv.groups, &dyp, &sv.a, spec.layout, g.w2, acc_w)?;
    mark(&mut ph, "grouped_gemm_dW")?;
    drop(dyp);
    let dh = gpu.empty(&[r, spec.act.width() * f], cd)?;
    act::backward(gpu, spec.act, ActIn::Fused(&sv.h), &da, ActIn::Fused(&dh))?;
    drop(da);
    mark(&mut ph, "act_bwd")?;
    // Up (gate_up) projection.
    let dxp = gpu.empty(&[r, dx_w], cd)?;
    gg::backward_input(gpu, "moe.experts.w1.dx", &sv.groups, &dh, p.w1, spec.layout, &dxp, false)?;
    mark(&mut ph, "grouped_gemm_dX")?;
    gg::backward_weight(gpu, "moe.experts.w1.dw", &sv.groups, &dh, &sv.xp, spec.layout, g.w1, acc_w)?;
    mark(&mut ph, "grouped_gemm_dW")?;
    drop(dh);
    // Back to tokens.
    let xin = xe.unwrap_or(x);
    let target = match xe {
        Some(_) => dxe.expect("dxe is required when xe is given"),
        None => dx,
    };
    dispatch::gather_backward(gpu, &sv.routing, &dxp, spec.weight_at_input.then_some((wt, xin, &dw)), target, accumulate)?;
    drop(dxp);
    mark(&mut ph, "dispatch_bwd")?;
    // Router.
    let dlogits = gpu.empty(&[t, e], spec.router_dtype)?;
    router::backward(gpu, &spec.router, &sv.router, &dw, extra_dscores, &dlogits)?;
    let xr = sv.xr.as_ref().unwrap_or(x);
    linear::backward_weight(gpu, "moe.router.dw", &dlogits, xr, g.router, true)?;
    linear::backward_input(gpu, "moe.router.dx", &dlogits, p.router, dx, xe.is_none() || accumulate)?;
    mark(&mut ph, "router_bwd")?;
    // Shared expert.
    if let (Some(ss), Some(sp), Some(sg)) = (sv.shared.as_ref(), p.shared, g.shared) {
        let ds_owned;
        let ds: &Tensor = if spec.fused_shared() {
            if let Some(gl) = &ss.gate_logits {
                let ds2 = gpu.empty(&[t, d], cd)?;
                let dgl = gpu.empty(&[t, 1], cd)?;
                dispatch::shared_gate_backward(gpu, dy, &ss.s, gl, &ds2, &dgl)?;
                linear::backward_weight(gpu, "moe.shared.gate_w.dw", &dgl, x, sg.gate_w.expect("shared gate grad"), true)?;
                linear::backward_input(gpu, "moe.shared.gate_w.dx", &dgl, sp.gate_w.unwrap(), dx, true)?;
                ds_owned = ds2;
                &ds_owned
            } else {
                dy
            }
        } else {
            dy_shared.expect("dy_shared is required when the shared output is separate")
        };
        let sf = spec.shared_f;
        let dsa = gpu.empty(&[t, sf], cd)?;
        linear::backward_input(gpu, "moe.shared.down.dx", ds, sp.down, &dsa, false)?;
        linear::backward_weight(gpu, "moe.shared.down.dw", ds, &ss.a, sg.down, true)?;
        let du = gpu.empty(&[t, sf], cd)?;
        match &ss.g {
            Some(gg_) => {
                let dg = gpu.empty(&[t, sf], cd)?;
                act::backward(gpu, spec.shared_act, ActIn::Split(gg_, &ss.u), &dsa, ActIn::Split(&dg, &du))?;
                linear::backward_weight(gpu, "moe.shared.gate.dw", &dg, x, sg.gate.expect("shared gate_proj grad"), true)?;
                linear::backward_input(gpu, "moe.shared.gate.dx", &dg, sp.gate.unwrap(), dx, true)?;
            }
            None => act::backward(gpu, spec.shared_act, ActIn::Fused(&ss.u), &dsa, ActIn::Fused(&du))?,
        }
        linear::backward_weight(gpu, "moe.shared.up.dw", &du, x, sg.up, true)?;
        linear::backward_input(gpu, "moe.shared.up.dx", &du, sp.up, dx, true)?;
        mark(&mut ph, "shared_bwd")?;
    }
    Ok(())
}

// ----- test data ----------------------------------------------------------------------

/// Fills `t` with `rand_vec(numel, seed, scale)` computed on the device (bitwise equal).
pub fn fill_hash(gpu: &Gpu, t: &Tensor, seed: u64, scale: f32) -> Result<()> {
    let name = match t.dtype() {
        DType::F32 => "moe_fill_hash_f32",
        DType::BF16 => "moe_fill_hash_bf16",
        d => panic!("fill_hash: {d}"),
    };
    let f = gpu.function(&MODULE, name)?;
    let n = t.numel();
    gpu.launch(&f, (grid_for(gpu, n), 1, 1), (256, 1, 1), 0, &Args::new().ptr(t).i64(n as i64).i64(seed as i64).f32(scale))
}

/// Per expert (first dimension) `(Σ x_i r_i, Σ x_i²)` with `r_i = hash(seed, i, 1)`, `i`
/// local to the expert, of an F32 tensor.
pub fn proj_stats(gpu: &Gpu, x: &Tensor, seed: u64) -> Result<Vec<(f64, f64)>> {
    assert_eq!(x.dtype(), DType::F32);
    let e = x.dim(0);
    let per = x.numel() / e;
    let b = per.div_ceil(1 << 20).clamp(1, 64);
    let part = gpu.empty(&[e * b * 2], DType::F32)?;
    let f = gpu.function(&MODULE, "moe_proj_stats")?;
    gpu.launch(&f, (b as u32, e as u32, 1), (256, 1, 1), 0, &Args::new().ptr(x).i64(per as i64).i64(seed as i64).ptr(&part))?;
    let v = gpu.to_vec_f32(&part)?;
    Ok((0..e)
        .map(|i| {
            let (mut a, mut q) = (0f64, 0f64);
            for j in 0..b {
                a += v[(i * b + j) * 2] as f64;
                q += v[(i * b + j) * 2 + 1] as f64;
            }
            (a, q)
        })
        .collect())
}

/// Perfectly balanced selection when `T·k` is a multiple of `E`: token `t` takes experts
/// `(t·k + j) mod E`.
pub fn balanced_idx(t: usize, k: usize, e: usize) -> Vec<i32> {
    (0..t * k).map(|s| (s % e) as i32).collect()
}

fn check(gpu: &Gpu) -> Result<Vec<CheckReport>> {
    reference::check_all(gpu)
}

/// Dims: `H` (0 qwen4, 1 deepseek, 2 nemotron, 3 maverick), optional `T` and `SKEW=1`
/// (default: T 2048, 8192, 32768 balanced and 8192 skewed), `LOOP=1` per-expert GEMM loop,
/// `OVERWRITE=1` routed-expert dW with beta = 0.
fn bench(gpu: &Gpu, args: &BenchArgs) -> Result<Vec<BenchReport>> {
    reference::bench_host(gpu, args)
}

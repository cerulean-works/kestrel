//! `qwen35`: Qwen3.5-2B text decoder (`transformers.Qwen3_5ForCausalLM`), group 01.
//!
//! Layers follow `layer_types` (default: every 4th layer is full attention, the rest Gated
//! DeltaNet), each followed by a SwiGLU MLP; zero-centered RMSNorm `(1 + w)` everywhere
//! except the GDN output norm (plain `w`, gated by `SiLU(z)`); tied head (C006).
//!
//! - Gated DeltaNet layer: `in_proj_qkv` → causal depthwise conv (width 4, SiLU, reset at
//!   every document start; `conv/short_conv`) → `recurrent/gdn` (L2-normed q/k, FP32 state
//!   reset at document starts, C013/C154) with `g = -exp(A_log)·softplus(a + dt_bias)` and
//!   `beta = sigmoid(b)` (`recurrent/gdn_gate`) → gated RMSNorm `norm(core)·w·SiLU(z)`
//!   (`norm/gated_rmsnorm`, C147) → `out_proj`.
//! - Gated full attention (C038): `q_proj` gives per head `[q | gate]` (`[T, Hq, 2·Dh]`);
//!   per-head QK-Norm reads q in place (`norm/qk_norm`, C002); partial RoPE on the first 64
//!   dims, θ = 1e7 (`position/rope`, C003/C039); GQA flash attention masked per document
//!   (`attention/flash`, C001/C154); `o_proj(attn · sigmoid(gate))` (`activation/sigmoid_gate`).
//!
//! Mixed precision follows `torch.autocast(bfloat16)` over FP32 parameters, as in `tiny`:
//! FP32 residual stream, norms in FP32 with BF16 outputs, BF16 GEMM operands with FP32
//! accumulation, BF16 branch outputs, FP32 GDN state. Parameter names are HF's, so the HF
//! reference (`src/kestrel/reference/qwen35.py`) loads the same weights. MTP layers
//! (`mtp.*`) are not part of HF training (`_keys_to_ignore_on_load_unexpected`) and are not built.

use kestrel_cuda::ops::activation::{sigmoid_gate, swiglu};
use kestrel_cuda::ops::attention::flash;
use kestrel_cuda::ops::conv::short_conv::{self, Act, Cols, Docs};
use kestrel_cuda::ops::elementwise::cast;
use kestrel_cuda::ops::embedding::lookup as embedding;
use kestrel_cuda::ops::gemm::cublas as linear;
use kestrel_cuda::ops::loss::linear_cross_entropy::{self as head_ce, HeadLoss, Variant};
use kestrel_cuda::ops::norm::gated_rmsnorm;
use kestrel_cuda::ops::norm::qk_norm;
use kestrel_cuda::ops::norm::rmsnorm::{self, NormSpec};
use kestrel_cuda::ops::position::rope::{self, Heads, Rope};
use kestrel_cuda::ops::recurrent::gdn::{self, Dims, Rule};
use kestrel_cuda::ops::recurrent::gdn_gate;
use kestrel_cuda::{DType, Gpu, Tensor};
use kestrel_engine::data::DeviceBatch;
use kestrel_engine::{BuildContext, Error, Flops, Init, Model, P, ParamStore, Result, Value, obj};

pub const KEY: &str = "qwen35";
pub const SUMMARY: &str = "Qwen3.5-2B: 3 Gated DeltaNet + 1 gated GQA per 4 layers, SwiGLU, zero-centered RMSNorm, tied head";

const SPEC: NormSpec = NormSpec::QWEN35;

#[derive(Clone, Debug)]
pub struct Config {
    pub vocab: usize,
    pub hidden: usize,
    pub layers: usize,
    /// `true` = full attention, `false` = Gated DeltaNet (HF `layer_types`).
    pub full: Vec<bool>,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub lin_k_heads: usize,
    pub lin_v_heads: usize,
    pub lin_k_dim: usize,
    pub lin_v_dim: usize,
    pub conv_width: usize,
    pub eps: f32,
    pub rope_theta: f64,
    pub partial_rotary: f64,
    pub max_positions: usize,
    pub init_std: f64,
    pub tie_word_embeddings: bool,
    pub head_loss: HeadLoss,
    pub deterministic_embedding: bool,
}

impl Config {
    pub fn from_value(v: &Value, ctx: &BuildContext) -> Result<Config> {
        let layers = v.usize_or("layers", 24)?;
        let interval = v.usize_or("full_attention_interval", 4)?.max(1);
        let full: Vec<bool> = match v.get("layer_types") {
            Some(Value::List(items)) => items
                .iter()
                .map(|x| match x.as_str() {
                    Some("full_attention") => Ok(true),
                    Some("linear_attention") => Ok(false),
                    other => Err(Error::Config(format!("qwen35: layer type {other:?}"))),
                })
                .collect::<Result<_>>()?,
            _ => (0..layers).map(|i| (i + 1) % interval == 0).collect(),
        };
        let c = Config {
            vocab: v.usize_or("vocab", 248320)?,
            hidden: v.usize_or("hidden", 2048)?,
            layers: full.len(),
            full,
            heads: v.usize_or("heads", 8)?,
            kv_heads: v.usize_or("kv_heads", 2)?,
            head_dim: v.usize_or("head_dim", 256)?,
            ffn: v.usize_or("ffn", 6144)?,
            lin_k_heads: v.usize_or("linear_num_key_heads", 16)?,
            lin_v_heads: v.usize_or("linear_num_value_heads", 16)?,
            lin_k_dim: v.usize_or("linear_key_head_dim", 128)?,
            lin_v_dim: v.usize_or("linear_value_head_dim", 128)?,
            conv_width: v.usize_or("linear_conv_kernel_dim", 4)?,
            eps: v.f64_or("eps", 1e-6)? as f32,
            rope_theta: v.f64_or("rope_theta", 10_000_000.0)?,
            partial_rotary: v.f64_or("partial_rotary_factor", 0.25)?,
            max_positions: v.usize_or("max_positions", ctx.seq_len)?,
            init_std: v.f64_or("init_std", 0.02)?,
            tie_word_embeddings: v.bool_or("tie_word_embeddings", true)?,
            head_loss: {
                let name = v.str_or("head_loss", "fused")?;
                HeadLoss::new(Variant::parse(name).ok_or_else(|| Error::Config(format!("qwen35: head_loss {name:?}")))?)
                    .chunk_rows(v.get("head_chunk_rows").and_then(Value::as_i64).map(|r| r as usize))
            },
            deterministic_embedding: v.bool_or("deterministic_embedding", true)?,
        };
        if ctx.compute != DType::BF16 {
            return Err(Error::Config("qwen35: needs precision bf16 (flash attention, BF16 GDN I/O)".into()));
        }
        if c.lin_k_dim != gdn::D || c.lin_v_dim != gdn::D || !c.lin_v_heads.is_multiple_of(c.lin_k_heads) {
            return Err(Error::Config("qwen35: GDN needs dk = dv = 128 and Hv a multiple of Hk".into()));
        }
        if !flash::HEAD_DIMS.contains(&c.head_dim) || !c.heads.is_multiple_of(c.kv_heads) || c.max_positions < ctx.seq_len {
            return Err(Error::Config("qwen35: bad attention geometry or max_positions < seq_len".into()));
        }
        if c.conv_width > 4 || c.layers == 0 {
            return Err(Error::Config("qwen35: conv width <= 4 and at least one layer".into()));
        }
        Ok(c)
    }

    fn rotary_dim(&self) -> usize {
        (self.head_dim as f64 * self.partial_rotary) as usize
    }
    fn key_dim(&self) -> usize {
        self.lin_k_heads * self.lin_k_dim
    }
    fn value_dim(&self) -> usize {
        self.lin_v_heads * self.lin_v_dim
    }
    fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
}

struct Gdn {
    qkv: P,
    z: P,
    b: P,
    a: P,
    conv: P,
    dt_bias: P,
    a_log: P,
    norm: P,
    out: P,
}

struct Attn {
    q: P,
    k: P,
    v: P,
    o: P,
    q_norm: P,
    k_norm: P,
}

enum Mixer {
    Gdn(Gdn),
    Attn(Attn),
}

struct Layer {
    ln1: P,
    mixer: Mixer,
    ln2: P,
    gate: P,
    up: P,
    down: P,
}

pub struct Qwen35 {
    cfg: Config,
    ps: ParamStore,
    embed: P,
    layers: Vec<Layer>,
    norm: P,
    head: P,
    rope: Rope,
}

/// What a token mixer keeps for backward.
#[allow(clippy::large_enum_variant)]
enum MixSaved {
    Gdn {
        mixed: Tensor,
        z: Tensor,
        b: Tensor,
        a: Tensor,
        qkv: Tensor,
        g: Tensor,
        beta: Tensor,
        core: Tensor,
        rstd_n: Tensor,
        gated: Tensor,
    },
    Attn {
        qg: Tensor,
        k: Tensor,
        rstd_q: Tensor,
        rstd_k: Tensor,
        flash: flash::Saved,
        att: Tensor,
        gated: Tensor,
    },
}

/// Activations one layer keeps for backward.
struct Saved {
    xin: Tensor,
    y1: Tensor,
    rstd1: Tensor,
    mix: MixSaved,
    xmid: Tensor,
    y2: Tensor,
    rstd2: Tensor,
    g: Tensor,
    u: Tensor,
    act: Tensor,
}

pub fn build(gpu: &Gpu, v: &Value, ctx: &BuildContext) -> Result<Box<dyn Model>> {
    Ok(Box::new(Qwen35::new(gpu, Config::from_value(v, ctx)?, ctx.compute)?))
}

impl Qwen35 {
    pub fn new(gpu: &Gpu, cfg: Config, compute: DType) -> Result<Qwen35> {
        let mut ps = ParamStore::new(compute);
        let (d, f) = (cfg.hidden, cfg.ffn);
        let w = Init::Normal { std: cfg.init_std };
        let embed = ps.add(gpu, "model.embed_tokens.weight", &[cfg.vocab, d], w, true, cfg.tie_word_embeddings)?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let n = |s: &str| format!("model.layers.{i}.{s}");
            let ln1 = ps.add(gpu, &n("input_layernorm.weight"), &[d], Init::Zeros, false, false)?;
            let mixer = if cfg.full[i] {
                let (hq, hkv, dh) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
                Mixer::Attn(Attn {
                    q: ps.add(gpu, &n("self_attn.q_proj.weight"), &[2 * hq * dh, d], w, true, true)?,
                    k: ps.add(gpu, &n("self_attn.k_proj.weight"), &[hkv * dh, d], w, true, true)?,
                    v: ps.add(gpu, &n("self_attn.v_proj.weight"), &[hkv * dh, d], w, true, true)?,
                    o: ps.add(gpu, &n("self_attn.o_proj.weight"), &[d, hq * dh], w, true, true)?,
                    q_norm: ps.add(gpu, &n("self_attn.q_norm.weight"), &[dh], Init::Zeros, false, false)?,
                    k_norm: ps.add(gpu, &n("self_attn.k_norm.weight"), &[dh], Init::Zeros, false, false)?,
                })
            } else {
                let (hv, vd) = (cfg.lin_v_heads, cfg.value_dim());
                Mixer::Gdn(Gdn {
                    qkv: ps.add(gpu, &n("linear_attn.in_proj_qkv.weight"), &[cfg.conv_dim(), d], w, true, true)?,
                    z: ps.add(gpu, &n("linear_attn.in_proj_z.weight"), &[vd, d], w, true, true)?,
                    b: ps.add(gpu, &n("linear_attn.in_proj_b.weight"), &[hv, d], w, true, true)?,
                    a: ps.add(gpu, &n("linear_attn.in_proj_a.weight"), &[hv, d], w, true, true)?,
                    // HF `nn.Conv1d` depthwise weight [C, 1, W]; default init is not the
                    // model's `_init_weights` normal, but any shared start works for parity.
                    conv: ps.add(gpu, &n("linear_attn.conv1d.weight"), &[cfg.conv_dim(), 1, cfg.conv_width], w, true, false)?,
                    dt_bias: ps.add(gpu, &n("linear_attn.dt_bias"), &[hv], Init::Ones, false, false)?,
                    a_log: ps.add(gpu, &n("linear_attn.A_log"), &[hv], Init::LogUniform { lo: 0.01, hi: 16.0 }, false, false)?,
                    norm: ps.add(gpu, &n("linear_attn.norm.weight"), &[cfg.lin_v_dim], Init::Ones, false, false)?,
                    out: ps.add(gpu, &n("linear_attn.out_proj.weight"), &[d, vd], w, true, true)?,
                })
            };
            layers.push(Layer {
                ln1,
                mixer,
                ln2: ps.add(gpu, &n("post_attention_layernorm.weight"), &[d], Init::Zeros, false, false)?,
                gate: ps.add(gpu, &n("mlp.gate_proj.weight"), &[f, d], w, true, true)?,
                up: ps.add(gpu, &n("mlp.up_proj.weight"), &[f, d], w, true, true)?,
                down: ps.add(gpu, &n("mlp.down_proj.weight"), &[d, f], w, true, true)?,
            });
        }
        let norm = ps.add(gpu, "model.norm.weight", &[d], Init::Zeros, false, false)?;
        let head = if cfg.tie_word_embeddings {
            embed
        } else {
            ps.add(gpu, "lm_head.weight", &[cfg.vocab, d], w, true, true)?
        };
        let rope = Rope::new(
            gpu,
            &rope::RopeFreqs::default(cfg.rope_theta, cfg.rotary_dim()),
            rope::RopeLayout::half(cfg.rotary_dim()),
            cfg.max_positions,
        )?;
        Ok(Qwen35 {
            cfg,
            ps,
            embed,
            layers,
            norm,
            head,
            rope,
        })
    }

    /// `h + r` (when `r` is given) then zero-centered RMSNorm: `(norm input, y BF16, rstd)`.
    fn add_norm(&self, gpu: &Gpu, h: &Tensor, r: Option<&Tensor>, w: P) -> Result<(Tensor, Tensor, Tensor)> {
        let (t, d) = (h.rows(), h.dim(-1));
        let y = gpu.empty(&[t, d], DType::BF16)?;
        let rstd = gpu.empty(&[t], DType::F32)?;
        let w = Some(self.ps.master(w));
        let x = match r {
            None => {
                rmsnorm::forward_ex(gpu, h, w, &SPEC, &y, &rstd)?;
                h.clone()
            }
            Some(r) => {
                let x = gpu.empty(&[t, d], DType::F32)?;
                rmsnorm::add_forward_ex(gpu, h, r, &x, w, &SPEC, &y, &rstd)?;
                x
            }
        };
        Ok((x, y, rstd))
    }

    fn heads(&self, b: usize, s: usize) -> Heads {
        Heads {
            b,
            s,
            hq: self.cfg.heads,
            hkv: self.cfg.kv_heads,
            dh: self.cfg.head_dim,
        }
    }

    fn gdn_dims(&self, b: usize, s: usize) -> Dims {
        Dims {
            b,
            s,
            hk: self.cfg.lin_k_heads,
            hv: self.cfg.lin_v_heads,
            dk: self.cfg.lin_k_dim,
            dv: self.cfg.lin_v_dim,
        }
    }

    fn gdn_forward(&self, gpu: &Gpu, m: &Gdn, y1: &Tensor, batch: &DeviceBatch) -> Result<(Tensor, MixSaved)> {
        let c = &self.cfg;
        let ps = &self.ps;
        let (t, d, hv) = (y1.rows(), c.hidden, c.lin_v_heads);
        let bf = DType::BF16;
        let docs = Docs { s: batch.s, doc_start: Some(&batch.doc_start) };
        let mixed = gpu.empty(&[t, c.conv_dim()], bf)?;
        let z = gpu.empty(&[t, c.value_dim()], bf)?;
        let bt = gpu.empty(&[t, hv], bf)?;
        let at = gpu.empty(&[t, hv], bf)?;
        linear::forward(gpu, "in_proj_qkv", y1, ps.w(m.qkv), &mixed)?;
        linear::forward(gpu, "in_proj_z", y1, ps.w(m.z), &z)?;
        linear::forward(gpu, "in_proj_b", y1, ps.w(m.b), &bt)?;
        linear::forward(gpu, "in_proj_a", y1, ps.w(m.a), &at)?;
        let conv_w = ps.master(m.conv).view(&[c.conv_dim(), c.conv_width]);
        let qkv = gpu.empty(&[t, c.conv_dim()], bf)?;
        short_conv::forward(gpu, Cols::all(&mixed), &conv_w, None, Act::Silu, docs, &qkv)?;
        let g = gpu.empty(&[t, hv], DType::F32)?;
        let beta = gpu.empty(&[t, hv], DType::F32)?;
        gdn_gate::forward(
            gpu,
            gdn_gate::Cols { t: &at, col: 0 },
            gdn_gate::Cols { t: &bt, col: 0 },
            hv,
            ps.master(m.a_log),
            ps.master(m.dt_bias),
            &g,
            &beta,
        )?;
        let core = gpu.empty(&[t, c.value_dim()], bf)?;
        gdn::forward(gpu, &self.gdn_dims(batch.b, batch.s), &Rule::qwen(), &qkv, &g, &beta, docs, &core, None)?;
        let gated = gpu.empty(&[t, c.value_dim()], bf)?;
        let rstd_n = gpu.empty(&[t * hv], DType::F32)?;
        gated_rmsnorm::forward(
            gpu,
            t,
            hv,
            &core,
            gated_rmsnorm::Cols { t: &z, col: 0 },
            ps.master(m.norm),
            c.eps,
            &gated,
            &rstd_n,
        )?;
        let out = gpu.empty(&[t, d], bf)?;
        linear::forward(gpu, "out_proj", &gated, ps.w(m.out), &out)?;
        Ok((
            out,
            MixSaved::Gdn {
                mixed,
                z,
                b: bt,
                a: at,
                qkv,
                g,
                beta,
                core,
                rstd_n,
                gated,
            },
        ))
    }

    fn attn_forward(&self, gpu: &Gpu, m: &Attn, y1: &Tensor, batch: &DeviceBatch) -> Result<(Tensor, MixSaved)> {
        let c = &self.cfg;
        let ps = &self.ps;
        let (t, d) = (y1.rows(), c.hidden);
        let (hq, hkv, dh) = (c.heads, c.kv_heads, c.head_dim);
        let bf = DType::BF16;
        let qg = gpu.empty(&[t, 2 * hq * dh], bf)?;
        let k = gpu.empty(&[t, hkv * dh], bf)?;
        let v = gpu.empty(&[t, hkv * dh], bf)?;
        linear::forward(gpu, "q_proj", y1, ps.w(m.q), &qg)?;
        linear::forward(gpu, "k_proj", y1, ps.w(m.k), &k)?;
        linear::forward(gpu, "v_proj", y1, ps.w(m.v), &v)?;
        let qn = gpu.empty(&[t, hq * dh], bf)?;
        let kn = gpu.empty(&[t, hkv * dh], bf)?;
        let rstd_q = gpu.empty(&[t * hq], DType::F32)?;
        let rstd_k = gpu.empty(&[t * hkv], DType::F32)?;
        qk_norm::forward(
            gpu,
            t,
            hq,
            dh,
            &SPEC,
            qk_norm::qwen35_q_view(&qg, hq, dh),
            Some(ps.master(m.q_norm)),
            qk_norm::dense(&qn, t, hq, dh),
            &rstd_q,
        )?;
        qk_norm::forward(gpu, t, hkv, dh, &SPEC, qk_norm::dense(&k, t, hkv, dh), Some(ps.master(m.k_norm)), qk_norm::dense(&kn, t, hkv, dh), &rstd_k)?;
        let g = self.heads(batch.b, batch.s);
        let (q4, k4, v4) = rope::forward_qkv(gpu, g, &self.rope, &batch.positions, &qn, &kn, &v)?;
        drop((qn, kn, v));
        let (att, fsaved) = flash::forward(gpu, &flash::Config::new(g), &q4, &k4, &v4, &batch.doc_start, None)?;
        let gated = gpu.empty(&[t, hq * dh], bf)?;
        sigmoid_gate::forward(gpu, t, hq, dh, &att, &qg, &gated)?;
        let out = gpu.empty(&[t, d], bf)?;
        linear::forward(gpu, "o_proj", &gated, ps.w(m.o), &out)?;
        Ok((
            out,
            MixSaved::Attn {
                qg,
                k,
                rstd_q,
                rstd_k,
                flash: fsaved,
                att,
                gated,
            },
        ))
    }

    /// Backward of a token mixer: `dout` is the BF16 gradient of the mixer output; returns
    /// the F32 gradient of its input `y1` (`[T, D]`).
    fn mixer_backward(&self, gpu: &Gpu, l: &Layer, sv: MixSaved, y1: &Tensor, dout: &Tensor, batch: &DeviceBatch) -> Result<Tensor> {
        let c = &self.cfg;
        let ps = &self.ps;
        let (t, d) = (y1.rows(), c.hidden);
        let bf = DType::BF16;
        let dy1 = gpu.empty(&[t, d], DType::F32)?;
        match (&l.mixer, sv) {
            (
                Mixer::Gdn(m),
                MixSaved::Gdn {
                    mixed,
                    z,
                    b: bt,
                    a: at,
                    qkv,
                    g,
                    beta,
                    core,
                    rstd_n,
                    gated,
                },
            ) => {
                let hv = c.lin_v_heads;
                let docs = Docs { s: batch.s, doc_start: Some(&batch.doc_start) };
                linear::backward_weight(gpu, "out_proj.dw", dout, &gated, ps.grad(m.out), true)?;
                let dgated = gpu.empty(&[t, c.value_dim()], bf)?;
                linear::backward_input(gpu, "out_proj.dx", dout, ps.w(m.out), &dgated, false)?;
                drop(gated);
                let dcore = gpu.empty(&[t, c.value_dim()], bf)?;
                let dz = gpu.empty(&[t, c.value_dim()], bf)?;
                gated_rmsnorm::backward(
                    gpu,
                    t,
                    hv,
                    &dgated,
                    &core,
                    gated_rmsnorm::Cols { t: &z, col: 0 },
                    ps.master(m.norm),
                    &rstd_n,
                    &dcore,
                    gated_rmsnorm::Cols { t: &dz, col: 0 },
                    ps.grad(m.norm),
                )?;
                drop((dgated, core, rstd_n));
                let dqkv = gpu.empty(&[t, c.conv_dim()], bf)?;
                let dg = gpu.empty(&[t, hv], DType::F32)?;
                let dbeta = gpu.empty(&[t, hv], DType::F32)?;
                gdn::backward(gpu, &self.gdn_dims(batch.b, batch.s), &Rule::qwen(), &qkv, &g, &beta, docs, &dcore, &dqkv, &dg, &dbeta)?;
                drop((dcore, qkv, g, beta));
                let da = gpu.empty(&[t, hv], bf)?;
                let db = gpu.empty(&[t, hv], bf)?;
                gdn_gate::backward(
                    gpu,
                    gdn_gate::Cols { t: &at, col: 0 },
                    gdn_gate::Cols { t: &bt, col: 0 },
                    hv,
                    ps.master(m.a_log),
                    ps.master(m.dt_bias),
                    &dg,
                    &dbeta,
                    gdn_gate::Cols { t: &da, col: 0 },
                    gdn_gate::Cols { t: &db, col: 0 },
                    ps.grad(m.a_log),
                    ps.grad(m.dt_bias),
                )?;
                drop((dg, dbeta, at, bt));
                let conv_w = ps.master(m.conv).view(&[c.conv_dim(), c.conv_width]);
                let dconv_w = ps.grad(m.conv).view(&[c.conv_dim(), c.conv_width]);
                let dmixed = gpu.empty(&[t, c.conv_dim()], bf)?;
                short_conv::backward(gpu, &dqkv, Cols::all(&mixed), &conv_w, None, Act::Silu, docs, Cols::all(&dmixed), false, &dconv_w, None, true)?;
                drop((dqkv, mixed));
                linear::backward_weight(gpu, "in_proj_qkv.dw", &dmixed, y1, ps.grad(m.qkv), true)?;
                linear::backward_weight(gpu, "in_proj_z.dw", &dz, y1, ps.grad(m.z), true)?;
                linear::backward_weight(gpu, "in_proj_b.dw", &db, y1, ps.grad(m.b), true)?;
                linear::backward_weight(gpu, "in_proj_a.dw", &da, y1, ps.grad(m.a), true)?;
                linear::backward_input(gpu, "in_proj_qkv.dx", &dmixed, ps.w(m.qkv), &dy1, false)?;
                linear::backward_input(gpu, "in_proj_z.dx", &dz, ps.w(m.z), &dy1, true)?;
                linear::backward_input(gpu, "in_proj_b.dx", &db, ps.w(m.b), &dy1, true)?;
                linear::backward_input(gpu, "in_proj_a.dx", &da, ps.w(m.a), &dy1, true)?;
                drop(z);
            }
            (
                Mixer::Attn(m),
                MixSaved::Attn {
                    qg,
                    k,
                    rstd_q,
                    rstd_k,
                    flash: fsaved,
                    att,
                    gated,
                },
            ) => {
                let (hq, hkv, dh) = (c.heads, c.kv_heads, c.head_dim);
                linear::backward_weight(gpu, "o_proj.dw", dout, &gated, ps.grad(m.o), true)?;
                let dgated = gpu.empty(&[t, hq * dh], bf)?;
                linear::backward_input(gpu, "o_proj.dx", dout, ps.w(m.o), &dgated, false)?;
                drop(gated);
                let datt = gpu.empty(&[t, hq * dh], bf)?;
                let dqg = gpu.empty(&[t, 2 * hq * dh], bf)?;
                sigmoid_gate::backward(gpu, t, hq, dh, &dgated, &att, &qg, &datt, &dqg)?;
                drop((dgated, att));
                let gr = flash::backward(gpu, &fsaved, &datt)?;
                drop((datt, fsaved));
                let g = self.heads(batch.b, batch.s);
                let (dqn, dkn, dv) = rope::backward_qkv(gpu, g, &self.rope, &batch.positions, &gr.dq, &gr.dk, &gr.dv)?;
                drop(gr);
                qk_norm::backward(
                    gpu,
                    t,
                    hq,
                    dh,
                    &SPEC,
                    qk_norm::dense(&dqn, t, hq, dh),
                    qk_norm::qwen35_q_view(&qg, hq, dh),
                    Some(ps.master(m.q_norm)),
                    &rstd_q,
                    qk_norm::qwen35_q_view(&dqg, hq, dh),
                    false,
                    Some(ps.grad(m.q_norm)),
                    true,
                )?;
                let dk = gpu.empty(&[t, hkv * dh], bf)?;
                qk_norm::backward(
                    gpu,
                    t,
                    hkv,
                    dh,
                    &SPEC,
                    qk_norm::dense(&dkn, t, hkv, dh),
                    qk_norm::dense(&k, t, hkv, dh),
                    Some(ps.master(m.k_norm)),
                    &rstd_k,
                    qk_norm::dense(&dk, t, hkv, dh),
                    false,
                    Some(ps.grad(m.k_norm)),
                    true,
                )?;
                drop((dqn, dkn, qg, k));
                linear::backward_weight(gpu, "q_proj.dw", &dqg, y1, ps.grad(m.q), true)?;
                linear::backward_weight(gpu, "k_proj.dw", &dk, y1, ps.grad(m.k), true)?;
                linear::backward_weight(gpu, "v_proj.dw", &dv, y1, ps.grad(m.v), true)?;
                linear::backward_input(gpu, "q_proj.dx", &dqg, ps.w(m.q), &dy1, false)?;
                linear::backward_input(gpu, "k_proj.dx", &dk, ps.w(m.k), &dy1, true)?;
                linear::backward_input(gpu, "v_proj.dx", &dv, ps.w(m.v), &dy1, true)?;
            }
            _ => unreachable!("mixer and saved state disagree"),
        }
        Ok(dy1)
    }
}

impl Model for Qwen35 {
    fn params(&self) -> &ParamStore {
        &self.ps
    }
    fn params_mut(&mut self) -> &mut ParamStore {
        &mut self.ps
    }
    fn vocab(&self) -> usize {
        self.cfg.vocab
    }

    fn forward_backward(&mut self, gpu: &Gpu, batch: &DeviceBatch, loss_scale: f32, loss: &Tensor) -> Result<()> {
        let c = &self.cfg;
        let bf = DType::BF16;
        let t = batch.b * batch.s;
        let (d, f) = (c.hidden, c.ffn);
        let ps = &self.ps;

        // ---- forward ----
        let mut h = embedding::forward(gpu, &batch.tokens, ps.master(self.embed), 1.0)?;
        let mut pending: Option<Tensor> = None;
        let mut saved = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let (xin, y1, rstd1) = self.add_norm(gpu, &h, pending.as_ref(), l.ln1)?;
            let (mo, mix) = match &l.mixer {
                Mixer::Gdn(m) => self.gdn_forward(gpu, m, &y1, batch)?,
                Mixer::Attn(m) => self.attn_forward(gpu, m, &y1, batch)?,
            };
            let (xmid, y2, rstd2) = self.add_norm(gpu, &xin, Some(&mo), l.ln2)?;
            drop(mo);
            let gt = gpu.empty(&[t, f], bf)?;
            let ut = gpu.empty(&[t, f], bf)?;
            linear::forward(gpu, "gate_proj", &y2, ps.w(l.gate), &gt)?;
            linear::forward(gpu, "up_proj", &y2, ps.w(l.up), &ut)?;
            let act = swiglu::forward(gpu, &gt, &ut)?;
            let dn = gpu.empty(&[t, d], bf)?;
            linear::forward(gpu, "down_proj", &act, ps.w(l.down), &dn)?;
            pending = Some(dn);
            h = xmid.clone();
            saved.push(Saved {
                xin,
                y1,
                rstd1,
                mix,
                xmid,
                y2,
                rstd2,
                g: gt,
                u: ut,
                act,
            });
        }
        let (xf, yf, rstdf) = self.add_norm(gpu, &h, pending.as_ref(), self.norm)?;
        drop((h, pending));
        // Head + loss (tied: `self.head` is the embedding; its dW lands before the embedding backward).
        let dyf = gpu.empty(&[t, d], DType::F32)?;
        let grads = head_ce::Grads {
            loss,
            loss_accumulate: false,
            dx: &dyf,
            dx_accumulate: false,
            dw: ps.grad(self.head),
            dw_accumulate: true,
        };
        head_ce::forward_backward(gpu, &c.head_loss, &yf, ps.w(self.head), &batch.targets, loss_scale, &grads)?;

        // ---- backward ----
        let dres = gpu.empty(&[t, d], DType::F32)?;
        rmsnorm::backward_ex(gpu, &dyf, &xf, Some(ps.master(self.norm)), &SPEC, &rstdf, &dres, false, Some(ps.grad(self.norm)), true)?;
        drop((dyf, xf, yf, rstdf));
        for (l, sv) in self.layers.iter().zip(saved).rev() {
            // MLP branch.
            let dd = cast::cast(gpu, &dres, bf)?;
            linear::backward_weight(gpu, "down_proj.dw", &dd, &sv.act, ps.grad(l.down), true)?;
            let dact = gpu.empty(&[t, f], bf)?;
            linear::backward_input(gpu, "down_proj.dx", &dd, ps.w(l.down), &dact, false)?;
            drop((dd, sv.act));
            let (dg, du) = swiglu::backward(gpu, &sv.g, &sv.u, &dact)?;
            drop((dact, sv.g, sv.u));
            linear::backward_weight(gpu, "gate_proj.dw", &dg, &sv.y2, ps.grad(l.gate), true)?;
            linear::backward_weight(gpu, "up_proj.dw", &du, &sv.y2, ps.grad(l.up), true)?;
            let dy2 = gpu.empty(&[t, d], DType::F32)?;
            linear::backward_input(gpu, "gate_proj.dx", &dg, ps.w(l.gate), &dy2, false)?;
            linear::backward_input(gpu, "up_proj.dx", &du, ps.w(l.up), &dy2, true)?;
            drop((dg, du, sv.y2));
            rmsnorm::backward_ex(gpu, &dy2, &sv.xmid, Some(ps.master(l.ln2)), &SPEC, &sv.rstd2, &dres, true, Some(ps.grad(l.ln2)), true)?;
            drop((dy2, sv.xmid, sv.rstd2));

            // Token mixer branch.
            let dmo = cast::cast(gpu, &dres, bf)?;
            let dy1 = self.mixer_backward(gpu, l, sv.mix, &sv.y1, &dmo, batch)?;
            drop((dmo, sv.y1));
            rmsnorm::backward_ex(gpu, &dy1, &sv.xin, Some(ps.master(l.ln1)), &SPEC, &sv.rstd1, &dres, true, Some(ps.grad(l.ln1)), true)?;
        }
        if c.deterministic_embedding {
            embedding::backward_sorted(gpu, &batch.tok_uniq, &batch.tok_offsets, &batch.tok_order, batch.n_uniq, &dres, 1.0, ps.grad(self.embed))?;
        } else {
            embedding::backward(gpu, &batch.tokens, &dres, 1.0, ps.grad(self.embed))?;
        }
        Ok(())
    }

    fn flops(&self, b: usize, s: usize, doc_lengths: &[usize]) -> Flops {
        let c = &self.cfg;
        let tokens = (b * s) as f64;
        let d = c.hidden as f64;
        let mlp = 3.0 * d * c.ffn as f64;
        let attn = d * (2 * c.heads * c.head_dim + 2 * c.kv_heads * c.head_dim) as f64 + (c.heads * c.head_dim) as f64 * d;
        let gdn = d * (c.conv_dim() + c.value_dim() + 2 * c.lin_v_heads) as f64 + c.value_dim() as f64 * d;
        let n_full = c.full.iter().filter(|&&x| x).count() as f64;
        let n_gdn = c.layers as f64 - n_full;
        let params = c.layers as f64 * mlp + n_full * attn + n_gdn * gdn + d * c.vocab as f64;
        let dense = 2.0 * tokens * params;
        // Visible query-key pairs of causal per-document attention (scores + values: 4·Dh·Hq per
        // pair), plus the gated delta rule per token and value head in its recurrent form:
        // S^T k, the rank-1 update and S^T q, 2·dk·dv each.
        let pairs = flash::visible_pairs(doc_lengths, 0);
        let sdpa = n_full * 4.0 * (c.heads * c.head_dim) as f64 * pairs;
        let delta = n_gdn * tokens * c.lin_v_heads as f64 * 6.0 * (c.lin_k_dim * c.lin_v_dim) as f64;
        Flops { dense, attention: sdpa + delta }
    }

    fn describe(&self) -> Value {
        let c = &self.cfg;
        let types: Vec<Value> = c.full.iter().map(|&f| Value::from(if f { "full_attention" } else { "linear_attention" })).collect();
        obj! {
            "key" => KEY,
            "architecture" => "Qwen3_5ForCausalLM",
            "vocab_size" => c.vocab,
            "hidden_size" => c.hidden,
            "num_hidden_layers" => c.layers,
            "layer_types" => Value::List(types),
            "num_attention_heads" => c.heads,
            "num_key_value_heads" => c.kv_heads,
            "head_dim" => c.head_dim,
            "intermediate_size" => c.ffn,
            "linear_num_key_heads" => c.lin_k_heads,
            "linear_num_value_heads" => c.lin_v_heads,
            "linear_key_head_dim" => c.lin_k_dim,
            "linear_value_head_dim" => c.lin_v_dim,
            "linear_conv_kernel_dim" => c.conv_width,
            "rms_norm_eps" => c.eps as f64,
            "rope_theta" => c.rope_theta,
            "partial_rotary_factor" => c.partial_rotary,
            "max_position_embeddings" => c.max_positions,
            "tie_word_embeddings" => c.tie_word_embeddings,
            "head_loss" => c.head_loss.variant.name(),
            "deterministic_embedding" => c.deterministic_embedding,
            "compute_dtype" => self.ps.compute.name(),
            "params" => self.ps.numel(),
        }
    }
}

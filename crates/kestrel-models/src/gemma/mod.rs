//! `gemma`: the Gemma 4 text decoder (HF `Gemma4ForCausalLM`, `google/gemma-4-E2B`
//! `text_config`), forward and backward of every parameter.
//!
//! Per layer `i` (HF `Gemma4TextDecoderLayer`, sandwich norms):
//!
//! ```text
//! h += post_attention_layernorm(o_proj(attn(input_layernorm(h))))
//! h += post_feedforward_layernorm(down(gelu_tanh(gate(x)) * up(x))),  x = pre_feedforward_layernorm(h)
//! h += post_per_layer_input_norm(per_layer_projection(gelu_tanh(per_layer_input_gate(h)) * ple[:, i]))
//! ```
//!
//! Attention: `q_norm` → RoPE on q; non-shared layers also `k_norm` → RoPE on k and the
//! weight-free `v_norm` on v; MQA (one K/V head), scale 1, causal within each document,
//! sliding layers windowed (512 keys, `head_dim` 256, default RoPE θ 1e4), full layers
//! `global_head_dim` 512 with proportional RoPE (θ 1e6, 64 rotated pairs over 512).
//! The last `num_kv_shared_layers` layers (C009) have no k/v projections or norms and
//! attend to the normed + roped K/V of the last non-shared layer of their type; their
//! MLP is twice as wide. In backward the source layer's dK/dV (F32) collect every
//! consumer's contribution (`flash::backward_into` with `accumulate`) before its own
//! attention backward adds to them and they go through RoPE, k_norm/v_norm and the k/v
//! projections.
//!
//! Per-layer embeddings (PLE, `embedding/ple`): `ple = (norm(per_layer_model_projection(e)
//! · D^-0.5) + embed_tokens_per_layer[id] · √P) · 2^-0.5`, `[T, L·P]` F32, sliced per layer.
//! Embedding `· √D` in F32; head tied to the embedding with the final logits softcapped
//! (`tanh`, 30) inside `loss/linear_cross_entropy`.
//!
//! Mixed precision is HF Trainer's BF16 autocast over FP32 parameters: the residual
//! stream, the embedding, PLE and norms' math are F32; matmul operands are BF16 copies;
//! norms of F32 inputs give BF16 (the autocast cast at the next GEMM), norms of BF16
//! branch outputs give BF16; q/k after RoPE are BF16 (HF's RoPE runs in F32 with F32
//! cos/sin, the attention call casts to BF16).
//!
//! The model only orders kernels from `kestrel_cuda::ops` and keeps the activations
//! backward needs; it owns no CUDA code.

mod config;

pub use config::{AttnImpl, Config, LayerType};

use kestrel_cuda::ops::activation::geglu;
use kestrel_cuda::ops::attention::flash;
use kestrel_cuda::ops::elementwise::{cast, residual_add};
use kestrel_cuda::ops::embedding::lookup as embedding;
use kestrel_cuda::ops::embedding::ple;
use kestrel_cuda::ops::gemm::cublas as linear;
use kestrel_cuda::ops::loss::linear_cross_entropy as head_ce;
use kestrel_cuda::ops::norm::qk_norm;
use kestrel_cuda::ops::norm::rmsnorm::{self, NormSpec};
use kestrel_cuda::ops::position::rope::{self, Geom, HeadView, Rope, RopeFreqs, RopeLayout};
use kestrel_cuda::{DType, Gpu, Tensor};
use kestrel_engine::data::DeviceBatch;
use kestrel_engine::{BuildContext, Flops, Init, Model, P, ParamStore, Result, Value, obj};

pub const KEY: &str = "gemma";
pub const SUMMARY: &str = "Gemma 4 text decoder (E2B): MQA sliding/full attention, shared KV, PLE, GeGLU, softcapped tied head";

const BF16: DType = DType::BF16;
const F32: DType = DType::F32;

/// k/v parameters of a layer that computes its own K/V.
struct KvParams {
    k: P,
    v: P,
    k_norm: P,
}

struct Layer {
    ty: LayerType,
    dh: usize,
    ffn: usize,
    window: usize,
    /// For KV-shared layers: the layer whose K/V they read.
    source: Option<usize>,
    ln_in: P,
    q: P,
    q_norm: P,
    kv: Option<KvParams>,
    o: P,
    ln_post_attn: P,
    ln_pre_ff: P,
    gate: P,
    up: P,
    down: P,
    ln_post_ff: P,
    ple_gate: P,
    ple_proj: P,
    ln_post_ple: P,
}

pub struct Gemma {
    cfg: Config,
    ps: ParamStore,
    embed: P,
    head: P,
    ple_table: P,
    ple_model_proj: P,
    ple_proj_norm: P,
    layers: Vec<Layer>,
    norm: P,
    rope_local: Rope,
    rope_global: Rope,
}

/// What a layer with its own K/V keeps for the k/v backward.
struct KvSaved {
    k_raw: Tensor,
    rstd_k: Tensor,
    v_raw: Tensor,
    rstd_v: Tensor,
}

/// Activations one layer keeps for backward.
struct Saved {
    /// Layer input (F32) and its input_layernorm output (BF16).
    xin: Tensor,
    y1: Tensor,
    rstd_in: Tensor,
    q_raw: Tensor,
    rstd_q: Tensor,
    kv: Option<KvSaved>,
    attn: flash::Saved,
    o: Tensor,
    rstd_post_attn: Tensor,
    h_mid: Tensor,
    y2: Tensor,
    rstd_pre_ff: Tensor,
    g: Tensor,
    u: Tensor,
    act: Tensor,
    dn: Tensor,
    rstd_post_ff: Tensor,
    /// BF16 copy of the residual stream after the MLP (PLE gate GEMM input).
    hb: Tensor,
    pg: Tensor,
    m: Tensor,
    pp: Tensor,
    rstd_post_ple: Tensor,
}

pub fn build(gpu: &Gpu, v: &Value, ctx: &BuildContext) -> Result<Box<dyn Model>> {
    Ok(Box::new(Gemma::new(gpu, Config::from_value(v, ctx)?, ctx.compute)?))
}

impl Gemma {
    pub fn new(gpu: &Gpu, cfg: Config, compute: DType) -> Result<Gemma> {
        let mut ps = ParamStore::new(compute);
        let (d, nl, p, hq) = (cfg.hidden, cfg.layers(), cfg.ple_dim, cfg.heads);
        let w = Init::Normal { std: cfg.init_std };
        // Parameter order follows HF `named_parameters()`; matrices decay, vectors do not
        // (as `hf_trainer` groups them by `p.dim() >= 2`).
        let embed = ps.add(gpu, "model.embed_tokens.weight", &[cfg.vocab, d], w, true, cfg.tie_word_embeddings)?;
        let mut layers = Vec::with_capacity(nl);
        for i in 0..nl {
            let n = |s: &str| format!("model.layers.{i}.{s}");
            let (dh, ffn) = (cfg.head_dim_of(i), cfg.ffn_of(i));
            let q = ps.add(gpu, &n("self_attn.q_proj.weight"), &[hq * dh, d], w, true, true)?;
            let q_norm = ps.add(gpu, &n("self_attn.q_norm.weight"), &[dh], Init::Ones, false, false)?;
            let kv = if cfg.is_consumer(i) {
                None
            } else {
                let k_norm = ps.add(gpu, &n("self_attn.k_norm.weight"), &[dh], Init::Ones, false, false)?;
                let k = ps.add(gpu, &n("self_attn.k_proj.weight"), &[dh, d], w, true, true)?;
                let v = ps.add(gpu, &n("self_attn.v_proj.weight"), &[dh, d], w, true, true)?;
                Some(KvParams { k, v, k_norm })
            };
            let o = ps.add(gpu, &n("self_attn.o_proj.weight"), &[d, hq * dh], w, true, true)?;
            let gate = ps.add(gpu, &n("mlp.gate_proj.weight"), &[ffn, d], w, true, true)?;
            let up = ps.add(gpu, &n("mlp.up_proj.weight"), &[ffn, d], w, true, true)?;
            let down = ps.add(gpu, &n("mlp.down_proj.weight"), &[d, ffn], w, true, true)?;
            let ln_in = ps.add(gpu, &n("input_layernorm.weight"), &[d], Init::Ones, false, false)?;
            let ln_post_attn = ps.add(gpu, &n("post_attention_layernorm.weight"), &[d], Init::Ones, false, false)?;
            let ln_pre_ff = ps.add(gpu, &n("pre_feedforward_layernorm.weight"), &[d], Init::Ones, false, false)?;
            let ln_post_ff = ps.add(gpu, &n("post_feedforward_layernorm.weight"), &[d], Init::Ones, false, false)?;
            let ple_gate = ps.add(gpu, &n("per_layer_input_gate.weight"), &[p, d], w, true, true)?;
            let ple_proj = ps.add(gpu, &n("per_layer_projection.weight"), &[d, p], w, true, true)?;
            let ln_post_ple = ps.add(gpu, &n("post_per_layer_input_norm.weight"), &[d], Init::Ones, false, false)?;
            layers.push(Layer {
                ty: cfg.layer_types[i],
                dh,
                ffn,
                window: cfg.window_of(i),
                source: cfg.kv_source(i),
                ln_in,
                q,
                q_norm,
                kv,
                o,
                ln_post_attn,
                ln_pre_ff,
                gate,
                up,
                down,
                ln_post_ff,
                ple_gate,
                ple_proj,
                ln_post_ple,
            });
        }
        let norm = ps.add(gpu, "model.norm.weight", &[d], Init::Ones, false, false)?;
        // The PLE table is only gathered (F32 master), never a GEMM operand.
        let ple_table = ps.add(gpu, "model.embed_tokens_per_layer.weight", &[cfg.vocab, nl * p], w, true, false)?;
        let ple_model_proj = ps.add(gpu, "model.per_layer_model_projection.weight", &[nl * p, d], w, true, true)?;
        let ple_proj_norm = ps.add(gpu, "model.per_layer_projection_norm.weight", &[p], Init::Ones, false, false)?;
        let head = if cfg.tie_word_embeddings {
            embed
        } else {
            ps.add(gpu, "lm_head.weight", &[cfg.vocab, d], w, true, true)?
        };
        let rope_local = Rope::new(
            gpu,
            &RopeFreqs::default(cfg.rope_local_theta, cfg.head_dim),
            RopeLayout::half(cfg.head_dim),
            cfg.max_positions,
        )?;
        let gfreqs = RopeFreqs::proportional(cfg.rope_global_theta, cfg.global_head_dim, cfg.rope_global_partial, 1.0);
        let rope_global = Rope::new(
            gpu,
            &gfreqs,
            RopeLayout::proportional(cfg.global_head_dim, gfreqs.pairs()),
            cfg.max_positions,
        )?;
        Ok(Gemma {
            cfg,
            ps,
            embed,
            head,
            ple_table,
            ple_model_proj,
            ple_proj_norm,
            layers,
            norm,
            rope_local,
            rope_global,
        })
    }

    fn rope(&self, ty: LayerType) -> &Rope {
        match ty {
            LayerType::Sliding => &self.rope_local,
            LayerType::Full => &self.rope_global,
        }
    }

    fn spec(&self) -> NormSpec {
        NormSpec { eps: self.cfg.eps, ..NormSpec::GEMMA4 }
    }

    /// `x = h + r` (new F32 buffer, or `h` itself when `in_place`) when `r` is given, then
    /// `y = norm(x)` in `out` dtype. Returns `(x, y, rstd)`.
    fn add_norm(&self, gpu: &Gpu, h: &Tensor, r: Option<&Tensor>, w: P, out: DType, in_place: bool) -> Result<(Tensor, Tensor, Tensor)> {
        let (t, d) = (h.rows(), h.dim(-1));
        let y = gpu.empty(&[t, d], out)?;
        let rstd = gpu.empty(&[t], F32)?;
        let (w, spec) = (self.ps.master(w), self.spec());
        let x = match r {
            None => {
                rmsnorm::forward_ex(gpu, h, Some(w), &spec, &y, &rstd)?;
                h.clone()
            }
            Some(r) => {
                let x = if in_place { h.clone() } else { gpu.empty(&[t, d], F32)? };
                if self.cfg.fused_add_rmsnorm {
                    rmsnorm::add_forward_ex(gpu, h, r, &x, Some(w), &spec, &y, &rstd)?;
                } else {
                    residual_add::forward_into(gpu, h, r, &x)?;
                    rmsnorm::forward_ex(gpu, &x, Some(w), &spec, &y, &rstd)?;
                }
                x
            }
        };
        Ok((x, y, rstd))
    }

    /// Sandwich post-norm of a BF16 branch output: `(y BF16, rstd)`.
    fn post_norm(&self, gpu: &Gpu, x: &Tensor, w: P) -> Result<(Tensor, Tensor)> {
        let y = gpu.empty(x.shape(), BF16)?;
        let rstd = gpu.empty(&[x.rows()], F32)?;
        rmsnorm::forward_ex(gpu, x, Some(self.ps.master(w)), &self.spec(), &y, &rstd)?;
        Ok((y, rstd))
    }

    /// Backward of a post-norm from the residual gradient: the branch output's gradient
    /// (BF16, as HF's `residual + bf16_branch` hands it back) through the norm.
    fn post_norm_backward(&self, gpu: &Gpu, dres: &Tensor, x: &Tensor, w: P, rstd: &Tensor) -> Result<Tensor> {
        let dy = cast::cast(gpu, dres, BF16)?;
        let dx = gpu.empty(x.shape(), BF16)?;
        rmsnorm::backward_ex(gpu, &dy, x, Some(self.ps.master(w)), &self.spec(), rstd, &dx, false, Some(self.ps.grad(w)), true)?;
        Ok(dx)
    }

    fn gemm(gpu: &Gpu, label: &'static str, x: &Tensor, w: &Tensor, n: usize) -> Result<Tensor> {
        let y = gpu.empty(&[x.rows(), n], BF16)?;
        linear::forward(gpu, label, x, w, &y)?;
        Ok(y)
    }
}

impl Model for Gemma {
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
        let ps = &self.ps;
        let (b, s) = (batch.b, batch.s);
        let t = b * s;
        let (d, nl, p, hq) = (c.hidden, c.layers(), c.ple_dim, c.heads);
        let spec = self.spec();
        let pos = &batch.positions;

        // ---- embeddings and per-layer inputs ----
        let x0 = embedding::forward(gpu, &batch.tokens, ps.master(self.embed), (d as f64).sqrt() as f32)?;
        let x0b = cast::cast(gpu, &x0, BF16)?;
        let pmp = Self::gemm(gpu, "ple_model_proj", &x0b, ps.w(self.ple_model_proj), nl * p)?;
        let (ple_in, ple_rstd) = ple::combine_forward(
            gpu,
            &batch.tokens,
            ps.master(self.ple_table),
            &pmp,
            ps.master(self.ple_proj_norm),
            nl,
            p,
            d,
            c.eps,
        )?;

        // ---- layers ----
        let mut h = x0;
        // The previous layer's PLE branch output, added to `h` by the next norm.
        let mut pending: Option<Tensor> = None;
        // Normed + roped K/V of each layer that computes its own (read by consumers).
        let mut kv_of: Vec<Option<(Tensor, Tensor)>> = vec![None; nl];
        let mut saved = Vec::with_capacity(nl);
        for (i, l) in self.layers.iter().enumerate() {
            let dh = l.dh;
            let rope = self.rope(l.ty);
            // A pending PLE output is added in place: the pre-add stream is not needed later.
            let (xin, y1, rstd_in) = self.add_norm(gpu, &h, pending.as_ref(), l.ln_in, BF16, true)?;
            // q: q_proj -> q_norm (per head) -> RoPE + head split.
            let q_raw = Self::gemm(gpu, "q_proj", &y1, ps.w(l.q), hq * dh)?;
            let qn = gpu.empty(&[t, hq * dh], BF16)?;
            let rstd_q = gpu.empty(&[t * hq], F32)?;
            qk_norm::forward(
                gpu,
                t,
                hq,
                dh,
                &spec,
                qk_norm::dense(&q_raw, t, hq, dh),
                Some(ps.master(l.q_norm)),
                qk_norm::dense(&qn, t, hq, dh),
                &rstd_q,
            )?;
            let qh = rope::forward_split(gpu, Geom { b, s, heads: hq, dh }, rope, pos, &qn)?;
            drop(qn);
            // k, v: own projections, or the source layer's.
            let (kh, vh, kv) = match &l.kv {
                Some(kvp) => {
                    let k_raw = Self::gemm(gpu, "k_proj", &y1, ps.w(kvp.k), dh)?;
                    let v_raw = Self::gemm(gpu, "v_proj", &y1, ps.w(kvp.v), dh)?;
                    // One K/V head: [B*S, Dh] is already the [B, 1, S, Dh] attention layout.
                    let kh = gpu.empty(&[t, dh], BF16)?;
                    let vh = gpu.empty(&[t, dh], BF16)?;
                    let (rstd_k, rstd_v) = (gpu.empty(&[t], F32)?, gpu.empty(&[t], F32)?);
                    let one = |x| qk_norm::dense(x, t, 1, dh);
                    qk_norm::forward(gpu, t, 1, dh, &spec, one(&k_raw), Some(ps.master(kvp.k_norm)), one(&kh), &rstd_k)?;
                    qk_norm::forward(gpu, t, 1, dh, &spec, one(&v_raw), None, one(&vh), &rstd_v)?;
                    let g1 = Geom { b, s, heads: 1, dh };
                    rope::apply_inplace(gpu, g1, rope, pos, &kh, HeadView::tokens(g1), false)?;
                    kv_of[i] = Some((kh.clone(), vh.clone()));
                    (
                        kh,
                        vh,
                        Some(KvSaved {
                            k_raw,
                            rstd_k,
                            v_raw,
                            rstd_v,
                        }),
                    )
                }
                None => {
                    let src = l.source.expect("consumer layer has a source");
                    let (kh, vh) = kv_of[src].clone().expect("source K/V computed earlier");
                    (kh, vh, None)
                }
            };
            let fc = flash::Config::new(flash::Heads { b, s, hq, hkv: 1, dh }).window(l.window).scale(1.0);
            let (att, attn) = flash::forward(gpu, &fc, &qh, &kh, &vh, &batch.doc_start, None)?;
            drop((qh, kh, vh));
            let o = Self::gemm(gpu, "o_proj", &att, ps.w(l.o), d)?;
            drop(att);
            let (ao, rstd_post_attn) = self.post_norm(gpu, &o, l.ln_post_attn)?;
            let (h_mid, y2, rstd_pre_ff) = self.add_norm(gpu, &xin, Some(&ao), l.ln_pre_ff, BF16, false)?;
            drop(ao);
            // MLP (GeGLU).
            let g = Self::gemm(gpu, "gate_proj", &y2, ps.w(l.gate), l.ffn)?;
            let u = Self::gemm(gpu, "up_proj", &y2, ps.w(l.up), l.ffn)?;
            let act = gpu.empty(&[t, l.ffn], BF16)?;
            geglu::forward_into(gpu, &g, &u, &act)?;
            let dn = Self::gemm(gpu, "down_proj", &act, ps.w(l.down), d)?;
            let (mo, rstd_post_ff) = self.post_norm(gpu, &dn, l.ln_post_ff)?;
            let h_ff = gpu.empty(&[t, d], F32)?;
            residual_add::forward_into(gpu, &h_mid, &mo, &h_ff)?;
            drop(mo);
            // PLE branch.
            let hb = cast::cast(gpu, &h_ff, BF16)?;
            let pg = Self::gemm(gpu, "ple_gate", &hb, ps.w(l.ple_gate), p)?;
            let m = gpu.empty(&[t, p], BF16)?;
            ple::gate_forward(gpu, &pg, &ple_in, i, nl, p, &m)?;
            let pp = Self::gemm(gpu, "ple_proj", &m, ps.w(l.ple_proj), d)?;
            let (po, rstd_post_ple) = self.post_norm(gpu, &pp, l.ln_post_ple)?;
            // `layer_scalar` is a constant-1 buffer in HF: no op.
            pending = Some(po);
            h = h_ff;
            saved.push(Saved {
                xin,
                y1,
                rstd_in,
                q_raw,
                rstd_q,
                kv,
                attn,
                o,
                rstd_post_attn,
                h_mid,
                y2,
                rstd_pre_ff,
                g,
                u,
                act,
                dn,
                rstd_post_ff,
                hb,
                pg,
                m,
                pp,
                rstd_post_ple,
            });
        }
        drop(kv_of);
        let (xf, yf, rstdf) = self.add_norm(gpu, &h, pending.as_ref(), self.norm, BF16, true)?;
        drop((h, pending));

        // ---- head + loss (forward and backward). A tied head's dW lands in the
        // embedding gradient before the embedding backward adds to it. ----
        let dyf = gpu.empty(&[t, d], F32)?;
        let _row_loss = head_ce::forward_backward(
            gpu,
            &c.head_loss,
            &yf,
            ps.w(self.head),
            &batch.targets,
            loss_scale,
            &head_ce::Grads {
                loss,
                loss_accumulate: false,
                dx: &dyf,
                dx_accumulate: false,
                dw: ps.grad(self.head),
                dw_accumulate: true,
            },
        )?;

        // ---- backward ----
        // `dres`: gradient of the residual stream, updated in place layer by layer.
        let dres = gpu.empty(&[t, d], F32)?;
        rmsnorm::backward_ex(gpu, &dyf, &xf, Some(ps.master(self.norm)), &spec, &rstdf, &dres, false, Some(ps.grad(self.norm)), true)?;
        drop((dyf, xf, yf, rstdf));
        // Gradient of the per-layer inputs, accumulated slice by slice.
        let dple = gpu.zeros(&[t, nl * p], F32)?;
        // dK/dV (F32, [B*S, Dh]) of every K/V source, accumulated by its consumers first.
        let mut dkv_of: Vec<Option<(Tensor, Tensor)>> = Vec::with_capacity(nl);
        for (i, l) in self.layers.iter().enumerate() {
            dkv_of.push(if c.is_store(i) {
                Some((gpu.zeros(&[t, l.dh], F32)?, gpu.zeros(&[t, l.dh], F32)?))
            } else {
                None
            });
        }

        for (i, (l, sv)) in self.layers.iter().zip(saved).enumerate().rev() {
            let dh = l.dh;
            // PLE branch: h_out = h_ff + post_ple_norm(ple_proj(m)).
            let dpp = self.post_norm_backward(gpu, &dres, &sv.pp, l.ln_post_ple, &sv.rstd_post_ple)?;
            linear::backward_weight(gpu, "ple_proj.dw", &dpp, &sv.m, ps.grad(l.ple_proj), true)?;
            let dm = gpu.empty(&[t, p], BF16)?;
            linear::backward_input(gpu, "ple_proj.dx", &dpp, ps.w(l.ple_proj), &dm, false)?;
            drop(dpp);
            let dpg = gpu.empty(&[t, p], BF16)?;
            ple::gate_backward(gpu, &sv.pg, &ple_in, i, nl, p, &dm, &dpg, &dple)?;
            drop(dm);
            linear::backward_weight(gpu, "ple_gate.dw", &dpg, &sv.hb, ps.grad(l.ple_gate), true)?;
            linear::backward_input(gpu, "ple_gate.dx", &dpg, ps.w(l.ple_gate), &dres, true)?;
            drop(dpg);

            // MLP branch: h_ff = h_mid + post_ff_norm(down(geglu(gate(y2), up(y2)))).
            let ddn = self.post_norm_backward(gpu, &dres, &sv.dn, l.ln_post_ff, &sv.rstd_post_ff)?;
            linear::backward_weight(gpu, "down_proj.dw", &ddn, &sv.act, ps.grad(l.down), true)?;
            let dact = gpu.empty(&[t, l.ffn], BF16)?;
            linear::backward_input(gpu, "down_proj.dx", &ddn, ps.w(l.down), &dact, false)?;
            drop(ddn);
            let dg = gpu.empty(&[t, l.ffn], BF16)?;
            let du = gpu.empty(&[t, l.ffn], BF16)?;
            geglu::backward_into(gpu, &sv.g, &sv.u, &dact, &dg, &du)?;
            drop(dact);
            linear::backward_weight(gpu, "gate_proj.dw", &dg, &sv.y2, ps.grad(l.gate), true)?;
            linear::backward_weight(gpu, "up_proj.dw", &du, &sv.y2, ps.grad(l.up), true)?;
            let dy2 = gpu.empty(&[t, d], F32)?;
            linear::backward_input(gpu, "gate_proj.dx", &dg, ps.w(l.gate), &dy2, false)?;
            linear::backward_input(gpu, "up_proj.dx", &du, ps.w(l.up), &dy2, true)?;
            drop((dg, du));
            rmsnorm::backward_ex(gpu, &dy2, &sv.h_mid, Some(ps.master(l.ln_pre_ff)), &spec, &sv.rstd_pre_ff, &dres, true, Some(ps.grad(l.ln_pre_ff)), true)?;
            drop(dy2);

            // Attention branch: h_mid = xin + post_attn_norm(o_proj(attn)).
            let dob = self.post_norm_backward(gpu, &dres, &sv.o, l.ln_post_attn, &sv.rstd_post_attn)?;
            linear::backward_weight(gpu, "o_proj.dw", &dob, &sv.attn.out, ps.grad(l.o), true)?;
            let datt = gpu.empty(&[t, hq * dh], BF16)?;
            linear::backward_input(gpu, "o_proj.dx", &dob, ps.w(l.o), &datt, false)?;
            drop(dob);
            let dqh = gpu.empty(&[b, hq, s, dh], BF16)?;
            // dK/dV target: the source's accumulators (consumers and stores), or fresh.
            let target = l.source.unwrap_or(i);
            let fresh;
            let ((dk, dv), accumulate) = match &dkv_of[target] {
                Some(acc) => (acc, true),
                None => {
                    fresh = (gpu.empty(&[t, dh], F32)?, gpu.empty(&[t, dh], F32)?);
                    (&fresh, false)
                }
            };
            flash::backward_into(
                gpu,
                &sv.attn,
                &datt,
                &flash::Targets {
                    dq: &dqh,
                    dk,
                    dv,
                    accumulate,
                    dsinks: None,
                },
            )?;
            drop((datt, sv.attn));
            let rope = self.rope(l.ty);
            let dqn = rope::backward_split(gpu, Geom { b, s, heads: hq, dh }, rope, pos, &dqh)?;
            drop(dqh);
            let dq = gpu.empty(&[t, hq * dh], BF16)?;
            qk_norm::backward(
                gpu,
                t,
                hq,
                dh,
                &spec,
                qk_norm::dense(&dqn, t, hq, dh),
                qk_norm::dense(&sv.q_raw, t, hq, dh),
                Some(ps.master(l.q_norm)),
                &sv.rstd_q,
                qk_norm::dense(&dq, t, hq, dh),
                false,
                Some(ps.grad(l.q_norm)),
                true,
            )?;
            drop(dqn);
            linear::backward_weight(gpu, "q_proj.dw", &dq, &sv.y1, ps.grad(l.q), true)?;
            let dy1 = gpu.empty(&[t, d], F32)?;
            linear::backward_input(gpu, "q_proj.dx", &dq, ps.w(l.q), &dy1, false)?;
            drop(dq);
            if let (Some(kvp), Some(ks)) = (&l.kv, &sv.kv) {
                // All consumers (later layers, already processed) have added to dk/dv.
                let g1 = Geom { b, s, heads: 1, dh };
                rope::apply_inplace(gpu, g1, rope, pos, dk, HeadView::tokens(g1), true)?;
                let one = |x| qk_norm::dense(x, t, 1, dh);
                let dkr = gpu.empty(&[t, dh], BF16)?;
                let dvr = gpu.empty(&[t, dh], BF16)?;
                qk_norm::backward(
                    gpu,
                    t,
                    1,
                    dh,
                    &spec,
                    one(dk),
                    one(&ks.k_raw),
                    Some(ps.master(kvp.k_norm)),
                    &ks.rstd_k,
                    one(&dkr),
                    false,
                    Some(ps.grad(kvp.k_norm)),
                    true,
                )?;
                qk_norm::backward(gpu, t, 1, dh, &spec, one(dv), one(&ks.v_raw), None, &ks.rstd_v, one(&dvr), false, None, false)?;
                linear::backward_weight(gpu, "k_proj.dw", &dkr, &sv.y1, ps.grad(kvp.k), true)?;
                linear::backward_weight(gpu, "v_proj.dw", &dvr, &sv.y1, ps.grad(kvp.v), true)?;
                linear::backward_input(gpu, "k_proj.dx", &dkr, ps.w(kvp.k), &dy1, true)?;
                linear::backward_input(gpu, "v_proj.dx", &dvr, ps.w(kvp.v), &dy1, true)?;
            }
            dkv_of[i] = None;
            rmsnorm::backward_ex(gpu, &dy1, &sv.xin, Some(ps.master(l.ln_in)), &spec, &sv.rstd_in, &dres, true, Some(ps.grad(l.ln_in)), true)?;
        }

        // ---- per-layer inputs and embeddings ----
        let dpmp = gpu.empty(&[t, nl * p], BF16)?;
        ple::combine_backward(
            gpu,
            &ple::SortedIds {
                uniq: &batch.tok_uniq,
                offsets: &batch.tok_offsets,
                order: &batch.tok_order,
                n_uniq: batch.n_uniq,
                // No padding row: packed pretraining has no padding and the main embedding
                // backward treats every id alike (HF reference: `pad_token_id=None`).
                padding_idx: None,
            },
            ps.grad(self.ple_table),
            &pmp,
            ps.master(self.ple_proj_norm),
            &ple_rstd,
            &dple,
            &dpmp,
            ps.grad(self.ple_proj_norm),
            nl,
            p,
            d,
            c.eps,
        )?;
        drop((dple, ple_in, ple_rstd, pmp));
        linear::backward_weight(gpu, "ple_model_proj.dw", &dpmp, &x0b, ps.grad(self.ple_model_proj), true)?;
        linear::backward_input(gpu, "ple_model_proj.dx", &dpmp, ps.w(self.ple_model_proj), &dres, true)?;
        drop((dpmp, x0b));
        let scale = (d as f64).sqrt() as f32;
        if c.deterministic_embedding {
            embedding::backward_sorted(
                gpu,
                &batch.tok_uniq,
                &batch.tok_offsets,
                &batch.tok_order,
                batch.n_uniq,
                &dres,
                scale,
                ps.grad(self.embed),
            )?;
        } else {
            embedding::backward(gpu, &batch.tokens, &dres, scale, ps.grad(self.embed))?;
        }
        Ok(())
    }

    fn flops(&self, b: usize, s: usize, doc_lengths: &[usize]) -> Flops {
        let c = &self.cfg;
        let (d, p, hq, nl) = (c.hidden as f64, c.ple_dim as f64, c.heads as f64, c.layers() as f64);
        let tokens = (b * s) as f64;
        // Parameters of the matmuls actually executed (KV-shared layers have no k/v GEMMs).
        let mut params = d * nl * p + d * c.vocab as f64; // per_layer_model_projection + head
        let mut attention = 0.0;
        for (i, l) in self.layers.iter().enumerate() {
            let dh = l.dh as f64;
            params += 2.0 * d * hq * dh; // q, o
            if !c.is_consumer(i) {
                params += 2.0 * d * dh; // k, v (one head)
            }
            params += 3.0 * d * l.ffn as f64 + 2.0 * d * p; // MLP, PLE gate + projection
            attention += 4.0 * dh * hq * flash::visible_pairs(doc_lengths, l.window);
        }
        Flops {
            dense: 2.0 * tokens * params,
            attention,
        }
    }

    fn describe(&self) -> Value {
        let c = &self.cfg;
        let types: Vec<&str> = c.layer_types.iter().map(|t| t.hf_name()).collect();
        let sources: Vec<Option<usize>> = (0..c.layers()).map(|i| c.kv_source(i)).collect();
        obj! {
            "key" => KEY,
            "architecture" => "Gemma4ForCausalLM",
            "vocab_size" => c.vocab,
            "vocab_size_per_layer_input" => c.vocab,
            "hidden_size" => c.hidden,
            "num_hidden_layers" => c.layers(),
            "layer_types" => types,
            "num_kv_shared_layers" => c.num_kv_shared_layers,
            "kv_sources" => sources,
            "num_attention_heads" => c.heads,
            "num_key_value_heads" => c.kv_heads,
            "head_dim" => c.head_dim,
            "global_head_dim" => c.global_head_dim,
            "sliding_window" => c.sliding_window,
            "rope_local_theta" => c.rope_local_theta,
            "rope_global_theta" => c.rope_global_theta,
            "rope_global_partial_rotary_factor" => c.rope_global_partial,
            "attention_scale" => 1.0,
            "intermediate_size" => c.ffn,
            "use_double_wide_mlp" => c.double_wide_mlp,
            "hidden_activation" => "gelu_pytorch_tanh",
            "hidden_size_per_layer_input" => c.ple_dim,
            "final_logit_softcapping" => c.softcap,
            "rms_norm_eps" => c.eps as f64,
            "tie_word_embeddings" => c.tie_word_embeddings,
            "max_position_embeddings" => c.max_positions,
            "initializer_range" => c.init_std,
            "pad_token_id" => Value::Null,
            "attention" => c.attention.name(),
            "head_loss" => c.head_loss.variant.name(),
            "head_chunk_rows" => c.head_loss.chunk_rows,
            "fused_add_rmsnorm" => c.fused_add_rmsnorm,
            "deterministic_embedding" => c.deterministic_embedding,
            "compute_dtype" => self.ps.compute.name(),
            "params" => self.ps.numel(),
        }
    }
}

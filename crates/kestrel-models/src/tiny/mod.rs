//! `tiny`: a small Llama-architecture decoder (RMSNorm, RoPE, causal MHA, SwiGLU MLP,
//! untied LM head), the framework's end-to-end test model and the minimal example of a
//! model plug-in. Opt-in (00.5 shared components; defaults keep the 00 path): a tied head
//! (`tie_word_embeddings`, C006) and the chunked/fused head + loss of
//! `loss/linear_cross_entropy` (`head_loss`, C140), and `attention/flash` instead of
//! `attention/naive` (`attention: flash`, C001/C154). Parameter names and math follow `transformers.LlamaForCausalLM`, so
//! the HF reference (`src/kestrel/reference/tiny/`) loads the same weights.
//!
//! Mixed precision follows `torch.autocast(bfloat16)` over FP32 parameters:
//! the residual stream, norms, softmax and loss are FP32; matmul operands are BF16
//! (copies of the FP32 masters) with FP32 accumulation; branch outputs are BF16.
//!
//! The model only orders kernels from `kestrel_cuda::ops` and keeps the activations
//! backward needs; it owns no CUDA code.

use kestrel_cuda::ops::activation::swiglu;
use kestrel_cuda::ops::attention::flash;
use kestrel_cuda::ops::attention::naive as attention;
use kestrel_cuda::ops::elementwise::{cast, residual_add};
use kestrel_cuda::ops::embedding::lookup as embedding;
use kestrel_cuda::ops::gemm::cublas as linear;
use kestrel_cuda::ops::loss::cross_entropy;
use kestrel_cuda::ops::loss::linear_cross_entropy::{self as head_ce, HeadLoss, Variant};
use kestrel_cuda::ops::norm::{add_rmsnorm, rmsnorm};
use kestrel_cuda::ops::position::rope::{self, Heads, RopeTable};
use kestrel_cuda::{DType, Gpu, Tensor};
use kestrel_engine::data::DeviceBatch;
use kestrel_engine::{BuildContext, Error, Flops, Init, Model, P, ParamStore, Result, Value, obj};

pub const KEY: &str = "tiny";
pub const SUMMARY: &str = "Llama-architecture decoder (RMSNorm, RoPE, MHA, SwiGLU, untied head); end-to-end test model";

#[derive(Clone, Debug)]
pub struct Config {
    pub vocab: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub eps: f32,
    pub rope_theta: f64,
    pub max_positions: usize,
    pub init_std: f64,
    /// Fuse the residual add into the following RMSNorm (`norm/add_rmsnorm`).
    pub fused_add_rmsnorm: bool,
    /// Sorted (bitwise reproducible) embedding backward; `false` uses atomics.
    pub deterministic_embedding: bool,
    /// The LM head is the input embedding (`model.embed_tokens.weight`, HF
    /// `tie_word_embeddings`): one parameter, one gradient, one update.
    pub tie_word_embeddings: bool,
    /// Head + loss through `loss/linear_cross_entropy` (`materialized`, `chunked`, `fused`;
    /// rows per chunk `head_chunk_rows`). `None`: the original GEMM + `loss/cross_entropy`.
    pub head_loss: Option<HeadLoss>,
    /// `attention: flash` uses `attention/flash` (BF16 only) instead of `attention/naive`.
    pub flash_attention: bool,
}

impl Config {
    pub fn from_value(v: &Value, ctx: &BuildContext) -> Result<Config> {
        let hidden = v.usize_or("hidden", 256)?;
        let heads = v.usize_or("heads", 4)?;
        let c = Config {
            vocab: v.usize_or("vocab", 8192)?,
            hidden,
            layers: v.usize_or("layers", 4)?,
            heads,
            head_dim: v.usize_or("head_dim", hidden / heads.max(1))?,
            ffn: v.usize_or("ffn", 704)?,
            eps: v.f64_or("eps", 1e-5)? as f32,
            rope_theta: v.f64_or("rope_theta", 10000.0)?,
            max_positions: v.usize_or("max_positions", ctx.seq_len)?,
            init_std: v.f64_or("init_std", 0.02)?,
            fused_add_rmsnorm: v.bool_or("fused_add_rmsnorm", true)?,
            deterministic_embedding: v.bool_or("deterministic_embedding", true)?,
            tie_word_embeddings: v.bool_or("tie_word_embeddings", false)?,
            head_loss: match v.get("head_loss").and_then(Value::as_str) {
                None => None,
                Some(name) => Some(
                    HeadLoss::new(
                        Variant::parse(name).ok_or_else(|| Error::Config(format!("tiny: head_loss {name:?}: materialized, chunked or fused")))?,
                    )
                    .chunk_rows(v.get("head_chunk_rows").and_then(Value::as_i64).map(|r| r as usize)),
                ),
            },
            flash_attention: match v.str_or("attention", "naive")? {
                "naive" => false,
                "flash" => true,
                other => return Err(Error::Config(format!("tiny: attention must be naive or flash, not {other:?}"))),
            },
        };
        if c.flash_attention && (ctx.compute != DType::BF16 || !flash::HEAD_DIMS.contains(&c.head_dim)) {
            return Err(Error::Config(format!(
                "tiny: attention: flash needs bf16 precision and head_dim in {:?}",
                flash::HEAD_DIMS
            )));
        }
        if let Some(kv) = v.get("kv_heads").and_then(Value::as_i64)
            && kv as usize != heads
        {
            return Err(Error::Config("tiny: kv_heads must equal heads (attention/naive is MHA)".into()));
        }
        if !c.head_dim.is_multiple_of(2) || c.max_positions < ctx.seq_len {
            return Err(Error::Config("tiny: head_dim must be even and max_positions >= seq_len".into()));
        }
        Ok(c)
    }
}

struct Layer {
    ln1: P,
    q: P,
    k: P,
    v: P,
    o: P,
    ln2: P,
    gate: P,
    up: P,
    down: P,
}

pub struct Tiny {
    cfg: Config,
    ps: ParamStore,
    embed: P,
    layers: Vec<Layer>,
    norm: P,
    head: P,
    rope: RopeTable,
}

/// What the attention op keeps for backward.
enum AttnSaved {
    Naive(attention::Saved),
    Flash(flash::Saved),
}

/// Activations one layer keeps for backward.
struct Saved {
    xin: Tensor,
    y1: Tensor,
    rstd1: Tensor,
    attn: AttnSaved,
    att: Tensor,
    xmid: Tensor,
    y2: Tensor,
    rstd2: Tensor,
    g: Tensor,
    u: Tensor,
    a: Tensor,
}

pub fn build(gpu: &Gpu, v: &Value, ctx: &BuildContext) -> Result<Box<dyn Model>> {
    Ok(Box::new(Tiny::new(gpu, Config::from_value(v, ctx)?, ctx.compute)?))
}

impl Tiny {
    pub fn new(gpu: &Gpu, cfg: Config, compute: DType) -> Result<Tiny> {
        let mut ps = ParamStore::new(compute);
        let (d, hd, f) = (cfg.hidden, cfg.heads * cfg.head_dim, cfg.ffn);
        let w = Init::Normal { std: cfg.init_std };
        // A tied embedding also serves the head GEMM, so it keeps a compute-dtype copy.
        let embed = ps.add(gpu, "model.embed_tokens.weight", &[cfg.vocab, d], w, true, cfg.tie_word_embeddings)?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let n = |s: &str| format!("model.layers.{i}.{s}");
            layers.push(Layer {
                ln1: ps.add(gpu, &n("input_layernorm.weight"), &[d], Init::Ones, false, false)?,
                q: ps.add(gpu, &n("self_attn.q_proj.weight"), &[hd, d], w, true, true)?,
                k: ps.add(gpu, &n("self_attn.k_proj.weight"), &[hd, d], w, true, true)?,
                v: ps.add(gpu, &n("self_attn.v_proj.weight"), &[hd, d], w, true, true)?,
                o: ps.add(gpu, &n("self_attn.o_proj.weight"), &[d, hd], w, true, true)?,
                ln2: ps.add(gpu, &n("post_attention_layernorm.weight"), &[d], Init::Ones, false, false)?,
                gate: ps.add(gpu, &n("mlp.gate_proj.weight"), &[f, d], w, true, true)?,
                up: ps.add(gpu, &n("mlp.up_proj.weight"), &[f, d], w, true, true)?,
                down: ps.add(gpu, &n("mlp.down_proj.weight"), &[d, f], w, true, true)?,
            });
        }
        let norm = ps.add(gpu, "model.norm.weight", &[d], Init::Ones, false, false)?;
        let head = if cfg.tie_word_embeddings {
            embed
        } else {
            ps.add(gpu, "lm_head.weight", &[cfg.vocab, d], w, true, true)?
        };
        let rope = RopeTable::new(gpu, cfg.rope_theta, cfg.head_dim, cfg.max_positions)?;
        Ok(Tiny {
            cfg,
            ps,
            embed,
            layers,
            norm,
            head,
            rope,
        })
    }

    fn cd(&self) -> DType {
        self.ps.compute
    }

    /// `h + r` (when `r` is given) then RMSNorm: returns `(norm input, y, rstd)`.
    fn add_norm(&self, gpu: &Gpu, h: &Tensor, r: Option<&Tensor>, w: P) -> Result<(Tensor, Tensor, Tensor)> {
        let (t, d) = (h.rows(), h.dim(-1));
        let y = gpu.empty(&[t, d], self.cd())?;
        let rstd = gpu.empty(&[t], DType::F32)?;
        let w = self.ps.master(w);
        let x = match r {
            None => {
                rmsnorm::forward_into(gpu, h, w, self.cfg.eps, &y, &rstd)?;
                h.clone()
            }
            Some(r) => {
                let x = gpu.empty(&[t, d], DType::F32)?;
                if self.cfg.fused_add_rmsnorm {
                    add_rmsnorm::forward_into(gpu, h, r, &x, w, self.cfg.eps, &y, &rstd)?;
                } else {
                    residual_add::forward_into(gpu, h, r, &x)?;
                    rmsnorm::forward_into(gpu, &x, w, self.cfg.eps, &y, &rstd)?;
                }
                x
            }
        };
        Ok((x, y, rstd))
    }

    /// The residual gradient as a branch-output gradient (compute dtype).
    fn branch_grad(&self, gpu: &Gpu, dres: &Tensor) -> Result<Tensor> {
        if self.cd() == DType::F32 { Ok(dres.clone()) } else { Ok(cast::cast(gpu, dres, self.cd())?) }
    }

    fn heads(&self, b: usize, s: usize) -> Heads {
        Heads {
            b,
            s,
            hq: self.cfg.heads,
            hkv: self.cfg.heads,
            dh: self.cfg.head_dim,
        }
    }
}

impl Model for Tiny {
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
        let cd = self.cd();
        let (b, s) = (batch.b, batch.s);
        let t = b * s;
        let (d, hd, f) = (c.hidden, c.heads * c.head_dim, c.ffn);
        let g = self.heads(b, s);
        let ps = &self.ps;

        // ---- forward ----
        let x0 = embedding::forward(gpu, &batch.tokens, ps.master(self.embed), 1.0)?;
        let mut h = x0;
        let mut pending: Option<Tensor> = None;
        let mut saved = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let (xin, y1, rstd1) = self.add_norm(gpu, &h, pending.as_ref(), l.ln1)?;
            let q = gpu.empty(&[t, hd], cd)?;
            let k = gpu.empty(&[t, hd], cd)?;
            let v = gpu.empty(&[t, hd], cd)?;
            linear::forward(gpu, "q_proj", &y1, ps.w(l.q), &q)?;
            linear::forward(gpu, "k_proj", &y1, ps.w(l.k), &k)?;
            linear::forward(gpu, "v_proj", &y1, ps.w(l.v), &v)?;
            let (qh, kh, vh) = rope::forward(gpu, g, &self.rope, &batch.positions, &q, &k, &v)?;
            drop((q, k, v));
            let (att, attn) = if c.flash_attention {
                let (att, sv) = flash::forward(gpu, &flash::Config::new(g), &qh, &kh, &vh, &batch.doc_start, None)?;
                (att, AttnSaved::Flash(sv))
            } else {
                let (att, sv) = attention::forward(gpu, g, &qh, &kh, &vh, &batch.doc_start)?;
                (att, AttnSaved::Naive(sv))
            };
            let o = gpu.empty(&[t, d], cd)?;
            linear::forward(gpu, "o_proj", &att, ps.w(l.o), &o)?;
            let (xmid, y2, rstd2) = self.add_norm(gpu, &xin, Some(&o), l.ln2)?;
            let gt = gpu.empty(&[t, f], cd)?;
            let ut = gpu.empty(&[t, f], cd)?;
            linear::forward(gpu, "gate_proj", &y2, ps.w(l.gate), &gt)?;
            linear::forward(gpu, "up_proj", &y2, ps.w(l.up), &ut)?;
            let a = swiglu::forward(gpu, &gt, &ut)?;
            let dn = gpu.empty(&[t, d], cd)?;
            linear::forward(gpu, "down_proj", &a, ps.w(l.down), &dn)?;
            pending = Some(dn);
            h = xmid.clone();
            saved.push(Saved {
                xin,
                y1,
                rstd1,
                attn,
                att,
                xmid,
                y2,
                rstd2,
                g: gt,
                u: ut,
                a,
            });
        }
        let (xf, yf, rstdf) = self.add_norm(gpu, &h, pending.as_ref(), self.norm)?;
        drop((h, pending));
        // Head + loss, forward and backward. With a tied head, `self.head` is the embedding:
        // its dW lands in the embedding's gradient before the embedding backward adds to it.
        let dyf = gpu.empty(&[t, d], DType::F32)?;
        if let Some(hl) = &c.head_loss {
            let g = head_ce::Grads {
                loss,
                loss_accumulate: false,
                dx: &dyf,
                dx_accumulate: false,
                dw: ps.grad(self.head),
                dw_accumulate: true,
            };
            head_ce::forward_backward(gpu, hl, &yf, ps.w(self.head), &batch.targets, loss_scale, &g)?;
        } else {
            let logits = gpu.empty(&[t, c.vocab], cd)?;
            linear::forward(gpu, "lm_head", &yf, ps.w(self.head), &logits)?;
            // Loss and its gradient; `logits` now holds dlogits.
            cross_entropy::forward_backward(gpu, &logits, &batch.targets, loss_scale, loss)?;
            let dlogits = logits;
            linear::backward_weight(gpu, "lm_head.dw", &dlogits, &yf, ps.grad(self.head), true)?;
            linear::backward_input(gpu, "lm_head.dx", &dlogits, ps.w(self.head), &dyf, false)?;
        }

        // ---- backward ----
        // `dres`: gradient of the residual stream, updated in place layer by layer.
        let dres = gpu.empty(&[t, d], DType::F32)?;
        rmsnorm::backward(gpu, &dyf, &xf, ps.master(self.norm), &rstdf, &dres, false, ps.grad(self.norm), true)?;
        drop((dyf, xf, yf, rstdf));

        for (l, sv) in self.layers.iter().zip(saved).rev() {
            // MLP branch.
            let dd = self.branch_grad(gpu, &dres)?;
            linear::backward_weight(gpu, "down_proj.dw", &dd, &sv.a, ps.grad(l.down), true)?;
            let da = gpu.empty(&[t, f], cd)?;
            linear::backward_input(gpu, "down_proj.dx", &dd, ps.w(l.down), &da, false)?;
            drop(dd);
            let (dg, du) = swiglu::backward(gpu, &sv.g, &sv.u, &da)?;
            drop(da);
            linear::backward_weight(gpu, "gate_proj.dw", &dg, &sv.y2, ps.grad(l.gate), true)?;
            linear::backward_weight(gpu, "up_proj.dw", &du, &sv.y2, ps.grad(l.up), true)?;
            let dy2 = gpu.empty(&[t, d], DType::F32)?;
            linear::backward_input(gpu, "gate_proj.dx", &dg, ps.w(l.gate), &dy2, false)?;
            linear::backward_input(gpu, "up_proj.dx", &du, ps.w(l.up), &dy2, true)?;
            drop((dg, du));
            rmsnorm::backward(gpu, &dy2, &sv.xmid, ps.master(l.ln2), &sv.rstd2, &dres, true, ps.grad(l.ln2), true)?;
            drop(dy2);

            // Attention branch.
            let dob = self.branch_grad(gpu, &dres)?;
            linear::backward_weight(gpu, "o_proj.dw", &dob, &sv.att, ps.grad(l.o), true)?;
            let datt = gpu.empty(&[t, hd], cd)?;
            linear::backward_input(gpu, "o_proj.dx", &dob, ps.w(l.o), &datt, false)?;
            drop(dob);
            let (dqh, dkh, dvh) = match sv.attn {
                AttnSaved::Naive(a) => attention::backward(gpu, a, &datt)?,
                AttnSaved::Flash(a) => {
                    let gr = flash::backward(gpu, &a, &datt)?;
                    (gr.dq, gr.dk, gr.dv)
                }
            };
            drop(datt);
            let (dq, dk, dv) = rope::backward(gpu, g, &self.rope, &batch.positions, &dqh, &dkh, &dvh)?;
            drop((dqh, dkh, dvh));
            linear::backward_weight(gpu, "q_proj.dw", &dq, &sv.y1, ps.grad(l.q), true)?;
            linear::backward_weight(gpu, "k_proj.dw", &dk, &sv.y1, ps.grad(l.k), true)?;
            linear::backward_weight(gpu, "v_proj.dw", &dv, &sv.y1, ps.grad(l.v), true)?;
            let dy1 = gpu.empty(&[t, d], DType::F32)?;
            linear::backward_input(gpu, "q_proj.dx", &dq, ps.w(l.q), &dy1, false)?;
            linear::backward_input(gpu, "k_proj.dx", &dk, ps.w(l.k), &dy1, true)?;
            linear::backward_input(gpu, "v_proj.dx", &dv, ps.w(l.v), &dy1, true)?;
            rmsnorm::backward(gpu, &dy1, &sv.xin, ps.master(l.ln1), &sv.rstd1, &dres, true, ps.grad(l.ln1), true)?;
        }
        if c.deterministic_embedding {
            // Sorted scatter-add: whole runs are bitwise reproducible.
            embedding::backward_sorted(
                gpu,
                &batch.tok_uniq,
                &batch.tok_offsets,
                &batch.tok_order,
                batch.n_uniq,
                &dres,
                1.0,
                ps.grad(self.embed),
            )?;
        } else {
            embedding::backward(gpu, &batch.tokens, &dres, 1.0, ps.grad(self.embed))?;
        }
        Ok(())
    }

    fn flops(&self, b: usize, s: usize, doc_lengths: &[usize]) -> Flops {
        let c = &self.cfg;
        let (d, hd, f) = (c.hidden as f64, (c.heads * c.head_dim) as f64, c.ffn as f64);
        let tokens = (b * s) as f64;
        let per_layer = d * hd * 3.0 + hd * d + 3.0 * d * f;
        let dense = 2.0 * tokens * (c.layers as f64 * per_layer + d * c.vocab as f64);
        let attention = c.layers as f64 * 4.0 * hd * attention::causal_pairs(doc_lengths);
        Flops { dense, attention }
    }

    fn describe(&self) -> Value {
        let c = &self.cfg;
        obj! {
            "key" => KEY,
            "architecture" => "LlamaForCausalLM",
            "vocab_size" => c.vocab,
            "hidden_size" => c.hidden,
            "num_hidden_layers" => c.layers,
            "num_attention_heads" => c.heads,
            "num_key_value_heads" => c.heads,
            "head_dim" => c.head_dim,
            "intermediate_size" => c.ffn,
            "rms_norm_eps" => c.eps as f64,
            "rope_theta" => c.rope_theta,
            "max_position_embeddings" => c.max_positions,
            "tie_word_embeddings" => c.tie_word_embeddings,
            "fused_add_rmsnorm" => c.fused_add_rmsnorm,
            "deterministic_embedding" => c.deterministic_embedding,
            "attention" => if c.flash_attention { "flash" } else { "naive" },
            "compute_dtype" => self.cd().name(),
            "params" => self.ps.numel(),
            "head_loss" => c.head_loss.map_or("none", |h| h.variant.name()),
        }
    }
}

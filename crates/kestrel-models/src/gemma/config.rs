//! `model_config` of `gemma`: the Gemma 4 text architecture (HF `Gemma4TextConfig`) plus
//! implementation switches, validated when the model is built.

use kestrel_cuda::DType;
use kestrel_cuda::ops::attention::flash;
use kestrel_cuda::ops::loss::linear_cross_entropy::{HeadLoss, Variant};
use kestrel_engine::{BuildContext, Error, Result, Value};

/// Attention type of one layer (`Gemma4TextConfig.layer_types`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerType {
    /// `sliding_attention`: local window, `head_dim`, default RoPE.
    Sliding,
    /// `full_attention`: causal over the document, `global_head_dim`, proportional RoPE.
    Full,
}

impl LayerType {
    pub fn hf_name(self) -> &'static str {
        match self {
            LayerType::Sliding => "sliding_attention",
            LayerType::Full => "full_attention",
        }
    }
    fn parse(s: &str) -> Option<LayerType> {
        match s {
            "S" | "s" | "sliding" | "sliding_attention" => Some(LayerType::Sliding),
            "F" | "f" | "full" | "full_attention" => Some(LayerType::Full),
            _ => None,
        }
    }
}

/// Attention kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnImpl {
    /// `attention/flash` (00.5 shared, any GQA ratio).
    Flash,
    /// `attention/flash_mqa` (03 `attn` package: MQA specialisation, same API).
    FlashMqa,
}

impl AttnImpl {
    pub fn name(self) -> &'static str {
        match self {
            AttnImpl::Flash => "flash",
            AttnImpl::FlashMqa => "flash_mqa",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub vocab: usize,
    pub hidden: usize,
    pub layer_types: Vec<LayerType>,
    /// The last `num_kv_shared_layers` layers reuse the K/V of the last earlier layer of
    /// their type (`kv_sharing_modes`: `reuse` / `store`).
    pub num_kv_shared_layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    /// Sliding layers' head dim.
    pub head_dim: usize,
    /// Full layers' head dim.
    pub global_head_dim: usize,
    /// Keys per query in sliding layers, the query included.
    pub sliding_window: usize,
    pub rope_local_theta: f64,
    pub rope_global_theta: f64,
    pub rope_global_partial: f64,
    pub ffn: usize,
    /// KV-shared layers use a `2 * ffn` MLP (`use_double_wide_mlp`).
    pub double_wide_mlp: bool,
    /// Per-layer-embedding width (`hidden_size_per_layer_input`).
    pub ple_dim: usize,
    /// Final logit softcap (`final_logit_softcapping`); `None`: off.
    pub softcap: Option<f32>,
    pub eps: f32,
    pub tie_word_embeddings: bool,
    /// `pad_token_id`: both embeddings are `nn.Embedding(padding_idx=pad)` in HF, so that
    /// row gets no lookup gradient (the tied head's dW still reaches it). `None`: no pad.
    pub pad_token_id: Option<usize>,
    pub init_std: f64,
    pub max_positions: usize,
    pub attention: AttnImpl,
    pub head_loss: HeadLoss,
    /// Sorted (bitwise reproducible) embedding backward; `false` uses atomics.
    pub deterministic_embedding: bool,
    /// Fuse each residual add into the following RMSNorm (`rmsnorm::add_forward_ex`).
    pub fused_add_rmsnorm: bool,
}

fn cfg_err(msg: impl Into<String>) -> Error {
    Error::Config(format!("gemma: {}", msg.into()))
}

/// `layer_types` from a list (`[sliding, full, ...]`, HF names or `S`/`F`), a pattern string
/// (`"SFSSSSF"`), or absent: HF's E2B pattern (every `full_every`-th layer is full) over
/// `layers` (default 35). With explicit types, `layers` defaults to their count.
fn layer_types(v: &Value) -> Result<Vec<LayerType>> {
    let parsed: Vec<LayerType> = match v.get("layer_types") {
        None | Some(Value::Null) => {
            let layers = v.usize_or("layers", 35)?;
            let every = v.usize_or("full_every", 5)?;
            if every == 0 {
                return Err(cfg_err("full_every must be > 0"));
            }
            (0..layers)
                .map(|i| if (i + 1) % every == 0 { LayerType::Full } else { LayerType::Sliding })
                .collect()
        }
        Some(Value::Str(s)) => s
            .chars()
            .filter(|c| !c.is_whitespace())
            .map(|c| LayerType::parse(&c.to_string()).ok_or_else(|| cfg_err(format!("layer_types: bad letter {c:?} (S or F)"))))
            .collect::<Result<_>>()?,
        Some(Value::List(items)) => items
            .iter()
            .map(|x| {
                x.as_str()
                    .and_then(LayerType::parse)
                    .ok_or_else(|| cfg_err(format!("layer_types: bad entry {x} (sliding|full)")))
            })
            .collect::<Result<_>>()?,
        Some(other) => return Err(cfg_err(format!("layer_types: expected a list or a string, got {other}"))),
    };
    let layers = v.usize_or("layers", parsed.len())?;
    if parsed.len() != layers {
        return Err(cfg_err(format!("layer_types has {} entries for {layers} layers", parsed.len())));
    }
    Ok(parsed)
}

impl Config {
    pub fn from_value(v: &Value, ctx: &BuildContext) -> Result<Config> {
        let head_loss = {
            let name = v.str_or("head_loss", "fused")?;
            let variant = Variant::parse(name).ok_or_else(|| cfg_err(format!("head_loss {name:?}: materialized, chunked or fused")))?;
            let cap = v.f64_or("final_logit_softcap", 30.0)?;
            HeadLoss::new(variant)
                .chunk_rows(v.get("head_chunk_rows").and_then(Value::as_i64).map(|r| r as usize))
                .softcap((cap > 0.0).then_some(cap as f32))
        };
        let c = Config {
            vocab: v.usize_or("vocab", 262_144)?,
            hidden: v.usize_or("hidden", 1536)?,
            layer_types: layer_types(v)?,
            num_kv_shared_layers: v.usize_or("num_kv_shared_layers", 20)?,
            heads: v.usize_or("heads", 8)?,
            kv_heads: v.usize_or("kv_heads", 1)?,
            head_dim: v.usize_or("head_dim", 256)?,
            global_head_dim: v.usize_or("global_head_dim", 512)?,
            sliding_window: v.usize_or("sliding_window", 512)?,
            rope_local_theta: v.f64_or("rope_local_theta", 10_000.0)?,
            rope_global_theta: v.f64_or("rope_global_theta", 1_000_000.0)?,
            rope_global_partial: v.f64_or("rope_global_partial", 0.25)?,
            ffn: v.usize_or("ffn", 6144)?,
            double_wide_mlp: v.bool_or("double_wide_mlp", true)?,
            ple_dim: v.usize_or("ple_dim", 256)?,
            softcap: head_loss.softcap,
            eps: v.f64_or("eps", 1e-6)? as f32,
            tie_word_embeddings: v.bool_or("tie_word_embeddings", true)?,
            pad_token_id: match v.get("pad_token_id") {
                None => Some(0),
                Some(Value::Null) => None,
                Some(x) => Some(x.as_i64().filter(|&i| i >= 0).ok_or_else(|| cfg_err("pad_token_id: a token id or null"))? as usize),
            },
            init_std: v.f64_or("init_std", 0.02)?,
            max_positions: v.usize_or("max_positions", ctx.seq_len)?,
            attention: match v.str_or("attention", "flash")? {
                "flash" => AttnImpl::Flash,
                "flash_mqa" => AttnImpl::FlashMqa,
                other => return Err(cfg_err(format!("attention must be flash or flash_mqa, not {other:?}"))),
            },
            head_loss,
            deterministic_embedding: v.bool_or("deterministic_embedding", true)?,
            fused_add_rmsnorm: v.bool_or("fused_add_rmsnorm", true)?,
        };
        c.validate(ctx)?;
        Ok(c)
    }

    fn validate(&self, ctx: &BuildContext) -> Result<()> {
        if ctx.compute != DType::BF16 {
            return Err(cfg_err("needs train.precision bf16 (attention/flash is BF16 only)"));
        }
        if self.attention == AttnImpl::FlashMqa {
            return Err(cfg_err("attention: flash_mqa is not in this build yet (03-gemma/attn); use flash"));
        }
        if self.layers() == 0 || self.hidden == 0 || self.vocab == 0 || self.heads == 0 {
            return Err(cfg_err("layers, hidden, vocab and heads must be > 0"));
        }
        if self.kv_heads != 1 {
            return Err(cfg_err("kv_heads must be 1 (Gemma 4 E2B is MQA; the K/V layout [B*S, Dh] = [B, 1, S, Dh] relies on it)"));
        }
        for dh in [self.head_dim, self.global_head_dim] {
            if !flash::HEAD_DIMS.contains(&dh) {
                return Err(cfg_err(format!("head dims must be in {:?}, got {dh}", flash::HEAD_DIMS)));
            }
        }
        if self.num_kv_shared_layers > self.layers() {
            return Err(cfg_err("num_kv_shared_layers > layers"));
        }
        if self.layer_types.last() != Some(&LayerType::Full) {
            return Err(cfg_err("the last layer must be full attention (HF forces it)"));
        }
        for i in self.first_shared()..self.layers() {
            if self.kv_source(i).is_none() {
                return Err(cfg_err(format!(
                    "layer {i} ({}) shares K/V but no earlier non-shared layer has that type",
                    self.layer_types[i].hf_name()
                )));
            }
        }
        if self.pad_token_id.is_some_and(|p| p >= self.vocab) {
            return Err(cfg_err("pad_token_id >= vocab"));
        }
        if self.sliding_window == 0 {
            return Err(cfg_err("sliding_window must be > 0"));
        }
        if !(self.hidden.is_multiple_of(8) && self.ffn.is_multiple_of(8) && self.ple_dim.is_multiple_of(8)) {
            return Err(cfg_err("hidden, ffn and ple_dim must be multiples of 8"));
        }
        let pairs = (self.rope_global_partial * self.global_head_dim as f64 / 2.0) as usize;
        if pairs == 0 || pairs > self.global_head_dim / 2 {
            return Err(cfg_err("rope_global_partial must give between 1 and global_head_dim/2 rotated pairs"));
        }
        if self.max_positions < ctx.seq_len {
            return Err(cfg_err("max_positions must be >= train.seq_len"));
        }
        Ok(())
    }

    pub fn layers(&self) -> usize {
        self.layer_types.len()
    }
    /// First layer that reuses K/V.
    pub fn first_shared(&self) -> usize {
        self.layers() - self.num_kv_shared_layers
    }
    pub fn is_consumer(&self, i: usize) -> bool {
        i >= self.first_shared()
    }
    /// The layer whose K/V layer `i` reuses: the last non-shared layer of the same type.
    pub fn kv_source(&self, i: usize) -> Option<usize> {
        if !self.is_consumer(i) {
            return None;
        }
        (0..self.first_shared()).rev().find(|&j| self.layer_types[j] == self.layer_types[i])
    }
    /// Whether some consumer reads layer `i`'s K/V (`kv_sharing_modes == "store"` with readers).
    pub fn is_store(&self, i: usize) -> bool {
        (self.first_shared()..self.layers()).any(|j| self.kv_source(j) == Some(i))
    }
    pub fn head_dim_of(&self, i: usize) -> usize {
        match self.layer_types[i] {
            LayerType::Sliding => self.head_dim,
            LayerType::Full => self.global_head_dim,
        }
    }
    /// Attention window of layer `i` (0 = none).
    pub fn window_of(&self, i: usize) -> usize {
        match self.layer_types[i] {
            LayerType::Sliding => self.sliding_window,
            LayerType::Full => 0,
        }
    }
    pub fn ffn_of(&self, i: usize) -> usize {
        if self.double_wide_mlp && self.is_consumer(i) { 2 * self.ffn } else { self.ffn }
    }
    /// Rotated pairs of the full layers' proportional RoPE (`int(partial * dh // 2)`).
    pub fn global_rope_pairs(&self) -> usize {
        (self.rope_global_partial * self.global_head_dim as f64 / 2.0) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kestrel_engine::value::parse_yaml;

    fn ctx() -> BuildContext {
        BuildContext {
            compute: DType::BF16,
            batch_size: 4,
            seq_len: 2048,
        }
    }

    #[test]
    fn e2b_defaults_match_hf_config() {
        let c = Config::from_value(&parse_yaml("layers: 35\n").unwrap(), &ctx()).unwrap();
        let full: Vec<usize> = (0..35).filter(|&i| c.layer_types[i] == LayerType::Full).collect();
        assert_eq!(full, vec![4, 9, 14, 19, 24, 29, 34]);
        assert_eq!(c.first_shared(), 15);
        // HF kv_sharing_modes: layer 13 stores sliding K/V, 14 full; 15..34 reuse.
        assert_eq!(c.kv_source(15), Some(13));
        assert_eq!(c.kv_source(19), Some(14));
        assert_eq!(c.kv_source(34), Some(14));
        assert_eq!(c.kv_source(14), None);
        assert!(c.is_store(13) && c.is_store(14) && !c.is_store(12));
        assert_eq!((c.ffn_of(14), c.ffn_of(15)), (6144, 12288));
        assert_eq!((c.head_dim_of(13), c.head_dim_of(14)), (256, 512));
        assert_eq!(c.global_rope_pairs(), 64);
        assert_eq!(c.head_loss.softcap, Some(30.0));
        assert_eq!(c.pad_token_id, Some(0));
        let nopad = Config::from_value(&parse_yaml("layers: 35\npad_token_id: null\n").unwrap(), &ctx()).unwrap();
        assert_eq!(nopad.pad_token_id, None);
    }

    #[test]
    fn slice_pattern_and_errors() {
        let v = parse_yaml("layers: 7\nlayer_types: SFSSSSF\nnum_kv_shared_layers: 5\n").unwrap();
        let c = Config::from_value(&v, &ctx()).unwrap();
        assert_eq!((c.kv_source(2), c.kv_source(3), c.kv_source(6)), (Some(0), Some(0), Some(1)));
        assert!(c.is_store(0) && c.is_store(1));
        let l = parse_yaml("layers: 3\nlayer_types: [sliding, full_attention, F]\nnum_kv_shared_layers: 1\n").unwrap();
        assert_eq!(Config::from_value(&l, &ctx()).unwrap().kv_source(2), Some(1));
        for bad in [
            "layers: 3\nlayer_types: SFS\nnum_kv_shared_layers: 0\n",       // last not full
            "layers: 3\nlayer_types: SSF\nnum_kv_shared_layers: 1\n",       // no full source
            "layers: 2\nlayer_types: SFS\n",                                // length
            "layers: 2\nlayer_types: SF\nkv_heads: 2\n",                    // MQA only
            "layers: 2\nlayer_types: SF\nhead_dim: 80\n",                   // head dim
            "layers: 2\nlayer_types: SF\nattention: flash_mqa\n",           // not in this build
            "layers: 2\nlayer_types: SF\nhead_loss: dense\n",               // variant
        ] {
            assert!(Config::from_value(&parse_yaml(bad).unwrap(), &ctx()).is_err(), "{bad}");
        }
        let f32ctx = BuildContext { compute: DType::F32, ..ctx() };
        assert!(Config::from_value(&parse_yaml("layers: 2\nlayer_types: SF\n").unwrap(), &f32ctx).is_err());
    }

    #[test]
    fn repo_configs() {
        use kestrel_engine::config::RunConfig;
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/gemma");
        let mut seen = 0;
        for e in std::fs::read_dir(&dir).unwrap() {
            let path = e.unwrap().path();
            let rc = RunConfig::load(&path, &[]).unwrap();
            let c = Config::from_value(&rc.model_config, &ctx()).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            if name == "e2b" {
                assert_eq!((c.layers(), c.first_shared(), c.kv_source(34)), (35, 15, Some(14)));
            } else {
                assert_eq!((c.layers(), c.first_shared(), c.kv_source(6)), (7, 2, Some(1)), "{name}");
            }
            seen += 1;
        }
        assert!(seen >= 3);
    }
}

//! Parameters with their gradient, AdamW moments and optional BF16 working copy.

use kestrel_cuda::ops::elementwise::cast;
use kestrel_cuda::{DType, Gpu, Tensor};

use crate::error::{Error, Result};
use crate::rng::Rng;

/// How a parameter starts.
#[derive(Clone, Copy, Debug)]
pub enum Init {
    Normal {
        std: f64,
    },
    Ones,
    Zeros,
    /// `ln(u)`, `u ~ U(lo, hi)` (Qwen3.5 / Qwen4 GDN `A_log`).
    LogUniform {
        lo: f64,
        hi: f64,
    },
}

pub struct Param {
    /// Hugging Face state-dict name, so checkpoints map one to one.
    pub name: String,
    pub shape: Vec<usize>,
    pub master: Tensor,
    pub grad: Tensor,
    pub m: Tensor,
    pub v: Tensor,
    /// BF16 copy used by BF16 GEMMs (refreshed by the optimizer).
    pub low: Option<Tensor>,
    pub decay: bool,
    pub init: Init,
}

/// Index of a parameter in its [`ParamStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P(pub usize);

pub struct ParamStore {
    pub params: Vec<Param>,
    /// Compute dtype of the GEMMs (F32 or BF16).
    pub compute: DType,
    /// All gradients in one buffer (after [`ParamStore::pack_grads`]), zeroed with one memset.
    grad_arena: Option<Tensor>,
}

impl ParamStore {
    pub fn new(compute: DType) -> Self {
        ParamStore {
            params: Vec::new(),
            compute,
            grad_arena: None,
        }
    }

    /// Adds a parameter. `low_precision` keeps a compute-dtype copy for GEMM operands
    /// (ignored in FP32). `decay`: weight decay applies (matrices, not norms).
    pub fn add(
        &mut self,
        gpu: &Gpu,
        name: &str,
        shape: &[usize],
        init: Init,
        decay: bool,
        low_precision: bool,
    ) -> Result<P> {
        if self.params.iter().any(|p| p.name == name) {
            return Err(Error::Config(format!("duplicate parameter {name}")));
        }
        let master = gpu.zeros(shape, DType::F32)?;
        let low = if low_precision && self.compute == DType::BF16 {
            Some(gpu.zeros(shape, DType::BF16)?)
        } else {
            None
        };
        self.params.push(Param {
            name: name.to_string(),
            shape: shape.to_vec(),
            grad: gpu.zeros(shape, DType::F32)?,
            m: gpu.zeros(shape, DType::F32)?,
            v: gpu.zeros(shape, DType::F32)?,
            master,
            low,
            decay,
            init,
        });
        Ok(P(self.params.len() - 1))
    }

    /// Moves every gradient into one contiguous buffer (256-byte aligned slots), so
    /// [`ParamStore::zero_grads`] is a single memset.
    pub fn pack_grads(&mut self, gpu: &Gpu) -> Result<()> {
        const ALIGN: usize = 64;
        let total: usize = self
            .params
            .iter()
            .map(|p| p.master.numel().div_ceil(ALIGN) * ALIGN)
            .sum();
        let arena = gpu.zeros(&[total.max(1)], DType::F32)?;
        let mut off = 0;
        for p in &mut self.params {
            let n = p.master.numel();
            p.grad = arena.narrow0(off, n).view(&p.shape);
            off += n.div_ceil(ALIGN) * ALIGN;
        }
        self.grad_arena = Some(arena);
        Ok(())
    }

    pub fn zero_grads(&self, gpu: &Gpu) -> Result<()> {
        match &self.grad_arena {
            Some(a) => gpu.zero(a)?,
            None => {
                for p in &self.params {
                    gpu.zero(&p.grad)?;
                }
            }
        }
        Ok(())
    }

    pub fn get(&self, p: P) -> &Param {
        &self.params[p.0]
    }
    /// The weight as GEMMs consume it: the BF16 copy when there is one.
    pub fn w(&self, p: P) -> &Tensor {
        let prm = &self.params[p.0];
        prm.low.as_ref().unwrap_or(&prm.master)
    }
    /// The FP32 master weight.
    pub fn master(&self, p: P) -> &Tensor {
        &self.params[p.0].master
    }
    pub fn grad(&self, p: P) -> &Tensor {
        &self.params[p.0].grad
    }
    pub fn find(&self, name: &str) -> Option<P> {
        self.params.iter().position(|p| p.name == name).map(P)
    }
    pub fn numel(&self) -> usize {
        self.params.iter().map(|p| p.master.numel()).sum()
    }

    /// Initialises every master weight from `seed` (host RNG, one stream per parameter)
    /// and refreshes the low-precision copies.
    pub fn initialize(&self, gpu: &Gpu, seed: u64) -> Result<()> {
        for (i, p) in self.params.iter().enumerate() {
            let n = p.master.numel();
            let data: Vec<f32> = match p.init {
                Init::Ones => vec![1.0; n],
                Init::Zeros => vec![0.0; n],
                Init::Normal { std } => {
                    let mut rng = Rng::derive(seed, i as u64);
                    (0..n).map(|_| (rng.normal() * std) as f32).collect()
                }
                Init::LogUniform { lo, hi } => {
                    let mut rng = Rng::derive(seed, i as u64);
                    (0..n)
                        .map(|_| (lo + (hi - lo) * rng.uniform()).ln() as f32)
                        .collect()
                }
            };
            gpu.write_f32(&p.master, &data)?;
        }
        self.refresh_low(gpu)
    }

    /// Recomputes the BF16 copies from the masters.
    pub fn refresh_low(&self, gpu: &Gpu) -> Result<()> {
        for p in &self.params {
            if let Some(low) = &p.low {
                cast::cast_into(gpu, &p.master, low)?;
            }
        }
        Ok(())
    }

    /// Loads masters by name from host tensors; every parameter must be present with
    /// the right shape.
    pub fn load(&self, gpu: &Gpu, tensors: &[crate::checkpoint::HostTensor]) -> Result<()> {
        for p in &self.params {
            let t = tensors
                .iter()
                .find(|t| t.name == p.name)
                .ok_or_else(|| Error::Io(format!("checkpoint has no tensor {}", p.name)))?;
            if t.shape != p.shape {
                return Err(Error::Io(format!(
                    "{}: checkpoint shape {:?}, model shape {:?}",
                    p.name, t.shape, p.shape
                )));
            }
            gpu.write_f32(&p.master, &t.data)?;
        }
        self.refresh_low(gpu)
    }

    /// Copies a per-parameter tensor (master, grad, m or v) of every parameter to host.
    pub fn snapshot(&self, gpu: &Gpu, which: Which) -> Result<Vec<crate::checkpoint::HostTensor>> {
        self.params
            .iter()
            .map(|p| {
                let t = match which {
                    Which::Master => &p.master,
                    Which::Grad => &p.grad,
                    Which::M => &p.m,
                    Which::V => &p.v,
                };
                Ok(crate::checkpoint::HostTensor {
                    name: p.name.clone(),
                    shape: p.shape.clone(),
                    data: gpu.to_vec_f32(t)?,
                })
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Which {
    Master,
    Grad,
    M,
    V,
}

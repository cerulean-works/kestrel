//! cuBLAS GEMMs (opened with `dlopen`: `libcublas.so.13` from the `nvidia-cublas` wheel
//! torch already installs, or `KESTREL_CUBLAS_LIB`), in row-major terms.
//!
//! All GEMMs use FP32 accumulation (`CUBLAS_COMPUTE_32F`). FP32 inputs run in true FP32
//! (TF32 off, as the HF FP32 reference requires); BF16 inputs run on tensor cores.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr;

use crate::CudaError;
use crate::dl::{Library, dyn_api};
use crate::driver::{CuStream, DevicePtr};
use crate::gpu::{DType, Gpu, Result, Tensor};

type Handle = *mut c_void;

const CUDA_R_32F: c_int = 0;
const CUDA_R_16BF: c_int = 14;
const CUBLAS_COMPUTE_32F: c_int = 68;
const CUBLAS_GEMM_DEFAULT: c_int = -1;
const CUBLAS_DEFAULT_MATH: c_int = 0;
const WORKSPACE_BYTES: usize = 32 << 20;

dyn_api! {
    pub struct BlasApi {
        create = ["cublasCreate_v2"]: fn(*mut Handle) -> c_int;
        destroy = ["cublasDestroy_v2"]: fn(Handle) -> c_int;
        set_stream = ["cublasSetStream_v2"]: fn(Handle, CuStream) -> c_int;
        set_math_mode = ["cublasSetMathMode"]: fn(Handle, c_int) -> c_int;
        set_workspace = ["cublasSetWorkspace_v2"]: fn(Handle, *mut c_void, usize) -> c_int;
        version = ["cublasGetVersion_v2"]: fn(Handle, *mut c_int) -> c_int;
        status_string = ["cublasGetStatusString"]: fn(c_int) -> *const c_char;
        gemm_ex = ["cublasGemmEx"]: fn(Handle, c_int, c_int, c_int, c_int, c_int, *const c_void, *const c_void, c_int, c_int, *const c_void, c_int, c_int, *const c_void, *mut c_void, c_int, c_int, c_int, c_int) -> c_int;
        gemm_batched_ex = ["cublasGemmStridedBatchedEx"]: fn(Handle, c_int, c_int, c_int, c_int, c_int, *const c_void, *const c_void, c_int, c_int, i64, *const c_void, c_int, c_int, i64, *const c_void, *mut c_void, c_int, c_int, i64, c_int, c_int, c_int) -> c_int;
    }
}

// `cublasGemmGroupedBatchedEx` (cuBLAS >= 12.5): optional, resolved separately so older
// libraries still load.
dyn_api! {
    pub struct GroupedApi {
        gemm_grouped_ex = ["cublasGemmGroupedBatchedEx"]: fn(Handle, *const c_int, *const c_int, *const c_int, *const c_int, *const c_int, *const c_void, *const *const c_void, c_int, *const c_int, *const *const c_void, c_int, *const c_int, *const c_void, *const *mut c_void, c_int, *const c_int, c_int, *const c_int, c_int) -> c_int;
    }
}

/// One row-major problem of [`Blas::gemm_grouped`]: `C[m,n] = op(A)[m,k] · op(B)[k,n]`
/// with raw device pointers and leading dimensions (elements).
#[derive(Clone, Copy, Debug)]
pub struct GroupedProblem {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub a: DevicePtr,
    pub lda: usize,
    pub b: DevicePtr,
    pub ldb: usize,
    pub c: DevicePtr,
    pub ldc: usize,
}

/// How [`Blas::gemm_grouped`] ran the problems.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupedPath {
    /// One `cublasGemmGroupedBatchedEx` call.
    Grouped,
    /// One `cublasGemmEx` per problem (requested, or the grouped call is unavailable or
    /// rejected the type combination).
    Loop,
}

/// A cuBLAS handle bound to the runtime's stream.
pub struct Blas {
    api: BlasApi,
    grouped: Option<GroupedApi>,
    /// Type combinations `(ab, c)` the grouped call rejected; they use the loop.
    grouped_rejected: std::cell::RefCell<Vec<(DType, DType)>>,
    handle: Handle,
    version: i32,
    _workspace: Tensor,
}

impl Drop for Blas {
    fn drop(&mut self) {
        // SAFETY: destroys the handle created in Blas::new.
        unsafe { (self.api.destroy)(self.handle) };
    }
}

fn data_type(d: DType) -> c_int {
    match d {
        DType::F32 => CUDA_R_32F,
        DType::BF16 => CUDA_R_16BF,
        DType::I32 => panic!("cuBLAS GEMM on i32 tensors is not supported"),
    }
}

/// One operand: a tensor and its leading dimension (row stride, in elements).
#[derive(Clone, Copy)]
pub struct Operand<'a> {
    pub t: &'a Tensor,
    pub ld: usize,
    pub trans: bool,
}

impl<'a> Operand<'a> {
    pub fn n(t: &'a Tensor, ld: usize) -> Self {
        Operand {
            t,
            ld,
            trans: false,
        }
    }
    pub fn t(t: &'a Tensor, ld: usize) -> Self {
        Operand { t, ld, trans: true }
    }
}

impl Blas {
    pub(crate) fn new(gpu: &Gpu) -> Result<Blas> {
        let lib = Library::open(&Library::candidates(
            "KESTREL_CUBLAS_LIB",
            &["libcublas.so.13", "libcublas.so.12", "libcublas.so"],
        ))?;
        let api = BlasApi::load(&lib)?;
        let grouped = GroupedApi::load(&lib).ok();
        // The library stays loaded: `Library` never calls dlclose.
        let workspace = gpu.empty(&[WORKSPACE_BYTES], DType::BF16)?;
        let mut handle: Handle = ptr::null_mut();
        let mut version = 0;
        // SAFETY: cuBLAS API contract; the handle uses the current (primary) context.
        unsafe {
            status(&api, (api.create)(&mut handle), "cublasCreate")?;
            status(
                &api,
                (api.set_stream)(handle, gpu.stream_raw()),
                "cublasSetStream",
            )?;
            status(
                &api,
                (api.set_math_mode)(handle, CUBLAS_DEFAULT_MATH),
                "cublasSetMathMode",
            )?;
            status(
                &api,
                (api.set_workspace)(handle, workspace.ptr() as *mut c_void, workspace.bytes()),
                "cublasSetWorkspace",
            )?;
            status(
                &api,
                (api.version)(handle, &mut version),
                "cublasGetVersion",
            )?;
        }
        Ok(Blas {
            api,
            grouped,
            grouped_rejected: Default::default(),
            handle,
            version,
            _workspace: workspace,
        })
    }

    /// cuBLAS version as an integer such as 130403.
    pub fn version(&self) -> i32 {
        self.version
    }

    /// Row-major `C[m,n] = alpha * op(A)[m,k] · op(B)[k,n] + beta * C`, FP32 accumulation.
    /// `label` names the call in profiles.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &self,
        gpu: &Gpu,
        label: &'static str,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: Operand<'_>,
        b: Operand<'_>,
        beta: f32,
        c: &Tensor,
        ldc: usize,
    ) -> Result<()> {
        self.gemm_batched(gpu, label, m, n, k, alpha, a, 0, b, 0, beta, c, ldc, 0, 1)
    }

    /// Batched form of [`Blas::gemm`]: `batch` independent products whose operands start
    /// `stride_*` elements apart.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_batched(
        &self,
        gpu: &Gpu,
        label: &'static str,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: Operand<'_>,
        stride_a: usize,
        b: Operand<'_>,
        stride_b: usize,
        beta: f32,
        c: &Tensor,
        ldc: usize,
        stride_c: usize,
        batch: usize,
    ) -> Result<()> {
        assert_eq!(
            a.t.dtype(),
            b.t.dtype(),
            "{label}: A and B must share a dtype"
        );
        // Row-major C = op(A)·op(B) is column-major Cᵀ = op(B)ᵀ·op(A)ᵀ: swap the operands
        // and keep each one's transpose flag.
        let (alpha, beta) = (alpha, beta);
        gpu.count_gemm();
        let prof = gpu.profile_begin();
        // SAFETY: pointers are device tensors whose extents the callers size for the
        // given m, n, k, leading dimensions, strides and batch.
        let r = unsafe {
            if batch == 1 {
                (self.api.gemm_ex)(
                    self.handle,
                    b.trans as c_int,
                    a.trans as c_int,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    (&alpha as *const f32).cast(),
                    b.t.ptr() as *const c_void,
                    data_type(b.t.dtype()),
                    b.ld as c_int,
                    a.t.ptr() as *const c_void,
                    data_type(a.t.dtype()),
                    a.ld as c_int,
                    (&beta as *const f32).cast(),
                    c.ptr() as *mut c_void,
                    data_type(c.dtype()),
                    ldc as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT,
                )
            } else {
                (self.api.gemm_batched_ex)(
                    self.handle,
                    b.trans as c_int,
                    a.trans as c_int,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    (&alpha as *const f32).cast(),
                    b.t.ptr() as *const c_void,
                    data_type(b.t.dtype()),
                    b.ld as c_int,
                    stride_b as i64,
                    a.t.ptr() as *const c_void,
                    data_type(a.t.dtype()),
                    a.ld as c_int,
                    stride_a as i64,
                    (&beta as *const f32).cast(),
                    c.ptr() as *mut c_void,
                    data_type(c.dtype()),
                    ldc as c_int,
                    stride_c as i64,
                    batch as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT,
                )
            }
        };
        status(&self.api, r, label)?;
        gpu.profile_end(prof, label);
        Ok(())
    }
}

impl Blas {
    /// Whether `cublasGemmGroupedBatchedEx` was found in the loaded library.
    pub fn has_grouped(&self) -> bool {
        self.grouped.is_some()
    }

    /// `(A/B dtype, C dtype)` combinations the grouped call rejected so far (they loop).
    pub fn grouped_rejected(&self) -> Vec<(DType, DType)> {
        self.grouped_rejected.borrow().clone()
    }

    /// Grouped GEMM: every problem shares the transpose flags, dtypes, `alpha` and `beta`
    /// but has its own shape and pointers (row-major, like [`Blas::gemm`]). Runs as one
    /// `cublasGemmGroupedBatchedEx` call (one group per problem) unless `force_loop`, the
    /// symbol is missing, or cuBLAS rejects the type combination, in which case it loops
    /// over `cublasGemmEx`. `ptrs` is device scratch for the pointer arrays (I32, at least
    /// `6 * problems.len()` elements). Problems with `m == 0` or `n == 0` are skipped by
    /// the caller; `k == 0` must also be filtered (cuBLAS would only scale C).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_grouped(
        &self,
        gpu: &Gpu,
        label: &'static str,
        trans_a: bool,
        trans_b: bool,
        ab: DType,
        c_type: DType,
        alpha: f32,
        beta: f32,
        problems: &[GroupedProblem],
        ptrs: &Tensor,
        force_loop: bool,
    ) -> Result<GroupedPath> {
        if problems.is_empty() {
            return Ok(GroupedPath::Grouped);
        }
        let rejected = self.grouped_rejected.borrow().contains(&(ab, c_type));
        if let (false, false, Some(g)) = (force_loop, rejected, self.grouped.as_ref()) {
            let n = problems.len();
            assert!(
                ptrs.dtype() == DType::I32 && ptrs.numel() >= 6 * n,
                "{label}: pointer scratch too small"
            );
            // Column-major view of the row-major problem: swap A and B (see gemm_batched).
            let mut host = Vec::with_capacity(6 * n);
            for list in [
                problems.iter().map(|p| p.b).collect::<Vec<_>>(),
                problems.iter().map(|p| p.a).collect(),
                problems.iter().map(|p| p.c).collect(),
            ] {
                for p in list {
                    host.push(p as u32 as i32);
                    host.push((p >> 32) as u32 as i32);
                }
            }
            let dev = ptrs.narrow0(0, 6 * n);
            gpu.write_i32(&dev, &host)?;
            let ta = vec![trans_b as c_int; n];
            let tb = vec![trans_a as c_int; n];
            let m: Vec<c_int> = problems.iter().map(|p| p.n as c_int).collect();
            let nn: Vec<c_int> = problems.iter().map(|p| p.m as c_int).collect();
            let k: Vec<c_int> = problems.iter().map(|p| p.k as c_int).collect();
            let lda: Vec<c_int> = problems.iter().map(|p| p.ldb as c_int).collect();
            let ldb: Vec<c_int> = problems.iter().map(|p| p.lda as c_int).collect();
            let ldc: Vec<c_int> = problems.iter().map(|p| p.ldc as c_int).collect();
            let alphas = vec![alpha; n];
            let betas = vec![beta; n];
            let sizes = vec![1 as c_int; n];
            let base = dev.ptr();
            gpu.count_gemm();
            let prof = gpu.profile_begin();
            // SAFETY: host arrays have `n` entries; the device pointer arrays were written
            // above (stream-ordered before this call); each problem's pointers and leading
            // dimensions are sized by the caller.
            let r = unsafe {
                (g.gemm_grouped_ex)(
                    self.handle,
                    ta.as_ptr(),
                    tb.as_ptr(),
                    m.as_ptr(),
                    nn.as_ptr(),
                    k.as_ptr(),
                    alphas.as_ptr().cast(),
                    base as *const *const c_void,
                    data_type(ab),
                    lda.as_ptr(),
                    (base + 8 * n as u64) as *const *const c_void,
                    data_type(ab),
                    ldb.as_ptr(),
                    betas.as_ptr().cast(),
                    (base + 16 * n as u64) as *const *mut c_void,
                    data_type(c_type),
                    ldc.as_ptr(),
                    n as c_int,
                    sizes.as_ptr(),
                    CUBLAS_COMPUTE_32F,
                )
            };
            if r == 0 {
                gpu.profile_end(prof, label);
                return Ok(GroupedPath::Grouped);
            }
            // CUBLAS_STATUS_NOT_SUPPORTED (15) or INVALID_VALUE (7) for this type combination:
            // remember and fall through to the loop.
            if r != 15 && r != 7 {
                status(&self.api, r, label)?;
            }
            self.grouped_rejected.borrow_mut().push((ab, c_type));
        }
        for p in problems {
            self.gemm_raw(gpu, label, trans_a, trans_b, ab, c_type, alpha, beta, p)?;
        }
        Ok(GroupedPath::Loop)
    }

    /// One row-major GEMM on raw pointers (see [`GroupedProblem`]).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_raw(
        &self,
        gpu: &Gpu,
        label: &'static str,
        trans_a: bool,
        trans_b: bool,
        ab: DType,
        c_type: DType,
        alpha: f32,
        beta: f32,
        p: &GroupedProblem,
    ) -> Result<()> {
        gpu.count_gemm();
        let prof = gpu.profile_begin();
        // SAFETY: the caller sizes the pointers for the shape and leading dimensions.
        let r = unsafe {
            (self.api.gemm_ex)(
                self.handle,
                trans_b as c_int,
                trans_a as c_int,
                p.n as c_int,
                p.m as c_int,
                p.k as c_int,
                (&alpha as *const f32).cast(),
                p.b as *const c_void,
                data_type(ab),
                p.ldb as c_int,
                p.a as *const c_void,
                data_type(ab),
                p.lda as c_int,
                (&beta as *const f32).cast(),
                p.c as *mut c_void,
                data_type(c_type),
                p.ldc as c_int,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        status(&self.api, r, label)?;
        gpu.profile_end(prof, label);
        Ok(())
    }
}

fn status(api: &BlasApi, code: c_int, call: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    // SAFETY: returns a static string.
    let text = unsafe {
        let p = (api.status_string)(code);
        if p.is_null() {
            "unknown".into()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    Err(CudaError::Runtime {
        code,
        message: format!("cuBLAS {call}: {text}"),
    })
}

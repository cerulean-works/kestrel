//! cuBLAS GEMMs (opened with `dlopen`: `libcublas.so.13` from the `nvidia-cublas` wheel
//! torch already installs, or `KESTREL_CUBLAS_LIB`), in row-major terms.
//!
//! All GEMMs use FP32 accumulation (`CUBLAS_COMPUTE_32F`). FP32 inputs run in true FP32
//! (TF32 off, as the HF FP32 reference requires); BF16 inputs run on tensor cores.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr;

use crate::CudaError;
use crate::dl::{Library, dyn_api};
use crate::driver::CuStream;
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

/// A cuBLAS handle bound to the runtime's stream.
pub struct Blas {
    api: BlasApi,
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

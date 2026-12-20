//! CUDA layer of the Kestrel engine: the GPU runtime ([`gpu::Gpu`]: device, stream,
//! caching allocator, kernel cache, events, profiling, CUDA graphs), cuBLAS GEMMs
//! ([`blas`]) and the shared kernels under `kernels/{family}/{op}/` ([`ops`]), each with
//! its own checks and benchmarks ([`registry`]).
//!
//! Every CUDA library is opened with `dlopen`, so the crate builds anywhere. Kernels are
//! compiled at run time with NVRTC (cached on disk), or ahead of time by nvcc with the
//! `cuda` feature (which needs a host C++ compiler; the H200 image has none).
//!
//! The bootstrap smoke example stays: one FP32 SAXPY kernel with a CPU reference, run
//! either through the nvcc-linked runtime API ([`saxpy`], feature `cuda`) or NVRTC
//! ([`nvrtc::saxpy`]), from the same source `kernels/smoke/saxpy/saxpy.cuh`.

use std::fmt;

pub mod blas;
pub(crate) mod dl;
pub mod driver;
pub mod gpu;
pub mod nvrtc;
pub mod overhead;
pub mod registry;

/// Generated from the `kernels/` tree by `build.rs`: [`ops`], `OPS`, `HEADERS`, fatbins.
pub mod kernels {
    include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
}
pub use gpu::{Args, DType, Gpu, KernelModule, Tensor};
pub use kernels::ops;

/// How kernels are loaded in this process: `nvcc` (fatbins linked at build time, feature
/// `cuda`) or `nvrtc` (compiled at run time; forced with `KESTREL_KERNEL_BACKEND=nvrtc`).
pub fn kernel_backend() -> &'static str {
    let force_nvrtc = std::env::var("KESTREL_KERNEL_BACKEND").is_ok_and(|v| v == "nvrtc");
    if cfg!(feature = "cuda") && !force_nvrtc {
        "nvcc"
    } else {
        "nvrtc"
    }
}

/// Build-time facts about the CUDA path, for logs and smoke-test records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildInfo {
    /// Whether the kernels were compiled and linked into this binary.
    pub cuda: bool,
    /// SM targets the kernels were compiled for, such as `90`; empty without CUDA.
    pub cuda_arch: &'static str,
    /// The `release` line of `nvcc --version`; empty without CUDA.
    pub nvcc_version: &'static str,
    /// Toolkit root used at build time; empty without CUDA.
    pub cuda_home: &'static str,
}

/// Returns how this crate was built.
pub fn build_info() -> BuildInfo {
    BuildInfo {
        cuda: cfg!(feature = "cuda"),
        cuda_arch: env!("KESTREL_CUDA_ARCH"),
        nvcc_version: env!("KESTREL_NVCC_VERSION"),
        cuda_home: env!("KESTREL_CUDA_HOME"),
    }
}

/// The device and driver the CUDA runtime sees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub name: String,
    pub device_count: i32,
    pub device: i32,
    pub compute_capability: (i32, i32),
    pub multiprocessors: i32,
    pub total_global_mem: u64,
    /// CUDA driver API version as an integer, such as 13020 for 13.2.
    pub driver_version: i32,
    /// CUDA runtime version linked into the binary, same encoding.
    pub runtime_version: i32,
}

/// Errors from the GPU path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CudaError {
    /// The binary was built without the `cuda` feature.
    NotBuilt,
    /// A CUDA runtime call failed.
    Runtime { code: i32, message: String },
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CudaError::NotBuilt => write!(
                f,
                "this binary was built without the `cuda` feature (rebuild with --features cuda)"
            ),
            CudaError::Runtime { code, message } => {
                write!(f, "CUDA runtime error {code}: {message}")
            }
        }
    }
}

impl std::error::Error for CudaError {}

/// CPU reference for [`saxpy`]: `a * x[i] + y[i]` with a fused multiply-add, the same
/// rounding as the kernel's `fmaf`, so results are expected to match bit for bit.
pub fn saxpy_cpu(a: f32, x: &[f32], y: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), y.len(), "x and y must have the same length");
    x.iter()
        .zip(y)
        .map(|(&xi, &yi)| a.mul_add(xi, yi))
        .collect()
}

/// Result of [`saxpy`] on the GPU.
#[derive(Clone, Debug)]
pub struct GpuRun {
    pub output: Vec<f32>,
    /// Kernel time from CUDA events, in milliseconds; diagnostic only, not a benchmark.
    pub kernel_ms: f32,
}

/// Queries the current device through the CUDA runtime.
pub fn device_info() -> Result<DeviceInfo, CudaError> {
    imp::device_info()
}

/// Runs the SAXPY kernel on the current device.
pub fn saxpy(a: f32, x: &[f32], y: &[f32]) -> Result<GpuRun, CudaError> {
    assert_eq!(x.len(), y.len(), "x and y must have the same length");
    imp::saxpy(a, x, y)
}

#[cfg(feature = "cuda")]
mod imp {
    use super::{CudaError, DeviceInfo, GpuRun};
    use std::ffi::{CStr, c_char, c_int};

    #[repr(C)]
    struct RawDeviceInfo {
        name: [c_char; 256],
        device_count: c_int,
        device: c_int,
        cc_major: c_int,
        cc_minor: c_int,
        multiprocessors: c_int,
        total_global_mem: usize,
        driver_version: c_int,
        runtime_version: c_int,
    }

    unsafe extern "C" {
        fn kestrel_device_info_query(info: *mut RawDeviceInfo) -> c_int;
        fn kestrel_saxpy(
            n: usize,
            a: f32,
            x: *const f32,
            y: *const f32,
            out: *mut f32,
            elapsed_ms: *mut f32,
        ) -> c_int;
        fn kestrel_cuda_error_string(code: c_int) -> *const c_char;
    }

    fn check(code: c_int) -> Result<(), CudaError> {
        if code == 0 {
            return Ok(());
        }
        // SAFETY: cudaGetErrorString returns a static NUL-terminated string for any code.
        let message = unsafe { CStr::from_ptr(kestrel_cuda_error_string(code)) }
            .to_string_lossy()
            .into_owned();
        Err(CudaError::Runtime { code, message })
    }

    pub fn device_info() -> Result<DeviceInfo, CudaError> {
        let mut raw = std::mem::MaybeUninit::<RawDeviceInfo>::zeroed();
        // SAFETY: the C side fills the struct (zeroing it first) and touches nothing else.
        check(unsafe { kestrel_device_info_query(raw.as_mut_ptr()) })?;
        // SAFETY: zero-initialised and then written by the C side; all fields are plain data.
        let raw = unsafe { raw.assume_init() };
        // SAFETY: the C side NUL-terminates `name` within its 256 bytes.
        let name = unsafe { CStr::from_ptr(raw.name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        Ok(DeviceInfo {
            name,
            device_count: raw.device_count,
            device: raw.device,
            compute_capability: (raw.cc_major, raw.cc_minor),
            multiprocessors: raw.multiprocessors,
            total_global_mem: raw.total_global_mem as u64,
            driver_version: raw.driver_version,
            runtime_version: raw.runtime_version,
        })
    }

    pub fn saxpy(a: f32, x: &[f32], y: &[f32]) -> Result<GpuRun, CudaError> {
        let mut output = vec![0.0f32; x.len()];
        let mut kernel_ms = 0.0f32;
        // SAFETY: x, y and output each hold x.len() floats; the C side reads and writes
        // exactly that many and keeps no pointer after returning.
        check(unsafe {
            kestrel_saxpy(
                x.len(),
                a,
                x.as_ptr(),
                y.as_ptr(),
                output.as_mut_ptr(),
                &mut kernel_ms,
            )
        })?;
        Ok(GpuRun { output, kernel_ms })
    }
}

#[cfg(not(feature = "cuda"))]
mod imp {
    use super::{CudaError, DeviceInfo, GpuRun};

    pub fn device_info() -> Result<DeviceInfo, CudaError> {
        Err(CudaError::NotBuilt)
    }

    pub fn saxpy(_a: f32, _x: &[f32], _y: &[f32]) -> Result<GpuRun, CudaError> {
        Err(CudaError::NotBuilt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_reference_matches_formula() {
        let out = saxpy_cpu(2.0, &[1.0, -3.0, 0.5], &[1.0, 1.0, 0.25]);
        assert_eq!(out, vec![3.0, -5.0, 1.25]);
    }

    #[test]
    fn build_info_is_consistent() {
        let info = build_info();
        assert_eq!(info.cuda, cfg!(feature = "cuda"));
        assert_eq!(info.cuda, !info.cuda_arch.is_empty());
    }

    /// Compiles the shared kernel with NVRTC for H200 (sm_90) when the library is
    /// reachable (set LD_LIBRARY_PATH to the cuda-toolkit lib directory); skipped otherwise.
    #[test]
    fn nvrtc_compiles_shared_kernel_when_available() {
        match nvrtc::compile_only("sm_90") {
            Ok(size) => assert!(size > 0),
            Err(CudaError::Runtime { code: -1, message }) => {
                eprintln!("skipping: NVRTC not loadable ({message})");
            }
            Err(e) => panic!("NVRTC failed to compile the kernel: {e}"),
        }
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn gpu_entry_points_report_not_built() {
        assert_eq!(device_info(), Err(CudaError::NotBuilt));
        assert!(matches!(
            saxpy(1.0, &[1.0], &[1.0]),
            Err(CudaError::NotBuilt)
        ));
    }
}

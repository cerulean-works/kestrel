//! Run-time compilation with NVRTC (`libnvrtc.so.13`, opened with `dlopen`).
//!
//! The H200 runtime image has no host C++ compiler, so nvcc cannot build there: every
//! training kernel is compiled from source at run time by NVRTC (see
//! [`crate::gpu::Gpu::function`]), with a disk cache. This module also keeps the bootstrap
//! smoke path ([`saxpy`]), which compiles `kernels/smoke/saxpy/saxpy.cuh` and runs it through
//! the driver API.
//!
//! Library: `libnvrtc.so.13` from `cuda-toolkit[nvrtc]`, found through `LD_LIBRARY_PATH`,
//! or named by `KESTREL_NVRTC_LIB`.

use std::ffi::{CStr, CString, c_char, c_int};
use std::ptr;
use std::sync::OnceLock;
use std::time::Instant;

use crate::dl::{Library, dyn_api};
use crate::driver::{self, CuContext, CuFunction, CuModule, DevicePtr, check};
use crate::{CudaError, DeviceInfo, GpuRun};

/// Kernel source shared with the nvcc smoke path.
pub const SAXPY_SOURCE: &str = include_str!("../kernels/smoke/saxpy/saxpy.cuh");
const KERNEL_NAME: &CStr = c"kestrel_saxpy_kernel";

type Program = *mut std::ffi::c_void;

dyn_api! {
    pub struct NvrtcApi {
        version = ["nvrtcVersion"]: fn(*mut c_int, *mut c_int) -> c_int;
        create = ["nvrtcCreateProgram"]: fn(*mut Program, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int;
        compile = ["nvrtcCompileProgram"]: fn(Program, c_int, *const *const c_char) -> c_int;
        log_size = ["nvrtcGetProgramLogSize"]: fn(Program, *mut usize) -> c_int;
        log = ["nvrtcGetProgramLog"]: fn(Program, *mut c_char) -> c_int;
        cubin_size = ["nvrtcGetCUBINSize"]: fn(Program, *mut usize) -> c_int;
        cubin = ["nvrtcGetCUBIN"]: fn(Program, *mut c_char) -> c_int;
        destroy = ["nvrtcDestroyProgram"]: fn(*mut Program) -> c_int;
        error_string = ["nvrtcGetErrorString"]: fn(c_int) -> *const c_char;
    }
}

static NVRTC: OnceLock<Result<NvrtcApi, CudaError>> = OnceLock::new();

/// The process-wide NVRTC table.
pub fn api() -> Result<&'static NvrtcApi, CudaError> {
    NVRTC
        .get_or_init(|| {
            let lib = Library::open(&Library::candidates(
                "KESTREL_NVRTC_LIB",
                &["libnvrtc.so.13", "libnvrtc.so"],
            ))?;
            let api = NvrtcApi::load(&lib)?;
            // The library stays loaded: `Library` never calls dlclose.
            Ok(api)
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// NVRTC version as `(major, minor)`.
pub fn version() -> Result<(i32, i32), CudaError> {
    let rtc = api()?;
    let (mut major, mut minor) = (0, 0);
    // SAFETY: writes two ints.
    rtc_check(
        rtc,
        unsafe { (rtc.version)(&mut major, &mut minor) },
        "nvrtcVersion",
    )?;
    Ok((major, minor))
}

fn rtc_check(rtc: &NvrtcApi, code: c_int, call: &str) -> Result<(), CudaError> {
    if code == 0 {
        return Ok(());
    }
    // SAFETY: nvrtcGetErrorString returns a static NUL-terminated string.
    let text = unsafe { CStr::from_ptr((rtc.error_string)(code)) }.to_string_lossy();
    Err(CudaError::Runtime {
        code,
        message: format!("{call}: {text}"),
    })
}

/// Compiles `source` (named `name` in diagnostics) to a CUBIN for `target` such as
/// `sm_90`. `headers` are `(include name, contents)` pairs the source may `#include`.
pub fn compile(
    source: &str,
    name: &str,
    headers: &[(&str, &str)],
    target: &str,
    extra_options: &[&str],
) -> Result<Vec<u8>, CudaError> {
    let rtc = api()?;
    let src = CString::new(source).expect("kernel source has no NUL");
    let cname = CString::new(name).expect("kernel name has no NUL");
    let hdr_src: Vec<CString> = headers
        .iter()
        .map(|(_, s)| CString::new(*s).expect("header has no NUL"))
        .collect();
    let hdr_name: Vec<CString> = headers
        .iter()
        .map(|(n, _)| CString::new(*n).expect("header name has no NUL"))
        .collect();
    let hdr_src_p: Vec<*const c_char> = hdr_src.iter().map(|s| s.as_ptr()).collect();
    let hdr_name_p: Vec<*const c_char> = hdr_name.iter().map(|s| s.as_ptr()).collect();
    let mut opts: Vec<CString> = vec![
        CString::new(format!("--gpu-architecture={target}")).unwrap(),
        CString::new("--std=c++17").unwrap(),
        CString::new("-lineinfo").unwrap(),
        CString::new("-DKESTREL_NVRTC=1").unwrap(),
    ];
    opts.extend(extra_options.iter().map(|o| CString::new(*o).unwrap()));
    let opt_p: Vec<*const c_char> = opts.iter().map(|s| s.as_ptr()).collect();

    // SAFETY: NVRTC API contract; every buffer is sized as NVRTC reports, and the
    // program is destroyed on every path.
    unsafe {
        let mut prog: Program = ptr::null_mut();
        rtc_check(
            rtc,
            (rtc.create)(
                &mut prog,
                src.as_ptr(),
                cname.as_ptr(),
                headers.len() as c_int,
                if headers.is_empty() {
                    ptr::null()
                } else {
                    hdr_src_p.as_ptr()
                },
                if headers.is_empty() {
                    ptr::null()
                } else {
                    hdr_name_p.as_ptr()
                },
            ),
            "nvrtcCreateProgram",
        )?;
        let compiled = (rtc.compile)(prog, opt_p.len() as c_int, opt_p.as_ptr());
        let mut log_len = 0usize;
        (rtc.log_size)(prog, &mut log_len);
        let mut log = vec![0 as c_char; log_len.max(1)];
        (rtc.log)(prog, log.as_mut_ptr());
        let log = CStr::from_ptr(log.as_ptr()).to_string_lossy().into_owned();
        if compiled != 0 {
            (rtc.destroy)(&mut prog);
            return Err(CudaError::Runtime {
                code: compiled,
                message: format!("nvrtcCompileProgram {name} for {target}:\n{log}"),
            });
        }
        let mut cubin_len = 0usize;
        let r = (rtc.cubin_size)(prog, &mut cubin_len);
        let mut cubin = vec![0u8; cubin_len];
        let r2 = if r == 0 {
            (rtc.cubin)(prog, cubin.as_mut_ptr().cast())
        } else {
            r
        };
        (rtc.destroy)(&mut prog);
        rtc_check(rtc, r2, "nvrtcGetCUBIN")?;
        Ok(cubin)
    }
}

/// Facts about one NVRTC smoke run, for the smoke record.
#[derive(Clone, Debug)]
pub struct NvrtcRun {
    pub device: DeviceInfo,
    pub run: GpuRun,
    /// NVRTC version as `major.minor`.
    pub nvrtc_version: String,
    /// The architecture the kernel was compiled for, such as `sm_90`.
    pub target: String,
    pub compile_ms: f64,
}

/// Compiles the SAXPY smoke kernel with NVRTC and runs it on device 0.
pub fn saxpy(a: f32, x: &[f32], y: &[f32]) -> Result<NvrtcRun, CudaError> {
    assert_eq!(x.len(), y.len(), "x and y must have the same length");
    let cu = driver::api()?;
    let device = crate::gpu::query_device(0)?;
    let dev = 0;
    let (rmaj, rmin) = version()?;
    let target = format!(
        "sm_{}{}",
        device.compute_capability.0, device.compute_capability.1
    );
    let started = Instant::now();
    let cubin = compile(SAXPY_SOURCE, "saxpy.cuh", &[], &target, &[])?;
    let compile_ms = started.elapsed().as_secs_f64() * 1e3;
    let mut device = device;
    device.runtime_version = rmaj * 1000 + rmin * 10;

    // SAFETY (whole block): every call follows the driver API contract; device memory
    // and the module are released on every path below.
    unsafe {
        let mut ctx: CuContext = ptr::null_mut();
        check(
            cu,
            (cu.ctx_retain)(&mut ctx, dev),
            "cuDevicePrimaryCtxRetain",
        )?;
        let result = (|| {
            check(cu, (cu.ctx_set)(ctx), "cuCtxSetCurrent")?;
            let mut module: CuModule = ptr::null_mut();
            check(
                cu,
                (cu.module_load)(&mut module, cubin.as_ptr().cast()),
                "cuModuleLoadData",
            )?;
            let run = (|| {
                let mut func: CuFunction = ptr::null_mut();
                check(
                    cu,
                    (cu.module_fn)(&mut func, module, KERNEL_NAME.as_ptr()),
                    "cuModuleGetFunction",
                )?;
                let bytes = std::mem::size_of_val(x);
                let mut bufs: [DevicePtr; 3] = [0; 3];
                let out = (|| {
                    for b in bufs.iter_mut() {
                        check(cu, (cu.mem_alloc)(b, bytes.max(4)), "cuMemAlloc")?;
                    }
                    check(
                        cu,
                        (cu.htod)(bufs[0], x.as_ptr().cast(), bytes),
                        "cuMemcpyHtoD",
                    )?;
                    check(
                        cu,
                        (cu.htod)(bufs[1], y.as_ptr().cast(), bytes),
                        "cuMemcpyHtoD",
                    )?;
                    let mut n = x.len() as u64;
                    let mut a = a;
                    let (mut px, mut py, mut po) = (bufs[0], bufs[1], bufs[2]);
                    let mut params: [*mut std::ffi::c_void; 5] = [
                        (&mut n as *mut u64).cast(),
                        (&mut a as *mut f32).cast(),
                        (&mut px as *mut u64).cast(),
                        (&mut py as *mut u64).cast(),
                        (&mut po as *mut u64).cast(),
                    ];
                    let threads = 256u32;
                    let blocks = x.len().div_ceil(threads as usize).max(1) as u32;
                    let t0 = Instant::now();
                    check(
                        cu,
                        (cu.launch)(
                            func,
                            blocks,
                            1,
                            1,
                            threads,
                            1,
                            1,
                            0,
                            ptr::null_mut(),
                            params.as_mut_ptr(),
                            ptr::null_mut(),
                        ),
                        "cuLaunchKernel",
                    )?;
                    check(cu, (cu.ctx_sync)(), "cuCtxSynchronize")?;
                    let kernel_ms = (t0.elapsed().as_secs_f64() * 1e3) as f32;
                    let mut output = vec![0.0f32; x.len()];
                    check(
                        cu,
                        (cu.dtoh)(output.as_mut_ptr().cast(), bufs[2], bytes),
                        "cuMemcpyDtoH",
                    )?;
                    Ok(GpuRun { output, kernel_ms })
                })();
                for b in bufs {
                    if b != 0 {
                        (cu.mem_free)(b);
                    }
                }
                out
            })();
            (cu.module_unload)(module);
            run
        })();
        (cu.ctx_release)(dev);
        let run = result?;
        Ok(NvrtcRun {
            device,
            run,
            nvrtc_version: format!("{rmaj}.{rmin}"),
            target,
            compile_ms,
        })
    }
}

/// Compiles the smoke kernel for `target` (such as `sm_90`) without a GPU, returning
/// the CUBIN size. Used by tests and to check NVRTC on build hosts.
pub fn compile_only(target: &str) -> Result<usize, CudaError> {
    compile(SAXPY_SOURCE, "saxpy.cuh", &[], target, &[]).map(|c| c.len())
}

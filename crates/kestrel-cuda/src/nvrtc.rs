//! Run-time CUDA path: compiles `kernels/saxpy.cuh` with NVRTC for the device it finds
//! and launches it through the CUDA driver API.
//!
//! Both libraries are opened with `dlopen` when first used, so this module builds on
//! any machine and needs neither nvcc nor a host C++ compiler. That makes it the
//! fallback on hosts whose image lacks `g++` (such as the stock Nest runtime image),
//! where the nvcc path cannot compile host code. It runs the same kernel source as the
//! nvcc path.
//!
//! Libraries: the driver's `libcuda.so.1`, and `libnvrtc.so.13` (from
//! `cuda-toolkit[nvrtc]`, found through `LD_LIBRARY_PATH`, or named by `KESTREL_NVRTC_LIB`).

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::ptr;
use std::time::Instant;

use crate::{CudaError, DeviceInfo, GpuRun};

/// Kernel source shared with the nvcc path.
pub const SAXPY_SOURCE: &str = include_str!("../kernels/saxpy.cuh");
const KERNEL_NAME: &CStr = c"kestrel_saxpy_kernel";

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

// CUdevice_attribute values from cuda.h.
const ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
const ATTR_CC_MAJOR: c_int = 75;
const ATTR_CC_MINOR: c_int = 76;

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

type CuResult = c_int;
type Device = c_int;
type Context = *mut c_void;
type Module = *mut c_void;
type Function = *mut c_void;
type DevicePtr = u64;
type Program = *mut c_void;

/// Facts about one NVRTC run, for the smoke record.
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

fn load_error(what: &str) -> CudaError {
    // SAFETY: dlerror returns null or a NUL-terminated string owned by the loader.
    let detail = unsafe {
        let e = dlerror();
        if e.is_null() {
            String::from("unknown error")
        } else {
            CStr::from_ptr(e).to_string_lossy().into_owned()
        }
    };
    CudaError::Runtime {
        code: -1,
        message: format!("{what}: {detail}"),
    }
}

struct Library(*mut c_void);

impl Library {
    fn open(names: &[String]) -> Result<Self, CudaError> {
        let mut last = None;
        for name in names {
            let c = CString::new(name.as_str()).expect("library name has no NUL");
            // SAFETY: c is a valid C string; the handle is never closed (process lifetime).
            let handle = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if !handle.is_null() {
                return Ok(Library(handle));
            }
            last = Some(load_error(&format!("dlopen({name})")));
        }
        Err(last.unwrap_or_else(|| load_error("dlopen")))
    }

    /// Resolves `name` as a function pointer of type `T`.
    ///
    /// # Safety
    /// `T` must be the `extern "C" fn` type of the symbol.
    unsafe fn sym<T: Copy>(&self, name: &CStr) -> Result<T, CudaError> {
        // SAFETY: valid handle and C string.
        let p = unsafe { dlsym(self.0, name.as_ptr()) };
        if p.is_null() {
            return Err(load_error(&format!("dlsym({})", name.to_string_lossy())));
        }
        assert_eq!(size_of::<T>(), size_of::<*mut c_void>());
        // SAFETY: the caller guarantees T is the symbol's function pointer type.
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
    }
}

macro_rules! api {
    ($lib:expr, $($field:ident = $sym:literal : fn($($arg:ty),*) -> $ret:ty;)*) => {{
        #[allow(non_snake_case)]
        struct Api { $($field: unsafe extern "C" fn($($arg),*) -> $ret,)* }
        // SAFETY: each type matches the CUDA / NVRTC header declaration of the symbol.
        Api { $($field: unsafe { $lib.sym(CStr::from_bytes_with_nul(concat!($sym, "\0").as_bytes()).unwrap())? },)* }
    }};
}

/// Compiles the SAXPY kernel with NVRTC and runs it on device 0.
pub fn saxpy(a: f32, x: &[f32], y: &[f32]) -> Result<NvrtcRun, CudaError> {
    assert_eq!(x.len(), y.len(), "x and y must have the same length");

    let cuda = Library::open(&["libcuda.so.1".into(), "libcuda.so".into()])?;
    let mut nvrtc_names: Vec<String> = std::env::var("KESTREL_NVRTC_LIB").into_iter().collect();
    nvrtc_names.extend(["libnvrtc.so.13".into(), "libnvrtc.so".into()]);
    let nvrtc = Library::open(&nvrtc_names)?;

    let cu = api!(cuda,
        init = "cuInit": fn(c_uint) -> CuResult;
        driver_version = "cuDriverGetVersion": fn(*mut c_int) -> CuResult;
        device_count = "cuDeviceGetCount": fn(*mut c_int) -> CuResult;
        device_get = "cuDeviceGet": fn(*mut Device, c_int) -> CuResult;
        device_name = "cuDeviceGetName": fn(*mut c_char, c_int, Device) -> CuResult;
        device_attr = "cuDeviceGetAttribute": fn(*mut c_int, c_int, Device) -> CuResult;
        device_mem = "cuDeviceTotalMem_v2": fn(*mut usize, Device) -> CuResult;
        ctx_retain = "cuDevicePrimaryCtxRetain": fn(*mut Context, Device) -> CuResult;
        ctx_release = "cuDevicePrimaryCtxRelease_v2": fn(Device) -> CuResult;
        ctx_set = "cuCtxSetCurrent": fn(Context) -> CuResult;
        ctx_sync = "cuCtxSynchronize": fn() -> CuResult;
        module_load = "cuModuleLoadData": fn(*mut Module, *const c_void) -> CuResult;
        module_unload = "cuModuleUnload": fn(Module) -> CuResult;
        module_fn = "cuModuleGetFunction": fn(*mut Function, Module, *const c_char) -> CuResult;
        mem_alloc = "cuMemAlloc_v2": fn(*mut DevicePtr, usize) -> CuResult;
        mem_free = "cuMemFree_v2": fn(DevicePtr) -> CuResult;
        htod = "cuMemcpyHtoD_v2": fn(DevicePtr, *const c_void, usize) -> CuResult;
        dtoh = "cuMemcpyDtoH_v2": fn(*mut c_void, DevicePtr, usize) -> CuResult;
        launch = "cuLaunchKernel": fn(Function, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> CuResult;
        error_string = "cuGetErrorString": fn(CuResult, *mut *const c_char) -> CuResult;
    );
    let rtc = api!(nvrtc,
        version = "nvrtcVersion": fn(*mut c_int, *mut c_int) -> c_int;
        create = "nvrtcCreateProgram": fn(*mut Program, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int;
        compile = "nvrtcCompileProgram": fn(Program, c_int, *const *const c_char) -> c_int;
        log_size = "nvrtcGetProgramLogSize": fn(Program, *mut usize) -> c_int;
        log = "nvrtcGetProgramLog": fn(Program, *mut c_char) -> c_int;
        cubin_size = "nvrtcGetCUBINSize": fn(Program, *mut usize) -> c_int;
        cubin = "nvrtcGetCUBIN": fn(Program, *mut c_char) -> c_int;
        destroy = "nvrtcDestroyProgram": fn(*mut Program) -> c_int;
        error_string = "nvrtcGetErrorString": fn(c_int) -> *const c_char;
    );

    let cu_check = |code: CuResult, call: &str| -> Result<(), CudaError> {
        if code == 0 {
            return Ok(());
        }
        let mut s: *const c_char = ptr::null();
        // SAFETY: cuGetErrorString writes a static string pointer or leaves it null.
        let text = unsafe {
            (cu.error_string)(code, &mut s);
            if s.is_null() {
                "unknown".into()
            } else {
                CStr::from_ptr(s).to_string_lossy().into_owned()
            }
        };
        Err(CudaError::Runtime {
            code,
            message: format!("{call}: {text}"),
        })
    };
    let rtc_check = |code: c_int, call: &str| -> Result<(), CudaError> {
        if code == 0 {
            return Ok(());
        }
        // SAFETY: nvrtcGetErrorString returns a static NUL-terminated string.
        let text = unsafe { CStr::from_ptr((rtc.error_string)(code)) }.to_string_lossy();
        Err(CudaError::Runtime {
            code,
            message: format!("{call}: {text}"),
        })
    };

    // SAFETY (whole block): every call follows the CUDA driver / NVRTC API contracts;
    // buffers passed to the API are sized as the API reports, and device memory and
    // the module are released on every path below.
    unsafe {
        cu_check((cu.init)(0), "cuInit")?;
        let mut device = DeviceInfo {
            name: String::new(),
            device_count: 0,
            device: 0,
            compute_capability: (0, 0),
            multiprocessors: 0,
            total_global_mem: 0,
            driver_version: 0,
            runtime_version: 0,
        };
        cu_check(
            (cu.driver_version)(&mut device.driver_version),
            "cuDriverGetVersion",
        )?;
        cu_check(
            (cu.device_count)(&mut device.device_count),
            "cuDeviceGetCount",
        )?;
        let mut dev: Device = 0;
        cu_check((cu.device_get)(&mut dev, 0), "cuDeviceGet")?;
        let mut name = [0 as c_char; 256];
        cu_check(
            (cu.device_name)(name.as_mut_ptr(), 255, dev),
            "cuDeviceGetName",
        )?;
        device.name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
        let (mut major, mut minor) = (0, 0);
        cu_check(
            (cu.device_attr)(&mut major, ATTR_CC_MAJOR, dev),
            "cuDeviceGetAttribute",
        )?;
        cu_check(
            (cu.device_attr)(&mut minor, ATTR_CC_MINOR, dev),
            "cuDeviceGetAttribute",
        )?;
        device.compute_capability = (major, minor);
        cu_check(
            (cu.device_attr)(&mut device.multiprocessors, ATTR_MULTIPROCESSOR_COUNT, dev),
            "cuDeviceGetAttribute",
        )?;
        let mut mem = 0usize;
        cu_check((cu.device_mem)(&mut mem, dev), "cuDeviceTotalMem")?;
        device.total_global_mem = mem as u64;

        let (mut rmaj, mut rmin) = (0, 0);
        rtc_check((rtc.version)(&mut rmaj, &mut rmin), "nvrtcVersion")?;
        device.runtime_version = rmaj * 1000 + rmin * 10;
        let target = format!("sm_{major}{minor}");

        // Compile.
        let started = Instant::now();
        let src = CString::new(SAXPY_SOURCE).expect("kernel source has no NUL");
        let mut prog: Program = ptr::null_mut();
        rtc_check(
            (rtc.create)(
                &mut prog,
                src.as_ptr(),
                c"saxpy.cuh".as_ptr(),
                0,
                ptr::null(),
                ptr::null(),
            ),
            "nvrtcCreateProgram",
        )?;
        let arch = CString::new(format!("--gpu-architecture={target}")).unwrap();
        let opts = [arch.as_ptr(), c"--std=c++17".as_ptr()];
        let compiled = (rtc.compile)(prog, opts.len() as c_int, opts.as_ptr());
        let mut log_len = 0usize;
        (rtc.log_size)(prog, &mut log_len);
        let mut log = vec![0 as c_char; log_len.max(1)];
        (rtc.log)(prog, log.as_mut_ptr());
        let log = CStr::from_ptr(log.as_ptr()).to_string_lossy().into_owned();
        if compiled != 0 {
            (rtc.destroy)(&mut prog);
            return Err(CudaError::Runtime {
                code: compiled,
                message: format!("nvrtcCompileProgram for {target}: {log}"),
            });
        }
        let mut cubin_len = 0usize;
        rtc_check((rtc.cubin_size)(prog, &mut cubin_len), "nvrtcGetCUBINSize")?;
        let mut cubin = vec![0u8; cubin_len];
        rtc_check(
            (rtc.cubin)(prog, cubin.as_mut_ptr().cast()),
            "nvrtcGetCUBIN",
        )?;
        (rtc.destroy)(&mut prog);
        let compile_ms = started.elapsed().as_secs_f64() * 1e3;

        // Load and run.
        let mut ctx: Context = ptr::null_mut();
        cu_check((cu.ctx_retain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
        let result = (|| {
            cu_check((cu.ctx_set)(ctx), "cuCtxSetCurrent")?;
            let mut module: Module = ptr::null_mut();
            cu_check(
                (cu.module_load)(&mut module, cubin.as_ptr().cast()),
                "cuModuleLoadData",
            )?;
            let run = (|| {
                let mut func: Function = ptr::null_mut();
                cu_check(
                    (cu.module_fn)(&mut func, module, KERNEL_NAME.as_ptr()),
                    "cuModuleGetFunction",
                )?;
                let bytes = std::mem::size_of_val(x);
                let mut bufs: [DevicePtr; 3] = [0; 3];
                let out = (|| {
                    for b in bufs.iter_mut() {
                        cu_check((cu.mem_alloc)(b, bytes.max(4)), "cuMemAlloc")?;
                    }
                    cu_check((cu.htod)(bufs[0], x.as_ptr().cast(), bytes), "cuMemcpyHtoD")?;
                    cu_check((cu.htod)(bufs[1], y.as_ptr().cast(), bytes), "cuMemcpyHtoD")?;
                    let mut n = x.len() as u64;
                    let mut a = a;
                    let (mut px, mut py, mut po) = (bufs[0], bufs[1], bufs[2]);
                    let mut params: [*mut c_void; 5] = [
                        (&mut n as *mut u64).cast(),
                        (&mut a as *mut f32).cast(),
                        (&mut px as *mut u64).cast(),
                        (&mut py as *mut u64).cast(),
                        (&mut po as *mut u64).cast(),
                    ];
                    let threads = 256u32;
                    let blocks = x.len().div_ceil(threads as usize).max(1) as u32;
                    let t0 = Instant::now();
                    cu_check(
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
                    cu_check((cu.ctx_sync)(), "cuCtxSynchronize")?;
                    let kernel_ms = (t0.elapsed().as_secs_f64() * 1e3) as f32;
                    let mut output = vec![0.0f32; x.len()];
                    cu_check(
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

/// Compiles the kernel source for `target` (such as `sm_90`) without a GPU, returning
/// the CUBIN size. Used by tests and to check NVRTC on build hosts.
pub fn compile_only(target: &str) -> Result<usize, CudaError> {
    let mut names: Vec<String> = std::env::var("KESTREL_NVRTC_LIB").into_iter().collect();
    names.extend(["libnvrtc.so.13".into(), "libnvrtc.so".into()]);
    let nvrtc = Library::open(&names)?;
    let rtc = api!(nvrtc,
        create = "nvrtcCreateProgram": fn(*mut Program, *const c_char, *const c_char, c_int, *const *const c_char, *const *const c_char) -> c_int;
        compile = "nvrtcCompileProgram": fn(Program, c_int, *const *const c_char) -> c_int;
        cubin_size = "nvrtcGetCUBINSize": fn(Program, *mut usize) -> c_int;
        destroy = "nvrtcDestroyProgram": fn(*mut Program) -> c_int;
    );
    let src = CString::new(SAXPY_SOURCE).unwrap();
    let arch = CString::new(format!("--gpu-architecture={target}")).unwrap();
    let opts = [arch.as_ptr()];
    // SAFETY: NVRTC API contract; the program is destroyed before returning.
    unsafe {
        let mut prog: Program = ptr::null_mut();
        let code = (rtc.create)(
            &mut prog,
            src.as_ptr(),
            c"saxpy.cuh".as_ptr(),
            0,
            ptr::null(),
            ptr::null(),
        );
        if code != 0 {
            return Err(CudaError::Runtime {
                code,
                message: "nvrtcCreateProgram".into(),
            });
        }
        let code = (rtc.compile)(prog, 1, opts.as_ptr());
        let mut size = 0usize;
        if code == 0 {
            (rtc.cubin_size)(prog, &mut size);
        }
        (rtc.destroy)(&mut prog);
        if code != 0 {
            return Err(CudaError::Runtime {
                code,
                message: format!("nvrtcCompileProgram for {target}"),
            });
        }
        Ok(size)
    }
}

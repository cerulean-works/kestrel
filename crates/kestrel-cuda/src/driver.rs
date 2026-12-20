//! CUDA driver API, loaded with `dlopen` from the driver's `libcuda.so.1`.

use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

use crate::CudaError;
use crate::dl::{Library, dyn_api};

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuContext = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuGraph = *mut c_void;
pub type CuGraphExec = *mut c_void;
pub type DevicePtr = u64;

// CUdevice_attribute values from cuda.h.
pub const ATTR_MAX_SHARED_PER_BLOCK_OPTIN: c_int = 97;
pub const ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
pub const ATTR_CLOCK_RATE: c_int = 13;
pub const ATTR_CC_MAJOR: c_int = 75;
pub const ATTR_CC_MINOR: c_int = 76;
// CUfunction_attribute.
pub const FUNC_ATTR_MAX_DYNAMIC_SHARED: c_int = 8;
pub const STREAM_NON_BLOCKING: c_uint = 1;
pub const EVENT_DEFAULT: c_uint = 0;
pub const EVENT_DISABLE_TIMING: c_uint = 2;
// CUstreamCaptureMode.
pub const CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

dyn_api! {
    pub struct DriverApi {
        init = ["cuInit"]: fn(c_uint) -> CuResult;
        driver_version = ["cuDriverGetVersion"]: fn(*mut c_int) -> CuResult;
        device_count = ["cuDeviceGetCount"]: fn(*mut c_int) -> CuResult;
        device_get = ["cuDeviceGet"]: fn(*mut CuDevice, c_int) -> CuResult;
        device_name = ["cuDeviceGetName"]: fn(*mut c_char, c_int, CuDevice) -> CuResult;
        device_attr = ["cuDeviceGetAttribute"]: fn(*mut c_int, c_int, CuDevice) -> CuResult;
        device_mem = ["cuDeviceTotalMem_v2"]: fn(*mut usize, CuDevice) -> CuResult;
        ctx_retain = ["cuDevicePrimaryCtxRetain"]: fn(*mut CuContext, CuDevice) -> CuResult;
        ctx_release = ["cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease"]: fn(CuDevice) -> CuResult;
        ctx_set = ["cuCtxSetCurrent"]: fn(CuContext) -> CuResult;
        ctx_sync = ["cuCtxSynchronize"]: fn() -> CuResult;
        mem_info = ["cuMemGetInfo_v2"]: fn(*mut usize, *mut usize) -> CuResult;
        stream_create = ["cuStreamCreate"]: fn(*mut CuStream, c_uint) -> CuResult;
        stream_sync = ["cuStreamSynchronize"]: fn(CuStream) -> CuResult;
        stream_destroy = ["cuStreamDestroy_v2"]: fn(CuStream) -> CuResult;
        module_load = ["cuModuleLoadData"]: fn(*mut CuModule, *const c_void) -> CuResult;
        module_unload = ["cuModuleUnload"]: fn(CuModule) -> CuResult;
        module_fn = ["cuModuleGetFunction"]: fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
        func_set_attr = ["cuFuncSetAttribute"]: fn(CuFunction, c_int, c_int) -> CuResult;
        mem_alloc = ["cuMemAlloc_v2"]: fn(*mut DevicePtr, usize) -> CuResult;
        mem_free = ["cuMemFree_v2"]: fn(DevicePtr) -> CuResult;
        htod = ["cuMemcpyHtoD_v2"]: fn(DevicePtr, *const c_void, usize) -> CuResult;
        dtoh = ["cuMemcpyDtoH_v2"]: fn(*mut c_void, DevicePtr, usize) -> CuResult;
        htod_async = ["cuMemcpyHtoDAsync_v2"]: fn(DevicePtr, *const c_void, usize, CuStream) -> CuResult;
        dtoh_async = ["cuMemcpyDtoHAsync_v2"]: fn(*mut c_void, DevicePtr, usize, CuStream) -> CuResult;
        dtod_async = ["cuMemcpyDtoDAsync_v2"]: fn(DevicePtr, DevicePtr, usize, CuStream) -> CuResult;
        memset_d32_async = ["cuMemsetD32Async"]: fn(DevicePtr, c_uint, usize, CuStream) -> CuResult;
        memset_d8_async = ["cuMemsetD8Async"]: fn(DevicePtr, u8, usize, CuStream) -> CuResult;
        launch = ["cuLaunchKernel"]: fn(CuFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CuStream, *mut *mut c_void, *mut *mut c_void) -> CuResult;
        event_create = ["cuEventCreate"]: fn(*mut CuEvent, c_uint) -> CuResult;
        event_record = ["cuEventRecord"]: fn(CuEvent, CuStream) -> CuResult;
        event_sync = ["cuEventSynchronize"]: fn(CuEvent) -> CuResult;
        event_elapsed = ["cuEventElapsedTime_v2", "cuEventElapsedTime"]: fn(*mut f32, CuEvent, CuEvent) -> CuResult;
        event_destroy = ["cuEventDestroy_v2"]: fn(CuEvent) -> CuResult;
        capture_begin = ["cuStreamBeginCapture_v2"]: fn(CuStream, c_int) -> CuResult;
        capture_end = ["cuStreamEndCapture"]: fn(CuStream, *mut CuGraph) -> CuResult;
        graph_instantiate = ["cuGraphInstantiateWithFlags"]: fn(*mut CuGraphExec, CuGraph, u64) -> CuResult;
        graph_launch = ["cuGraphLaunch"]: fn(CuGraphExec, CuStream) -> CuResult;
        graph_exec_destroy = ["cuGraphExecDestroy"]: fn(CuGraphExec) -> CuResult;
        graph_destroy = ["cuGraphDestroy"]: fn(CuGraph) -> CuResult;
        error_string = ["cuGetErrorString"]: fn(CuResult, *mut *const c_char) -> CuResult;
    }
}

static DRIVER: OnceLock<Result<DriverApi, CudaError>> = OnceLock::new();

/// The process-wide driver API table (loaded and `cuInit`-ed on first use).
pub fn api() -> Result<&'static DriverApi, CudaError> {
    DRIVER
        .get_or_init(|| {
            let lib = Library::open(&Library::candidates(
                "KESTREL_CUDA_DRIVER_LIB",
                &["libcuda.so.1", "libcuda.so"],
            ))?;
            let api = DriverApi::load(&lib)?;
            // The library stays loaded: `Library` never calls dlclose.
            // SAFETY: plain driver initialisation call.
            check(&api, unsafe { (api.init)(0) }, "cuInit")?;
            Ok(api)
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Turns a driver result into a [`CudaError`] naming the call.
pub fn check(api: &DriverApi, code: CuResult, call: &str) -> Result<(), CudaError> {
    if code == 0 {
        return Ok(());
    }
    let mut s: *const c_char = std::ptr::null();
    // SAFETY: cuGetErrorString writes a static string pointer or leaves it null.
    let text = unsafe {
        (api.error_string)(code, &mut s);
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
}

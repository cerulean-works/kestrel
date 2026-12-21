//! The GPU runtime every op and model runs on: one device, one stream, a caching
//! allocator, a kernel cache (NVRTC or nvcc-built fatbins), cuBLAS, CUDA events,
//! optional per-launch profiling and counters for launches, allocations and syncs.
//!
//! Single-threaded by design ([`Gpu`] is `Rc`-based): one training process drives one
//! GPU. Everything is issued on one stream, so a buffer returned to the pool can be
//! handed out again immediately: later work on the same stream is ordered after the
//! work that last used it.

use std::cell::{Cell, OnceCell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::fmt;
use std::path::PathBuf;
use std::ptr;
use std::rc::Rc;
use std::time::Instant;

use crate::blas::Blas;
use crate::driver::{
    self, CuContext, CuDevice, CuEvent, CuFunction, CuModule, CuStream, DevicePtr, DriverApi, check,
};
use crate::{CudaError, DeviceInfo};

pub type Result<T> = std::result::Result<T, CudaError>;

/// Element type of a [`Tensor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    BF16,
    I32,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::F32 | DType::I32 => 4,
            DType::BF16 => 2,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::BF16 => "bf16",
            DType::I32 => "i32",
        }
    }
    /// Suffix of the kernel instantiation for this storage type (`_f32`, `_bf16`).
    pub fn suffix(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::BF16 => "bf16",
            DType::I32 => "i32",
        }
    }
    pub fn parse(s: &str) -> Option<DType> {
        match s {
            "f32" | "fp32" | "float32" => Some(DType::F32),
            "bf16" | "bfloat16" => Some(DType::BF16),
            "i32" | "int32" => Some(DType::I32),
            _ => None,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Round-to-nearest-even FP32 → BF16, matching the device helper and PyTorch.
pub fn bf16_from_f32(v: f32) -> u16 {
    let u = v.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return ((u >> 16) | 0x40) as u16;
    }
    let r = 0x7fff + ((u >> 16) & 1);
    ((u.wrapping_add(r)) >> 16) as u16
}

pub fn f32_from_bf16(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

/// Rounds an FP32 value to the nearest BF16 value, kept as FP32.
pub fn round_bf16(v: f32) -> f32 {
    f32_from_bf16(bf16_from_f32(v))
}

/// Counters of the work the runtime issued, for overhead accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    /// Kernel launches through [`Gpu::launch`].
    pub launches: u64,
    /// cuBLAS calls.
    pub gemms: u64,
    /// `cuMemAlloc` calls (pool misses).
    pub device_allocs: u64,
    /// Allocations served from the pool.
    pub pool_hits: u64,
    /// Host waits on the stream or an event.
    pub syncs: u64,
    pub h2d: u64,
    pub d2h: u64,
    pub d2d: u64,
    pub memsets: u64,
    /// Kernel modules compiled by NVRTC in this process (not served from the disk cache).
    pub compiles: u64,
    pub graph_launches: u64,
}

impl Counters {
    pub fn delta(&self, earlier: &Counters) -> Counters {
        Counters {
            launches: self.launches - earlier.launches,
            gemms: self.gemms - earlier.gemms,
            device_allocs: self.device_allocs - earlier.device_allocs,
            pool_hits: self.pool_hits - earlier.pool_hits,
            syncs: self.syncs - earlier.syncs,
            h2d: self.h2d - earlier.h2d,
            d2h: self.d2h - earlier.d2h,
            d2d: self.d2d - earlier.d2d,
            memsets: self.memsets - earlier.memsets,
            compiles: self.compiles - earlier.compiles,
            graph_launches: self.graph_launches - earlier.graph_launches,
        }
    }
}

/// Memory statistics of the caching allocator, in bytes.
#[derive(Clone, Copy, Debug, Default)]
pub struct MemStats {
    /// Held by live tensors now.
    pub allocated: usize,
    /// Highest `allocated` since the last reset.
    pub peak_allocated: usize,
    /// Obtained from the driver (live + pooled).
    pub reserved: usize,
    pub peak_reserved: usize,
}

/// A device kernel source file, embedded in the binary.
#[derive(Debug)]
pub struct KernelModule {
    /// Op directory under `kernels/`, such as `norm/rmsnorm`.
    pub dir: &'static str,
    /// File in that directory, such as `rmsnorm.cu`.
    pub file: &'static str,
    pub source: &'static str,
}

impl KernelModule {
    pub fn path(&self) -> String {
        format!("{}/{}", self.dir, self.file)
    }
}

/// A loaded kernel entry point.
#[derive(Clone, Copy, Debug)]
pub struct Func {
    raw: CuFunction,
    pub name: &'static str,
}

impl Func {
    /// The driver handle, for code that launches without the runtime (the overhead
    /// experiment's direct path).
    pub fn raw(&self) -> CuFunction {
        self.raw
    }
}

/// Most kernel parameters a launch may take.
pub const MAX_ARGS: usize = 24;

/// Kernel arguments, each at most 8 bytes (pointers and scalars). Lives on the stack:
/// building and launching allocates nothing.
#[derive(Clone, Copy, Debug)]
pub struct Args {
    vals: [u64; MAX_ARGS],
    len: usize,
}

impl Default for Args {
    fn default() -> Self {
        Args::new()
    }
}

impl Args {
    #[inline(always)]
    pub const fn new() -> Self {
        Args {
            vals: [0; MAX_ARGS],
            len: 0,
        }
    }
    #[inline(always)]
    fn push(mut self, v: u64) -> Self {
        assert!(self.len < MAX_ARGS, "more than {MAX_ARGS} kernel arguments");
        self.vals[self.len] = v;
        self.len += 1;
        self
    }
    #[inline(always)]
    pub fn ptr(self, t: &Tensor) -> Self {
        self.push(t.ptr())
    }
    #[inline(always)]
    pub fn ptr_opt(self, t: Option<&Tensor>) -> Self {
        self.push(t.map_or(0, Tensor::ptr))
    }
    #[inline(always)]
    pub fn raw_ptr(self, p: DevicePtr) -> Self {
        self.push(p)
    }
    #[inline(always)]
    pub fn i32(self, v: i32) -> Self {
        self.push(v as u32 as u64)
    }
    #[inline(always)]
    pub fn u32(self, v: u32) -> Self {
        self.push(v as u64)
    }
    #[inline(always)]
    pub fn i64(self, v: i64) -> Self {
        self.push(v as u64)
    }
    #[inline(always)]
    pub fn f32(self, v: f32) -> Self {
        self.push(v.to_bits() as u64)
    }
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

struct Profiler {
    enabled: bool,
    free_events: Vec<CuEvent>,
    pending: Vec<(&'static str, CuEvent, CuEvent)>,
    totals: BTreeMap<&'static str, (u64, f64)>,
}

struct Inner {
    /// Swappable only so the overhead benchmark can time the host path against a
    /// stub `cuLaunchKernel` ([`Gpu::swap_api`]).
    api: Cell<&'static DriverApi>,
    device: CuDevice,
    ctx: CuContext,
    stream: CuStream,
    info: DeviceInfo,
    target: String,
    pool: RefCell<HashMap<usize, Vec<DevicePtr>>>,
    mem: Cell<MemStats>,
    modules: RefCell<HashMap<String, CuModule>>,
    /// Keyed by the addresses and lengths of the module's `dir`, `file` and the kernel
    /// name (static strings), so a lookup builds no string.
    functions: RefCell<HashMap<FnKey, CuFunction, FxBuild>>,
    /// Direct-mapped cache in front of `functions`, indexed by the kernel name's
    /// address: a hit is one compare of the key, no hashing or probing.
    fn_fast: [Cell<(FnKey, CuFunction)>; FN_FAST],
    /// `profiler.enabled && !capturing`, read on every launch without borrowing.
    profiling: Cell<bool>,
    counters: Cell<Counters>,
    /// Kept apart from `counters` so a launch updates one word.
    launches: Cell<u64>,
    profiler: RefCell<Profiler>,
    blas: OnceCell<Blas>,
    capturing: Cell<bool>,
    compile_ms: Cell<f64>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        let api = self.api.get();
        // SAFETY: tears down what `Gpu::open` created; every tensor holds an Rc to this,
        // so none is alive any more.
        unsafe {
            (api.stream_sync)(self.stream);
            for (_, ptrs) in self.pool.borrow_mut().drain() {
                for p in ptrs {
                    (api.mem_free)(p);
                }
            }
            let prof = self.profiler.get_mut();
            for (_, a, b) in prof.pending.drain(..) {
                (api.event_destroy)(a);
                (api.event_destroy)(b);
            }
            for e in prof.free_events.drain(..) {
                (api.event_destroy)(e);
            }
            for (_, m) in self.modules.get_mut().drain() {
                (api.module_unload)(m);
            }
            (api.stream_destroy)(self.stream);
            (api.ctx_release)(self.device);
        }
    }
}

type FnKey = (usize, usize, usize, usize, usize);

/// Slots of the direct-mapped function cache (a power of two).
const FN_FAST: usize = 64;

#[inline(always)]
fn fn_slot(key: &FnKey) -> usize {
    // Name strings are static and at least byte-aligned; mix the address bits so
    // names packed next to each other land in different slots.
    (key.3 ^ (key.3 >> 7) ^ key.4) & (FN_FAST - 1)
}

/// FxHash-style hasher for the function cache: its keys are a few pointer-sized
/// integers, for which SipHash costs more than the rest of a launch's host work.
#[derive(Default, Clone, Copy)]
pub(crate) struct FxHasher(u64);

impl std::hash::Hasher for FxHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

type FxBuild = std::hash::BuildHasherDefault<FxHasher>;

fn fn_key(module: &KernelModule, name: &'static str) -> FnKey {
    (
        module.dir.as_ptr() as usize,
        module.dir.len(),
        module.file.as_ptr() as usize,
        name.as_ptr() as usize,
        name.len(),
    )
}

/// Handle to the GPU runtime; cheap to clone.
#[derive(Clone)]
pub struct Gpu(Rc<Inner>);

/// Queries device `ordinal` through the driver API.
pub fn query_device(ordinal: i32) -> Result<DeviceInfo> {
    let cu = driver::api()?;
    let mut info = DeviceInfo {
        name: String::new(),
        device_count: 0,
        device: ordinal,
        compute_capability: (0, 0),
        multiprocessors: 0,
        total_global_mem: 0,
        driver_version: 0,
        runtime_version: 0,
    };
    // SAFETY: each call writes plain values into the locals given.
    unsafe {
        check(
            cu,
            (cu.driver_version)(&mut info.driver_version),
            "cuDriverGetVersion",
        )?;
        check(
            cu,
            (cu.device_count)(&mut info.device_count),
            "cuDeviceGetCount",
        )?;
        let mut dev: CuDevice = 0;
        check(cu, (cu.device_get)(&mut dev, ordinal), "cuDeviceGet")?;
        let mut name = [0 as c_char; 256];
        check(
            cu,
            (cu.device_name)(name.as_mut_ptr(), 255, dev),
            "cuDeviceGetName",
        )?;
        info.name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
        let (mut major, mut minor) = (0, 0);
        check(
            cu,
            (cu.device_attr)(&mut major, driver::ATTR_CC_MAJOR, dev),
            "cuDeviceGetAttribute",
        )?;
        check(
            cu,
            (cu.device_attr)(&mut minor, driver::ATTR_CC_MINOR, dev),
            "cuDeviceGetAttribute",
        )?;
        info.compute_capability = (major, minor);
        check(
            cu,
            (cu.device_attr)(
                &mut info.multiprocessors,
                driver::ATTR_MULTIPROCESSOR_COUNT,
                dev,
            ),
            "cuDeviceGetAttribute",
        )?;
        let mut mem = 0usize;
        check(cu, (cu.device_mem)(&mut mem, dev), "cuDeviceTotalMem")?;
        info.total_global_mem = mem as u64;
    }
    Ok(info)
}

fn round_alloc(bytes: usize) -> usize {
    // 512-byte granularity; training steps repeat shapes exactly, so exact-size reuse
    // is enough for the pool to reach a steady state after the first step.
    bytes.max(1).div_ceil(512) * 512
}

/// FNV-1a, for the kernel cache key (not security relevant).
pub(crate) fn fnv1a(parts: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        for &b in *part {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn kernel_cache_dir() -> Option<PathBuf> {
    match std::env::var("KESTREL_KERNEL_CACHE") {
        Ok(v) if v == "off" || v == "0" => return None,
        Ok(v) if !v.is_empty() => return Some(PathBuf::from(v)),
        _ => {}
    }
    if let Ok(v) = std::env::var("KESTREL_CACHE_DIR") {
        return Some(PathBuf::from(v).join("kernels"));
    }
    std::env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join(".cache/kestrel/kernels"))
}

/// Marker a kernel source contains when it needs the architecture-specific Hopper target
/// (`sm_90a`: `wgmma`, `setmaxnreg`, ...). Such modules are compiled for `sm_90a` when the
/// device target is `sm_90`; every other module keeps the plain target.
pub const SM90A_MARKER: &str = "KESTREL_SM90A";

/// The NVRTC target for `source` on a device whose plain target is `target` (see
/// [`SM90A_MARKER`]).
pub fn module_target(source: &str, target: &str) -> String {
    if target == "sm_90" && source.contains(SM90A_MARKER) {
        "sm_90a".to_string()
    } else {
        target.to_string()
    }
}

/// Compiles (or loads from the disk cache) the CUBIN of `module` for `target`.
/// Returns the image and whether NVRTC actually ran.
pub fn compile_module(module: &KernelModule, target: &str) -> Result<(Vec<u8>, bool)> {
    let target = &module_target(module.source, target);
    let (maj, min) = crate::nvrtc::version()?;
    let headers = crate::kernels::HEADERS;
    let mut parts: Vec<&[u8]> = vec![
        target.as_bytes(),
        module.dir.as_bytes(),
        module.file.as_bytes(),
        module.source.as_bytes(),
    ];
    let ver = format!("nvrtc{maj}.{min}");
    parts.push(ver.as_bytes());
    for (name, text) in headers {
        parts.push(name.as_bytes());
        parts.push(text.as_bytes());
    }
    let key = fnv1a(&parts);
    let cache = kernel_cache_dir().map(|d| {
        d.join(format!(
            "{}-{}-{key:016x}.cubin",
            module.dir.replace('/', "."),
            target
        ))
    });
    if let Some(path) = &cache
        && let Ok(bytes) = std::fs::read(path)
        && !bytes.is_empty()
    {
        return Ok((bytes, false));
    }
    let cubin = crate::nvrtc::compile(module.source, &module.path(), headers, target, &[])?;
    if let Some(path) = &cache
        && let Some(dir) = path.parent()
        && std::fs::create_dir_all(dir).is_ok()
    {
        let tmp = path.with_extension(format!("tmp{}", std::process::id()));
        if std::fs::write(&tmp, &cubin).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }
    Ok((cubin, true))
}

impl Gpu {
    /// Opens device `ordinal`: retains its primary context (shared with cuBLAS) and
    /// creates the stream all work is issued on.
    pub fn open(ordinal: i32) -> Result<Gpu> {
        let api = driver::api()?;
        let info = query_device(ordinal)?;
        let mut device: CuDevice = 0;
        let mut ctx: CuContext = ptr::null_mut();
        let mut stream: CuStream = ptr::null_mut();
        // SAFETY: driver API contract; released in Inner::drop.
        unsafe {
            check(api, (api.device_get)(&mut device, ordinal), "cuDeviceGet")?;
            check(
                api,
                (api.ctx_retain)(&mut ctx, device),
                "cuDevicePrimaryCtxRetain",
            )?;
            check(api, (api.ctx_set)(ctx), "cuCtxSetCurrent")?;
            check(
                api,
                (api.stream_create)(&mut stream, driver::STREAM_NON_BLOCKING),
                "cuStreamCreate",
            )?;
        }
        let target = format!(
            "sm_{}{}",
            info.compute_capability.0, info.compute_capability.1
        );
        Ok(Gpu(Rc::new(Inner {
            api: Cell::new(api),
            device,
            ctx,
            stream,
            info,
            target,
            pool: RefCell::new(HashMap::new()),
            mem: Cell::new(MemStats::default()),
            modules: RefCell::new(HashMap::new()),
            functions: RefCell::new(HashMap::default()),
            fn_fast: std::array::from_fn(|_| Cell::new(((0, 0, 0, 0, 0), ptr::null_mut()))),
            profiling: Cell::new(false),
            counters: Cell::new(Counters::default()),
            launches: Cell::new(0),
            profiler: RefCell::new(Profiler {
                enabled: false,
                free_events: Vec::new(),
                pending: Vec::new(),
                totals: BTreeMap::new(),
            }),
            blas: OnceCell::new(),
            capturing: Cell::new(false),
            compile_ms: Cell::new(0.0),
        })))
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.0.info
    }
    /// Compile target such as `sm_90`.
    pub fn target(&self) -> &str {
        &self.0.target
    }
    #[inline(always)]
    pub(crate) fn api(&self) -> &'static DriverApi {
        self.0.api.get()
    }
    /// Replaces the driver function table, returning the previous one. For the
    /// overhead benchmark only: it times host work against a stub launch.
    pub(crate) fn swap_api(&self, api: &'static DriverApi) -> &'static DriverApi {
        self.0.api.replace(api)
    }
    pub fn stream_raw(&self) -> CuStream {
        self.0.stream
    }
    /// Makes this runtime's context current on the calling thread.
    pub fn make_current(&self) -> Result<()> {
        // SAFETY: the context is retained for the lifetime of Inner.
        check(
            self.api(),
            unsafe { (self.api().ctx_set)(self.0.ctx) },
            "cuCtxSetCurrent",
        )
    }

    fn bump(&self, f: impl FnOnce(&mut Counters)) {
        let mut c = self.0.counters.get();
        f(&mut c);
        self.0.counters.set(c);
    }
    pub(crate) fn count_gemm(&self) {
        self.bump(|c| c.gemms += 1);
    }
    pub fn counters(&self) -> Counters {
        let mut c = self.0.counters.get();
        c.launches = self.0.launches.get();
        c
    }
    pub fn mem_stats(&self) -> MemStats {
        self.0.mem.get()
    }
    pub fn reset_peak(&self) {
        let mut m = self.0.mem.get();
        m.peak_allocated = m.allocated;
        m.peak_reserved = m.reserved;
        self.0.mem.set(m);
    }
    /// Device memory `(free, total)` as the driver reports it.
    pub fn device_mem_info(&self) -> Result<(usize, usize)> {
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: writes two integers.
        check(
            self.api(),
            unsafe { (self.api().mem_info)(&mut free, &mut total) },
            "cuMemGetInfo",
        )?;
        Ok((free, total))
    }
    /// Milliseconds spent compiling kernels with NVRTC in this process.
    pub fn compile_ms(&self) -> f64 {
        self.0.compile_ms.get()
    }

    // ----- memory -------------------------------------------------------------------

    fn alloc_raw(&self, bytes: usize) -> Result<(DevicePtr, usize)> {
        let size = round_alloc(bytes);
        let hit = self.0.pool.borrow_mut().get_mut(&size).and_then(Vec::pop);
        let ptr = match hit {
            Some(p) => {
                self.bump(|c| c.pool_hits += 1);
                p
            }
            None => {
                let mut p: DevicePtr = 0;
                // SAFETY: allocates `size` bytes of device memory.
                let r = unsafe { (self.api().mem_alloc)(&mut p, size) };
                if r != 0 {
                    // Out of memory: give the pool back to the driver once and retry.
                    self.release_pool();
                    // SAFETY: as above.
                    check(
                        self.api(),
                        unsafe { (self.api().mem_alloc)(&mut p, size) },
                        "cuMemAlloc",
                    )
                    .map_err(|e| match e {
                        CudaError::Runtime { code, message } => CudaError::Runtime {
                            code,
                            message: format!("{message} ({size} bytes; {:?})", self.mem_stats()),
                        },
                        other => other,
                    })?;
                }
                self.bump(|c| c.device_allocs += 1);
                let mut m = self.0.mem.get();
                m.reserved += size;
                m.peak_reserved = m.peak_reserved.max(m.reserved);
                self.0.mem.set(m);
                p
            }
        };
        let mut m = self.0.mem.get();
        m.allocated += size;
        m.peak_allocated = m.peak_allocated.max(m.allocated);
        self.0.mem.set(m);
        Ok((ptr, size))
    }

    fn free_raw(&self, ptr: DevicePtr, size: usize) {
        self.0.pool.borrow_mut().entry(size).or_default().push(ptr);
        let mut m = self.0.mem.get();
        m.allocated -= size;
        self.0.mem.set(m);
    }

    /// Returns every pooled (unused) block to the driver.
    pub fn release_pool(&self) {
        let _ = self.sync();
        let mut freed = 0;
        for (size, ptrs) in self.0.pool.borrow_mut().drain() {
            for p in ptrs {
                // SAFETY: the block is unused (it is in the pool) and the stream is idle.
                unsafe { (self.api().mem_free)(p) };
                freed += size;
            }
        }
        let mut m = self.0.mem.get();
        m.reserved -= freed;
        self.0.mem.set(m);
    }

    /// An uninitialised tensor.
    pub fn empty(&self, shape: &[usize], dtype: DType) -> Result<Tensor> {
        let numel: usize = shape.iter().product();
        let (ptr, size) = self.alloc_raw(numel * dtype.size())?;
        Ok(Tensor {
            buf: Rc::new(DevBuf {
                ptr,
                size,
                gpu: self.clone(),
            }),
            offset: 0,
            shape: shape.to_vec(),
            numel,
            dtype,
        })
    }

    pub fn zeros(&self, shape: &[usize], dtype: DType) -> Result<Tensor> {
        let t = self.empty(shape, dtype)?;
        self.zero(&t)?;
        Ok(t)
    }

    /// Sets every byte of `t` to zero (stream-ordered).
    pub fn zero(&self, t: &Tensor) -> Result<()> {
        self.bump(|c| c.memsets += 1);
        let bytes = t.bytes();
        // SAFETY: the range lies inside t's allocation.
        let r = unsafe {
            if bytes.is_multiple_of(4) && t.ptr().is_multiple_of(4) {
                (self.api().memset_d32_async)(t.ptr(), 0, bytes / 4, self.0.stream)
            } else {
                (self.api().memset_d8_async)(t.ptr(), 0, bytes, self.0.stream)
            }
        };
        check(self.api(), r, "cuMemsetAsync")
    }

    /// Fills an F32 tensor with `value`.
    pub fn fill_f32(&self, t: &Tensor, value: f32) -> Result<()> {
        assert_eq!(t.dtype, DType::F32);
        self.bump(|c| c.memsets += 1);
        // SAFETY: the range lies inside t's allocation.
        let r = unsafe {
            (self.api().memset_d32_async)(t.ptr(), value.to_bits(), t.numel(), self.0.stream)
        };
        check(self.api(), r, "cuMemsetD32Async")
    }

    fn upload_bytes(&self, t: &Tensor, bytes: &[u8]) -> Result<()> {
        assert_eq!(bytes.len(), t.bytes());
        self.bump(|c| c.h2d += 1);
        // SAFETY: host and device ranges have the same size; pageable host memory is
        // staged before the call returns, so the slice may be dropped afterwards.
        let r = unsafe {
            (self.api().htod_async)(t.ptr(), bytes.as_ptr().cast(), bytes.len(), self.0.stream)
        };
        check(self.api(), r, "cuMemcpyHtoDAsync")
    }

    pub fn upload_f32(&self, data: &[f32], shape: &[usize]) -> Result<Tensor> {
        let t = self.empty(shape, DType::F32)?;
        assert_eq!(
            t.numel(),
            data.len(),
            "shape {shape:?} vs {} values",
            data.len()
        );
        // SAFETY: f32 has no padding; viewing it as bytes is sound.
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
        self.upload_bytes(&t, bytes)?;
        Ok(t)
    }

    pub fn upload_i32(&self, data: &[i32], shape: &[usize]) -> Result<Tensor> {
        let t = self.empty(shape, DType::I32)?;
        assert_eq!(
            t.numel(),
            data.len(),
            "shape {shape:?} vs {} values",
            data.len()
        );
        // SAFETY: i32 has no padding.
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
        self.upload_bytes(&t, bytes)?;
        Ok(t)
    }

    /// Uploads FP32 values as BF16 (rounded to nearest even).
    pub fn upload_bf16(&self, data: &[f32], shape: &[usize]) -> Result<Tensor> {
        let t = self.empty(shape, DType::BF16)?;
        assert_eq!(t.numel(), data.len());
        let bits: Vec<u16> = data.iter().map(|&v| bf16_from_f32(v)).collect();
        // SAFETY: u16 has no padding.
        let bytes =
            unsafe { std::slice::from_raw_parts(bits.as_ptr().cast::<u8>(), bits.len() * 2) };
        self.upload_bytes(&t, bytes)?;
        Ok(t)
    }

    /// Uploads `data` as `dtype` (F32 or BF16).
    pub fn upload(&self, data: &[f32], shape: &[usize], dtype: DType) -> Result<Tensor> {
        match dtype {
            DType::F32 => self.upload_f32(data, shape),
            DType::BF16 => self.upload_bf16(data, shape),
            DType::I32 => panic!("upload: use upload_i32 for integer data"),
        }
    }

    /// Writes host FP32 values into an existing F32 tensor.
    pub fn write_f32(&self, t: &Tensor, data: &[f32]) -> Result<()> {
        assert_eq!(t.dtype, DType::F32);
        // SAFETY: f32 has no padding.
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
        self.upload_bytes(t, bytes)
    }

    /// Writes host i32 values into an existing I32 tensor.
    pub fn write_i32(&self, t: &Tensor, data: &[i32]) -> Result<()> {
        assert_eq!(t.dtype, DType::I32);
        // SAFETY: i32 has no padding.
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
        self.upload_bytes(t, bytes)
    }

    fn download_bytes(&self, t: &Tensor) -> Result<Vec<u8>> {
        let mut out = vec![0u8; t.bytes()];
        self.bump(|c| {
            c.d2h += 1;
            c.syncs += 1;
        });
        // SAFETY: same-size ranges; the stream is synchronised before reading `out`.
        unsafe {
            check(
                self.api(),
                (self.api().dtoh_async)(out.as_mut_ptr().cast(), t.ptr(), out.len(), self.0.stream),
                "cuMemcpyDtoHAsync",
            )?;
            check(
                self.api(),
                (self.api().stream_sync)(self.0.stream),
                "cuStreamSynchronize",
            )?;
        }
        Ok(out)
    }

    /// Copies a tensor to the host as FP32 (BF16 widened exactly). Synchronises.
    pub fn to_vec_f32(&self, t: &Tensor) -> Result<Vec<f32>> {
        let bytes = self.download_bytes(t)?;
        Ok(match t.dtype {
            DType::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            DType::BF16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32_from_bf16(u16::from_le_bytes(*c)))
                .collect(),
            DType::I32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c) as f32)
                .collect(),
        })
    }

    pub fn to_vec_i32(&self, t: &Tensor) -> Result<Vec<i32>> {
        assert_eq!(t.dtype, DType::I32);
        let bytes = self.download_bytes(t)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect())
    }

    /// Stream-ordered device-to-device copy of equal-sized tensors.
    pub fn copy(&self, dst: &Tensor, src: &Tensor) -> Result<()> {
        assert_eq!(dst.bytes(), src.bytes(), "copy size mismatch");
        self.bump(|c| c.d2d += 1);
        // SAFETY: both ranges are inside their allocations.
        let r =
            unsafe { (self.api().dtod_async)(dst.ptr(), src.ptr(), src.bytes(), self.0.stream) };
        check(self.api(), r, "cuMemcpyDtoDAsync")
    }

    /// Waits for all work issued so far.
    pub fn sync(&self) -> Result<()> {
        if self.0.capturing.get() {
            return Err(CudaError::Runtime {
                code: -2,
                message: "sync during CUDA graph capture".into(),
            });
        }
        self.bump(|c| c.syncs += 1);
        // SAFETY: plain stream wait.
        check(
            self.api(),
            unsafe { (self.api().stream_sync)(self.0.stream) },
            "cuStreamSynchronize",
        )
    }

    // ----- kernels --------------------------------------------------------------------

    fn load_module(&self, module: &KernelModule) -> Result<CuModule> {
        let key = module.path();
        if let Some(m) = self.0.modules.borrow().get(&key) {
            return Ok(*m);
        }
        let started = Instant::now();
        let force_nvrtc = std::env::var("KESTREL_KERNEL_BACKEND").is_ok_and(|v| v == "nvrtc");
        let image = match crate::kernels::fatbin(module.dir, module.file) {
            Some(fatbin) if !force_nvrtc => fatbin.to_vec(),
            _ => {
                let (cubin, compiled) = compile_module(module, &self.0.target)?;
                if compiled {
                    self.bump(|c| c.compiles += 1);
                }
                cubin
            }
        };
        self.0
            .compile_ms
            .set(self.0.compile_ms.get() + started.elapsed().as_secs_f64() * 1e3);
        let mut m: CuModule = ptr::null_mut();
        // SAFETY: the image is a CUBIN/fatbin built for this device.
        check(
            self.api(),
            unsafe { (self.api().module_load)(&mut m, image.as_ptr().cast()) },
            &format!("cuModuleLoadData({key})"),
        )?;
        self.0.modules.borrow_mut().insert(key, m);
        Ok(m)
    }

    /// Looks up kernel `name` in `module`, compiling and loading the module on first use.
    /// The hit path is a direct-mapped slot compare and is inlined into op wrappers;
    /// misses and loading live in [`Gpu::function_slow`].
    #[inline(always)]
    pub fn function(&self, module: &KernelModule, name: &'static str) -> Result<Func> {
        let key = fn_key(module, name);
        let (k, f) = self.0.fn_fast[fn_slot(&key)].get();
        if k == key && !f.is_null() {
            return Ok(Func { raw: f, name });
        }
        self.function_slow(module, name, key)
    }

    #[cold]
    #[inline(never)]
    fn function_slow(&self, module: &KernelModule, name: &'static str, key: FnKey) -> Result<Func> {
        let slot = &self.0.fn_fast[fn_slot(&key)];
        if let Some(f) = self.0.functions.borrow().get(&key).copied() {
            slot.set((key, f));
            return Ok(Func { raw: f, name });
        }
        let m = self.load_module(module)?;
        let cname = CString::new(name).expect("kernel name has no NUL");
        let mut f: CuFunction = ptr::null_mut();
        // SAFETY: valid module and C string.
        check(
            self.api(),
            unsafe { (self.api().module_fn)(&mut f, m, cname.as_ptr()) },
            &format!("cuModuleGetFunction({}::{name})", module.path()),
        )?;
        self.0.functions.borrow_mut().insert(key, f);
        slot.set((key, f));
        Ok(Func { raw: f, name })
    }

    /// Allows `func` to use more than 48 KiB of dynamic shared memory.
    pub fn set_max_dynamic_smem(&self, func: &Func, bytes: u32) -> Result<()> {
        // SAFETY: valid function handle.
        check(
            self.api(),
            unsafe {
                (self.api().func_set_attr)(
                    func.raw,
                    driver::FUNC_ATTR_MAX_DYNAMIC_SHARED,
                    bytes as c_int,
                )
            },
            "cuFuncSetAttribute",
        )
    }

    /// Launches `func` on the runtime's stream.
    #[inline(always)]
    pub fn launch(
        &self,
        func: &Func,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem: u32,
        args: &Args,
    ) -> Result<()> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        // The driver reads each parameter through its pointer and only for the
        // kernel's own parameter count; it does not write them.
        let mut params: [*mut c_void; MAX_ARGS] = [ptr::null_mut(); MAX_ARGS];
        for (p, v) in params.iter_mut().zip(args.vals.iter()).take(args.len) {
            *p = (v as *const u64).cast_mut().cast();
        }
        let prof = self.profile_begin();
        self.0.launches.set(self.0.launches.get() + 1);
        // SAFETY: each parameter slot holds a value of at most 8 bytes, little-endian, as
        // the kernel signature expects (checked by the op wrappers and their tests).
        let r = unsafe {
            (self.api().launch)(
                func.raw,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                smem as c_uint,
                self.0.stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        if r != 0 {
            return self.launch_error(r, func.name);
        }
        self.profile_end(prof, func.name);
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn launch_error(&self, r: driver::CuResult, name: &'static str) -> Result<()> {
        check(self.api(), r, &format!("cuLaunchKernel({name})"))
    }

    /// The cuBLAS handle bound to this runtime's stream (created on first use).
    pub fn blas(&self) -> Result<&Blas> {
        if let Some(b) = self.0.blas.get() {
            return Ok(b);
        }
        let b = Blas::new(self)?;
        let _ = self.0.blas.set(b);
        Ok(self.0.blas.get().expect("just set"))
    }

    // ----- events, profiling, graphs --------------------------------------------------

    pub fn event(&self) -> Result<Event> {
        let mut e: CuEvent = ptr::null_mut();
        // SAFETY: creates an event, destroyed in Event::drop.
        check(
            self.api(),
            unsafe { (self.api().event_create)(&mut e, driver::EVENT_DEFAULT) },
            "cuEventCreate",
        )?;
        Ok(Event {
            raw: e,
            gpu: self.clone(),
        })
    }

    fn take_event(&self, prof: &mut Profiler) -> Result<CuEvent> {
        if let Some(e) = prof.free_events.pop() {
            return Ok(e);
        }
        let mut e: CuEvent = ptr::null_mut();
        // SAFETY: creates an event owned by the profiler.
        check(
            self.api(),
            unsafe { (self.api().event_create)(&mut e, driver::EVENT_DEFAULT) },
            "cuEventCreate",
        )?;
        Ok(e)
    }

    /// Records a start event when profiling is on.
    #[inline(always)]
    pub(crate) fn profile_begin(&self) -> Option<CuEvent> {
        if !self.0.profiling.get() {
            return None;
        }
        self.profile_record_start()
    }

    #[cold]
    #[inline(never)]
    fn profile_record_start(&self) -> Option<CuEvent> {
        let mut prof = self.0.profiler.borrow_mut();
        let e = self.take_event(&mut prof).ok()?;
        // SAFETY: valid event and stream.
        unsafe { (self.api().event_record)(e, self.0.stream) };
        Some(e)
    }

    #[inline(always)]
    pub(crate) fn profile_end(&self, start: Option<CuEvent>, label: &'static str) {
        if let Some(start) = start {
            self.profile_record_end(start, label);
        }
    }

    #[cold]
    #[inline(never)]
    fn profile_record_end(&self, start: CuEvent, label: &'static str) {
        let mut prof = self.0.profiler.borrow_mut();
        let Ok(end) = self.take_event(&mut prof) else {
            return;
        };
        // SAFETY: valid event and stream.
        unsafe { (self.api().event_record)(end, self.0.stream) };
        prof.pending.push((label, start, end));
    }

    /// Turns per-launch timing on or off. With it on, every kernel and GEMM is bracketed
    /// by CUDA events; [`Gpu::profile_collect`] sums them by kernel name.
    pub fn set_profiling(&self, on: bool) {
        self.0.profiler.borrow_mut().enabled = on;
        self.0.profiling.set(on && !self.0.capturing.get());
    }

    /// Waits for the stream and adds the pending launch timings to the totals.
    pub fn profile_collect(&self) -> Result<()> {
        self.sync()?;
        let mut prof = self.0.profiler.borrow_mut();
        let pending = std::mem::take(&mut prof.pending);
        for (label, a, b) in pending {
            let mut ms = 0.0f32;
            // SAFETY: both events were recorded and the stream is idle.
            unsafe { (self.api().event_elapsed)(&mut ms, a, b) };
            let entry = prof.totals.entry(label).or_insert((0, 0.0));
            entry.0 += 1;
            entry.1 += ms as f64;
            prof.free_events.push(a);
            prof.free_events.push(b);
        }
        Ok(())
    }

    /// Totals per kernel name: `(name, launches, milliseconds)`, then clears them.
    pub fn profile_take(&self) -> Vec<(&'static str, u64, f64)> {
        let mut prof = self.0.profiler.borrow_mut();
        let out = prof
            .totals
            .iter()
            .map(|(k, (n, ms))| (*k, *n, *ms))
            .collect();
        prof.totals.clear();
        out
    }

    /// Starts capturing the stream into a CUDA graph. No host sync is allowed until
    /// [`Gpu::end_capture`].
    pub fn begin_capture(&self) -> Result<()> {
        // SAFETY: valid stream.
        check(
            self.api(),
            unsafe { (self.api().capture_begin)(self.0.stream, driver::CAPTURE_MODE_THREAD_LOCAL) },
            "cuStreamBeginCapture",
        )?;
        self.0.capturing.set(true);
        self.0.profiling.set(false);
        Ok(())
    }

    pub fn end_capture(&self) -> Result<Graph> {
        let mut g: driver::CuGraph = ptr::null_mut();
        self.0.capturing.set(false);
        self.0.profiling.set(self.0.profiler.borrow().enabled);
        // SAFETY: ends the capture begun on this stream.
        check(
            self.api(),
            unsafe { (self.api().capture_end)(self.0.stream, &mut g) },
            "cuStreamEndCapture",
        )?;
        let mut exec: driver::CuGraphExec = ptr::null_mut();
        // SAFETY: instantiates the captured graph.
        let r = unsafe { (self.api().graph_instantiate)(&mut exec, g, 0) };
        // SAFETY: the graph is no longer needed once instantiated (or on failure).
        unsafe { (self.api().graph_destroy)(g) };
        check(self.api(), r, "cuGraphInstantiate")?;
        Ok(Graph {
            exec,
            gpu: self.clone(),
        })
    }

    pub fn is_capturing(&self) -> bool {
        self.0.capturing.get()
    }
}

/// An instantiated CUDA graph.
pub struct Graph {
    exec: driver::CuGraphExec,
    gpu: Gpu,
}

impl Graph {
    pub fn launch(&self) -> Result<()> {
        self.gpu.bump(|c| c.graph_launches += 1);
        // SAFETY: valid executable graph and stream.
        check(
            self.gpu.api(),
            unsafe { (self.gpu.api().graph_launch)(self.exec, self.gpu.0.stream) },
            "cuGraphLaunch",
        )
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        // SAFETY: destroys the graph created in end_capture.
        unsafe { (self.gpu.api().graph_exec_destroy)(self.exec) };
    }
}

/// A CUDA event on the runtime's stream.
pub struct Event {
    raw: CuEvent,
    gpu: Gpu,
}

impl Event {
    pub fn record(&self) -> Result<()> {
        // SAFETY: valid event and stream.
        check(
            self.gpu.api(),
            unsafe { (self.gpu.api().event_record)(self.raw, self.gpu.0.stream) },
            "cuEventRecord",
        )
    }
    pub fn synchronize(&self) -> Result<()> {
        self.gpu.bump(|c| c.syncs += 1);
        // SAFETY: valid event.
        check(
            self.gpu.api(),
            unsafe { (self.gpu.api().event_sync)(self.raw) },
            "cuEventSynchronize",
        )
    }
    /// Milliseconds from `start` to this event (both recorded and complete).
    pub fn elapsed_since(&self, start: &Event) -> Result<f32> {
        let mut ms = 0.0f32;
        // SAFETY: both events recorded on the same context.
        check(
            self.gpu.api(),
            unsafe { (self.gpu.api().event_elapsed)(&mut ms, start.raw, self.raw) },
            "cuEventElapsedTime",
        )?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: destroys the event created in Gpu::event.
        unsafe { (self.gpu.api().event_destroy)(self.raw) };
    }
}

struct DevBuf {
    ptr: DevicePtr,
    size: usize,
    gpu: Gpu,
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        self.gpu.free_raw(self.ptr, self.size);
    }
}

/// A dense row-major device tensor. Cloning shares the storage.
#[derive(Clone)]
pub struct Tensor {
    buf: Rc<DevBuf>,
    offset: usize,
    shape: Vec<usize>,
    /// Product of `shape`, kept so op wrappers' shape checks cost a load each.
    numel: usize,
    dtype: DType,
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Tensor({:?}, {}, 0x{:x})",
            self.shape,
            self.dtype,
            self.ptr()
        )
    }
}

impl Tensor {
    #[inline(always)]
    pub fn ptr(&self) -> DevicePtr {
        self.buf.ptr + self.offset as u64
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn dtype(&self) -> DType {
        self.dtype
    }
    #[inline(always)]
    pub fn numel(&self) -> usize {
        self.numel
    }
    pub fn bytes(&self) -> usize {
        self.numel() * self.dtype.size()
    }
    pub fn gpu(&self) -> &Gpu {
        &self.buf.gpu
    }
    /// Size of dimension `i`; negative counts from the end.
    pub fn dim(&self, i: isize) -> usize {
        let n = self.shape.len() as isize;
        self.shape[if i < 0 { n + i } else { i } as usize]
    }
    /// Product of all but the last dimension.
    pub fn rows(&self) -> usize {
        self.numel() / self.shape.last().copied().unwrap_or(1).max(1)
    }
    /// Same storage, new shape with the same number of elements.
    pub fn view(&self, shape: &[usize]) -> Tensor {
        assert_eq!(
            shape.iter().product::<usize>(),
            self.numel(),
            "view {:?} -> {shape:?}",
            self.shape
        );
        Tensor {
            buf: self.buf.clone(),
            offset: self.offset,
            shape: shape.to_vec(),
            numel: self.numel,
            dtype: self.dtype,
        }
    }
    /// Rows `start..start+len` of the first dimension.
    pub fn narrow0(&self, start: usize, len: usize) -> Tensor {
        assert!(start + len <= self.shape[0]);
        let row = self.numel() / self.shape[0].max(1);
        let mut shape = self.shape.clone();
        shape[0] = len;
        Tensor {
            buf: self.buf.clone(),
            offset: self.offset + start * row * self.dtype.size(),
            numel: row * len,
            shape,
            dtype: self.dtype,
        }
    }
    /// Whether two tensors share storage.
    pub fn same_storage(&self, other: &Tensor) -> bool {
        Rc::ptr_eq(&self.buf, &other.buf)
    }
}

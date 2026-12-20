//! `dlopen` helpers shared by the driver, NVRTC and cuBLAS bindings.
//!
//! Every GPU library is opened at run time, so the crate builds and links on machines
//! without CUDA, and the binary built on a GPU node needs neither nvcc nor a host C++
//! compiler.

use std::ffi::{CStr, CString, c_char, c_int, c_void};

use crate::CudaError;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

pub(crate) fn load_error(what: &str) -> CudaError {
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

/// A shared library opened with `dlopen`; never closed (process lifetime).
pub(crate) struct Library(*mut c_void);

impl Library {
    /// Opens the first of `names` that loads.
    pub(crate) fn open(names: &[String]) -> Result<Self, CudaError> {
        let mut last = None;
        for name in names {
            let c = CString::new(name.as_str()).expect("library name has no NUL");
            // SAFETY: c is a valid C string.
            let handle = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if !handle.is_null() {
                return Ok(Library(handle));
            }
            last = Some(load_error(&format!("dlopen({name})")));
        }
        Err(last.unwrap_or_else(|| load_error("dlopen")))
    }

    /// Library names to try: `env_var` (a path or soname) first, then `defaults`.
    pub(crate) fn candidates(env_var: &str, defaults: &[&str]) -> Vec<String> {
        let mut names: Vec<String> = std::env::var(env_var).into_iter().collect();
        names.extend(defaults.iter().map(|s| s.to_string()));
        names
    }

    /// Resolves the first of `names` as a function pointer of type `T`.
    ///
    /// # Safety
    /// `T` must be the `extern "C" fn` type of the symbol.
    pub(crate) unsafe fn sym<T: Copy>(&self, names: &[&str]) -> Result<T, CudaError> {
        assert_eq!(size_of::<T>(), size_of::<*mut c_void>());
        for name in names {
            let c = CString::new(*name).expect("symbol has no NUL");
            // SAFETY: valid handle and C string.
            let p = unsafe { dlsym(self.0, c.as_ptr()) };
            if !p.is_null() {
                // SAFETY: the caller guarantees T is the symbol's function pointer type.
                return Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) });
            }
        }
        Err(load_error(&format!("dlsym({})", names.join(" | "))))
    }
}

// SAFETY: the handle is only used to look up symbols, which the loader allows from any
// thread.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

/// Declares a struct of C function pointers and a `load` constructor that resolves each
/// from a [`Library`]. Each entry lists one or more symbol names, tried in order.
macro_rules! dyn_api {
    ($vis:vis struct $name:ident { $($field:ident = [$($sym:literal),+] : fn($($arg:ty),*) -> $ret:ty;)* }) => {
        #[allow(non_snake_case, dead_code)]
        #[derive(Clone, Copy)]
        $vis struct $name {
            $(pub(crate) $field: unsafe extern "C" fn($($arg),*) -> $ret,)*
        }
        impl $name {
            pub(crate) fn load(lib: &$crate::dl::Library) -> ::std::result::Result<Self, $crate::CudaError> {
                // SAFETY: each type matches the CUDA header declaration of the symbol.
                Ok(Self { $($field: unsafe { lib.sym(&[$($sym),+])? },)* })
            }
        }
    };
}
pub(crate) use dyn_api;

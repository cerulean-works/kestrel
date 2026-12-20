//! Compiles `kernels/*.cu` with nvcc and links them, with the static CUDA runtime, into
//! this crate when the `cuda` feature is on. Without the feature it does nothing, so the
//! workspace builds, lints and tests on machines without a GPU or CUDA Toolkit.
//!
//! With the feature, a missing nvcc or CUDA runtime is a build error, never a silent
//! CPU-only fallback.
//!
//! Inputs (all optional):
//! - `CUDA_HOME` / `CUDA_PATH`: toolkit root holding `bin/nvcc`, `include/` and `lib64/` or
//!   `lib/` (the pip wheel `cuda-toolkit[nvcc,cudart]` installs one at
//!   `site-packages/nvidia/cu13`; `python -m kestrel.toolchain cuda-home` prints it).
//! - `NVCC`: nvcc executable, overriding the one under `CUDA_HOME` or on `PATH`.
//! - `NVCC_CCBIN`: host C++ compiler passed to nvcc as `-ccbin`.
//! - `KESTREL_CUDA_ARCH`: semicolon-separated SM numbers to compile for; default `90` (H200).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const DEFAULT_ARCH: &str = "90";

fn main() {
    for var in [
        "CUDA_HOME",
        "CUDA_PATH",
        "NVCC",
        "NVCC_CCBIN",
        "KESTREL_CUDA_ARCH",
        "PATH",
    ] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernels");

    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        println!("cargo:rustc-env=KESTREL_CUDA_ARCH=");
        println!("cargo:rustc-env=KESTREL_NVCC_VERSION=");
        println!("cargo:rustc-env=KESTREL_CUDA_HOME=");
        return;
    }

    if let Err(message) = build_kernels() {
        // A panic is how a build script fails with a readable message.
        panic!("\n\nkestrel-cuda: the `cuda` feature was requested, but {message}\n\n");
    }
}

fn build_kernels() -> Result<(), String> {
    let out_dir = PathBuf::from(env::var("OUT_DIR").map_err(|e| e.to_string())?);
    let cuda_home = env::var_os("CUDA_HOME")
        .or_else(|| env::var_os("CUDA_PATH"))
        .map(PathBuf::from);

    let nvcc = find_nvcc(cuda_home.as_deref()).ok_or_else(|| {
        "nvcc was not found. Install a CUDA Toolkit (or `uv sync --group cuda-build`) and set \
         CUDA_HOME to its root, or set NVCC to the nvcc executable."
            .to_string()
    })?;
    // nvcc sits in <root>/bin: the root also holds the headers and the runtime library.
    let root = cuda_home
        .clone()
        .or_else(|| nvcc.parent().and_then(Path::parent).map(Path::to_path_buf))
        .ok_or("could not derive the CUDA root from the nvcc path")?;

    let version = run_capture(Command::new(&nvcc).arg("--version"))
        .map_err(|e| format!("`{} --version` failed: {e}", nvcc.display()))?;
    let version_line = version
        .lines()
        .rev()
        .find(|l| l.contains("release"))
        .unwrap_or("")
        .trim()
        .to_string();

    let lib_dir = ["lib64", "lib"]
        .iter()
        .map(|d| root.join(d))
        .find(|d| d.join("libcudart_static.a").is_file())
        .ok_or_else(|| {
            format!(
                "libcudart_static.a was not found under {}/lib64 or {}/lib. Install the CUDA \
                 runtime (cuda-toolkit[cudart]) or point CUDA_HOME at a full toolkit.",
                root.display(),
                root.display()
            )
        })?;

    let arch = env::var("KESTREL_CUDA_ARCH").unwrap_or_else(|_| DEFAULT_ARCH.to_string());
    let sms: Vec<&str> = arch
        .split(';')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if sms.is_empty()
        || sms
            .iter()
            .any(|s| !s.chars().all(|c| c.is_ascii_alphanumeric()))
    {
        return Err(format!(
            "KESTREL_CUDA_ARCH={arch:?} is not a list of SM numbers such as `90` or `90;100`"
        ));
    }

    let mut kernels: Vec<PathBuf> = fs::read_dir("kernels")
        .map_err(|e| format!("cannot read kernels/: {e}"))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "cu"))
        .collect();
    kernels.sort();

    let mut objects = Vec::new();
    for kernel in &kernels {
        let stem = kernel.file_stem().unwrap().to_string_lossy();
        let object = out_dir.join(format!("{stem}.o"));
        let mut cmd = Command::new(&nvcc);
        cmd.args(["-c", "-O3", "-std=c++17", "-Xcompiler", "-fPIC"]);
        for sm in &sms {
            // SASS for each target plus PTX for the newest, so the driver can JIT forward.
            cmd.arg(format!("-gencode=arch=compute_{sm},code=sm_{sm}"));
        }
        let newest = sms.last().unwrap();
        cmd.arg(format!(
            "-gencode=arch=compute_{newest},code=compute_{newest}"
        ));
        if let Some(ccbin) = env::var_os("NVCC_CCBIN") {
            cmd.arg("-ccbin").arg(ccbin);
        }
        cmd.arg("-o").arg(&object).arg(kernel);
        run(&mut cmd).map_err(|e| format!("nvcc failed on {}: {e}", kernel.display()))?;
        objects.push(object);
    }

    let archive = out_dir.join("libkestrel_kernels.a");
    let _ = fs::remove_file(&archive);
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    run(Command::new(&ar).arg("crs").arg(&archive).args(&objects))
        .map_err(|e| format!("`{ar} crs` failed: {e}"))?;

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=kestrel_kernels");
    // The static runtime keeps the binary free of a libcudart.so dependency; only the
    // driver (libcuda.so.1, loaded by cudart at run time) must come from the machine.
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=cudart_static");
    for lib in ["dl", "rt", "pthread"] {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
    // cudart_static uses the C++ ABI (__cxa_guard_*, __gxx_personality_v0). Name the
    // runtime library itself: images with only `gcc` (such as the Nest runtime) ship
    // libstdc++.so.6 but not the libstdc++.so link that `-lstdc++` needs.
    println!("cargo:rustc-link-lib=dylib:+verbatim=libstdc++.so.6");

    println!("cargo:rustc-env=KESTREL_CUDA_ARCH={}", sms.join(";"));
    println!("cargo:rustc-env=KESTREL_NVCC_VERSION={version_line}");
    println!("cargo:rustc-env=KESTREL_CUDA_HOME={}", root.display());
    Ok(())
}

fn find_nvcc(cuda_home: Option<&Path>) -> Option<PathBuf> {
    if let Some(nvcc) = env::var_os("NVCC") {
        let nvcc = PathBuf::from(nvcc);
        return nvcc.is_file().then_some(nvcc);
    }
    if let Some(home) = cuda_home {
        let nvcc = home.join("bin").join("nvcc");
        return nvcc.is_file().then_some(nvcc);
    }
    env::split_paths(&env::var_os("PATH")?)
        .map(|dir| dir.join("nvcc"))
        .find(|p| p.is_file())
}

fn run(cmd: &mut Command) -> Result<(), String> {
    eprintln!("running: {cmd:?}");
    let status = cmd.status().map_err(|e| e.to_string())?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("exit status {status}"))
    }
}

fn run_capture(cmd: &mut Command) -> Result<String, String> {
    let output = cmd.output().map_err(|e| e.to_string())?;
    if output.status.success() {
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    } else {
        Err(format!(
            "exit status {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        ))
    }
}

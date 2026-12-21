//! Finds every kernel under `kernels/` and generates `$OUT_DIR/kernels.rs`, so adding a
//! kernel directory never means editing a shared list:
//!
//! - **Op directories** `kernels/{family}/{op}/` with a `mod.rs` become the Rust module
//!   `kestrel_cuda::ops::{family}::{op}`. Each sees its directory as `super::DIR`. When the
//!   `mod.rs` declares `pub const ENTRY`, the op is listed in `kernels::OPS` (checks,
//!   benchmarks, `kestrel op ...`). Families and ops are directory names, so two ops may
//!   each have a `kernel.cu` without clashing.
//! - **Headers**: every `*.cuh` under `kernels/`, as `kernels::HEADERS` (`(path relative to
//!   kernels/, contents)`), handed to NVRTC so `#include "common/kestrel.cuh"` resolves the
//!   same way for NVRTC and nvcc (`-I kernels`).
//! - With the `cuda` feature (needs nvcc and a host C++ compiler, which the H200 image
//!   lacks): every device `*.cu` in an op directory is compiled ahead of time to a fatbin
//!   (`kernels::fatbin`), preferred over NVRTC at run time; `*_host.cu` files (C ABI host
//!   wrappers, such as the smoke test) are compiled and linked with the static CUDA runtime.
//!   Without the feature, kernels are compiled at run time by NVRTC.
//!
//! Inputs (all optional): `CUDA_HOME`/`CUDA_PATH`, `NVCC`, `NVCC_CCBIN`, `KESTREL_CUDA_ARCH`
//! (semicolon-separated SM numbers, default `90`).

use std::env;
use std::fmt::Write as _;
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

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("kernels");
    let tree = scan(&root).unwrap_or_else(|e| panic!("\n\nkestrel-cuda: {e}\n\n"));

    let cuda = env::var_os("CARGO_FEATURE_CUDA").is_some();
    let fatbins = if cuda {
        match build_with_nvcc(&root, &tree, &out_dir) {
            Ok(f) => f,
            Err(message) => {
                panic!("\n\nkestrel-cuda: the `cuda` feature was requested, but {message}\n\n")
            }
        }
    } else {
        println!("cargo:rustc-env=KESTREL_CUDA_ARCH=");
        println!("cargo:rustc-env=KESTREL_NVCC_VERSION=");
        println!("cargo:rustc-env=KESTREL_CUDA_HOME=");
        Vec::new()
    };

    let code = generate(&tree, &fatbins);
    fs::write(out_dir.join("kernels.rs"), code).unwrap();
}

struct Op {
    family: String,
    op: String,
    dir: PathBuf,
    has_entry: bool,
    device_sources: Vec<PathBuf>,
}

struct Tree {
    ops: Vec<Op>,
    headers: Vec<(String, PathBuf)>,
    host_sources: Vec<PathBuf>,
}

fn is_ident(s: &str) -> bool {
    let mut chars = s.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_lowercase() || c == '_')
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        && !matches!(
            s,
            "mod"
                | "type"
                | "fn"
                | "self"
                | "super"
                | "crate"
                | "impl"
                | "use"
                | "ref"
                | "move"
                | "loop"
                | "match"
                | "struct"
                | "enum"
                | "trait"
                | "where"
                | "const"
                | "static"
                | "async"
                | "await"
                | "dyn"
                | "box"
                | "macro"
        )
}

fn sorted_entries(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut v: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("cannot read {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    v.sort();
    Ok(v)
}

fn walk(dir: &Path, files: &mut Vec<PathBuf>) -> Result<(), String> {
    println!("cargo:rerun-if-changed={}", dir.display());
    for p in sorted_entries(dir)? {
        if p.is_dir() {
            walk(&p, files)?;
        } else {
            println!("cargo:rerun-if-changed={}", p.display());
            files.push(p);
        }
    }
    Ok(())
}

fn scan(root: &Path) -> Result<Tree, String> {
    let mut files = Vec::new();
    walk(root, &mut files)?;
    let rel = |p: &Path| {
        p.strip_prefix(root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/")
    };

    let headers = files
        .iter()
        .filter(|p| p.extension().is_some_and(|x| x == "cuh"))
        .map(|p| (rel(p), p.clone()))
        .collect();
    let host_sources = files
        .iter()
        .filter(|p| p.to_string_lossy().ends_with("_host.cu"))
        .cloned()
        .collect();

    let mut ops = Vec::new();
    for family_dir in sorted_entries(root)? {
        if !family_dir.is_dir() {
            continue;
        }
        for op_dir in sorted_entries(&family_dir)? {
            let mod_rs = op_dir.join("mod.rs");
            if !op_dir.is_dir() || !mod_rs.is_file() {
                continue;
            }
            let family = family_dir
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned();
            let op = op_dir.file_name().unwrap().to_string_lossy().into_owned();
            for name in [&family, &op] {
                if !is_ident(name) {
                    return Err(format!(
                        "kernels/{family}/{op}: directory names must be lowercase Rust identifiers (got {name:?})"
                    ));
                }
            }
            let text = fs::read_to_string(&mod_rs).map_err(|e| e.to_string())?;
            let device_sources = sorted_entries(&op_dir)?
                .into_iter()
                .filter(|p| {
                    p.extension().is_some_and(|x| x == "cu")
                        && !p.to_string_lossy().ends_with("_host.cu")
                })
                .collect();
            ops.push(Op {
                family,
                op,
                dir: op_dir,
                has_entry: text.contains("pub const ENTRY"),
                device_sources,
            });
        }
    }
    Ok(Tree {
        ops,
        headers,
        host_sources,
    })
}

fn generate(tree: &Tree, fatbins: &[(String, String, PathBuf)]) -> String {
    let mut s = String::from(
        "// @generated by kestrel-cuda/build.rs from the kernels/ tree. Do not edit.\n\n",
    );
    s.push_str("/// Every op directory `kernels/{family}/{op}/` with a `mod.rs`.\npub mod ops {\n");
    let mut family = None;
    for op in &tree.ops {
        if family.as_deref() != Some(op.family.as_str()) {
            if family.is_some() {
                s.push_str("    }\n");
            }
            let _ = writeln!(s, "    pub mod {} {{", op.family);
            family = Some(op.family.clone());
        }
        let _ = writeln!(
            s,
            "        pub mod {op} {{\n            /// This op's directory under `kernels/`.\n            pub const DIR: &str = \"{fam}/{op}\";\n            #[path = {path:?}]\n            mod imp;\n            pub use imp::*;\n        }}",
            op = op.op,
            fam = op.family,
            path = op.dir.join("mod.rs").to_string_lossy(),
        );
    }
    if family.is_some() {
        s.push_str("    }\n");
    }
    s.push_str("}\n\n/// Registered ops (directories whose `mod.rs` declares `pub const ENTRY`).\npub const OPS: &[&crate::registry::OpEntry] = &[\n");
    for op in tree.ops.iter().filter(|o| o.has_entry) {
        let _ = writeln!(s, "    &ops::{}::{}::ENTRY,", op.family, op.op);
    }
    s.push_str("];\n\n/// Every `*.cuh` under `kernels/`: (include path, contents).\npub const HEADERS: &[(&str, &str)] = &[\n");
    for (name, path) in &tree.headers {
        let _ = writeln!(
            s,
            "    ({name:?}, include_str!({:?})),",
            path.to_string_lossy()
        );
    }
    s.push_str("];\n\n/// Every device source in an op directory: (op dir, file).\npub const DEVICE_SOURCES: &[(&str, &str)] = &[\n");
    for op in &tree.ops {
        for src in &op.device_sources {
            let _ = writeln!(
                s,
                "    (\"{}/{}\", {:?}),",
                op.family,
                op.op,
                src.file_name().unwrap().to_string_lossy()
            );
        }
    }
    s.push_str("];\n\n/// The nvcc-built fatbin of `dir/file`, when built with the `cuda` feature.\n#[allow(clippy::match_single_binding)]\npub fn fatbin(dir: &str, file: &str) -> Option<&'static [u8]> {\n    match (dir, file) {\n");
    for (dir, file, path) in fatbins {
        let _ = writeln!(
            s,
            "        ({dir:?}, {file:?}) => Some(include_bytes!({:?})),",
            path.to_string_lossy()
        );
    }
    s.push_str("        _ => None,\n    }\n}\n");
    s
}

fn build_with_nvcc(
    root: &Path,
    tree: &Tree,
    out_dir: &Path,
) -> Result<Vec<(String, String, PathBuf)>, String> {
    let cuda_home = env::var_os("CUDA_HOME")
        .or_else(|| env::var_os("CUDA_PATH"))
        .map(PathBuf::from);
    let nvcc = find_nvcc(cuda_home.as_deref()).ok_or_else(|| {
        "nvcc was not found. Install a CUDA Toolkit (or `uv sync --group cuda-build`) and set \
         CUDA_HOME to its root, or set NVCC to the nvcc executable."
            .to_string()
    })?;
    let cuda_root = cuda_home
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
        .map(|d| cuda_root.join(d))
        .find(|d| d.join("libcudart_static.a").is_file())
        .ok_or_else(|| {
            format!(
                "libcudart_static.a was not found under {}/lib64 or {}/lib. Install the CUDA \
                 runtime (cuda-toolkit[cudart]) or point CUDA_HOME at a full toolkit.",
                cuda_root.display(),
                cuda_root.display()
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
    let gencode = |cmd: &mut Command| {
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
        cmd.arg("-I").arg(root);
    };
    let unique = |p: &Path| {
        p.strip_prefix(root)
            .unwrap()
            .to_string_lossy()
            .replace(['/', '\\'], "__")
    };

    // Host wrappers: objects linked into the crate.
    let mut objects = Vec::new();
    for src in &tree.host_sources {
        let object = out_dir.join(format!("{}.o", unique(src)));
        let mut cmd = Command::new(&nvcc);
        cmd.args(["-c", "-O3", "-std=c++17", "-Xcompiler", "-fPIC"]);
        gencode(&mut cmd);
        cmd.arg("-o").arg(&object).arg(src);
        run(&mut cmd).map_err(|e| format!("nvcc failed on {}: {e}", src.display()))?;
        objects.push(object);
    }
    // Device kernels: one fatbin each, loaded at run time instead of NVRTC output.
    let mut fatbins = Vec::new();
    for op in &tree.ops {
        for src in &op.device_sources {
            let out = out_dir.join(format!("{}.fatbin", unique(src)));
            let mut cmd = Command::new(&nvcc);
            cmd.args(["--fatbin", "-O3", "-std=c++17", "-lineinfo"]);
            // Sources marked `KESTREL_SM90A` (wgmma etc.) need the arch-specific Hopper
            // target, as in `gpu::module_target` for NVRTC.
            let sm90a = fs::read_to_string(src).is_ok_and(|t| t.contains("KESTREL_SM90A"));
            if sm90a {
                cmd.arg("-gencode=arch=compute_90a,code=sm_90a");
                if let Some(ccbin) = env::var_os("NVCC_CCBIN") {
                    cmd.arg("-ccbin").arg(ccbin);
                }
                cmd.arg("-I").arg(root);
            } else {
                gencode(&mut cmd);
            }
            cmd.arg("-o").arg(&out).arg(src);
            run(&mut cmd).map_err(|e| format!("nvcc failed on {}: {e}", src.display()))?;
            fatbins.push((
                format!("{}/{}", op.family, op.op),
                src.file_name().unwrap().to_string_lossy().into_owned(),
                out,
            ));
        }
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
    // runtime library itself: images with only `gcc` ship libstdc++.so.6 but not the
    // libstdc++.so link that `-lstdc++` needs.
    println!("cargo:rustc-link-lib=dylib:+verbatim=libstdc++.so.6");

    println!("cargo:rustc-env=KESTREL_CUDA_ARCH={}", sms.join(";"));
    println!("cargo:rustc-env=KESTREL_NVCC_VERSION={version_line}");
    println!("cargo:rustc-env=KESTREL_CUDA_HOME={}", cuda_root.display());
    Ok(fatbins)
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

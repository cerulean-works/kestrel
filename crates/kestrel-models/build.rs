//! Registers every model directory `src/{key}/mod.rs` (which must export `KEY`,
//! `SUMMARY` and `build`) in the generated `models.rs`, so adding a model never edits
//! a shared list.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;

fn main() {
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let src = root.join("src");
    println!("cargo:rerun-if-changed={}", src.display());
    let mut keys: Vec<String> = Vec::new();
    for entry in fs::read_dir(&src).expect("read src/") {
        let entry = entry.expect("dir entry");
        let path = entry.path();
        if path.is_dir() && path.join("mod.rs").is_file() {
            println!("cargo:rerun-if-changed={}", path.display());
            let name = entry.file_name().to_string_lossy().into_owned();
            assert!(
                name.chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'),
                "model directory {name:?}: use lowercase letters, digits and _"
            );
            keys.push(name);
        }
    }
    keys.sort();
    let mut out = String::new();
    for k in &keys {
        let p = src.join(k).join("mod.rs");
        writeln!(out, "#[path = {:?}]\npub mod {k};", p.display().to_string()).unwrap();
    }
    out.push_str("\n/// Every registered model, sorted by directory name.\npub const MODELS: &[kestrel_engine::ModelEntry] = &[\n");
    for k in &keys {
        writeln!(out, "    kestrel_engine::ModelEntry {{ key: {k}::KEY, summary: {k}::SUMMARY, build: {k}::build }},").unwrap();
    }
    out.push_str("];\n");
    fs::write(
        PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR")).join("models.rs"),
        out,
    )
    .expect("write models.rs");
}

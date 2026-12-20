//! Run records. Every run writes one directory:
//!
//! - `run.json`: config, device, build, commit, parameter count, timing summary, MFU
//! - `steps.jsonl`: one line per update (loss, pre-clip grad norm, lr, time, counters)
//! - `profile.json` (with `--profile`): per-kernel GPU time of the profiled steps
//! - `dump/` (with `--dump`): tensor directories for numerical comparison
//!
//! The launcher (`kestrel.launch`) copies the directory into
//! `experiments/{experiment}/runs/` with the Nest execution id.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::error::Result;
use crate::value::Value;

pub struct RunDir {
    pub path: PathBuf,
    steps: Option<fs::File>,
}

impl RunDir {
    pub fn create(path: &Path) -> Result<RunDir> {
        fs::create_dir_all(path)?;
        let steps = fs::File::create(path.join("steps.jsonl"))?;
        Ok(RunDir {
            path: path.to_path_buf(),
            steps: Some(steps),
        })
    }
    pub fn write(&self, name: &str, v: &Value) -> Result<()> {
        fs::write(self.path.join(name), v.to_json() + "\n")?;
        Ok(())
    }
    pub fn step(&mut self, v: &Value) -> Result<()> {
        if let Some(f) = &mut self.steps {
            writeln!(f, "{}", v.to_json())?;
        }
        Ok(())
    }
    pub fn sub(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

/// Source commit as the launcher recorded it (`KESTREL_COMMIT`), else unknown.
pub fn commit() -> String {
    std::env::var("KESTREL_COMMIT").unwrap_or_else(|_| "unknown".into())
}

/// Seconds since the Unix epoch, and an RFC 3339 UTC timestamp.
pub fn now() -> (f64, String) {
    let d = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = d.as_secs() as i64;
    let (days, rem) = (secs.div_euclid(86400), secs.rem_euclid(86400));
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if month <= 2 { y + 1 } else { y };
    (
        d.as_secs_f64(),
        format!(
            "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
            rem / 3600,
            rem % 3600 / 60,
            rem % 60
        ),
    )
}

//! A plain tensor directory format shared with Python (`kestrel.tensors`):
//! `index.tsv` lines `name<TAB>dtype<TAB>d0,d1,...<TAB>offset<TAB>nbytes` and `data.bin`
//! with the raw little-endian values. Only F32 for now.

use std::fs;
use std::io::Write;
use std::path::Path;

use crate::error::{Error, Result};

#[derive(Clone, Debug)]
pub struct HostTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

pub fn save(dir: &Path, tensors: &[HostTensor]) -> Result<()> {
    fs::create_dir_all(dir)?;
    let mut index = String::new();
    let mut data = fs::File::create(dir.join("data.bin"))?;
    let mut offset = 0usize;
    for t in tensors {
        assert_eq!(
            t.shape.iter().product::<usize>(),
            t.data.len(),
            "{}",
            t.name
        );
        let shape: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
        let nbytes = t.data.len() * 4;
        index.push_str(&format!(
            "{}\tf32\t{}\t{offset}\t{nbytes}\n",
            t.name,
            shape.join(",")
        ));
        let mut buf = Vec::with_capacity(nbytes);
        for v in &t.data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        data.write_all(&buf)?;
        offset += nbytes;
    }
    fs::write(dir.join("index.tsv"), index)?;
    Ok(())
}

pub fn load(dir: &Path) -> Result<Vec<HostTensor>> {
    let index = fs::read_to_string(dir.join("index.tsv"))
        .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    let data = fs::read(dir.join("data.bin"))?;
    let mut out = Vec::new();
    for (no, line) in index.lines().enumerate() {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() != 5 || f[1] != "f32" {
            return Err(Error::Io(format!("index.tsv line {}: {line:?}", no + 1)));
        }
        let shape: Vec<usize> = if f[2].is_empty() {
            vec![]
        } else {
            f[2].split(',')
                .map(|d| {
                    d.parse()
                        .map_err(|_| Error::Io(format!("bad shape {line:?}")))
                })
                .collect::<Result<_>>()?
        };
        let offset: usize = f[3]
            .parse()
            .map_err(|_| Error::Io(format!("bad offset {line:?}")))?;
        let nbytes: usize = f[4]
            .parse()
            .map_err(|_| Error::Io(format!("bad size {line:?}")))?;
        if offset + nbytes > data.len() || nbytes != shape.iter().product::<usize>() * 4 {
            return Err(Error::Io(format!("{}: inconsistent extent", f[0])));
        }
        let values = data[offset..offset + nbytes]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        out.push(HostTensor {
            name: f[0].to_string(),
            shape,
            data: values,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let dir = std::env::temp_dir().join(format!("kestrel-ckpt-{}", std::process::id()));
        let t = vec![
            HostTensor {
                name: "a.weight".into(),
                shape: vec![2, 3],
                data: vec![1.0, -2.0, 3.5, 0.0, 1e-30, f32::MAX],
            },
            HostTensor {
                name: "b".into(),
                shape: vec![1],
                data: vec![7.0],
            },
        ];
        save(&dir, &t).unwrap();
        let back = load(&dir).unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].data, t[0].data);
        assert_eq!(back[1].shape, vec![1]);
        let _ = fs::remove_dir_all(&dir);
    }
}

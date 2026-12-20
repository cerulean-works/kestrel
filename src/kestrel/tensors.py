"""
Tensor directory format shared with Rust (`kestrel_engine::checkpoint`):
`index.tsv` lines `name<TAB>f32<TAB>d0,d1,..<TAB>offset<TAB>nbytes` plus `data.bin`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def save(directory: str | Path, tensors: dict[str, np.ndarray]) -> None:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    lines = []
    offset = 0
    with open(d / "data.bin", "wb") as f:
        for name, arr in tensors.items():
            a = np.ascontiguousarray(arr, dtype="<f4")
            buf = a.tobytes()
            f.write(buf)
            shape = ",".join(str(x) for x in a.shape)
            lines.append(f"{name}\tf32\t{shape}\t{offset}\t{len(buf)}\n")
            offset += len(buf)
    (d / "index.tsv").write_text("".join(lines))


def load(directory: str | Path) -> dict[str, np.ndarray]:
    d = Path(directory)
    data = np.fromfile(d / "data.bin", dtype="<f4")
    out: dict[str, np.ndarray] = {}
    for line in (d / "index.tsv").read_text().splitlines():
        name, dtype, shape, offset, nbytes = line.split("\t")
        assert dtype == "f32", line
        dims = tuple(int(x) for x in shape.split(",")) if shape else ()
        start = int(offset) // 4
        out[name] = data[start : start + int(nbytes) // 4].reshape(dims)
    return out


def load_tokens(directory: str | Path) -> tuple[np.ndarray, dict]:
    """A token directory (`kestrel data synth`): int32 rows and its meta."""
    import yaml

    d = Path(directory)
    meta = yaml.safe_load((d / "meta.yaml").read_text())
    toks = np.fromfile(d / "tokens.bin", dtype="<i4").reshape(meta["rows"], meta["seq_len"])
    return toks, meta

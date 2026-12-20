//! Parser of `hf_fixture.txt` (see `src/kestrel/reference/rope_fixture.py`): per host
//! configuration, HF's `inv_freq`, cos/sin at a few positions, and HF's FP32 and BF16
//! outputs of `apply_rotary_pos_emb` on a BF16-representable head vector.

pub const TEXT: &str = include_str!("hf_fixture.txt");

#[derive(Clone, Debug, Default)]
pub struct HfCase {
    pub name: String,
    /// `half` (rotate_half) or `interleaved` (pairs 2j, 2j+1).
    pub pairing: String,
    pub dh: usize,
    pub inv_freq: Vec<f32>,
    pub scaling: f32,
    pub positions: Vec<i32>,
    /// Per position: `[pairs]` (one copy of HF's duplicated cos/sin).
    pub cos: Vec<Vec<f32>>,
    pub sin: Vec<Vec<f32>>,
    /// Per position: `[dh]`.
    pub x: Vec<Vec<f32>>,
    pub y: Vec<Vec<f32>>,
    pub ybf16: Vec<Vec<f32>>,
}

fn hex(words: &[&str]) -> Vec<f32> {
    words
        .iter()
        .map(|w| f32::from_bits(u32::from_str_radix(w, 16).expect("fixture: bad hex")))
        .collect()
}

pub fn cases() -> Vec<HfCase> {
    let mut out = Vec::new();
    let mut cur = HfCase::default();
    for line in TEXT.lines() {
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let w: Vec<&str> = line.split_whitespace().collect();
        match w[0] {
            "config" => cur = HfCase { name: w[1].to_string(), ..Default::default() },
            "pairing" => cur.pairing = w[1].to_string(),
            "dh" => cur.dh = w[1].parse().unwrap(),
            "inv_freq" => cur.inv_freq = hex(&w[2..]),
            "scaling" => cur.scaling = hex(&w[1..])[0],
            "positions" => cur.positions = w[2..].iter().map(|v| v.parse().unwrap()).collect(),
            "cos" => cur.cos.push(hex(&w[2..])),
            "sin" => cur.sin.push(hex(&w[2..])),
            "x" => cur.x.push(hex(&w[2..])),
            "y" => cur.y.push(hex(&w[2..])),
            "ybf16" => cur.ybf16.push(hex(&w[2..])),
            "end" => out.push(std::mem::take(&mut cur)),
            other => panic!("fixture: unknown line kind {other}"),
        }
    }
    out
}

pub fn case(name: &str) -> HfCase {
    cases()
        .into_iter()
        .find(|c| c.name == name)
        .unwrap_or_else(|| panic!("fixture: no case {name}"))
}

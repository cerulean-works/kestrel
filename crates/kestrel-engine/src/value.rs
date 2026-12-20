//! A small document model shared by configs (a YAML subset) and records (JSON output),
//! so the workspace keeps zero external crates.
//!
//! The YAML subset: block maps and lists by indentation, `- item` lists (scalars or
//! flow collections), flow lists `[a, b]` and maps `{a: 1}` on one line, `#` comments,
//! plain and quoted scalars, `null`/`~`, `true`/`false`, integers and floats. Every
//! config in `configs/` is also valid YAML, read by PyYAML on the Python side.

use std::fmt::Write as _;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<Value>),
    Map(Vec<(String, Value)>),
}

impl Value {
    pub fn map() -> Value {
        Value::Map(Vec::new())
    }

    /// Looks up a dotted path such as `train.lr`.
    pub fn get(&self, path: &str) -> Option<&Value> {
        let mut cur = self;
        for key in path.split('.') {
            match cur {
                Value::Map(entries) => cur = &entries.iter().find(|(k, _)| k == key)?.1,
                _ => return None,
            }
        }
        Some(cur)
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(i) => Some(*i as f64),
            Value::Float(f) => Some(*f),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            Value::Float(f) if f.fract() == 0.0 => Some(*f as i64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn as_list(&self) -> Option<&[Value]> {
        match self {
            Value::List(v) => Some(v),
            _ => None,
        }
    }

    /// Typed getters with a default, failing on a present value of the wrong type.
    pub fn f64_or(&self, path: &str, default: f64) -> Result<f64, String> {
        match self.get(path) {
            None | Some(Value::Null) => Ok(default),
            Some(v) => v
                .as_f64()
                .ok_or_else(|| format!("{path}: expected a number, got {v}")),
        }
    }
    pub fn usize_or(&self, path: &str, default: usize) -> Result<usize, String> {
        match self.get(path) {
            None | Some(Value::Null) => Ok(default),
            Some(v) => v
                .as_i64()
                .filter(|&i| i >= 0)
                .map(|i| i as usize)
                .ok_or_else(|| format!("{path}: expected a non-negative integer, got {v}")),
        }
    }
    pub fn bool_or(&self, path: &str, default: bool) -> Result<bool, String> {
        match self.get(path) {
            None | Some(Value::Null) => Ok(default),
            Some(v) => v
                .as_bool()
                .ok_or_else(|| format!("{path}: expected true/false, got {v}")),
        }
    }
    pub fn str_or<'a>(&'a self, path: &str, default: &'a str) -> Result<&'a str, String> {
        match self.get(path) {
            None | Some(Value::Null) => Ok(default),
            Some(v) => v
                .as_str()
                .ok_or_else(|| format!("{path}: expected a string, got {v}")),
        }
    }
    pub fn usize_req(&self, path: &str) -> Result<usize, String> {
        match self.get(path) {
            None | Some(Value::Null) => Err(format!("{path}: required")),
            Some(_) => self.usize_or(path, 0),
        }
    }

    /// Sets `key` in a map (replacing an existing entry).
    pub fn set(&mut self, key: &str, v: impl Into<Value>) {
        if let Value::Map(entries) = self {
            let v = v.into();
            if let Some(e) = entries.iter_mut().find(|(k, _)| k == key) {
                e.1 = v;
            } else {
                entries.push((key.to_string(), v));
            }
        } else {
            panic!("Value::set on a non-map");
        }
    }

    /// Sets a dotted path, creating maps on the way (`train.lr=3e-4` overrides).
    pub fn set_path(&mut self, path: &str, v: Value) -> Result<(), String> {
        let mut cur = self;
        let parts: Vec<&str> = path.split('.').collect();
        for (i, key) in parts.iter().enumerate() {
            let Value::Map(entries) = cur else {
                return Err(format!("{path}: {key} is not inside a map"));
            };
            if i + 1 == parts.len() {
                if let Some(e) = entries.iter_mut().find(|(k, _)| k == key) {
                    e.1 = v;
                } else {
                    entries.push((key.to_string(), v));
                }
                return Ok(());
            }
            let idx = match entries.iter().position(|(k, _)| k == key) {
                Some(i) => i,
                None => {
                    entries.push((key.to_string(), Value::map()));
                    entries.len() - 1
                }
            };
            cur = &mut entries[idx].1;
        }
        Ok(())
    }

    /// Compact JSON.
    pub fn to_json(&self) -> String {
        let mut s = String::new();
        write_json(self, &mut s);
        s
    }
}

impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_json())
    }
}

impl From<f64> for Value {
    fn from(v: f64) -> Self {
        Value::Float(v)
    }
}
impl From<f32> for Value {
    fn from(v: f32) -> Self {
        Value::Float(v as f64)
    }
}
impl From<i64> for Value {
    fn from(v: i64) -> Self {
        Value::Int(v)
    }
}
impl From<usize> for Value {
    fn from(v: usize) -> Self {
        Value::Int(v as i64)
    }
}
impl From<u64> for Value {
    fn from(v: u64) -> Self {
        Value::Int(v as i64)
    }
}
impl From<i32> for Value {
    fn from(v: i32) -> Self {
        Value::Int(v as i64)
    }
}
impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Value::Bool(v)
    }
}
impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Value::Str(v.to_string())
    }
}
impl From<String> for Value {
    fn from(v: String) -> Self {
        Value::Str(v)
    }
}
impl<T: Into<Value>> From<Vec<T>> for Value {
    fn from(v: Vec<T>) -> Self {
        Value::List(v.into_iter().map(Into::into).collect())
    }
}
impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(v: Option<T>) -> Self {
        v.map_or(Value::Null, Into::into)
    }
}

/// Builds a [`Value::Map`] from `key => value` pairs.
#[macro_export]
macro_rules! obj {
    ($($k:expr => $v:expr),* $(,)?) => {
        $crate::value::Value::Map(vec![$(($k.to_string(), $crate::value::Value::from($v))),*])
    };
}

pub fn json_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Int(i) => {
            let _ = write!(out, "{i}");
        }
        Value::Float(f) => {
            if f.is_finite() {
                // Shortest representation that round-trips.
                let _ = write!(out, "{f:?}");
            } else {
                out.push_str("null");
            }
        }
        Value::Str(s) => json_string(s, out),
        Value::List(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Value::Map(entries) => {
            out.push('{');
            for (i, (k, item)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                json_string(k, out);
                out.push(':');
                write_json(item, out);
            }
            out.push('}');
        }
    }
}

// ----- YAML subset -------------------------------------------------------------------

struct Line<'a> {
    no: usize,
    indent: usize,
    text: &'a str,
}

fn strip_comment(s: &str) -> &str {
    let mut quote: Option<char> = None;
    let bytes: Vec<char> = s.chars().collect();
    for (i, &c) in bytes.iter().enumerate() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => {}
            None if c == '"' || c == '\'' => quote = Some(c),
            None if c == '#' && (i == 0 || bytes[i - 1].is_whitespace()) => {
                return s[..s.char_indices().nth(i).map_or(s.len(), |(b, _)| b)].trim_end();
            }
            None => {}
        }
    }
    s.trim_end()
}

/// Parses the YAML subset described in the module docs.
pub fn parse_yaml(src: &str) -> Result<Value, String> {
    let lines: Vec<Line<'_>> = src
        .lines()
        .enumerate()
        .filter_map(|(no, raw)| {
            if raw.trim_start().starts_with("---") && raw.trim() == "---" {
                return None;
            }
            let text = strip_comment(raw);
            if text.trim().is_empty() {
                return None;
            }
            let indent = text.len() - text.trim_start().len();
            Some(Line {
                no: no + 1,
                indent,
                text: text.trim_start(),
            })
        })
        .collect();
    if lines.is_empty() {
        return Ok(Value::map());
    }
    let mut pos = 0;
    let v = parse_block(&lines, &mut pos, lines[0].indent)?;
    if pos != lines.len() {
        return Err(format!("line {}: unexpected indentation", lines[pos].no));
    }
    Ok(v)
}

fn parse_block(lines: &[Line<'_>], pos: &mut usize, indent: usize) -> Result<Value, String> {
    if lines[*pos].text.starts_with("- ") || lines[*pos].text == "-" {
        let mut items = Vec::new();
        while *pos < lines.len()
            && lines[*pos].indent == indent
            && (lines[*pos].text.starts_with("- ") || lines[*pos].text == "-")
        {
            let line = &lines[*pos];
            let rest = line.text[1..].trim();
            *pos += 1;
            if rest.is_empty() {
                if *pos < lines.len() && lines[*pos].indent > indent {
                    items.push(parse_block(lines, pos, lines[*pos].indent)?);
                } else {
                    items.push(Value::Null);
                }
            } else if split_key(rest).is_some() && !rest.starts_with('{') && !rest.starts_with('[')
            {
                return Err(format!(
                    "line {}: maps inside block lists are not supported; use {{k: v}}",
                    line.no
                ));
            } else {
                items.push(parse_scalar(rest).map_err(|e| format!("line {}: {e}", line.no))?);
            }
        }
        return Ok(Value::List(items));
    }
    let mut entries: Vec<(String, Value)> = Vec::new();
    while *pos < lines.len() && lines[*pos].indent == indent {
        let line = &lines[*pos];
        let (key, rest) = split_key(line.text).ok_or_else(|| {
            format!(
                "line {}: expected `key: value`, got {:?}",
                line.no, line.text
            )
        })?;
        if entries.iter().any(|(k, _)| k == &key) {
            return Err(format!("line {}: duplicate key {key:?}", line.no));
        }
        *pos += 1;
        let value = if rest.is_empty() {
            if *pos < lines.len() && lines[*pos].indent > indent {
                parse_block(lines, pos, lines[*pos].indent)?
            } else if *pos < lines.len()
                && lines[*pos].indent == indent
                && lines[*pos].text.starts_with("- ")
            {
                // A list may sit at the key's own indentation.
                parse_block(lines, pos, indent)?
            } else {
                Value::Null
            }
        } else {
            parse_scalar(rest).map_err(|e| format!("line {}: {e}", line.no))?
        };
        entries.push((key, value));
    }
    if *pos < lines.len() && lines[*pos].indent > indent {
        return Err(format!("line {}: unexpected indentation", lines[*pos].no));
    }
    Ok(Value::Map(entries))
}

/// Splits `key: rest` (the colon followed by a space or the end of the line).
fn split_key(text: &str) -> Option<(String, &str)> {
    let (key, rest) = if let Some(stripped) = text.strip_prefix('"') {
        let end = stripped.find('"')?;
        let after = &stripped[end + 1..];
        (stripped[..end].to_string(), after.strip_prefix(':')?)
    } else {
        let idx = text
            .find(": ")
            .or_else(|| text.ends_with(':').then(|| text.len() - 1))?;
        let key = text[..idx].trim();
        if key.is_empty() || key.contains(['{', '[', ',']) {
            return None;
        }
        (key.to_string(), &text[idx + 1..])
    };
    Some((key, rest.trim()))
}

fn parse_scalar(s: &str) -> Result<Value, String> {
    let s = s.trim();
    if s.starts_with('[') || s.starts_with('{') {
        let mut p = Flow {
            s: s.as_bytes(),
            i: 0,
            src: s,
        };
        let v = p.value()?;
        p.ws();
        if p.i != p.s.len() {
            return Err(format!("trailing text after flow collection: {s:?}"));
        }
        return Ok(v);
    }
    Ok(plain(s))
}

fn plain(s: &str) -> Value {
    let s = s.trim();
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        return Value::Str(s[1..s.len() - 1].to_string());
    }
    match s {
        "null" | "~" | "Null" | "NULL" | "" => return Value::Null,
        "true" | "True" | "TRUE" => return Value::Bool(true),
        "false" | "False" | "FALSE" => return Value::Bool(false),
        _ => {}
    }
    let digits = s.trim_start_matches(['-', '+']);
    if !digits.is_empty()
        && digits.chars().all(|c| c.is_ascii_digit() || c == '_')
        && let Ok(i) = s.replace('_', "").parse::<i64>()
    {
        return Value::Int(i);
    }
    // YAML 1.1 (PyYAML) only reads floats with a dot; accept both forms here but keep
    // configs to the dotted form (1.0e-3) so both sides agree.
    let looks_float = s
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_digit() || c == '-' || c == '+' || c == '.')
        && s.chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | 'E' | '-' | '+' | '_'));
    if looks_float && let Ok(f) = s.replace('_', "").parse::<f64>() {
        return Value::Float(f);
    }
    match s {
        ".inf" | "+.inf" => Value::Float(f64::INFINITY),
        "-.inf" => Value::Float(f64::NEG_INFINITY),
        ".nan" => Value::Float(f64::NAN),
        _ => Value::Str(s.to_string()),
    }
}

struct Flow<'a> {
    s: &'a [u8],
    i: usize,
    src: &'a str,
}

impl Flow<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn value(&mut self) -> Result<Value, String> {
        self.ws();
        match self.s.get(self.i) {
            Some(b'[') => {
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    self.ws();
                    if self.s.get(self.i) == Some(&b']') {
                        self.i += 1;
                        return Ok(Value::List(items));
                    }
                    items.push(self.value()?);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b']') => {}
                        _ => return Err(format!("expected , or ] in {:?}", self.src)),
                    }
                }
            }
            Some(b'{') => {
                self.i += 1;
                let mut entries = Vec::new();
                loop {
                    self.ws();
                    if self.s.get(self.i) == Some(&b'}') {
                        self.i += 1;
                        return Ok(Value::Map(entries));
                    }
                    let key = self.atom(b":")?;
                    let key = match plain(&key) {
                        Value::Str(s) => s,
                        other => other.to_json(),
                    };
                    if self.s.get(self.i) != Some(&b':') {
                        return Err(format!("expected : in {:?}", self.src));
                    }
                    self.i += 1;
                    let v = self.value()?;
                    entries.push((key, v));
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {}
                        _ => return Err(format!("expected , or }} in {:?}", self.src)),
                    }
                }
            }
            Some(_) => Ok(plain(&self.atom(b",]}")?)),
            None => Err(format!("unexpected end of {:?}", self.src)),
        }
    }
    fn atom(&mut self, stops: &[u8]) -> Result<String, String> {
        self.ws();
        let start = self.i;
        if let Some(&q) = self.s.get(self.i).filter(|&&c| c == b'"' || c == b'\'') {
            self.i += 1;
            while self.i < self.s.len() && self.s[self.i] != q {
                self.i += 1;
            }
            self.i += 1;
            return Ok(self.src[start..self.i.min(self.s.len())].to_string());
        }
        while self.i < self.s.len() && !stops.contains(&self.s[self.i]) {
            self.i += 1;
        }
        Ok(self.src[start..self.i].trim().to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_config_subset() {
        let src = r#"
# comment
model: tiny   # trailing
experiment: "00-framework"
model_config:
  hidden: 256
  rope_theta: 10000.0
  eps: 1.0e-5
  flags: [a, b, 3]
  nested: {x: 1, y: [1, 2]}
train:
  lr: 3.0e-4
  fused: true
  name: null
lengths:
  - 1
  - 2
"#;
        let v = parse_yaml(src).unwrap();
        assert_eq!(v.get("model").unwrap().as_str(), Some("tiny"));
        assert_eq!(v.get("experiment").unwrap().as_str(), Some("00-framework"));
        assert_eq!(v.get("model_config.hidden").unwrap().as_i64(), Some(256));
        assert_eq!(v.get("model_config.eps").unwrap().as_f64(), Some(1e-5));
        assert_eq!(
            v.get("model_config.flags")
                .unwrap()
                .as_list()
                .unwrap()
                .len(),
            3
        );
        assert_eq!(
            v.get("model_config.nested.y").unwrap().as_list().unwrap()[1],
            Value::Int(2)
        );
        assert_eq!(v.get("train.fused").unwrap().as_bool(), Some(true));
        assert_eq!(v.get("train.name"), Some(&Value::Null));
        assert_eq!(
            v.get("lengths").unwrap().as_list().unwrap(),
            &[Value::Int(1), Value::Int(2)]
        );
    }

    #[test]
    fn rejects_duplicates_and_bad_indent() {
        assert!(parse_yaml("a: 1\na: 2\n").is_err());
        assert!(parse_yaml("a: 1\n   b: 2\n").is_err());
    }

    #[test]
    fn json_round_trip_text() {
        let v = obj! {"a" => 1i64, "b" => vec![1.5f64, 2.0], "s" => "x\"y", "n" => Value::Null};
        assert_eq!(v.to_json(), r#"{"a":1,"b":[1.5,2.0],"s":"x\"y","n":null}"#);
    }

    #[test]
    fn set_path_creates_maps() {
        let mut v = Value::map();
        v.set_path("train.lr", Value::Float(1e-3)).unwrap();
        assert_eq!(v.get("train.lr").unwrap().as_f64(), Some(1e-3));
    }
}

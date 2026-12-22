//! `.kbm` 轻量扁平二进制权重格式（纯 Rust 零外部依赖）。
//!
//! ## 布局（全部小端序）
//! ```text
//! magic         4B   = b"KBM1"
//! version       u32  = 1
//! meta_len      u32  = meta 字节数（UTF-8，`key=value` 每行一项）
//! tensor_count  u32
//! meta          meta_len B
//! tensors       重复 tensor_count 次：
//!   name_len    u32
//!   name        name_len B（UTF-8）
//!   ndim        u32
//!   dims        ndim × u32
//!   data        prod(dims) × f32（行主序，PyTorch 布局）
//! ```
//!
//! 设计目标：单文件自描述、零 C++ 依赖、可直接 `include_bytes!` 或从磁盘流式解析，
//! 端侧（RK3528 / aarch64）交叉编译无需任何第三方 crate。

use std::fmt;
use std::fs;
use std::io;
use std::path::Path;

pub const KBM_MAGIC: &[u8; 4] = b"KBM1";
pub const KBM_VERSION: u32 = 1;

#[derive(Debug)]
pub enum WeightError {
    Io(io::Error),
    BadMagic([u8; 4]),
    UnsupportedVersion(u32),
    Truncated { need: usize, have: usize, at: &'static str },
    InvalidUtf8(&'static str),
    DimensionOverflow { name: String },
    DataLengthMismatch { name: String, dims: Vec<u32>, got: usize },
    ShapeMismatch { tensor: &'static str, expected: String, got: Vec<u32> },
    MissingTensor(&'static str),
    DuplicateTensor(String),
    InvalidMetaLine(String),
    Empty,
}

impl fmt::Display for WeightError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "io error: {e}"),
            Self::BadMagic(m) => write!(f, "bad .kbm magic {m:?} (expected KBM1)"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .kbm version {v}"),
            Self::Truncated { need, have, at } => {
                write!(f, "truncated .kbm at {at}: need {need} bytes, have {have}")
            }
            Self::InvalidUtf8(what) => write!(f, "invalid UTF-8 in {what}"),
            Self::DimensionOverflow { name } => {
                write!(f, "tensor '{name}' element count overflows usize")
            }
            Self::DataLengthMismatch { name, dims, got } => write!(
                f,
                "tensor '{name}' data length {got} does not match dims {dims:?}"
            ),
            Self::ShapeMismatch { tensor, expected, got } => write!(
                f,
                "tensor '{tensor}' shape {got:?} does not match expected {expected}"
            ),
            Self::MissingTensor(t) => write!(f, "missing required tensor '{t}'"),
            Self::DuplicateTensor(t) => write!(f, "duplicate tensor '{t}'"),
            Self::InvalidMetaLine(l) => write!(f, "invalid meta line '{l}' (expected key=value)"),
            Self::Empty => write!(f, "empty .kbm payload"),
        }
    }
}

impl std::error::Error for WeightError {}

impl From<io::Error> for WeightError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub dims: Vec<u32>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn new(name: impl Into<String>, dims: Vec<u32>, data: Vec<f32>) -> Self {
        Self { name: name.into(), dims, data }
    }

    /// 元素总数（校验溢出）。
    pub fn numel(&self) -> Result<usize, WeightError> {
        let mut n = 1usize;
        for &d in &self.dims {
            n = n
                .checked_mul(d as usize)
                .ok_or_else(|| WeightError::DimensionOverflow { name: self.name.clone() })?;
        }
        Ok(n)
    }

    /// 校验 `dims` 与 `data.len()` 一致。
    pub fn validate(&self) -> Result<(), WeightError> {
        let n = self.numel()?;
        if n != self.data.len() {
            return Err(WeightError::DataLengthMismatch {
                name: self.name.clone(),
                dims: self.dims.clone(),
                got: self.data.len(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct KbmFile {
    /// `key=value` 行组成的元数据（名称/场景/来源/参数统计等）。
    pub meta: String,
    pub tensors: Vec<Tensor>,
}

impl KbmFile {
    pub fn new(meta: impl Into<String>, tensors: Vec<Tensor>) -> Self {
        Self { meta: meta.into(), tensors }
    }

    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn require_tensor(&self, name: &'static str) -> Result<&Tensor, WeightError> {
        self.tensor(name).ok_or(WeightError::MissingTensor(name))
    }

    /// 读取 `key=value` 元数据项。
    pub fn meta_value(&self, key: &str) -> Option<&str> {
        self.meta.lines().find_map(|line| {
            let (k, v) = line.split_once('=')?;
            if k.trim() == key {
                Some(v.trim())
            } else {
                None
            }
        })
    }

    pub fn param_count(&self) -> usize {
        self.tensors.iter().map(|t| t.data.len()).sum()
    }

    pub fn validate(&self) -> Result<(), WeightError> {
        let mut seen = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            t.validate()?;
            if seen.iter().any(|n: &String| n == &t.name) {
                return Err(WeightError::DuplicateTensor(t.name.clone()));
            }
            seen.push(t.name.clone());
        }
        for line in self.meta.lines() {
            if !line.trim().is_empty() && !line.contains('=') {
                return Err(WeightError::InvalidMetaLine(line.to_string()));
            }
        }
        Ok(())
    }

    /// 序列化为 `.kbm` 字节流。
    pub fn to_bytes(&self) -> Vec<u8> {
        let meta = self.meta.as_bytes();
        let mut cap = 16 + meta.len();
        for t in &self.tensors {
            cap += 8 + t.name.len() + 4 * (t.dims.len() + 1) + t.data.len() * 4;
        }
        let mut out = Vec::with_capacity(cap);
        out.extend_from_slice(KBM_MAGIC);
        push_u32(&mut out, KBM_VERSION);
        push_u32(&mut out, meta.len() as u32);
        push_u32(&mut out, self.tensors.len() as u32);
        out.extend_from_slice(meta);
        for t in &self.tensors {
            let name = t.name.as_bytes();
            push_u32(&mut out, name.len() as u32);
            out.extend_from_slice(name);
            push_u32(&mut out, t.dims.len() as u32);
            for &d in &t.dims {
                push_u32(&mut out, d);
            }
            out.reserve(t.data.len() * 4);
            for &v in &t.data {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// 从字节流解析并校验。
    pub fn parse(bytes: &[u8]) -> Result<Self, WeightError> {
        if bytes.is_empty() {
            return Err(WeightError::Empty);
        }
        let mut r = Reader { buf: bytes, pos: 0 };
        if bytes.len() < 16 {
            return Err(WeightError::Truncated { need: 16, have: bytes.len(), at: "header" });
        }
        let mut magic = [0u8; 4];
        magic.copy_from_slice(r.take(4, "magic")?);
        if &magic != KBM_MAGIC {
            return Err(WeightError::BadMagic(magic));
        }
        let version = r.u32("version")?;
        if version != KBM_VERSION {
            return Err(WeightError::UnsupportedVersion(version));
        }
        let meta_len = r.u32("meta_len")? as usize;
        let tensor_count = r.u32("tensor_count")? as usize;
        if meta_len > 16 * 1024 * 1024 || tensor_count > 65_536 {
            return Err(WeightError::Truncated {
                need: meta_len.max(tensor_count),
                have: bytes.len(),
                at: "header sizes",
            });
        }
        let meta_bytes = r.take(meta_len, "meta")?;
        let meta = std::str::from_utf8(meta_bytes)
            .map_err(|_| WeightError::InvalidUtf8("meta"))?
            .to_string();
        let mut tensors = Vec::with_capacity(tensor_count);
        for i in 0..tensor_count {
            let name_len = r.u32("tensor.name_len")? as usize;
            if name_len > 4096 {
                return Err(WeightError::Truncated {
                    need: name_len,
                    have: bytes.len() - r.pos,
                    at: "tensor name",
                });
            }
            let name_bytes = r.take(name_len, "tensor.name")?;
            let name = std::str::from_utf8(name_bytes)
                .map_err(|_| WeightError::InvalidUtf8("tensor name"))?
                .to_string();
            let ndim = r.u32("tensor.ndim")? as usize;
            if ndim > 8 {
                return Err(WeightError::Truncated {
                    need: ndim,
                    have: bytes.len() - r.pos,
                    at: "tensor ndim",
                });
            }
            let mut dims = Vec::with_capacity(ndim);
            let mut numel = 1usize;
            for _ in 0..ndim {
                let d = r.u32("tensor.dim")?;
                dims.push(d);
                numel = numel
                    .checked_mul(d as usize)
                    .ok_or_else(|| WeightError::DimensionOverflow { name: name.clone() })?;
            }
            let byte_len = numel.checked_mul(4).ok_or_else(|| WeightError::DimensionOverflow {
                name: name.clone(),
            })?;
            let raw = r.take(byte_len, "tensor.data")?;
            let mut data = Vec::with_capacity(numel);
            for chunk in raw.chunks_exact(4) {
                data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            let t = Tensor { name: name.clone(), dims, data };
            t.validate()?;
            if tensors.iter().any(|x: &Tensor| x.name == name) {
                return Err(WeightError::DuplicateTensor(name));
            }
            tensors.push(t);
            let _ = i;
        }
        if r.pos != bytes.len() {
            return Err(WeightError::Truncated {
                need: bytes.len(),
                have: r.pos,
                at: "trailing bytes",
            });
        }
        let file = Self { meta, tensors };
        file.validate()?;
        Ok(file)
    }

    pub fn read_file(path: impl AsRef<Path>) -> Result<Self, WeightError> {
        let bytes = fs::read(path)?;
        Self::parse(&bytes)
    }

    pub fn write_file(&self, path: impl AsRef<Path>) -> Result<(), WeightError> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, self.to_bytes())?;
        Ok(())
    }
}

#[inline]
fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize, at: &'static str) -> Result<&'a [u8], WeightError> {
        let have = self.buf.len().saturating_sub(self.pos);
        if n > have {
            return Err(WeightError::Truncated { need: n, have, at });
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u32(&mut self, at: &'static str) -> Result<u32, WeightError> {
        let b = self.take(4, at)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> KbmFile {
        KbmFile::new(
            "name=demo\nscenario=3v3\n",
            vec![
                Tensor::new("w", vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]),
                Tensor::new("b", vec![2], vec![-0.5, 0.25]),
            ],
        )
    }

    #[test]
    fn roundtrip_and_metadata() {
        let f = sample();
        let bytes = f.to_bytes();
        assert_eq!(&bytes[..4], KBM_MAGIC);
        let g = KbmFile::parse(&bytes).expect("parse");
        assert_eq!(g.meta, f.meta);
        assert_eq!(g.tensors, f.tensors);
        assert_eq!(g.meta_value("name"), Some("demo"));
        assert_eq!(g.meta_value("missing"), None);
        assert_eq!(g.param_count(), 6);
        assert_eq!(g.require_tensor("w").unwrap().dims, vec![2, 2]);
        assert!(matches!(
            g.require_tensor("nope"),
            Err(WeightError::MissingTensor("nope"))
        ));
    }

    #[test]
    fn rejects_bad_inputs() {
        assert!(matches!(KbmFile::parse(b""), Err(WeightError::Empty)));
        let mut bytes = sample().to_bytes();
        bytes[0] = b'X';
        assert!(matches!(KbmFile::parse(&bytes), Err(WeightError::BadMagic(_))));

        let f = sample();
        let mut bytes = f.to_bytes();
        bytes[4..8].copy_from_slice(&999u32.to_le_bytes());
        assert!(matches!(
            KbmFile::parse(&bytes),
            Err(WeightError::UnsupportedVersion(999))
        ));

        let bad = KbmFile::new("k=v\n", vec![Tensor::new("w", vec![3], vec![1.0, 2.0])]);
        assert!(matches!(bad.validate(), Err(WeightError::DataLengthMismatch { .. })));

        let mut bytes = f.to_bytes();
        bytes.pop();
        assert!(matches!(KbmFile::parse(&bytes), Err(WeightError::Truncated { .. })));
    }
}

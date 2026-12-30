//! Zero-copy GGUF value descriptors (`GgufType`, `GgufValueRef`, `KvEntry`, `TensorDesc`).

use crate::gguf_types::GgmlType;
use crate::SurgError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GgufType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl GgufType {
    pub fn from_u32(raw: u32) -> Result<Self, SurgError> {
        match raw {
            0 => Ok(Self::Uint8),
            1 => Ok(Self::Int8),
            2 => Ok(Self::Uint16),
            3 => Ok(Self::Int16),
            4 => Ok(Self::Uint32),
            5 => Ok(Self::Int32),
            6 => Ok(Self::Float32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::Uint64),
            11 => Ok(Self::Int64),
            12 => Ok(Self::Float64),
            other => Err(SurgError::InvalidValueType(other)),
        }
    }

    pub fn fixed_scalar_width(self) -> Option<usize> {
        match self {
            Self::Uint8 | Self::Int8 => Some(1),
            Self::Uint16 | Self::Int16 => Some(2),
            Self::Uint32 | Self::Int32 | Self::Float32 => Some(4),
            Self::Uint64 | Self::Int64 | Self::Float64 => Some(8),
            Self::Bool | Self::String | Self::Array => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufArrayRef<'a> {
    pub elem_type: GgufType,
    pub len: u64,
    pub raw_bytes: &'a [u8],
}

#[derive(Debug, Clone, Copy)]
pub enum GgufValueRef<'a> {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(&'a str),
    Array(GgufArrayRef<'a>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValueRef<'_> {
    /// Canonical string representation used for structural metadata comparison and inspection.
    pub fn summary(&self) -> String {
        match self {
            Self::U8(v) => v.to_string(),
            Self::I8(v) => v.to_string(),
            Self::U16(v) => v.to_string(),
            Self::I16(v) => v.to_string(),
            Self::U32(v) => v.to_string(),
            Self::I32(v) => v.to_string(),
            Self::F32(v) => format!("{v:?}"),
            Self::Bool(v) => v.to_string(),
            Self::Str(s) => (*s).to_owned(),
            Self::Array(arr) => {
                let d = Sha256::digest(arr.raw_bytes);
                let tag = u64::from_be_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]);
                format!(
                    "array<{:?}; len={}; sha256={tag:016x}>",
                    arr.elem_type, arr.len
                )
            }
            Self::U64(v) => v.to_string(),
            Self::I64(v) => v.to_string(),
            Self::F64(v) => format!("{v:?}"),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct KvEntry<'a> {
    pub key: &'a str,
    pub value: GgufValueRef<'a>,
    pub raw_range: (usize, usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorDesc<'a> {
    pub name: &'a str,
    pub n_dims: u32,
    pub ne: [u64; 4],
    pub ggml_type: GgmlType,
    pub rel_offset: u64,
    pub raw_range: (usize, usize),
}

impl TensorDesc<'_> {
    pub fn active_dims(&self) -> &[u64] {
        &self.ne[..self.n_dims as usize]
    }
}

//! GGUF v2/v3 metadata types, zero-copy value slices, and `ggml` quantization block table.

use crate::{SurgError, ValidationIssue};
use serde::{Deserialize, Serialize};

pub const MAX_GGUF_TENSORS: u64 = 1_000_000;
pub const MAX_GGUF_KVS: u64 = 1_000_000;
pub const MAX_ARRAY_DEPTH: usize = 4;
pub const MAX_ARRAY_ELEMENTS: u64 = 10_000_000;
pub const DEFAULT_GGUF_ALIGNMENT: usize = 32;

/// Canonical `ggml_type` discriminants and `(block_size, type_size)` byte geometry.
#[repr(u32)]
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
    MXFP4 = 39,
}

impl GgmlType {
    pub fn from_u32(raw: u32) -> Result<Self, SurgError> {
        match raw {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            4 | 5 | 31 | 32 | 33 | 36 | 37 | 38 => Err(SurgError::DeprecatedGgmlType(raw)),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2_K),
            11 => Ok(Self::Q3_K),
            12 => Ok(Self::Q4_K),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            15 => Ok(Self::Q8_K),
            16 => Ok(Self::IQ2_XXS),
            17 => Ok(Self::IQ2_XS),
            18 => Ok(Self::IQ3_XXS),
            19 => Ok(Self::IQ1_S),
            20 => Ok(Self::IQ4_NL),
            21 => Ok(Self::IQ3_S),
            22 => Ok(Self::IQ2_S),
            23 => Ok(Self::IQ4_XS),
            24 => Ok(Self::I8),
            25 => Ok(Self::I16),
            26 => Ok(Self::I32),
            27 => Ok(Self::I64),
            28 => Ok(Self::F64),
            29 => Ok(Self::IQ1_M),
            30 => Ok(Self::BF16),
            34 => Ok(Self::TQ1_0),
            35 => Ok(Self::TQ2_0),
            39 => Ok(Self::MXFP4),
            other => Err(SurgError::UnknownGgmlType(other)),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::Q8_K => "Q8_K",
            Self::IQ2_XXS => "IQ2_XXS",
            Self::IQ2_XS => "IQ2_XS",
            Self::IQ3_XXS => "IQ3_XXS",
            Self::IQ1_S => "IQ1_S",
            Self::IQ4_NL => "IQ4_NL",
            Self::IQ3_S => "IQ3_S",
            Self::IQ2_S => "IQ2_S",
            Self::IQ4_XS => "IQ4_XS",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F64 => "F64",
            Self::IQ1_M => "IQ1_M",
            Self::BF16 => "BF16",
            Self::TQ1_0 => "TQ1_0",
            Self::TQ2_0 => "TQ2_0",
            Self::MXFP4 => "MXFP4",
        }
    }

    /// Returns `(block_size, type_size_bytes)` matching `ggml-common.h`.
    pub fn block_geometry(self) -> (u64, u64) {
        match self {
            Self::F32 | Self::I32 => (1, 4),
            Self::F16 | Self::I16 | Self::BF16 => (1, 2),
            Self::I8 => (1, 1),
            Self::I64 | Self::F64 => (1, 8),
            Self::Q4_0 | Self::IQ4_NL => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::MXFP4 => (32, 17),
            Self::Q2_K => (256, 84),
            Self::Q3_K | Self::IQ3_S => (256, 110),
            Self::Q4_K => (256, 144),
            Self::Q5_K => (256, 176),
            Self::Q6_K => (256, 210),
            Self::Q8_K => (256, 292),
            Self::IQ2_XXS | Self::TQ2_0 => (256, 66),
            Self::IQ2_XS => (256, 74),
            Self::IQ3_XXS => (256, 98),
            Self::IQ1_S => (256, 50),
            Self::IQ2_S => (256, 82),
            Self::IQ4_XS => (256, 136),
            Self::IQ1_M => (256, 56),
            Self::TQ1_0 => (256, 54),
        }
    }

    /// Computes exact byte size for tensor `name` with `ne[0..n_dims]`, checking all overflows.
    pub fn checked_tensor_bytes(
        self,
        name: &str,
        n_dims: u32,
        ne: &[u64; 4],
    ) -> Result<u64, ValidationIssue> {
        if !(1..=4).contains(&n_dims) {
            return Err(ValidationIssue::new(
                "INVALID_DIMENSIONS",
                format!("tensor '{name}' has invalid n_dims={n_dims}"),
            ));
        }
        for (axis, &dim) in ne.iter().take(n_dims as usize).enumerate() {
            if dim == 0 {
                return Err(ValidationIssue::new(
                    "ZERO_DIMENSION",
                    format!("tensor '{name}' has zero size on axis {axis}"),
                ));
            }
        }
        let (block_size, type_size) = self.block_geometry();
        if ne[0] % block_size != 0 {
            return Err(ValidationIssue::new(
                "BLOCK_SIZE_MISMATCH",
                format!(
                    "tensor '{name}' ne[0]={} is not divisible by {} block_size={block_size}",
                    ne[0],
                    self.name()
                ),
            ));
        }
        let mut bytes = (ne[0] / block_size).checked_mul(type_size).ok_or_else(|| {
            ValidationIssue::new(
                "ARITHMETIC_OVERFLOW",
                format!("tensor '{name}' row byte overflow"),
            )
        })?;
        for &dim in ne.iter().take(n_dims as usize).skip(1) {
            bytes = bytes.checked_mul(dim).ok_or_else(|| {
                ValidationIssue::new(
                    "ARITHMETIC_OVERFLOW",
                    format!("tensor '{name}' byte size overflow"),
                )
            })?;
        }
        Ok(bytes)
    }
}

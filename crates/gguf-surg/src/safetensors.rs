//! Safetensors header parser and streaming prefix reader.

use crate::safetensors_de::{map_json_err, RawSafetensorsHeader};
use crate::safetensors_validate::validate_st_view;
use crate::{SurgError, ValidationReport};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

pub const MAX_SAFETENSORS_HEADER_LEN: u64 = 100 * 1024 * 1024;
pub const MAX_SAFETENSORS_TENSORS: usize = 1_000_000;

pub fn safetensor_dtype_bytes(dtype: &str) -> Option<u64> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" => Some(1),
        "F16" | "BF16" | "I16" | "U16" => Some(2),
        "F32" | "I32" | "U32" => Some(4),
        "F64" | "I64" | "U64" => Some(8),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetensorDesc {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub data_offsets: [u64; 2],
}

#[derive(Debug, Clone)]
pub struct SafetensorsView {
    header_len: u64,
    data_base: u64,
    metadata: BTreeMap<String, String>,
    tensors: Vec<SafetensorDesc>,
}

impl SafetensorsView {
    pub fn parse(bytes: &[u8]) -> Result<Self, SurgError> {
        if bytes.len() < 8 {
            return Err(SurgError::UnexpectedEof {
                context: "safetensors prefix",
                needed: 8,
                remaining: bytes.len(),
            });
        }
        let prefix: [u8; 8] = bytes[..8].try_into().expect("8-byte prefix");
        let header_len = u64::from_le_bytes(prefix);
        if header_len == 0 {
            return Err(SurgError::JsonParse("empty safetensors header".to_owned()));
        }
        if header_len > MAX_SAFETENSORS_HEADER_LEN {
            return Err(SurgError::SafetensorsHeaderTooLarge(header_len));
        }
        let data_base = 8u64
            .checked_add(header_len)
            .ok_or(SurgError::ArithmeticOverflow("safetensors data_base"))?;
        let hdr_end = usize::try_from(data_base)
            .map_err(|_| SurgError::ArithmeticOverflow("safetensors header usize"))?;
        if bytes.len() < hdr_end {
            return Err(SurgError::UnexpectedEof {
                context: "safetensors json header",
                needed: hdr_end - 8,
                remaining: bytes.len().saturating_sub(8),
            });
        }
        let json_str =
            std::str::from_utf8(&bytes[8..hdr_end]).map_err(|_| SurgError::InvalidUtf8 {
                context: "safetensors header",
            })?;
        let raw: RawSafetensorsHeader = serde_json::from_str(json_str).map_err(map_json_err)?;
        if raw.tensors.len() > MAX_SAFETENSORS_TENSORS {
            return Err(SurgError::CountExceedsCap {
                field: "safetensors.tensors",
                count: raw.tensors.len() as u64,
                cap: MAX_SAFETENSORS_TENSORS as u64,
            });
        }
        let tensors = raw
            .tensors
            .into_iter()
            .map(|(name, e)| SafetensorDesc {
                name,
                dtype: e.dtype,
                shape: e.shape,
                data_offsets: e.data_offsets,
            })
            .collect();
        Ok(Self {
            header_len,
            data_base,
            metadata: raw.metadata,
            tensors,
        })
    }

    /// Reads only `[0 .. 8 + header_len]` from disk (`0` weight reads on multi-GB shards).
    pub fn open_header(path: &Path) -> Result<(Self, u64), SurgError> {
        let mut f = File::open(path).map_err(|e| SurgError::Io(e.to_string()))?;
        let file_len = f
            .metadata()
            .map_err(|e| SurgError::Io(e.to_string()))?
            .len();
        if file_len < 8 {
            return Err(SurgError::UnexpectedEof {
                context: "safetensors prefix",
                needed: 8,
                remaining: file_len as usize,
            });
        }
        let mut prefix = [0u8; 8];
        f.read_exact(&mut prefix)
            .map_err(|e| SurgError::Io(e.to_string()))?;
        let header_len = u64::from_le_bytes(prefix);
        if header_len == 0 {
            return Err(SurgError::JsonParse("empty safetensors header".to_owned()));
        }
        if header_len > MAX_SAFETENSORS_HEADER_LEN {
            return Err(SurgError::SafetensorsHeaderTooLarge(header_len));
        }
        let data_base = 8u64
            .checked_add(header_len)
            .ok_or(SurgError::ArithmeticOverflow("safetensors data_base"))?;
        if data_base > file_len {
            return Err(SurgError::UnexpectedEof {
                context: "safetensors json header",
                needed: header_len as usize,
                remaining: (file_len - 8) as usize,
            });
        }
        let mut buf = vec![0u8; data_base as usize];
        buf[..8].copy_from_slice(&prefix);
        f.read_exact(&mut buf[8..])
            .map_err(|e| SurgError::Io(e.to_string()))?;
        Ok((Self::parse(&buf)?, file_len))
    }

    pub fn header_len(&self) -> u64 {
        self.header_len
    }
    pub fn data_base(&self) -> u64 {
        self.data_base
    }
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }
    pub fn tensors(&self) -> &[SafetensorDesc] {
        &self.tensors
    }

    pub fn validate(&self, file_len: u64) -> ValidationReport {
        validate_st_view(self, file_len, None)
    }

    pub fn validate_with_options(
        &self,
        file_len: u64,
        strict_align: Option<usize>,
    ) -> ValidationReport {
        validate_st_view(self, file_len, strict_align)
    }
}

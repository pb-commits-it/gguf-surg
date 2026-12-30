//! Zero-copy GGUF v2/v3 and Safetensors header validator, structural diff engine,
//! and bounded-RSS checkpoint surgeon.

pub mod audit;
pub mod checkpoint;
pub mod dequant;
pub mod diff;
pub mod equiv;
pub mod extract;
pub mod gguf;
mod gguf_cursor;
pub mod gguf_types;
pub mod gguf_validate;
pub mod gguf_values;
pub mod glob_match;
pub mod name_map;
pub mod patch_dsl;
pub mod safetensors;
mod safetensors_de;
pub mod safetensors_index;
pub mod safetensors_validate;
pub mod sparse_probe;
pub mod surgeon;
mod surgeon_gguf;
mod surgeon_gguf_enc;
mod surgeon_gguf_plan;
mod surgeon_gguf_shard;
pub mod surgeon_io;
mod surgeon_st;
mod surgeon_st_shard;

use serde::{Deserialize, Serialize};
use std::fmt;

pub use audit::{
    audit_checkpoint, AuditAnomaly, AuditOptions, AuditReport, AuditStatus, TensorAuditReport,
};
pub use checkpoint::{
    inspect_checkpoint, validate_checkpoint_path, validate_checkpoint_with_options,
    CheckpointSummary, NormalizedTensor,
};
pub use diff::{diff_checkpoints, diff_summaries, DiffReport, KvChange, TensorDiff};
pub use equiv::{
    verify_checkpoint_equivalence, EquivMode, EquivOptions, EquivReport, ShapeMatch,
    TensorEquivEntry,
};
pub use extract::{extract_gguf_subset, ExtractOptions, ExtractReceipt};
pub use gguf::{GgufMmap, GgufView};
pub use gguf_types::{GgmlType, DEFAULT_GGUF_ALIGNMENT};
pub use gguf_validate::{align_up, validate_gguf};
pub use gguf_values::{GgufArrayRef, GgufType, GgufValueRef, KvEntry, TensorDesc};
pub use glob_match::{glob_match, parse_layer_spec, LayerRangeSet};
pub use name_map::{NameMapConfig, NameMapPreset};
pub use patch_dsl::{
    parse_patch_dsl, parse_patch_file, PatchDiffEntry, PatchOp, PatchPlan, PatchSpec, ScalarValue,
};
pub use safetensors::{
    safetensor_dtype_bytes, SafetensorDesc, SafetensorsView, MAX_SAFETENSORS_HEADER_LEN,
};
pub use safetensors_index::{validate_safetensors_index, SafetensorsIndex};
pub use safetensors_validate::validate_safetensors;
pub use sparse_probe::{build_70b_topology_header, resident_weight_pages};
pub use surgeon::{
    apply_checkpoint_patch, merge_checkpoint, patch_checkpoint_metadata, patch_gguf_metadata,
    patch_safetensors_metadata, plan_checkpoint_patch, reshard_checkpoint, split_checkpoint,
    KvEdit, PatchReceipt, ShardManifest,
};
pub use surgeon_io::{tensor_sha256_map, STREAM_CHUNK_BYTES};

/// Errors returned by `gguf-surg` parsing, validation, diffing, and surgery routines.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SurgError {
    Io(String),
    InvalidMagic([u8; 4]),
    UnsupportedEndianness,
    UnsupportedGgufVersion(u32),
    CountExceedsCap {
        field: &'static str,
        count: u64,
        cap: u64,
    },
    UnexpectedEof {
        context: &'static str,
        needed: usize,
        remaining: usize,
    },
    InvalidUtf8 {
        context: &'static str,
    },
    InvalidValueType(u32),
    InvalidBoolByte(u8),
    ArrayDepthExceeded(usize),
    InvalidAlignment(u64),
    InvalidDimensions(u32),
    ZeroDimension {
        tensor: String,
        axis: usize,
    },
    UnknownGgmlType(u32),
    DeprecatedGgmlType(u32),
    ArithmeticOverflow(&'static str),
    SafetensorsHeaderTooLarge(u64),
    JsonParse(String),
    DuplicateKey {
        scope: &'static str,
        key: String,
    },
    PathTraversal(String),
    InvalidArgument(String),
    TypeMismatch {
        key: String,
        expected: String,
        actual: String,
    },
    ValidationFailed(Vec<ValidationIssue>),
    Unimplemented(&'static str),
}

impl fmt::Display for SurgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for SurgError {}

/// Single structural invariant violation reported by checkpoint validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationIssue {
    pub code: String,
    pub message: String,
}

impl ValidationIssue {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code: code.to_owned(),
            message: message.into(),
        }
    }
}

/// Structured validation result for a GGUF or Safetensors checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationReport {
    pub valid: bool,
    pub format: String,
    pub tensor_count: usize,
    pub total_tensor_bytes: u64,
    pub data_base: u64,
    pub alignment: usize,
    pub issues: Vec<ValidationIssue>,
}

impl ValidationReport {
    pub fn unimplemented() -> Self {
        Self {
            valid: false,
            format: "unimplemented".to_owned(),
            tensor_count: 0,
            total_tensor_bytes: 0,
            data_base: 0,
            alignment: 0,
            issues: vec![ValidationIssue::new(
                "UNIMPLEMENTED",
                "validator not yet implemented",
            )],
        }
    }
}

//! Public checkpoint surgery API: zero-weight-alloc KV patching and streaming shard split/merge.

use crate::checkpoint::is_gguf_file;
use crate::patch_dsl::{PatchOp, PatchPlan, PatchSpec, ScalarValue};
use crate::safetensors_index::SafetensorsIndex;
use crate::surgeon_gguf::apply_gguf_patch;
use crate::surgeon_gguf_plan::plan_gguf_patch;
use crate::surgeon_gguf_shard::{merge_gguf_shards, reshard_gguf};
use crate::surgeon_st::{apply_safetensors_patch, plan_safetensors_patch};
use crate::surgeon_st_shard::{merge_safetensors_index, reshard_safetensors};
use crate::SurgError;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub use crate::surgeon_gguf::patch_gguf_metadata;
pub use crate::surgeon_st::patch_safetensors_metadata;

#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum KvEdit {
    SetString(String, String),
    SetU8(String, u8),
    SetI8(String, i8),
    SetU16(String, u16),
    SetI16(String, i16),
    SetU32(String, u32),
    SetI32(String, i32),
    SetU64(String, u64),
    SetI64(String, i64),
    SetF32(String, f32),
    SetF64(String, f64),
    SetBool(String, bool),
    Delete(String),
    Rename { from: String, to: String },
}

impl KvEdit {
    pub fn key(&self) -> &str {
        match self {
            Self::SetString(k, _)
            | Self::SetU8(k, _)
            | Self::SetI8(k, _)
            | Self::SetU16(k, _)
            | Self::SetI16(k, _)
            | Self::SetU32(k, _)
            | Self::SetI32(k, _)
            | Self::SetU64(k, _)
            | Self::SetI64(k, _)
            | Self::SetF32(k, _)
            | Self::SetF64(k, _)
            | Self::SetBool(k, _)
            | Self::Delete(k) => k,
            Self::Rename { from, .. } => from,
        }
    }

    pub fn into_patch_op(self) -> PatchOp {
        match self {
            Self::SetString(key, v) => PatchOp::Set {
                key,
                value: ScalarValue::Str(v),
            },
            Self::SetU8(key, v) => PatchOp::Set {
                key,
                value: ScalarValue::U8(v),
            },
            Self::SetI8(key, v) => PatchOp::Set {
                key,
                value: ScalarValue::I8(v),
            },
            Self::SetU16(key, v) => PatchOp::Set {
                key,
                value: ScalarValue::U16(v),
            },
            Self::SetI16(key, v) => PatchOp::Set {
                key,
                value: ScalarValue::I16(v),
            },
            Self::SetU32(key, v) => PatchOp::Set {
                key,
                value: ScalarValue::U32(v),
            },
            Self::SetI32(key, v) => PatchOp::Set {
                key,
                value: ScalarValue::I32(v),
            },
            Self::SetU64(key, v) => PatchOp::Set {
                key,
                value: ScalarValue::U64(v),
            },
            Self::SetI64(key, v) => PatchOp::Set {
                key,
                value: ScalarValue::I64(v),
            },
            Self::SetF32(key, v) => PatchOp::Set {
                key,
                value: ScalarValue::F32(v),
            },
            Self::SetF64(key, v) => PatchOp::Set {
                key,
                value: ScalarValue::F64(v),
            },
            Self::SetBool(key, v) => PatchOp::Set {
                key,
                value: ScalarValue::Bool(v),
            },
            Self::Delete(key) => PatchOp::Delete { key },
            Self::Rename { from, to } => PatchOp::Rename { from, to },
        }
    }
}

pub(crate) fn kv_edits_to_spec(edits: &[KvEdit]) -> PatchSpec {
    PatchSpec {
        ops: edits.iter().cloned().map(KvEdit::into_patch_op).collect(),
        strict_types: false,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchReceipt {
    pub in_place: bool,
    pub old_data_base: u64,
    pub new_data_base: u64,
    pub payload_bytes_copied: u64,
    pub kv_count_before: usize,
    pub kv_count_after: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardManifest {
    pub format: String,
    pub shards: Vec<PathBuf>,
    pub index_path: Option<PathBuf>,
    pub tensor_count: usize,
    pub total_tensor_bytes: u64,
}

pub fn patch_checkpoint_metadata(
    src: &Path,
    dst: &Path,
    edits: &[KvEdit],
) -> Result<PatchReceipt, SurgError> {
    let name = src.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if is_gguf_file(src)? || name.ends_with(".gguf") {
        patch_gguf_metadata(src, dst, edits)
    } else {
        patch_safetensors_metadata(src, dst, edits)
    }
}

/// Computes a zero-write, zero-weight-read dry-run `PatchPlan` for a GGUF or Safetensors file.
pub fn plan_checkpoint_patch(
    src: &Path,
    dst: Option<&Path>,
    spec: &PatchSpec,
) -> Result<PatchPlan, SurgError> {
    let name = src.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if is_gguf_file(src)? || name.ends_with(".gguf") {
        plan_gguf_patch(src, dst, spec)
    } else {
        plan_safetensors_patch(src, dst, spec)
    }
}

/// Applies a validated `PatchSpec` (in-place when layout is invariant and `src == dst`, otherwise
/// streaming atomically via sibling `.tmp` + `fsync` + `rename`).
pub fn apply_checkpoint_patch(
    src: &Path,
    dst: &Path,
    spec: &PatchSpec,
) -> Result<PatchReceipt, SurgError> {
    let name = src.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if is_gguf_file(src)? || name.ends_with(".gguf") {
        apply_gguf_patch(src, dst, spec)
    } else {
        apply_safetensors_patch(src, dst, spec)
    }
}

pub fn reshard_checkpoint(
    inputs: &[PathBuf],
    out_dir: &Path,
    max_shard_bytes: u64,
) -> Result<ShardManifest, SurgError> {
    if inputs.is_empty() {
        return Err(SurgError::InvalidArgument(
            "inputs must not be empty".to_owned(),
        ));
    }
    if inputs.len() == 1
        && inputs[0].file_name().and_then(|s| s.to_str()) == Some("model.safetensors.index.json")
    {
        let idx = SafetensorsIndex::parse_file(&inputs[0])?;
        let parent = inputs[0].parent().unwrap_or_else(|| Path::new("."));
        let shards: BTreeSet<&str> = idx.weight_map.values().map(String::as_str).collect();
        let expanded: Vec<PathBuf> = shards.into_iter().map(|s| parent.join(s)).collect();
        return reshard_safetensors(&expanded, out_dir, max_shard_bytes);
    }
    let first_name = inputs[0].file_name().and_then(|s| s.to_str()).unwrap_or("");
    if is_gguf_file(&inputs[0])? || first_name.ends_with(".gguf") {
        let stem = inputs[0]
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model");
        reshard_gguf(inputs, out_dir, max_shard_bytes, stem)
    } else {
        reshard_safetensors(inputs, out_dir, max_shard_bytes)
    }
}

pub fn split_checkpoint(
    src: &Path,
    out_dir: &Path,
    max_shard_bytes: u64,
) -> Result<ShardManifest, SurgError> {
    reshard_checkpoint(&[src.to_path_buf()], out_dir, max_shard_bytes)
}

fn parse_5digit(s: &str) -> Option<usize> {
    (s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit()))
        .then(|| s.parse().ok())
        .flatten()
}

/// Parses `<stem>-NNNNN-of-MMMMM.gguf` into `(stem, index_1based, total)`.
fn parse_gguf_shard_name(fname: &str) -> Option<(&str, usize, usize)> {
    let (left, count_str) = fname.strip_suffix(".gguf")?.rsplit_once("-of-")?;
    let total = parse_5digit(count_str)?;
    let (stem, idx_str) = left.rsplit_once('-')?;
    let idx = parse_5digit(idx_str)?;
    (!stem.is_empty() && idx > 0 && total > 0 && idx <= total).then_some((stem, idx, total))
}

pub(crate) fn discover_gguf_shard_set(
    dir: &Path,
    stem_filter: Option<&str>,
) -> Result<Vec<PathBuf>, SurgError> {
    let mut numbered: BTreeMap<usize, PathBuf> = BTreeMap::new();
    let mut expected_set: Option<(String, usize)> = None;
    let mut unnumbered: Vec<PathBuf> = Vec::new();

    for entry in fs::read_dir(dir).map_err(|e| SurgError::Io(e.to_string()))? {
        let p = entry.map_err(|e| SurgError::Io(e.to_string()))?.path();
        if p.extension().and_then(|e| e.to_str()) != Some("gguf") {
            continue;
        }
        let smeta = fs::symlink_metadata(&p).map_err(|e| SurgError::Io(e.to_string()))?;
        if smeta.file_type().is_symlink() {
            return Err(SurgError::PathTraversal(format!(
                "symlink shard '{}' rejected",
                p.display()
            )));
        }
        if !smeta.is_file() {
            continue;
        }
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if let Some((stem, idx, total)) = parse_gguf_shard_name(fname) {
            if let Some(req_stem) = stem_filter {
                if stem != req_stem {
                    continue;
                }
            }
            match &expected_set {
                None => expected_set = Some((stem.to_owned(), total)),
                Some((s, t)) if s == stem && *t == total => {}
                Some((s, t)) => {
                    return Err(SurgError::InvalidArgument(format!(
                        "conflicting GGUF shard sets in '{}': '{s}' ({t}) vs '{stem}' ({total})",
                        dir.display()
                    )));
                }
            }
            numbered.insert(idx, p);
        } else if stem_filter.is_none() {
            unnumbered.push(p);
        }
    }

    if let Some((stem, total)) = expected_set {
        if stem_filter.is_none() && !unnumbered.is_empty() {
            return Err(SurgError::InvalidArgument(format!(
                "unrelated .gguf files present alongside '{stem}' shards in '{}'",
                dir.display()
            )));
        }
        if numbered.len() != total {
            let missing = (1..=total).find(|i| !numbered.contains_key(i)).unwrap_or(1);
            return Err(SurgError::InvalidArgument(format!(
                "missing GGUF shard '{stem}-{missing:05}-of-{total:05}.gguf' (found {} of {total})",
                numbered.len()
            )));
        }
        let mut ordered = Vec::with_capacity(total);
        for idx in 1..=total {
            let p = numbered.remove(&idx).ok_or_else(|| {
                SurgError::InvalidArgument(format!(
                    "missing GGUF shard '{stem}-{idx:05}-of-{total:05}.gguf'"
                ))
            })?;
            ordered.push(p);
        }
        return Ok(ordered);
    }
    if unnumbered.len() == 1 {
        return Ok(unnumbered);
    }
    Err(SurgError::InvalidArgument(format!(
        "no complete GGUF shard set or index.json found in '{}'",
        dir.display()
    )))
}

pub fn merge_checkpoint(src_dir_or_index: &Path, dst: &Path) -> Result<PathBuf, SurgError> {
    if src_dir_or_index.is_file() {
        let fname = src_dir_or_index
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if fname.ends_with(".index.json") {
            return merge_safetensors_index(src_dir_or_index, dst);
        }
        let parent = src_dir_or_index.parent().unwrap_or_else(|| Path::new("."));
        if let Some((stem, _, _)) = parse_gguf_shard_name(fname) {
            let shards = discover_gguf_shard_set(parent, Some(stem))?;
            return merge_gguf_shards(&shards, dst);
        }
        return merge_gguf_shards(&[src_dir_or_index.to_path_buf()], dst);
    }
    let idx = src_dir_or_index.join("model.safetensors.index.json");
    if idx.is_file() {
        return merge_safetensors_index(&idx, dst);
    }
    let shards = discover_gguf_shard_set(src_dir_or_index, None)?;
    merge_gguf_shards(&shards, dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn discover_gguf_shard_set_rejects_huge_declared_total_before_allocating() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("model-00001-of-99999.gguf");
        fs::write(&path, b"stub").unwrap();
        let err = discover_gguf_shard_set(dir.path(), None).unwrap_err();
        assert!(matches!(err, SurgError::InvalidArgument(_)));
    }
}

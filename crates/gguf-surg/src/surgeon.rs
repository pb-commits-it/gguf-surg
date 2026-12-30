//! Public checkpoint surgery API: zero-weight-alloc KV patching and streaming shard split/merge.

use crate::checkpoint::is_gguf_file;
use crate::safetensors_index::SafetensorsIndex;
use crate::surgeon_gguf_shard::{merge_gguf_shards, reshard_gguf};
use crate::surgeon_st_shard::{merge_safetensors_index, reshard_safetensors};
use crate::SurgError;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub use crate::surgeon_gguf::patch_gguf_metadata;
pub use crate::surgeon_st::patch_safetensors_metadata;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum KvEdit {
    SetString(String, String),
    SetU32(String, u32),
    SetF32(String, f32),
    SetBool(String, bool),
    Delete(String),
}

impl KvEdit {
    pub fn key(&self) -> &str {
        match self {
            Self::SetString(k, _)
            | Self::SetU32(k, _)
            | Self::SetF32(k, _)
            | Self::SetBool(k, _)
            | Self::Delete(k) => k,
        }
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

fn discover_gguf_shard_set(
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

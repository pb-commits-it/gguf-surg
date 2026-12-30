//! Unified zero-weight-read checkpoint loader (`CheckpointSummary` & `validate_checkpoint_path`).

use crate::safetensors::{safetensor_dtype_bytes, SafetensorsView};
use crate::safetensors_index::{validate_safetensors_index, SafetensorsIndex};
use crate::{GgufMmap, SurgError, ValidationReport};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NormalizedTensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub byte_size: u64,
    pub rel_offset: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointSummary {
    pub format: String,
    pub alignment: Option<usize>,
    pub data_base: u64,
    pub total_tensor_bytes: u64,
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, NormalizedTensor>,
}

pub(crate) fn resolve_checkpoint_target(path: &Path) -> Result<PathBuf, SurgError> {
    if path.is_dir() {
        let idx = path.join("model.safetensors.index.json");
        if idx.is_file() {
            return Ok(idx);
        }
        let mut candidates = Vec::new();
        for entry in fs::read_dir(path).map_err(|e| SurgError::Io(e.to_string()))? {
            let p = entry.map_err(|e| SurgError::Io(e.to_string()))?.path();
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if p.is_file()
                && (name.ends_with(".gguf")
                    || name.ends_with(".safetensors")
                    || name.ends_with(".index.json"))
            {
                candidates.push(p);
            }
        }
        candidates.sort();
        if candidates.len() == 1 {
            return Ok(candidates.remove(0));
        }
        return Err(SurgError::InvalidArgument(format!(
            "directory '{}' must contain model.safetensors.index.json or a single checkpoint",
            path.display()
        )));
    }
    Ok(path.to_path_buf())
}

pub(crate) fn is_gguf_file(path: &Path) -> Result<bool, SurgError> {
    let mut f = File::open(path).map_err(|e| SurgError::Io(e.to_string()))?;
    let mut magic = [0u8; 4];
    if f.read_exact(&mut magic).is_err() {
        return Ok(false);
    }
    Ok(&magic == b"GGUF" || &magic == b"FUGG")
}

pub fn validate_checkpoint_with_options(
    path: &Path,
    strict_align: Option<usize>,
    page_align: Option<usize>,
) -> Result<ValidationReport, SurgError> {
    let target = resolve_checkpoint_target(path)?;
    let name = target.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if name.ends_with(".index.json") {
        return validate_safetensors_index(&target, strict_align.or(page_align));
    }
    if is_gguf_file(&target)? || name.ends_with(".gguf") {
        let mapped = GgufMmap::open(&target)?;
        let view = mapped.view()?;
        return Ok(view.validate_with_options(mapped.file_len(), strict_align, page_align));
    }
    let (view, file_len) = SafetensorsView::open_header(&target)?;
    Ok(view.validate_with_options(file_len, strict_align.or(page_align)))
}

pub fn validate_checkpoint_path(
    path: &Path,
    strict_align: Option<usize>,
) -> Result<ValidationReport, SurgError> {
    validate_checkpoint_with_options(path, strict_align, None)
}

pub fn inspect_checkpoint(path: &Path) -> Result<CheckpointSummary, SurgError> {
    let target = resolve_checkpoint_target(path)?;
    let name = target.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if name.ends_with(".index.json") {
        let idx = SafetensorsIndex::parse_file(&target)?;
        let parent = target.parent().unwrap_or_else(|| Path::new("."));
        let metadata = idx
            .metadata
            .iter()
            .map(|(k, v)| (k.clone(), v.to_string()))
            .collect();
        let shards: BTreeSet<&str> = idx.weight_map.values().map(String::as_str).collect();
        let mut tensors = BTreeMap::new();
        let mut total_bytes = 0u64;
        for shard in shards {
            let (view, _len) = SafetensorsView::open_header(&parent.join(shard))?;
            for t in view.tensors() {
                if idx.weight_map.get(&t.name).map(String::as_str) == Some(shard) {
                    let sz = t.data_offsets[1].saturating_sub(t.data_offsets[0]);
                    total_bytes = total_bytes.saturating_add(sz);
                    tensors.insert(
                        t.name.clone(),
                        NormalizedTensor {
                            name: t.name.clone(),
                            dtype: t.dtype.clone(),
                            shape: t.shape.clone(),
                            byte_size: sz,
                            rel_offset: t.data_offsets[0],
                        },
                    );
                }
            }
        }
        return Ok(CheckpointSummary {
            format: "safetensors-sharded".to_owned(),
            alignment: None,
            data_base: 0,
            total_tensor_bytes: total_bytes,
            metadata,
            tensors,
        });
    }
    if is_gguf_file(&target)? || name.ends_with(".gguf") {
        let mapped = GgufMmap::open(&target)?;
        let view = mapped.view()?;
        let data_base = view.data_base()?;
        let metadata = view
            .kvs()
            .iter()
            .map(|kv| (kv.key.to_owned(), kv.value.summary()))
            .collect();
        let mut tensors = BTreeMap::new();
        let mut total_bytes = 0u64;
        for t in view.tensors() {
            let sz = t
                .ggml_type
                .checked_tensor_bytes(t.name, t.n_dims, &t.ne)
                .map_err(|iss| SurgError::ValidationFailed(vec![iss]))?;
            total_bytes = total_bytes.saturating_add(sz);
            tensors.insert(
                t.name.to_owned(),
                NormalizedTensor {
                    name: t.name.to_owned(),
                    dtype: t.ggml_type.name().to_owned(),
                    shape: t.active_dims().to_vec(),
                    byte_size: sz,
                    rel_offset: t.rel_offset,
                },
            );
        }
        return Ok(CheckpointSummary {
            format: format!("gguf-v{}", view.version()),
            alignment: Some(view.alignment()),
            data_base,
            total_tensor_bytes: total_bytes,
            metadata,
            tensors,
        });
    }
    let (view, _len) = SafetensorsView::open_header(&target)?;
    let mut tensors = BTreeMap::new();
    let mut total_bytes = 0u64;
    for t in view.tensors() {
        let dw = safetensor_dtype_bytes(&t.dtype)
            .ok_or_else(|| SurgError::InvalidArgument(format!("unknown dtype '{}'", t.dtype)))?;
        let sz = t
            .shape
            .iter()
            .try_fold(dw, |acc, &d| acc.checked_mul(d))
            .ok_or(SurgError::ArithmeticOverflow("safetensors inspect size"))?;
        total_bytes = total_bytes.saturating_add(sz);
        tensors.insert(
            t.name.clone(),
            NormalizedTensor {
                name: t.name.clone(),
                dtype: t.dtype.clone(),
                shape: t.shape.clone(),
                byte_size: sz,
                rel_offset: t.data_offsets[0],
            },
        );
    }
    Ok(CheckpointSummary {
        format: "safetensors".to_owned(),
        alignment: None,
        data_base: view.data_base(),
        total_tensor_bytes: total_bytes,
        metadata: view.metadata().clone(),
        tensors,
    })
}

//! Structural KV, shape, quantization/dtype, and alignment comparator across checkpoints.

use crate::checkpoint::{inspect_checkpoint, CheckpointSummary};
use crate::SurgError;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvChange {
    pub key: String,
    pub left: String,
    pub right: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorDiff {
    pub name: String,
    pub left_dtype: String,
    pub right_dtype: String,
    pub left_shape: Vec<u64>,
    pub right_shape: Vec<u64>,
    pub left_bytes: u64,
    pub right_bytes: u64,
    pub transposed_equivalent: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffReport {
    pub identical: bool,
    pub left_format: String,
    pub right_format: String,
    pub alignment_change: Option<(Option<usize>, Option<usize>)>,
    pub kv_added: BTreeMap<String, String>,
    pub kv_removed: BTreeMap<String, String>,
    pub kv_changed: Vec<KvChange>,
    pub tensors_added: Vec<String>,
    pub tensors_removed: Vec<String>,
    pub tensor_diffs: Vec<TensorDiff>,
}

pub(crate) fn is_reversed_shape(left: &[u64], right: &[u64]) -> bool {
    left != right && left.len() > 1 && left.iter().copied().rev().eq(right.iter().copied())
}

pub fn diff_summaries(left: &CheckpointSummary, right: &CheckpointSummary) -> DiffReport {
    let alignment_change = if left.alignment != right.alignment {
        Some((left.alignment, right.alignment))
    } else {
        None
    };

    let mut kv_added = BTreeMap::new();
    let mut kv_removed = BTreeMap::new();
    let mut kv_changed = Vec::new();

    for (k, lv) in &left.metadata {
        match right.metadata.get(k) {
            Some(rv) if rv != lv => kv_changed.push(KvChange {
                key: k.clone(),
                left: lv.clone(),
                right: rv.clone(),
            }),
            None => {
                kv_removed.insert(k.clone(), lv.clone());
            }
            _ => {}
        }
    }
    for (k, rv) in &right.metadata {
        if !left.metadata.contains_key(k) {
            kv_added.insert(k.clone(), rv.clone());
        }
    }

    let mut tensors_added = Vec::new();
    let mut tensors_removed = Vec::new();
    let mut tensor_diffs = Vec::new();

    for (name, lt) in &left.tensors {
        match right.tensors.get(name) {
            None => tensors_removed.push(name.clone()),
            Some(rt) => {
                if lt.dtype != rt.dtype || lt.shape != rt.shape || lt.byte_size != rt.byte_size {
                    let transposed_equivalent = is_reversed_shape(&lt.shape, &rt.shape);
                    tensor_diffs.push(TensorDiff {
                        name: name.clone(),
                        left_dtype: lt.dtype.clone(),
                        right_dtype: rt.dtype.clone(),
                        left_shape: lt.shape.clone(),
                        right_shape: rt.shape.clone(),
                        left_bytes: lt.byte_size,
                        right_bytes: rt.byte_size,
                        transposed_equivalent,
                    });
                }
            }
        }
    }
    for name in right.tensors.keys() {
        if !left.tensors.contains_key(name) {
            tensors_added.push(name.clone());
        }
    }

    let identical = alignment_change.is_none()
        && kv_added.is_empty()
        && kv_removed.is_empty()
        && kv_changed.is_empty()
        && tensors_added.is_empty()
        && tensors_removed.is_empty()
        && tensor_diffs.is_empty();

    DiffReport {
        identical,
        left_format: left.format.clone(),
        right_format: right.format.clone(),
        alignment_change,
        kv_added,
        kv_removed,
        kv_changed,
        tensors_added,
        tensors_removed,
        tensor_diffs,
    }
}

pub fn diff_checkpoints(left: &Path, right: &Path) -> Result<DiffReport, SurgError> {
    let l_sum = inspect_checkpoint(left)?;
    let r_sum = inspect_checkpoint(right)?;
    Ok(diff_summaries(&l_sum, &r_sum))
}

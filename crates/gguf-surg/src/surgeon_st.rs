//! Safetensors metadata patcher and dry-run planner (in-place whitespace pad or streaming rewrite).

use crate::gguf_values::GgufType;
use crate::patch_dsl::{gguf_type_label, PatchDiffEntry, PatchOp, PatchPlan, PatchSpec};
use crate::safetensors::SafetensorsView;
use crate::surgeon::{kv_edits_to_spec, KvEdit, PatchReceipt};
use crate::surgeon_io::{
    commit_atomic_temp_with_mode, copy_range_streaming, create_atomic_temp, same_existing_file,
    STREAM_CHUNK_BYTES,
};
use crate::SurgError;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[derive(Clone)]
pub(crate) struct StSlice {
    pub src_path: PathBuf,
    pub abs_offset: u64,
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub byte_len: u64,
}

pub(crate) fn serialize_st_header(
    meta: &BTreeMap<String, String>,
    tensors: &[(StSlice, [u64; 2])],
) -> Result<Vec<u8>, SurgError> {
    let mut root = Map::new();
    if !meta.is_empty() {
        let mut m = Map::new();
        for (k, v) in meta {
            m.insert(k.clone(), Value::String(v.clone()));
        }
        root.insert("__metadata__".to_owned(), Value::Object(m));
    }
    for (t, offs) in tensors {
        root.insert(
            t.name.clone(),
            json!({ "dtype": t.dtype, "shape": t.shape, "data_offsets": [offs[0], offs[1]] }),
        );
    }
    serde_json::to_vec(&Value::Object(root)).map_err(|e| SurgError::JsonParse(e.to_string()))
}

struct StComputedPlan {
    old_hdr_len: usize,
    old_data_base: u64,
    file_len: u64,
    kv_before: usize,
    kv_after: usize,
    json_bytes: Vec<u8>,
    plan: PatchPlan,
}

fn compute_st_plan(
    src: &Path,
    dst: Option<&Path>,
    spec: &PatchSpec,
) -> Result<StComputedPlan, SurgError> {
    let (view, file_len) = SafetensorsView::open_header(src)?;
    let rep = view.validate(file_len);
    if !rep.valid {
        return Err(SurgError::ValidationFailed(rep.issues));
    }
    let old_hdr_len = view.header_len() as usize;
    let old_data_base = view.data_base();
    let orig_meta = view.metadata();
    let kv_before = orig_meta.len();
    let mut meta = orig_meta.clone();
    let mut origin_of: BTreeMap<String, Option<String>> = orig_meta
        .keys()
        .map(|k| (k.clone(), Some(k.clone())))
        .collect();

    for op in &spec.ops {
        match op {
            PatchOp::ExpectType { key, expected } => {
                if !meta.contains_key(key) {
                    return Err(SurgError::TypeMismatch {
                        key: key.clone(),
                        expected: gguf_type_label(*expected).to_owned(),
                        actual: "<missing>".to_owned(),
                    });
                }
                if *expected != GgufType::String {
                    return Err(SurgError::TypeMismatch {
                        key: key.clone(),
                        expected: gguf_type_label(*expected).to_owned(),
                        actual: "str".to_owned(),
                    });
                }
            }
            PatchOp::Set { key, value } => {
                if key.is_empty() {
                    return Err(SurgError::InvalidArgument("empty metadata key".to_owned()));
                }
                value.validate_finite()?;
                if spec.strict_types
                    && meta.contains_key(key)
                    && value.gguf_type() != GgufType::String
                {
                    return Err(SurgError::TypeMismatch {
                        key: key.clone(),
                        expected: "str".to_owned(),
                        actual: value.type_name().to_owned(),
                    });
                }
                meta.insert(key.clone(), value.summary());
                origin_of.entry(key.clone()).or_insert(None);
            }
            PatchOp::Delete { key } => {
                meta.remove(key);
                origin_of.remove(key);
            }
            PatchOp::Rename { from, to } => {
                if from.is_empty() || to.is_empty() || from == to {
                    return Err(SurgError::InvalidArgument(format!(
                        "invalid rename '{from}' -> '{to}'"
                    )));
                }
                if meta.contains_key(to) {
                    return Err(SurgError::DuplicateKey {
                        scope: "patch.rename",
                        key: to.clone(),
                    });
                }
                let val = meta.remove(from).ok_or_else(|| {
                    SurgError::InvalidArgument(format!("rename source key '{from}' not found"))
                })?;
                let orig = origin_of.remove(from).unwrap_or(None);
                meta.insert(to.clone(), val);
                origin_of.insert(to.clone(), orig);
            }
        }
    }

    let kv_after = meta.len();
    let mut sorted_tensors = view.tensors().to_vec();
    sorted_tensors.sort_by_key(|t| t.data_offsets[0]);
    let pairs: Vec<(StSlice, [u64; 2])> = sorted_tensors
        .into_iter()
        .map(|t| {
            let sz = t.data_offsets[1] - t.data_offsets[0];
            (
                StSlice {
                    src_path: src.to_path_buf(),
                    abs_offset: old_data_base + t.data_offsets[0],
                    name: t.name,
                    dtype: t.dtype,
                    shape: t.shape,
                    byte_len: sz,
                },
                t.data_offsets,
            )
        })
        .collect();
    let json_bytes = serialize_st_header(&meta, &pairs)?;
    let in_place_compatible_layout = json_bytes.len() <= old_hdr_len;
    let would_patch_in_place =
        dst.is_some_and(|d| same_existing_file(src, d)) && in_place_compatible_layout;
    let padded_len = if json_bytes.len() % 8 == 0 {
        json_bytes.len()
    } else {
        json_bytes.len() + (8 - (json_bytes.len() % 8))
    };
    let new_data_base = if would_patch_in_place {
        old_data_base
    } else {
        8 + padded_len as u64
    };
    let payload_len = file_len.saturating_sub(old_data_base);

    let mut surviving_origins: BTreeMap<String, bool> = BTreeMap::new();
    for orig in origin_of.values().flatten() {
        surviving_origins.insert(orig.clone(), true);
    }
    let mut diffs = Vec::new();
    for (k, v) in orig_meta {
        if !surviving_origins.contains_key(k) {
            diffs.push(PatchDiffEntry {
                action: "delete".to_owned(),
                key: k.clone(),
                old_type: Some("str".to_owned()),
                new_type: None,
                old_summary: Some(v.clone()),
                new_summary: None,
                renamed_from: None,
            });
        }
    }
    for (k, v) in &meta {
        match origin_of.get(k).and_then(|o| o.as_deref()) {
            None => diffs.push(PatchDiffEntry {
                action: "add".to_owned(),
                key: k.clone(),
                old_type: None,
                new_type: Some("str".to_owned()),
                old_summary: None,
                new_summary: Some(v.clone()),
                renamed_from: None,
            }),
            Some(orig) if orig != k => diffs.push(PatchDiffEntry {
                action: "rename".to_owned(),
                key: k.clone(),
                old_type: Some("str".to_owned()),
                new_type: Some("str".to_owned()),
                old_summary: orig_meta.get(orig).cloned(),
                new_summary: Some(v.clone()),
                renamed_from: Some(orig.to_owned()),
            }),
            Some(orig) if orig_meta.get(orig) != Some(v) => diffs.push(PatchDiffEntry {
                action: "modify".to_owned(),
                key: k.clone(),
                old_type: Some("str".to_owned()),
                new_type: Some("str".to_owned()),
                old_summary: orig_meta.get(orig).cloned(),
                new_summary: Some(v.clone()),
                renamed_from: None,
            }),
            Some(_) => {}
        }
    }

    let plan = PatchPlan {
        format: "safetensors".to_owned(),
        in_place_compatible_layout,
        would_patch_in_place,
        needs_repack: false,
        old_alignment: None,
        new_alignment: None,
        old_data_base,
        new_data_base,
        estimated_payload_bytes_copied: if would_patch_in_place { 0 } else { payload_len },
        kv_count_before: kv_before,
        kv_count_after: kv_after,
        diffs,
    };

    Ok(StComputedPlan {
        old_hdr_len,
        old_data_base,
        file_len,
        kv_before,
        kv_after,
        json_bytes,
        plan,
    })
}

pub(crate) fn plan_safetensors_patch(
    src: &Path,
    dst: Option<&Path>,
    spec: &PatchSpec,
) -> Result<PatchPlan, SurgError> {
    Ok(compute_st_plan(src, dst, spec)?.plan)
}

pub(crate) fn apply_safetensors_patch(
    src: &Path,
    dst: &Path,
    spec: &PatchSpec,
) -> Result<PatchReceipt, SurgError> {
    let mut computed = compute_st_plan(src, Some(dst), spec)?;
    if computed.plan.would_patch_in_place {
        computed.json_bytes.resize(computed.old_hdr_len, b' ');
        let mut f = OpenOptions::new()
            .write(true)
            .open(dst)
            .map_err(|e| SurgError::Io(e.to_string()))?;
        f.seek(SeekFrom::Start(0))
            .map_err(|e| SurgError::Io(e.to_string()))?;
        f.write_all(&(computed.old_hdr_len as u64).to_le_bytes())
            .map_err(|e| SurgError::Io(e.to_string()))?;
        f.write_all(&computed.json_bytes)
            .map_err(|e| SurgError::Io(e.to_string()))?;
        f.sync_all().map_err(|e| SurgError::Io(e.to_string()))?;
        return Ok(PatchReceipt {
            in_place: true,
            old_data_base: computed.old_data_base,
            new_data_base: computed.old_data_base,
            payload_bytes_copied: 0,
            kv_count_before: computed.kv_before,
            kv_count_after: computed.kv_after,
        });
    }

    let rem = computed.json_bytes.len() % 8;
    if rem != 0 {
        computed
            .json_bytes
            .resize(computed.json_bytes.len() + (8 - rem), b' ');
    }
    let new_data_base = 8 + computed.json_bytes.len() as u64;
    let payload_len = computed.file_len - computed.old_data_base;
    let mut tmp = create_atomic_temp(dst)?;
    tmp.as_file_mut()
        .write_all(&(computed.json_bytes.len() as u64).to_le_bytes())
        .map_err(|e| SurgError::Io(e.to_string()))?;
    tmp.as_file_mut()
        .write_all(&computed.json_bytes)
        .map_err(|e| SurgError::Io(e.to_string()))?;
    let mut src_f = File::open(src).map_err(|e| SurgError::Io(e.to_string()))?;
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES.min((payload_len as usize).max(4096))];
    copy_range_streaming(
        &mut src_f,
        computed.old_data_base,
        payload_len,
        tmp.as_file_mut(),
        &mut buf,
    )?;
    commit_atomic_temp_with_mode(tmp, dst, Some(src))?;
    Ok(PatchReceipt {
        in_place: false,
        old_data_base: computed.old_data_base,
        new_data_base,
        payload_bytes_copied: payload_len,
        kv_count_before: computed.kv_before,
        kv_count_after: computed.kv_after,
    })
}

pub fn patch_safetensors_metadata(
    src: &Path,
    dst: &Path,
    edits: &[KvEdit],
) -> Result<PatchReceipt, SurgError> {
    let spec = kv_edits_to_spec(edits);
    apply_safetensors_patch(src, dst, &spec)
}

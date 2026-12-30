//! Safetensors metadata patcher (in-place whitespace pad or streaming atomic rewrite).

use crate::safetensors::SafetensorsView;
use crate::surgeon::{KvEdit, PatchReceipt};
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

pub fn patch_safetensors_metadata(
    src: &Path,
    dst: &Path,
    edits: &[KvEdit],
) -> Result<PatchReceipt, SurgError> {
    let (view, file_len) = SafetensorsView::open_header(src)?;
    let rep = view.validate(file_len);
    if !rep.valid {
        return Err(SurgError::ValidationFailed(rep.issues));
    }
    let old_hdr_len = view.header_len() as usize;
    let old_data_base = view.data_base();
    let kv_before = view.metadata().len();
    let mut meta = view.metadata().clone();
    for e in edits {
        match e {
            KvEdit::SetString(k, v) => {
                meta.insert(k.clone(), v.clone());
            }
            KvEdit::SetU32(k, v) => {
                meta.insert(k.clone(), v.to_string());
            }
            KvEdit::SetF32(k, v) => {
                meta.insert(k.clone(), format!("{v:?}"));
            }
            KvEdit::SetBool(k, v) => {
                meta.insert(k.clone(), v.to_string());
            }
            KvEdit::Delete(k) => {
                meta.remove(k);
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
    let mut json_bytes = serialize_st_header(&meta, &pairs)?;

    if same_existing_file(src, dst) && json_bytes.len() <= old_hdr_len {
        json_bytes.resize(old_hdr_len, b' ');
        let mut f = OpenOptions::new()
            .write(true)
            .open(dst)
            .map_err(|e| SurgError::Io(e.to_string()))?;
        f.seek(SeekFrom::Start(0))
            .map_err(|e| SurgError::Io(e.to_string()))?;
        f.write_all(&(old_hdr_len as u64).to_le_bytes())
            .map_err(|e| SurgError::Io(e.to_string()))?;
        f.write_all(&json_bytes)
            .map_err(|e| SurgError::Io(e.to_string()))?;
        f.sync_all().map_err(|e| SurgError::Io(e.to_string()))?;
        return Ok(PatchReceipt {
            in_place: true,
            old_data_base,
            new_data_base: old_data_base,
            payload_bytes_copied: 0,
            kv_count_before: kv_before,
            kv_count_after: kv_after,
        });
    }

    let rem = json_bytes.len() % 8;
    if rem != 0 {
        json_bytes.resize(json_bytes.len() + (8 - rem), b' ');
    }
    let new_data_base = 8 + json_bytes.len() as u64;
    let payload_len = file_len - old_data_base;
    let mut tmp = create_atomic_temp(dst)?;
    tmp.as_file_mut()
        .write_all(&(json_bytes.len() as u64).to_le_bytes())
        .map_err(|e| SurgError::Io(e.to_string()))?;
    tmp.as_file_mut()
        .write_all(&json_bytes)
        .map_err(|e| SurgError::Io(e.to_string()))?;
    let mut src_f = File::open(src).map_err(|e| SurgError::Io(e.to_string()))?;
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES.min((payload_len as usize).max(4096))];
    copy_range_streaming(
        &mut src_f,
        old_data_base,
        payload_len,
        tmp.as_file_mut(),
        &mut buf,
    )?;
    commit_atomic_temp_with_mode(tmp, dst, Some(src))?;
    Ok(PatchReceipt {
        in_place: false,
        old_data_base,
        new_data_base,
        payload_bytes_copied: payload_len,
        kv_count_before: kv_before,
        kv_count_after: kv_after,
    })
}

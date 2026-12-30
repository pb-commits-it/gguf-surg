//! Bounded-RSS Safetensors shard splitter, resharder, and `index.json` merger.

use crate::safetensors::SafetensorsView;
use crate::safetensors_index::{validate_safetensors_index, SafetensorsIndex};
use crate::surgeon::ShardManifest;
use crate::surgeon_io::{
    commit_atomic_temp_with_mode, copy_range_streaming, create_atomic_temp, STREAM_CHUNK_BYTES,
};
use crate::surgeon_st::{serialize_st_header, StSlice};
use crate::SurgError;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

fn collect_st_slices(
    inputs: &[PathBuf],
) -> Result<(BTreeMap<String, String>, Vec<StSlice>), SurgError> {
    let mut meta = BTreeMap::new();
    let mut slices = Vec::new();
    let mut seen = HashSet::new();
    for (idx, p) in inputs.iter().enumerate() {
        let (view, flen) = SafetensorsView::open_header(p)?;
        let rep = view.validate(flen);
        if !rep.valid {
            return Err(SurgError::ValidationFailed(rep.issues));
        }
        if idx == 0 {
            meta = view.metadata().clone();
        }
        let mut ts = view.tensors().to_vec();
        ts.sort_by_key(|t| t.data_offsets[0]);
        for t in ts {
            if !seen.insert(t.name.clone()) {
                return Err(SurgError::DuplicateKey {
                    scope: "safetensors.merge",
                    key: t.name,
                });
            }
            let sz = t.data_offsets[1] - t.data_offsets[0];
            slices.push(StSlice {
                src_path: p.clone(),
                abs_offset: view.data_base() + t.data_offsets[0],
                name: t.name,
                dtype: t.dtype,
                shape: t.shape,
                byte_len: sz,
            });
        }
    }
    Ok((meta, slices))
}

fn write_st_shard(
    dst: &Path,
    meta: &BTreeMap<String, String>,
    slices: &[StSlice],
    buf: &mut [u8],
) -> Result<u64, SurgError> {
    let mut off = 0u64;
    let pairs: Vec<(StSlice, [u64; 2])> = slices
        .iter()
        .map(|s| {
            let start = off;
            off += s.byte_len;
            (s.clone(), [start, off])
        })
        .collect();
    let mut json_bytes = serialize_st_header(meta, &pairs)?;
    let rem = json_bytes.len() % 8;
    if rem != 0 {
        json_bytes.resize(json_bytes.len() + (8 - rem), b' ');
    }
    let mut tmp = create_atomic_temp(dst)?;
    tmp.as_file_mut()
        .write_all(&(json_bytes.len() as u64).to_le_bytes())
        .map_err(|e| SurgError::Io(e.to_string()))?;
    tmp.as_file_mut()
        .write_all(&json_bytes)
        .map_err(|e| SurgError::Io(e.to_string()))?;
    let mut open_src: Option<(PathBuf, File)> = None;
    for (s, _) in &pairs {
        if open_src
            .as_ref()
            .map(|(p, _)| p != &s.src_path)
            .unwrap_or(true)
        {
            let f = File::open(&s.src_path).map_err(|e| SurgError::Io(e.to_string()))?;
            open_src = Some((s.src_path.clone(), f));
        }
        let src_file = &mut open_src.as_mut().expect("open").1;
        copy_range_streaming(src_file, s.abs_offset, s.byte_len, tmp.as_file_mut(), buf)?;
    }
    let mode_ref = slices.first().map(|s| s.src_path.as_path());
    commit_atomic_temp_with_mode(tmp, dst, mode_ref)?;
    Ok(off)
}

pub(crate) fn reshard_safetensors(
    inputs: &[PathBuf],
    out_dir: &Path,
    max_shard_bytes: u64,
) -> Result<ShardManifest, SurgError> {
    if max_shard_bytes == 0 {
        return Err(SurgError::InvalidArgument(
            "max_shard_bytes must be > 0".to_owned(),
        ));
    }
    let (meta, all_slices) = collect_st_slices(inputs)?;
    fs::create_dir_all(out_dir).map_err(|e| SurgError::Io(e.to_string()))?;
    let mut groups: Vec<Vec<StSlice>> = Vec::new();
    let (mut cur, mut cur_sz) = (Vec::new(), 64u64);
    for s in &all_slices {
        let est = 64 + s.name.len() as u64 + s.byte_len;
        if !cur.is_empty() && cur_sz + est > max_shard_bytes {
            groups.push(std::mem::take(&mut cur));
            cur_sz = 64;
        }
        cur_sz += est;
        cur.push(s.clone());
    }
    if !cur.is_empty() || groups.is_empty() {
        groups.push(cur);
    }
    let max_t = all_slices.iter().map(|s| s.byte_len).max().unwrap_or(4096) as usize;
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES.min(max_t.max(4096))];
    let (mut shards, mut weight_map, mut total_bytes) = (Vec::new(), BTreeMap::new(), 0u64);
    for (i, grp) in groups.iter().enumerate() {
        let fname = format!("model-{:05}-of-{:05}.safetensors", i + 1, groups.len());
        for s in grp {
            weight_map.insert(s.name.clone(), fname.clone());
        }
        let dst = out_dir.join(&fname);
        total_bytes += write_st_shard(&dst, &meta, grp, &mut buf)?;
        shards.push(dst);
    }
    let idx_path = out_dir.join("model.safetensors.index.json");
    let idx_json = serde_json::to_vec_pretty(&json!({
        "metadata": { "total_size": total_bytes },
        "weight_map": weight_map,
    }))
    .map_err(|e| SurgError::JsonParse(e.to_string()))?;
    let mut idx_tmp = create_atomic_temp(&idx_path)?;
    idx_tmp
        .as_file_mut()
        .write_all(&idx_json)
        .map_err(|e| SurgError::Io(e.to_string()))?;
    commit_atomic_temp_with_mode(idx_tmp, &idx_path, inputs.first().map(PathBuf::as_path))?;
    Ok(ShardManifest {
        format: "safetensors-sharded".to_owned(),
        shards,
        index_path: Some(idx_path),
        tensor_count: all_slices.len(),
        total_tensor_bytes: total_bytes,
    })
}

pub(crate) fn merge_safetensors_index(index_path: &Path, dst: &Path) -> Result<PathBuf, SurgError> {
    let rep = validate_safetensors_index(index_path, None)?;
    if !rep.valid {
        return Err(SurgError::ValidationFailed(rep.issues));
    }
    let idx = SafetensorsIndex::parse_file(index_path)?;
    let parent = index_path.parent().unwrap_or_else(|| Path::new("."));
    let shard_names: BTreeSet<&str> = idx.weight_map.values().map(String::as_str).collect();
    let shard_paths: Vec<PathBuf> = shard_names.into_iter().map(|s| parent.join(s)).collect();
    let (meta, all_slices) = collect_st_slices(&shard_paths)?;
    let max_t = all_slices.iter().map(|s| s.byte_len).max().unwrap_or(4096) as usize;
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES.min(max_t.max(4096))];
    write_st_shard(dst, &meta, &all_slices, &mut buf)?;
    Ok(dst.to_path_buf())
}

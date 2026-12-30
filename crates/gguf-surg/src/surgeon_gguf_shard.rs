//! Bounded-RSS GGUF shard splitter, merger, and resharder preserving tensor alignment.

use crate::gguf_validate::align_up;
use crate::surgeon::ShardManifest;
use crate::surgeon_gguf_enc::{
    encode_kv_i32, encode_kv_u16, parse_one_shard, write_gguf_file_header, write_gguf_file_payload,
    OwnedTensorSpec, ParsedShard,
};
use crate::surgeon_io::STREAM_CHUNK_BYTES;
use crate::SurgError;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

struct GgufInputs {
    version: u32,
    alignment: usize,
    base_kvs: Vec<(String, Vec<u8>)>,
    all_tensors: Vec<OwnedTensorSpec>,
}

fn collect_gguf_inputs(inputs: &[PathBuf], require_split: bool) -> Result<GgufInputs, SurgError> {
    if inputs.is_empty() {
        return Err(SurgError::InvalidArgument(
            "empty GGUF input list".to_owned(),
        ));
    }
    let mut shards: Vec<ParsedShard> = inputs
        .iter()
        .map(|p| parse_one_shard(p))
        .collect::<Result<_, _>>()?;
    let any_split = shards
        .iter()
        .any(|s| s.split_no.is_some() || s.split_count.is_some() || s.split_tensors.is_some());
    let mut exp_tensors: Option<usize> = None;

    if any_split || (require_split && shards.len() > 1) {
        let count = shards[0]
            .split_count
            .ok_or_else(|| SurgError::InvalidArgument("missing split.count".to_owned()))?;
        let t_tot = shards[0]
            .split_tensors
            .ok_or_else(|| SurgError::InvalidArgument("missing split.tensors.count".to_owned()))?;
        if count != shards.len() {
            return Err(SurgError::InvalidArgument(format!(
                "expected {count} GGUF shards, got {}",
                shards.len()
            )));
        }
        if shards.iter().any(|s| {
            s.split_count != Some(count) || s.split_tensors != Some(t_tot) || s.split_no.is_none()
        }) {
            return Err(SurgError::InvalidArgument(
                "inconsistent GGUF split.* metadata".to_owned(),
            ));
        }
        shards.sort_by_key(|s| s.split_no.unwrap_or(usize::MAX));
        for (i, s) in shards.iter().enumerate() {
            if s.split_no != Some(i) {
                return Err(SurgError::InvalidArgument(format!(
                    "missing GGUF shard split.no={i}"
                )));
            }
        }
        exp_tensors = Some(t_tot);
    }

    let version = shards[0].version;
    let alignment = shards[0].alignment;
    let base_kvs = std::mem::take(&mut shards[0].kvs);
    let (mut all_tensors, mut seen) = (Vec::new(), HashSet::new());
    for s in shards {
        for spec in s.tensors {
            if !seen.insert(spec.name.clone()) {
                return Err(SurgError::DuplicateKey {
                    scope: "gguf.merge",
                    key: spec.name,
                });
            }
            all_tensors.push(spec);
        }
    }
    if exp_tensors.is_some_and(|exp| all_tensors.len() != exp) {
        return Err(SurgError::InvalidArgument(
            "merged tensor count != split.tensors.count".to_owned(),
        ));
    }
    Ok(GgufInputs {
        version,
        alignment,
        base_kvs,
        all_tensors,
    })
}

pub(crate) fn reshard_gguf(
    inputs: &[PathBuf],
    out_dir: &Path,
    max_shard_bytes: u64,
    stem: &str,
) -> Result<ShardManifest, SurgError> {
    if max_shard_bytes == 0 {
        return Err(SurgError::InvalidArgument(
            "max_shard_bytes must be > 0".to_owned(),
        ));
    }
    let GgufInputs {
        version,
        alignment,
        base_kvs,
        all_tensors,
    } = collect_gguf_inputs(inputs, false)?;
    fs::create_dir_all(out_dir).map_err(|e| SurgError::Io(e.to_string()))?;
    let core_kvs: Vec<Vec<u8>> = base_kvs
        .iter()
        .filter(|(k, _)| k == "general.alignment" || k == "general.architecture")
        .map(|(_, v)| v.clone())
        .collect();
    let full_sz: usize = base_kvs.iter().map(|(_, v)| v.len()).sum::<usize>() + 96;
    let core_sz: usize = core_kvs.iter().map(|v| v.len()).sum::<usize>() + 96;

    let (mut groups, mut cur, mut desc_sz, mut end) = (Vec::new(), Vec::new(), 24 + full_sz, 0u64);
    for t in &all_tensors {
        let dsz = 24 + t.name.len() + (t.n_dims as usize) * 8;
        let next_end = align_up(end, alignment as u64)? + t.byte_len;
        let next_hdr = align_up((desc_sz + dsz) as u64, alignment as u64)?;
        if !cur.is_empty() && next_hdr + next_end > max_shard_bytes {
            groups.push(std::mem::take(&mut cur));
            desc_sz = 24 + core_sz;
            end = 0;
        }
        end = align_up(end, alignment as u64)? + t.byte_len;
        desc_sz += dsz;
        cur.push(t.clone());
    }
    if !cur.is_empty() || groups.is_empty() {
        groups.push(cur);
    }

    let shard_count = u16::try_from(groups.len())
        .map_err(|_| SurgError::InvalidArgument("too many shards".to_owned()))?;
    let total_t = i32::try_from(all_tensors.len())
        .map_err(|_| SurgError::InvalidArgument("too many tensors".to_owned()))?;
    let max_t = all_tensors.iter().map(|t| t.byte_len).max().unwrap_or(4096) as usize;
    let buf_len = STREAM_CHUNK_BYTES.min(max_t.max(4096));
    let mut base_kvs = Some(base_kvs);
    let mut buf: Option<Vec<u8>> = None;
    let (mut shard_paths, mut total_bytes) = (Vec::with_capacity(groups.len()), 0u64);

    for (idx, grp) in groups.iter().enumerate() {
        let split_extra: Vec<Vec<u8>> = if groups.len() > 1 {
            vec![
                encode_kv_u16("split.no", idx as u16),
                encode_kv_u16("split.count", shard_count),
                encode_kv_i32("split.tensors.count", total_t),
            ]
        } else {
            Vec::new()
        };
        let dst = out_dir.join(format!("{stem}-{:05}-of-{:05}.gguf", idx + 1, groups.len()));
        let (tmp, rel_offsets) = {
            let mut kv_refs: Vec<&[u8]> = if idx == 0 {
                base_kvs
                    .as_ref()
                    .expect("base_kvs retained for shard 0")
                    .iter()
                    .map(|(_, v)| v.as_slice())
                    .collect()
            } else {
                core_kvs.iter().map(Vec::as_slice).collect()
            };
            kv_refs.extend(split_extra.iter().map(Vec::as_slice));
            write_gguf_file_header(&dst, version, alignment, &kv_refs, grp)?
        };
        // Release full metadata KVs immediately after shard 0's header is flushed so they never
        // overlap in memory with the 8 MiB payload stream buffer.
        if idx == 0 {
            base_kvs = None;
        }
        let stream_buf = buf.get_or_insert_with(|| vec![0u8; buf_len]);
        total_bytes += write_gguf_file_payload(tmp, &dst, grp, &rel_offsets, stream_buf)?;
        shard_paths.push(dst);
    }
    Ok(ShardManifest {
        format: format!("gguf-v{version}"),
        shards: shard_paths,
        index_path: None,
        tensor_count: all_tensors.len(),
        total_tensor_bytes: total_bytes,
    })
}

pub(crate) fn merge_gguf_shards(shards: &[PathBuf], dst: &Path) -> Result<PathBuf, SurgError> {
    let GgufInputs {
        version,
        alignment,
        base_kvs,
        all_tensors,
    } = collect_gguf_inputs(shards, true)?;
    let (tmp, rel_offsets) = {
        let kv_refs: Vec<&[u8]> = base_kvs.iter().map(|(_, v)| v.as_slice()).collect();
        write_gguf_file_header(dst, version, alignment, &kv_refs, &all_tensors)?
    };
    drop(base_kvs);
    let max_t = all_tensors.iter().map(|t| t.byte_len).max().unwrap_or(4096) as usize;
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES.min(max_t.max(4096))];
    write_gguf_file_payload(tmp, dst, &all_tensors, &rel_offsets, &mut buf)?;
    Ok(dst.to_path_buf())
}

//! Bounded-RSS GGUF shard splitter, merger, and resharder preserving tensor alignment.

use crate::gguf_validate::align_up;
use crate::surgeon::ShardManifest;
use crate::surgeon_gguf_enc::{
    encode_kv_i32, encode_kv_u16, parse_one_shard, tensor_desc_wire_len, write_gguf_file_header,
    write_gguf_file_payload, OwnedTensorSpec, ParsedShard,
};
use crate::surgeon_io::STREAM_CHUNK_BYTES;
use crate::SurgError;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

pub(crate) struct GgufInputs {
    pub version: u32,
    pub alignment: usize,
    pub shard0_path: PathBuf,
    pub base_kvs: Vec<(String, Vec<u8>)>,
    pub all_tensors: Vec<OwnedTensorSpec>,
}

pub(crate) fn collect_gguf_inputs(
    inputs: &[PathBuf],
    require_split: bool,
) -> Result<GgufInputs, SurgError> {
    if inputs.is_empty() {
        return Err(SurgError::InvalidArgument(
            "empty GGUF input list".to_owned(),
        ));
    }
    let mut shards: Vec<(PathBuf, ParsedShard)> = inputs
        .iter()
        .map(|p| parse_one_shard(p).map(|s| (p.clone(), s)))
        .collect::<Result<_, _>>()?;
    let any_split = shards
        .iter()
        .any(|(_, s)| s.split_no.is_some() || s.split_count.is_some() || s.split_tensors.is_some());
    let mut exp_tensors: Option<usize> = None;

    if any_split || (require_split && shards.len() > 1) {
        let count = shards[0]
            .1
            .split_count
            .ok_or_else(|| SurgError::InvalidArgument("missing split.count".to_owned()))?;
        let t_tot = shards[0]
            .1
            .split_tensors
            .ok_or_else(|| SurgError::InvalidArgument("missing split.tensors.count".to_owned()))?;
        if count != shards.len() {
            return Err(SurgError::InvalidArgument(format!(
                "expected {count} GGUF shards, got {}",
                shards.len()
            )));
        }
        if shards.iter().any(|(_, s)| {
            s.split_count != Some(count) || s.split_tensors != Some(t_tot) || s.split_no.is_none()
        }) {
            return Err(SurgError::InvalidArgument(
                "inconsistent GGUF split.* metadata".to_owned(),
            ));
        }
        shards.sort_by_key(|(_, s)| s.split_no.unwrap_or(usize::MAX));
        for (i, (_, s)) in shards.iter().enumerate() {
            if s.split_no != Some(i) {
                return Err(SurgError::InvalidArgument(format!(
                    "missing GGUF shard split.no={i}"
                )));
            }
        }
        exp_tensors = Some(t_tot);
    }

    let shard0_path = shards[0].0.clone();
    let version = shards[0].1.version;
    let alignment = shards[0].1.alignment;
    let base_kvs = std::mem::take(&mut shards[0].1.kvs);
    let (mut all_tensors, mut seen) = (Vec::new(), HashSet::new());
    for (_, s) in shards {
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
        shard0_path,
        base_kvs,
        all_tensors,
    })
}

fn checked_shard_step(
    cur_end: u64,
    cur_desc_sz: u64,
    tensor_desc_len: u64,
    tensor_byte_len: u64,
    alignment: u64,
) -> Result<(u64, u64, u64), SurgError> {
    let aligned_end = align_up(cur_end, alignment)?;
    let next_end = aligned_end
        .checked_add(tensor_byte_len)
        .ok_or(SurgError::ArithmeticOverflow("reshard tensor end"))?;
    let next_desc_sz = cur_desc_sz
        .checked_add(tensor_desc_len)
        .ok_or(SurgError::ArithmeticOverflow("reshard header desc size"))?;
    let next_hdr = align_up(next_desc_sz, alignment)?;
    let next_total = next_hdr
        .checked_add(next_end)
        .ok_or(SurgError::ArithmeticOverflow("reshard total shard size"))?;
    Ok((next_end, next_desc_sz, next_total))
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
        shard0_path: _,
        base_kvs,
        all_tensors,
    } = collect_gguf_inputs(inputs, false)?;
    fs::create_dir_all(out_dir).map_err(|e| SurgError::Io(e.to_string()))?;
    let core_kvs: Vec<Vec<u8>> = base_kvs
        .iter()
        .filter(|(k, _)| k == "general.alignment" || k == "general.architecture")
        .map(|(_, v)| v.clone())
        .collect();
    let full_sz = base_kvs
        .iter()
        .try_fold(96u64, |acc, (_, v)| acc.checked_add(v.len() as u64))
        .ok_or(SurgError::ArithmeticOverflow("reshard full kv size"))?;
    let core_sz = core_kvs
        .iter()
        .try_fold(96u64, |acc, v| acc.checked_add(v.len() as u64))
        .ok_or(SurgError::ArithmeticOverflow("reshard core kv size"))?;

    let mut desc_sz = 24u64
        .checked_add(full_sz)
        .ok_or(SurgError::ArithmeticOverflow("reshard initial desc_sz"))?;
    let core_base_desc_sz = 24u64
        .checked_add(core_sz)
        .ok_or(SurgError::ArithmeticOverflow("reshard core desc_sz"))?;
    let (mut groups, mut cur, mut end) = (Vec::new(), Vec::new(), 0u64);
    for t in &all_tensors {
        let dsz = tensor_desc_wire_len(t);
        let (next_end, next_desc_sz, next_total) =
            checked_shard_step(end, desc_sz, dsz, t.byte_len, alignment as u64)?;
        if !cur.is_empty() && next_total > max_shard_bytes {
            groups.push(std::mem::take(&mut cur));
            desc_sz = core_base_desc_sz;
            end = 0;
            let (fresh_end, fresh_desc_sz, _) =
                checked_shard_step(end, desc_sz, dsz, t.byte_len, alignment as u64)?;
            end = fresh_end;
            desc_sz = fresh_desc_sz;
        } else {
            end = next_end;
            desc_sz = next_desc_sz;
        }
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
        shard0_path: _,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_shard_step_rejects_u64_overflows_in_release() {
        assert!(matches!(
            checked_shard_step(u64::MAX - 64, 64, 32, 128, 32),
            Err(SurgError::ArithmeticOverflow(_))
        ));
        assert!(matches!(
            checked_shard_step(0, u64::MAX - 16, 32, 64, 32),
            Err(SurgError::ArithmeticOverflow(_))
        ));
        assert!(matches!(
            checked_shard_step(u64::MAX - 1024, 2048, 64, 32, 32),
            Err(SurgError::ArithmeticOverflow(_))
        ));
    }
}

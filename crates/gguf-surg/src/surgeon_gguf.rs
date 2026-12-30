//! Zero-weight-alloc GGUF metadata patcher (in-place within padding or streaming atomic rewrite).

use crate::gguf_types::DEFAULT_GGUF_ALIGNMENT;
use crate::gguf_validate::align_up;
use crate::surgeon::{KvEdit, PatchReceipt};
use crate::surgeon_gguf_enc::{
    encode_kv_edit, tensor_desc_wire_len, write_all_io, write_tensor_desc, write_zero_pad,
    OwnedTensorSpec,
};
use crate::surgeon_io::{
    commit_atomic_temp_with_mode, copy_range_streaming, create_atomic_temp, same_existing_file,
    write_zeros, STREAM_CHUNK_BYTES,
};
use crate::{GgufMmap, SurgError};
use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

const HEADER_WRITE_BUF_BYTES: usize = 64 * 1024;

enum KvSource {
    Original(usize, usize),
    Encoded(Vec<u8>),
}

impl KvSource {
    fn byte_len(&self) -> usize {
        match self {
            Self::Original(start, end) => end - start,
            Self::Encoded(bytes) => bytes.len(),
        }
    }
}

pub fn patch_gguf_metadata(
    src: &Path,
    dst: &Path,
    edits: &[KvEdit],
) -> Result<PatchReceipt, SurgError> {
    let mapped = GgufMmap::open(src)?;
    let file_len = mapped.file_len();
    let view = mapped.view()?;
    let report = view.validate(file_len);
    if !report.valid {
        return Err(SurgError::ValidationFailed(report.issues));
    }

    let version = view.version();
    let old_alignment = view.alignment();
    let old_data_base = view.data_base()?;
    let kv_count_before = view.kvs().len();

    let mut tensors: Vec<OwnedTensorSpec> = view
        .tensors()
        .iter()
        .map(|t| {
            let byte_len = t
                .ggml_type
                .checked_tensor_bytes(t.name, t.n_dims, &t.ne)
                .expect("validated");
            OwnedTensorSpec {
                src_path: src.to_path_buf(),
                abs_src_offset: old_data_base + t.rel_offset,
                name: t.name.to_owned(),
                n_dims: t.n_dims,
                ne: t.ne,
                ggml_type: t.ggml_type,
                rel_offset: t.rel_offset,
                byte_len,
            }
        })
        .collect();

    let mut final_edit_map: HashMap<String, &KvEdit> = HashMap::new();
    let mut edit_order: Vec<String> = Vec::new();
    for e in edits {
        let key = e.key().to_owned();
        if !final_edit_map.contains_key(&key) {
            edit_order.push(key.clone());
        }
        final_edit_map.insert(key, e);
    }

    let mut new_alignment = old_alignment;
    if let Some(ae) = final_edit_map.get("general.alignment") {
        match ae {
            KvEdit::SetU32(_, a) if *a >= 8 && a.is_power_of_two() && *a <= (1 << 20) => {
                new_alignment = *a as usize;
            }
            KvEdit::SetU32(_, a) => return Err(SurgError::InvalidAlignment(*a as u64)),
            KvEdit::Delete(_) => new_alignment = DEFAULT_GGUF_ALIGNMENT,
            _ => return Err(SurgError::InvalidAlignment(0)),
        }
    }

    let mut kv_plan: Vec<KvSource> = Vec::with_capacity(view.kvs().len() + edit_order.len());
    let mut seen_keys: HashSet<&str> = HashSet::with_capacity(view.kvs().len());
    for kv in view.kvs() {
        seen_keys.insert(kv.key);
        match final_edit_map.get(kv.key) {
            Some(KvEdit::Delete(_)) => continue,
            Some(ed) => kv_plan.push(KvSource::Encoded(encode_kv_edit(kv.key, ed))),
            None => kv_plan.push(KvSource::Original(kv.raw_range.0, kv.raw_range.1)),
        }
    }
    for k in &edit_order {
        if !seen_keys.contains(k.as_str()) {
            if let Some(ed) = final_edit_map.get(k) {
                if !matches!(ed, KvEdit::Delete(_)) {
                    kv_plan.push(KvSource::Encoded(encode_kv_edit(k, ed)));
                }
            }
        }
    }
    let kv_count_after = kv_plan.len();

    let needs_repack = new_alignment != old_alignment
        && tensors
            .iter()
            .any(|t| t.rel_offset % (new_alignment as u64) != 0);
    if needs_repack {
        tensors.sort_by_key(|t| t.rel_offset);
    }

    let mut repacked_offsets = Vec::with_capacity(tensors.len());
    let mut cur_rel = 0u64;
    for t in &tensors {
        let rel = if needs_repack {
            let aligned = align_up(cur_rel, new_alignment as u64)?;
            cur_rel = aligned
                .checked_add(t.byte_len)
                .ok_or(SurgError::ArithmeticOverflow("repack tensor offset"))?;
            aligned
        } else {
            t.rel_offset
        };
        repacked_offsets.push(rel);
    }

    let mut new_hdr_unpadded = 24u64;
    for item in &kv_plan {
        new_hdr_unpadded = new_hdr_unpadded
            .checked_add(item.byte_len() as u64)
            .ok_or(SurgError::ArithmeticOverflow("patched header kv len"))?;
    }
    for t in &tensors {
        new_hdr_unpadded = new_hdr_unpadded
            .checked_add(tensor_desc_wire_len(t))
            .ok_or(SurgError::ArithmeticOverflow("patched header tensor len"))?;
    }
    let new_data_base = if tensors.is_empty() {
        new_hdr_unpadded
    } else {
        align_up(new_hdr_unpadded, new_alignment as u64)?
    };
    let pad_bytes = new_data_base - new_hdr_unpadded;

    if !needs_repack
        && same_existing_file(src, dst)
        && new_alignment == old_alignment
        && new_data_base == old_data_base
    {
        // Copy out only the surviving KVs, then unmap before overwriting the file in place.
        let orig_hdr = mapped.header_bytes();
        let in_place_kvs: Vec<Vec<u8>> = kv_plan
            .into_iter()
            .map(|src_kv| match src_kv {
                KvSource::Original(s, e) => orig_hdr[s..e].to_vec(),
                KvSource::Encoded(bytes) => bytes,
            })
            .collect();
        drop(seen_keys);
        drop(view);
        drop(mapped);

        let mut f = OpenOptions::new()
            .write(true)
            .open(dst)
            .map_err(|e| SurgError::Io(e.to_string()))?;
        f.seek(SeekFrom::Start(0))
            .map_err(|e| SurgError::Io(e.to_string()))?;
        {
            let mut w = BufWriter::with_capacity(HEADER_WRITE_BUF_BYTES, &mut f);
            write_all_io(&mut w, b"GGUF")?;
            write_all_io(&mut w, &version.to_le_bytes())?;
            write_all_io(&mut w, &(tensors.len() as u64).to_le_bytes())?;
            write_all_io(&mut w, &(kv_count_after as u64).to_le_bytes())?;
            for raw_kv in &in_place_kvs {
                write_all_io(&mut w, raw_kv)?;
            }
            for (t, &rel) in tensors.iter().zip(&repacked_offsets) {
                write_tensor_desc(&mut w, t, rel)?;
            }
            write_zero_pad(&mut w, pad_bytes)?;
            w.flush().map_err(|e| SurgError::Io(e.to_string()))?;
        }
        f.sync_all().map_err(|e| SurgError::Io(e.to_string()))?;
        return Ok(PatchReceipt {
            in_place: true,
            old_data_base,
            new_data_base,
            payload_bytes_copied: 0,
            kv_count_before,
            kv_count_after,
        });
    }

    let mut tmp = create_atomic_temp(dst)?;
    {
        let orig_hdr = mapped.header_bytes();
        let mut w = BufWriter::with_capacity(HEADER_WRITE_BUF_BYTES, tmp.as_file_mut());
        write_all_io(&mut w, b"GGUF")?;
        write_all_io(&mut w, &version.to_le_bytes())?;
        write_all_io(&mut w, &(tensors.len() as u64).to_le_bytes())?;
        write_all_io(&mut w, &(kv_count_after as u64).to_le_bytes())?;
        for item in &kv_plan {
            match item {
                KvSource::Original(s, e) => write_all_io(&mut w, &orig_hdr[*s..*e])?,
                KvSource::Encoded(bytes) => write_all_io(&mut w, bytes)?,
            }
        }
        for (t, &rel) in tensors.iter().zip(&repacked_offsets) {
            write_tensor_desc(&mut w, t, rel)?;
        }
        write_zero_pad(&mut w, pad_bytes)?;
        w.flush().map_err(|e| SurgError::Io(e.to_string()))?;
    }
    // Unmap the source header before allocating the 8 MiB streaming payload buffer.
    drop(kv_plan);
    drop(seen_keys);
    drop(view);
    drop(mapped);

    let mut src_file = File::open(src).map_err(|e| SurgError::Io(e.to_string()))?;
    let payload_len = file_len.saturating_sub(old_data_base);
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES.min((payload_len as usize).max(4096))];
    let mut copied = 0u64;

    if !needs_repack {
        copy_range_streaming(
            &mut src_file,
            old_data_base,
            payload_len,
            tmp.as_file_mut(),
            &mut buf,
        )?;
        copied = payload_len;
    } else {
        let mut written_rel = 0u64;
        for (t, &new_rel) in tensors.iter().zip(&repacked_offsets) {
            if new_rel > written_rel {
                write_zeros(tmp.as_file_mut(), new_rel - written_rel)?;
            }
            copy_range_streaming(
                &mut src_file,
                t.abs_src_offset,
                t.byte_len,
                tmp.as_file_mut(),
                &mut buf,
            )?;
            written_rel = new_rel + t.byte_len;
            copied += t.byte_len;
        }
    }

    commit_atomic_temp_with_mode(tmp, dst, Some(src))?;
    Ok(PatchReceipt {
        in_place: false,
        old_data_base,
        new_data_base,
        payload_bytes_copied: copied,
        kv_count_before,
        kv_count_after,
    })
}

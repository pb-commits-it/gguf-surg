//! Zero-weight-alloc GGUF metadata patcher (in-place within padding or streaming atomic rewrite).

use crate::patch_dsl::PatchSpec;
use crate::surgeon::{kv_edits_to_spec, KvEdit, PatchReceipt};
use crate::surgeon_gguf_enc::{write_all_io, write_tensor_desc, write_zero_pad};
use crate::surgeon_gguf_plan::{compute_gguf_patch_plan, PlannedKvSource};
use crate::surgeon_io::{
    commit_atomic_temp_with_mode, copy_range_streaming, create_atomic_temp, write_zeros,
    STREAM_CHUNK_BYTES,
};
use crate::{GgufMmap, SurgError};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

const HEADER_WRITE_BUF_BYTES: usize = 64 * 1024;

fn write_planned_kv(
    w: &mut impl Write,
    item: &PlannedKvSource,
    orig_hdr: &[u8],
) -> Result<(), SurgError> {
    match item {
        PlannedKvSource::Original(s, e) => write_all_io(w, &orig_hdr[*s..*e]),
        PlannedKvSource::Rekeyed {
            new_key,
            val_start,
            val_end,
        } => {
            write_all_io(w, &(new_key.len() as u64).to_le_bytes())?;
            write_all_io(w, new_key.as_bytes())?;
            write_all_io(w, &orig_hdr[*val_start..*val_end])
        }
        PlannedKvSource::Encoded(bytes) => write_all_io(w, bytes),
    }
}

pub fn patch_gguf_metadata(
    src: &Path,
    dst: &Path,
    edits: &[KvEdit],
) -> Result<PatchReceipt, SurgError> {
    let spec = kv_edits_to_spec(edits);
    apply_gguf_patch(src, dst, &spec)
}

pub(crate) fn apply_gguf_patch(
    src: &Path,
    dst: &Path,
    spec: &PatchSpec,
) -> Result<PatchReceipt, SurgError> {
    let mapped = GgufMmap::open(src)?;
    let file_len = mapped.file_len();
    let view = mapped.view()?;
    let report = view.validate(file_len);
    if !report.valid {
        return Err(SurgError::ValidationFailed(report.issues));
    }

    let computed = compute_gguf_patch_plan(src, Some(dst), &view, file_len, spec)?;
    let kv_count_after = computed.kv_plan.len();

    if computed.would_patch_in_place {
        let orig_hdr = mapped.header_bytes();
        let in_place_kvs: Vec<Vec<u8>> = computed
            .kv_plan
            .iter()
            .map(|src_kv| match src_kv {
                PlannedKvSource::Original(s, e) => orig_hdr[*s..*e].to_vec(),
                PlannedKvSource::Rekeyed {
                    new_key,
                    val_start,
                    val_end,
                } => {
                    let mut out = Vec::with_capacity(8 + new_key.len() + (*val_end - *val_start));
                    out.extend_from_slice(&(new_key.len() as u64).to_le_bytes());
                    out.extend_from_slice(new_key.as_bytes());
                    out.extend_from_slice(&orig_hdr[*val_start..*val_end]);
                    out
                }
                PlannedKvSource::Encoded(bytes) => bytes.clone(),
            })
            .collect();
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
            write_all_io(&mut w, &computed.version.to_le_bytes())?;
            write_all_io(&mut w, &(computed.tensors.len() as u64).to_le_bytes())?;
            write_all_io(&mut w, &(kv_count_after as u64).to_le_bytes())?;
            for raw_kv in &in_place_kvs {
                write_all_io(&mut w, raw_kv)?;
            }
            for (t, &rel) in computed.tensors.iter().zip(&computed.repacked_offsets) {
                write_tensor_desc(&mut w, t, rel)?;
            }
            write_zero_pad(&mut w, computed.pad_bytes)?;
            w.flush().map_err(|e| SurgError::Io(e.to_string()))?;
        }
        f.sync_all().map_err(|e| SurgError::Io(e.to_string()))?;
        return Ok(PatchReceipt {
            in_place: true,
            old_data_base: computed.old_data_base,
            new_data_base: computed.new_data_base,
            payload_bytes_copied: 0,
            kv_count_before: computed.kv_count_before,
            kv_count_after,
        });
    }

    let mut tmp = create_atomic_temp(dst)?;
    {
        let orig_hdr = mapped.header_bytes();
        let mut w = BufWriter::with_capacity(HEADER_WRITE_BUF_BYTES, tmp.as_file_mut());
        write_all_io(&mut w, b"GGUF")?;
        write_all_io(&mut w, &computed.version.to_le_bytes())?;
        write_all_io(&mut w, &(computed.tensors.len() as u64).to_le_bytes())?;
        write_all_io(&mut w, &(kv_count_after as u64).to_le_bytes())?;
        for item in &computed.kv_plan {
            write_planned_kv(&mut w, item, orig_hdr)?;
        }
        for (t, &rel) in computed.tensors.iter().zip(&computed.repacked_offsets) {
            write_tensor_desc(&mut w, t, rel)?;
        }
        write_zero_pad(&mut w, computed.pad_bytes)?;
        w.flush().map_err(|e| SurgError::Io(e.to_string()))?;
    }
    // Unmap the source header before allocating the 8 MiB streaming payload buffer.
    drop(view);
    drop(mapped);

    let mut src_file = File::open(src).map_err(|e| SurgError::Io(e.to_string()))?;
    let payload_len = file_len.saturating_sub(computed.old_data_base);
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES.min((payload_len as usize).max(4096))];
    let mut copied = 0u64;

    if !computed.needs_repack {
        copy_range_streaming(
            &mut src_file,
            computed.old_data_base,
            payload_len,
            tmp.as_file_mut(),
            &mut buf,
        )?;
        copied = payload_len;
    } else {
        let mut written_rel = 0u64;
        for (t, &new_rel) in computed.tensors.iter().zip(&computed.repacked_offsets) {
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
        old_data_base: computed.old_data_base,
        new_data_base: computed.new_data_base,
        payload_bytes_copied: copied,
        kv_count_before: computed.kv_count_before,
        kv_count_after,
    })
}

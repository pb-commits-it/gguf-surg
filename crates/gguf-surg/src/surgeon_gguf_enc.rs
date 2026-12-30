//! Wire encoders, shard parser, and atomic writer for GGUF v2/v3 file surgery.

use crate::gguf_types::GgmlType;
use crate::gguf_validate::align_up;
use crate::gguf_values::GgufValueRef;
use crate::surgeon::KvEdit;
use crate::surgeon_io::{
    commit_atomic_temp_with_mode, copy_range_streaming, create_atomic_temp, write_zeros,
};
use crate::{GgufMmap, SurgError};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use tempfile::NamedTempFile;

const HEADER_WRITE_BUF_BYTES: usize = 64 * 1024;

#[derive(Clone)]
pub(crate) struct OwnedTensorSpec {
    pub src_path: PathBuf,
    pub abs_src_offset: u64,
    pub name: String,
    pub n_dims: u32,
    pub ne: [u64; 4],
    pub ggml_type: GgmlType,
    pub rel_offset: u64,
    pub byte_len: u64,
}

pub(crate) struct ParsedShard {
    pub split_no: Option<usize>,
    pub split_count: Option<usize>,
    pub split_tensors: Option<usize>,
    pub version: u32,
    pub alignment: usize,
    pub kvs: Vec<(String, Vec<u8>)>,
    pub tensors: Vec<OwnedTensorSpec>,
}

fn kv_as_usize(v: GgufValueRef<'_>, name: &'static str) -> Result<usize, SurgError> {
    match v {
        GgufValueRef::U16(n) => Ok(n as usize),
        GgufValueRef::U32(n) => Ok(n as usize),
        GgufValueRef::I32(n) if n >= 0 => Ok(n as usize),
        _ => Err(SurgError::InvalidArgument(format!("invalid {name} type"))),
    }
}

pub(crate) fn parse_one_shard(path: &Path) -> Result<ParsedShard, SurgError> {
    let mapped = GgufMmap::open(path)?;
    let view = mapped.view()?;
    let rep = view.validate(mapped.file_len());
    if !rep.valid {
        return Err(SurgError::ValidationFailed(rep.issues));
    }
    let data_base = view.data_base()?;
    let raw_hdr = mapped.header_bytes();
    let split_no = view
        .get_kv("split.no")
        .map(|v| kv_as_usize(v, "split.no"))
        .transpose()?;
    let split_count = view
        .get_kv("split.count")
        .map(|v| kv_as_usize(v, "split.count"))
        .transpose()?;
    let split_tensors = view
        .get_kv("split.tensors.count")
        .map(|v| kv_as_usize(v, "split.tensors.count"))
        .transpose()?;
    let kvs = view
        .kvs()
        .iter()
        .filter(|kv| !matches!(kv.key, "split.no" | "split.count" | "split.tensors.count"))
        .map(|kv| {
            (
                kv.key.to_owned(),
                raw_hdr[kv.raw_range.0..kv.raw_range.1].to_vec(),
            )
        })
        .collect();
    let mut tensors: Vec<OwnedTensorSpec> = view
        .tensors()
        .iter()
        .map(|t| OwnedTensorSpec {
            src_path: path.to_path_buf(),
            abs_src_offset: data_base + t.rel_offset,
            name: t.name.to_owned(),
            n_dims: t.n_dims,
            ne: t.ne,
            ggml_type: t.ggml_type,
            rel_offset: t.rel_offset,
            byte_len: t
                .ggml_type
                .checked_tensor_bytes(t.name, t.n_dims, &t.ne)
                .expect("valid"),
        })
        .collect();
    tensors.sort_by_key(|t| t.rel_offset);
    Ok(ParsedShard {
        split_no,
        split_count,
        split_tensors,
        version: view.version(),
        alignment: view.alignment(),
        kvs,
        tensors,
    })
}

pub(crate) fn encode_gguf_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

pub(crate) fn encode_kv_u16(key: &str, val: u16) -> Vec<u8> {
    let mut out = Vec::new();
    encode_gguf_str(&mut out, key);
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&val.to_le_bytes());
    out
}

pub(crate) fn encode_kv_i32(key: &str, val: i32) -> Vec<u8> {
    let mut out = Vec::new();
    encode_gguf_str(&mut out, key);
    out.extend_from_slice(&5u32.to_le_bytes());
    out.extend_from_slice(&val.to_le_bytes());
    out
}

pub(crate) fn encode_kv_edit(key: &str, edit: &KvEdit) -> Vec<u8> {
    let mut out = Vec::new();
    encode_gguf_str(&mut out, key);
    match edit {
        KvEdit::SetString(_, val) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            encode_gguf_str(&mut out, val);
        }
        KvEdit::SetU32(_, val) => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&val.to_le_bytes());
        }
        KvEdit::SetF32(_, val) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&val.to_bits().to_le_bytes());
        }
        KvEdit::SetBool(_, val) => {
            out.extend_from_slice(&7u32.to_le_bytes());
            out.push(u8::from(*val));
        }
        KvEdit::Delete(_) => unreachable!("deletes filtered before encoding"),
    }
    out
}

pub(crate) fn tensor_desc_wire_len(t: &OwnedTensorSpec) -> u64 {
    24u64 + (t.name.len() as u64) + (t.n_dims as u64) * 8
}

pub(crate) fn write_all_io(out: &mut impl Write, bytes: &[u8]) -> Result<(), SurgError> {
    out.write_all(bytes)
        .map_err(|e| SurgError::Io(e.to_string()))
}

pub(crate) fn write_tensor_desc(
    out: &mut impl Write,
    t: &OwnedTensorSpec,
    rel_offset: u64,
) -> Result<(), SurgError> {
    write_all_io(out, &(t.name.len() as u64).to_le_bytes())?;
    write_all_io(out, t.name.as_bytes())?;
    write_all_io(out, &t.n_dims.to_le_bytes())?;
    for &d in t.ne.iter().take(t.n_dims as usize) {
        write_all_io(out, &d.to_le_bytes())?;
    }
    write_all_io(out, &(t.ggml_type as u32).to_le_bytes())?;
    write_all_io(out, &rel_offset.to_le_bytes())
}

pub(crate) fn write_zero_pad(out: &mut impl Write, mut count: u64) -> Result<(), SurgError> {
    let zeros = [0u8; 4096];
    while count > 0 {
        let step = usize::try_from(count)
            .unwrap_or(usize::MAX)
            .min(zeros.len());
        write_all_io(out, &zeros[..step])?;
        count -= step as u64;
    }
    Ok(())
}

/// Streams a GGUF header directly into an atomic sibling `.tmp` file without materializing a
/// contiguous header `Vec<u8>`, returning the open temp handle and aligned tensor offsets.
pub(crate) fn write_gguf_file_header(
    dst: &Path,
    version: u32,
    alignment: usize,
    raw_kvs: &[&[u8]],
    tensors: &[OwnedTensorSpec],
) -> Result<(NamedTempFile, Vec<u64>), SurgError> {
    let mut rel_offsets = Vec::with_capacity(tensors.len());
    let mut cur_rel = 0u64;
    for t in tensors {
        let aligned = align_up(cur_rel, alignment as u64)?;
        rel_offsets.push(aligned);
        cur_rel = aligned
            .checked_add(t.byte_len)
            .ok_or(SurgError::ArithmeticOverflow("rel"))?;
    }

    let mut tmp = create_atomic_temp(dst)?;
    {
        let mut w = BufWriter::with_capacity(HEADER_WRITE_BUF_BYTES, tmp.as_file_mut());
        write_all_io(&mut w, b"GGUF")?;
        write_all_io(&mut w, &version.to_le_bytes())?;
        write_all_io(&mut w, &(tensors.len() as u64).to_le_bytes())?;
        write_all_io(&mut w, &(raw_kvs.len() as u64).to_le_bytes())?;
        let mut written = 24u64;
        for kv in raw_kvs {
            write_all_io(&mut w, kv)?;
            written = written
                .checked_add(kv.len() as u64)
                .ok_or(SurgError::ArithmeticOverflow("gguf header kv len"))?;
        }
        for (t, &rel) in tensors.iter().zip(&rel_offsets) {
            write_tensor_desc(&mut w, t, rel)?;
            written = written
                .checked_add(tensor_desc_wire_len(t))
                .ok_or(SurgError::ArithmeticOverflow("gguf header tensor len"))?;
        }
        let data_base = align_up(written, alignment as u64)?;
        write_zero_pad(&mut w, data_base - written)?;
        w.flush().map_err(|e| SurgError::Io(e.to_string()))?;
    }
    Ok((tmp, rel_offsets))
}

/// Streams tensor payloads into an initialized GGUF `.tmp` file and atomically commits it.
pub(crate) fn write_gguf_file_payload(
    mut tmp: NamedTempFile,
    dst: &Path,
    tensors: &[OwnedTensorSpec],
    rel_offsets: &[u64],
    buf: &mut [u8],
) -> Result<u64, SurgError> {
    let mut open_src: Option<(PathBuf, File)> = None;
    let (mut written_rel, mut total_bytes) = (0u64, 0u64);
    for (t, &rel) in tensors.iter().zip(rel_offsets) {
        if rel > written_rel {
            write_zeros(tmp.as_file_mut(), rel - written_rel)?;
        }
        if open_src
            .as_ref()
            .map(|(p, _)| p != &t.src_path)
            .unwrap_or(true)
        {
            let f = File::open(&t.src_path).map_err(|e| SurgError::Io(e.to_string()))?;
            open_src = Some((t.src_path.clone(), f));
        }
        let sf = &mut open_src.as_mut().expect("opened").1;
        copy_range_streaming(sf, t.abs_src_offset, t.byte_len, tmp.as_file_mut(), buf)?;
        written_rel = rel + t.byte_len;
        total_bytes += t.byte_len;
    }
    let mode_ref = tensors.first().map(|t| t.src_path.as_path());
    commit_atomic_temp_with_mode(tmp, dst, mode_ref)?;
    Ok(total_bytes)
}

//! Bounded-RSS (`<= 8 MiB` chunk) streaming file I/O, atomic `.tmp` commits, and SHA-256 digests.

use crate::checkpoint::{is_gguf_file, resolve_checkpoint_target};
use crate::safetensors::SafetensorsView;
use crate::safetensors_index::SafetensorsIndex;
use crate::{GgufMmap, SurgError};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::Path;
use tempfile::{Builder, NamedTempFile};

pub const STREAM_CHUNK_BYTES: usize = 8 * 1024 * 1024;
const HASH_CHUNK_BYTES: usize = 64 * 1024;

/// Reads UTF-8 text from an opened regular file handle capped at `max_bytes` via `Read::take`,
/// eliminating metadata-then-read TOCTOU races.
pub fn read_utf8_capped(file: File, max_bytes: u64, label: &str) -> Result<String, SurgError> {
    let limit = max_bytes.saturating_add(1);
    let mut buf = Vec::new();
    file.take(limit)
        .read_to_end(&mut buf)
        .map_err(|e| SurgError::Io(e.to_string()))?;
    if (buf.len() as u64) > max_bytes {
        return Err(SurgError::InvalidArgument(format!(
            "file '{label}' exceeds {max_bytes}-byte cap"
        )));
    }
    String::from_utf8(buf).map_err(|_| SurgError::InvalidUtf8 {
        context: "utf8 file",
    })
}

pub(crate) fn same_existing_file(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(ma), Ok(mb)) = (fs::metadata(a), fs::metadata(b)) {
            return ma.dev() == mb.dev() && ma.ino() == mb.ino();
        }
        false
    }
    #[cfg(not(unix))]
    {
        match (fs::canonicalize(a), fs::canonicalize(b)) {
            (Ok(ca), Ok(cb)) => ca == cb,
            _ => false,
        }
    }
}

fn parent_or_dot(dst: &Path) -> &Path {
    dst.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

pub(crate) fn create_atomic_temp(dst: &Path) -> Result<NamedTempFile, SurgError> {
    let parent = parent_or_dot(dst);
    fs::create_dir_all(parent).map_err(|e| SurgError::Io(e.to_string()))?;
    Builder::new()
        .prefix(".gguf-surg-")
        .suffix(".tmp")
        .tempfile_in(parent)
        .map_err(|e| SurgError::Io(e.to_string()))
}

pub(crate) fn commit_atomic_temp_with_mode(
    tmp: NamedTempFile,
    dst: &Path,
    mode_ref: Option<&Path>,
) -> Result<(), SurgError> {
    if let Some(meta) = mode_ref
        .or_else(|| dst.exists().then_some(dst))
        .and_then(|p| fs::metadata(p).ok())
    {
        let _ = tmp.as_file().set_permissions(meta.permissions());
    }
    tmp.as_file()
        .sync_all()
        .map_err(|e| SurgError::Io(e.to_string()))?;
    tmp.persist(dst)
        .map_err(|e| SurgError::Io(e.error.to_string()))?;
    #[cfg(unix)]
    if let Ok(dir_file) = File::open(parent_or_dot(dst)) {
        let _ = dir_file.sync_all();
    }
    Ok(())
}

fn read_retry(src: &mut File, buf: &mut [u8]) -> Result<usize, SurgError> {
    loop {
        match src.read(buf) {
            Ok(n) => return Ok(n),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(SurgError::Io(e.to_string())),
        }
    }
}

pub(crate) fn copy_range_streaming(
    src: &mut File,
    offset: u64,
    mut remaining: u64,
    dst: &mut File,
    buf: &mut [u8],
) -> Result<(), SurgError> {
    src.seek(SeekFrom::Start(offset))
        .map_err(|e| SurgError::Io(e.to_string()))?;
    while remaining > 0 {
        let step = usize::try_from(remaining)
            .unwrap_or(usize::MAX)
            .min(buf.len());
        let n = read_retry(src, &mut buf[..step])?;
        if n == 0 {
            return Err(SurgError::UnexpectedEof {
                context: "streaming tensor payload",
                needed: step,
                remaining: 0,
            });
        }
        dst.write_all(&buf[..n])
            .map_err(|e| SurgError::Io(e.to_string()))?;
        remaining -= n as u64;
    }
    Ok(())
}

pub(crate) fn write_zeros(dst: &mut File, mut count: u64) -> Result<(), SurgError> {
    let zeros = [0u8; 4096];
    while count > 0 {
        let step = usize::try_from(count)
            .unwrap_or(usize::MAX)
            .min(zeros.len());
        dst.write_all(&zeros[..step])
            .map_err(|e| SurgError::Io(e.to_string()))?;
        count -= step as u64;
    }
    Ok(())
}

fn sha256_range(
    src: &mut File,
    offset: u64,
    mut remaining: u64,
    buf: &mut [u8],
) -> Result<[u8; 32], SurgError> {
    src.seek(SeekFrom::Start(offset))
        .map_err(|e| SurgError::Io(e.to_string()))?;
    let mut hasher = Sha256::new();
    while remaining > 0 {
        let step = usize::try_from(remaining)
            .unwrap_or(usize::MAX)
            .min(buf.len());
        let n = read_retry(src, &mut buf[..step])?;
        if n == 0 {
            return Err(SurgError::UnexpectedEof {
                context: "sha256 tensor payload",
                needed: step,
                remaining: 0,
            });
        }
        hasher.update(&buf[..n]);
        remaining -= n as u64;
    }
    Ok(hasher.finalize().into())
}

/// Computes streaming per-tensor SHA-256 digests (`< 64 KiB` heap buffer) for bit-exact verification.
pub fn tensor_sha256_map(path: &Path) -> Result<BTreeMap<String, [u8; 32]>, SurgError> {
    let target = resolve_checkpoint_target(path)?;
    let name = target.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let mut buf = vec![0u8; HASH_CHUNK_BYTES];
    let mut out = BTreeMap::new();

    if name.ends_with(".index.json") {
        let idx = SafetensorsIndex::parse_file(&target)?;
        let parent = target.parent().unwrap_or_else(|| Path::new("."));
        let shards: BTreeSet<&str> = idx.weight_map.values().map(String::as_str).collect();
        for shard in shards {
            let shard_path = parent.join(shard);
            let (view, file_len) = SafetensorsView::open_header(&shard_path)?;
            let rep = view.validate(file_len);
            if !rep.valid {
                return Err(SurgError::ValidationFailed(rep.issues));
            }
            let mut f = File::open(&shard_path).map_err(|e| SurgError::Io(e.to_string()))?;
            for t in view.tensors() {
                if idx.weight_map.get(&t.name).map(String::as_str) == Some(shard) {
                    let abs = view.data_base() + t.data_offsets[0];
                    let sz = t.data_offsets[1] - t.data_offsets[0];
                    out.insert(t.name.clone(), sha256_range(&mut f, abs, sz, &mut buf)?);
                }
            }
        }
        return Ok(out);
    }
    if is_gguf_file(&target)? || name.ends_with(".gguf") {
        let mapped = GgufMmap::open(&target)?;
        let view = mapped.view()?;
        let rep = view.validate(mapped.file_len());
        if !rep.valid {
            return Err(SurgError::ValidationFailed(rep.issues));
        }
        let data_base = view.data_base()?;
        let specs: Vec<(String, u64, u64)> = view
            .tensors()
            .iter()
            .map(|t| {
                let sz = t
                    .ggml_type
                    .checked_tensor_bytes(t.name, t.n_dims, &t.ne)
                    .expect("valid");
                (t.name.to_owned(), data_base + t.rel_offset, sz)
            })
            .collect();
        drop(mapped);
        let mut f = File::open(&target).map_err(|e| SurgError::Io(e.to_string()))?;
        for (tname, abs, sz) in specs {
            out.insert(tname, sha256_range(&mut f, abs, sz, &mut buf)?);
        }
        return Ok(out);
    }
    let (view, file_len) = SafetensorsView::open_header(&target)?;
    let rep = view.validate(file_len);
    if !rep.valid {
        return Err(SurgError::ValidationFailed(rep.issues));
    }
    let mut f = File::open(&target).map_err(|e| SurgError::Io(e.to_string()))?;
    for t in view.tensors() {
        let abs = view.data_base() + t.data_offsets[0];
        let sz = t.data_offsets[1] - t.data_offsets[0];
        out.insert(t.name.clone(), sha256_range(&mut f, abs, sz, &mut buf)?);
    }
    Ok(out)
}

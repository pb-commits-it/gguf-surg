//! Zero-copy GGUF v2/v3 binary header parser and offset-bounded `mmap` wrapper.

use crate::gguf_cursor::Cursor;
use crate::gguf_types::{GgmlType, DEFAULT_GGUF_ALIGNMENT, MAX_GGUF_KVS, MAX_GGUF_TENSORS};
use crate::gguf_validate::{align_up, validate_view};
use crate::gguf_values::{GgufType, GgufValueRef, KvEntry, TensorDesc};
use crate::{SurgError, ValidationReport};
use memmap2::{Mmap, MmapOptions};
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct GgufView<'a> {
    version: u32,
    alignment: usize,
    header_end: usize,
    kvs: Vec<KvEntry<'a>>,
    tensors: Vec<TensorDesc<'a>>,
}

impl<'a> GgufView<'a> {
    /// Parses a GGUF v2/v3 header in-place with zero heap copies of string/array/weight payloads.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, SurgError> {
        let mut cur = Cursor::new(bytes);
        let magic_slice = cur.read_exact(4, "gguf magic")?;
        let magic: [u8; 4] = magic_slice.try_into().expect("4-byte magic");
        if &magic == b"FUGG" {
            return Err(SurgError::UnsupportedEndianness);
        }
        if &magic != b"GGUF" {
            return Err(SurgError::InvalidMagic(magic));
        }
        let version = cur.read_u32("gguf version")?;
        if version != 2 && version != 3 {
            return Err(SurgError::UnsupportedGgufVersion(version));
        }
        let tensor_count = cur.read_u64("tensor_count")?;
        if tensor_count > MAX_GGUF_TENSORS {
            return Err(SurgError::CountExceedsCap {
                field: "tensor_count",
                count: tensor_count,
                cap: MAX_GGUF_TENSORS,
            });
        }
        let kv_count = cur.read_u64("metadata_kv_count")?;
        if kv_count > MAX_GGUF_KVS {
            return Err(SurgError::CountExceedsCap {
                field: "metadata_kv_count",
                count: kv_count,
                cap: MAX_GGUF_KVS,
            });
        }
        let mut alignment = DEFAULT_GGUF_ALIGNMENT;
        let mut array_budget = 0u64;
        let mut kvs = Vec::with_capacity((kv_count as usize).min(4096));
        for _ in 0..kv_count {
            let entry_start = cur.pos;
            let key = cur.read_str("kv key")?;
            let val_ty = GgufType::from_u32(cur.read_u32("kv value_type")?)?;
            let value = cur.parse_value(val_ty, 0, &mut array_budget)?;
            if key == "general.alignment" {
                match value {
                    GgufValueRef::U32(a) if a >= 8 && a.is_power_of_two() && a <= (1 << 20) => {
                        alignment = a as usize;
                    }
                    GgufValueRef::U32(a) => return Err(SurgError::InvalidAlignment(a as u64)),
                    _ => return Err(SurgError::InvalidAlignment(0)),
                }
            }
            kvs.push(KvEntry {
                key,
                value,
                raw_range: (entry_start, cur.pos),
            });
        }
        let mut tensors = Vec::with_capacity((tensor_count as usize).min(16384));
        for _ in 0..tensor_count {
            let t_start = cur.pos;
            let name = cur.read_str("tensor name")?;
            let n_dims = cur.read_u32("tensor n_dims")?;
            if !(1..=4).contains(&n_dims) {
                return Err(SurgError::InvalidDimensions(n_dims));
            }
            let mut ne = [1u64; 4];
            for slot in ne.iter_mut().take(n_dims as usize) {
                *slot = cur.read_u64("tensor dim")?;
            }
            let ggml_type = GgmlType::from_u32(cur.read_u32("tensor ggml_type")?)?;
            let rel_offset = cur.read_u64("tensor rel_offset")?;
            tensors.push(TensorDesc {
                name,
                n_dims,
                ne,
                ggml_type,
                rel_offset,
                raw_range: (t_start, cur.pos),
            });
        }
        Ok(Self {
            version,
            alignment,
            header_end: cur.pos,
            kvs,
            tensors,
        })
    }

    pub fn version(&self) -> u32 {
        self.version
    }
    pub fn alignment(&self) -> usize {
        self.alignment
    }
    pub fn header_end(&self) -> usize {
        self.header_end
    }
    pub fn data_base(&self) -> Result<u64, SurgError> {
        if self.tensors.is_empty() {
            Ok(self.header_end as u64)
        } else {
            align_up(self.header_end as u64, self.alignment as u64)
        }
    }
    pub fn kvs(&self) -> &[KvEntry<'a>] {
        &self.kvs
    }
    pub fn get_kv(&self, key: &str) -> Option<GgufValueRef<'a>> {
        self.kvs.iter().find(|kv| kv.key == key).map(|kv| kv.value)
    }
    pub fn tensors(&self) -> &[TensorDesc<'a>] {
        &self.tensors
    }
    pub fn validate(&self, file_len: u64) -> ValidationReport {
        validate_view(self, file_len, None, None)
    }
    pub fn validate_with_options(
        &self,
        file_len: u64,
        strict_align: Option<usize>,
        page_align: Option<usize>,
    ) -> ValidationReport {
        validate_view(self, file_len, strict_align, page_align)
    }
}

/// Read-only memory-mapped GGUF handle storing header bounds without self-referential `unsafe`.
pub struct GgufMmap {
    mmap: Mmap,
    file_len: u64,
    header_end: usize,
}

impl GgufMmap {
    pub fn open(path: &Path) -> Result<Self, SurgError> {
        let file = File::open(path).map_err(|e| SurgError::Io(e.to_string()))?;
        let file_len = file
            .metadata()
            .map_err(|e| SurgError::Io(e.to_string()))?
            .len();
        if file_len < 24 {
            return Err(SurgError::UnexpectedEof {
                context: "gguf prefix",
                needed: 24,
                remaining: file_len as usize,
            });
        }
        // SAFETY: Read-only private mapping of an existing regular file with `file_len >= 24`.
        // Callers treat checkpoint files as immutable during header inspection; weight pages past
        // `header_end` are never dereferenced by `GgufMmap::open` or `GgufMmap::view`.
        let mmap =
            unsafe { MmapOptions::new().map(&file) }.map_err(|e| SurgError::Io(e.to_string()))?;
        let header_end = GgufView::parse(&mmap)?.header_end();
        Ok(Self {
            mmap,
            file_len,
            header_end,
        })
    }
    pub fn file_len(&self) -> u64 {
        self.file_len
    }
    pub fn bytes(&self) -> &[u8] {
        &self.mmap
    }
    pub fn header_bytes(&self) -> &[u8] {
        &self.mmap[..self.header_end]
    }
    pub fn view(&self) -> Result<GgufView<'_>, SurgError> {
        GgufView::parse(&self.mmap[..self.header_end])
    }
}

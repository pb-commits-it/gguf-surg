//! Deterministic bounded-RSS layer-range pruning and tensor-subset extraction (`gguf-surg extract`).

use crate::gguf_values::{GgufType, GgufValueRef};
use crate::glob_match::{glob_match, parse_gguf_layer_index, LayerRangeSet};
use crate::patch_dsl::ScalarValue;
use crate::surgeon::discover_gguf_shard_set;
use crate::surgeon_gguf_enc::{write_gguf_file_header, write_gguf_file_payload, OwnedTensorSpec};
use crate::surgeon_gguf_plan::encode_scalar_kv;
use crate::surgeon_gguf_shard::{collect_gguf_inputs, GgufInputs};
use crate::surgeon_io::STREAM_CHUNK_BYTES;
use crate::{GgufMmap, GgufView, SurgError};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractOptions {
    pub layers: Option<LayerRangeSet>,
    pub include_globs: Vec<String>,
    pub exclude_globs: Vec<String>,
    pub include_globals: bool,
    pub reindex_layers: bool,
    pub alignment: Option<usize>,
}

impl Default for ExtractOptions {
    fn default() -> Self {
        Self {
            layers: None,
            include_globs: Vec::new(),
            exclude_globs: Vec::new(),
            include_globals: true,
            reindex_layers: false,
            alignment: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtractReceipt {
    pub output_path: PathBuf,
    pub source_tensor_count: usize,
    pub extracted_tensor_count: usize,
    pub extracted_bytes: u64,
    pub alignment: usize,
    pub reindexed_layers: Option<usize>,
    pub updated_block_count: Option<u64>,
    pub warnings: Vec<String>,
}

fn validate_alignment_opt(align: Option<usize>) -> Result<Option<usize>, SurgError> {
    if let Some(a) = align {
        if a < 8 || !a.is_power_of_two() || a > (1 << 20) {
            return Err(SurgError::InvalidAlignment(a as u64));
        }
        return Ok(Some(a));
    }
    Ok(None)
}

struct SelectedTensors {
    kept: Vec<OwnedTensorSpec>,
    final_layers: Vec<u32>,
    reindexed_layers: Option<usize>,
}

fn select_tensors(
    source_tensors: Vec<OwnedTensorSpec>,
    opts: &ExtractOptions,
) -> Result<SelectedTensors, SurgError> {
    let mut kept = Vec::new();
    for t in source_tensors {
        let layer_info = parse_gguf_layer_index(&t.name);
        let layer_ok = match layer_info {
            Some((l, _)) => opts.layers.as_ref().is_none_or(|set| set.contains(l)),
            None => opts.include_globals,
        };
        if !layer_ok {
            continue;
        }
        if !opts.include_globs.is_empty()
            && !opts.include_globs.iter().any(|g| glob_match(g, &t.name))
        {
            continue;
        }
        if opts.exclude_globs.iter().any(|g| glob_match(g, &t.name)) {
            continue;
        }
        kept.push(t);
    }
    if kept.is_empty() {
        return Err(SurgError::InvalidArgument(
            "extract selection matched 0 tensors".to_owned(),
        ));
    }

    let mut distinct_layers: BTreeSet<u32> = BTreeSet::new();
    for t in &kept {
        if let Some((l, _)) = parse_gguf_layer_index(&t.name) {
            distinct_layers.insert(l);
        }
    }

    let reindexed_layers = if opts.reindex_layers && !distinct_layers.is_empty() {
        let remap: BTreeMap<u32, u32> = distinct_layers
            .iter()
            .enumerate()
            .map(|(new_idx, &old_idx)| (old_idx, new_idx as u32))
            .collect();
        let mut seen = HashSet::with_capacity(kept.len());
        for t in &mut kept {
            if let Some((old_l, suffix)) = parse_gguf_layer_index(&t.name) {
                let new_l = remap[&old_l];
                t.name = format!("blk.{new_l}.{suffix}");
            }
            if !seen.insert(t.name.clone()) {
                return Err(SurgError::DuplicateKey {
                    scope: "extract.reindex",
                    key: t.name.clone(),
                });
            }
        }
        Some(distinct_layers.len())
    } else {
        None
    };

    let final_layers: Vec<u32> = if let Some(n) = reindexed_layers {
        (0..n as u32).collect()
    } else {
        distinct_layers.into_iter().collect()
    };
    Ok(SelectedTensors {
        kept,
        final_layers,
        reindexed_layers,
    })
}

fn encode_int_preserving_type(key: &str, ty: GgufType, count: u64) -> Result<Vec<u8>, SurgError> {
    let val = match ty {
        GgufType::Uint8 => ScalarValue::U8(
            u8::try_from(count).map_err(|_| SurgError::ArithmeticOverflow("block_count u8"))?,
        ),
        GgufType::Uint16 => ScalarValue::U16(
            u16::try_from(count).map_err(|_| SurgError::ArithmeticOverflow("block_count u16"))?,
        ),
        GgufType::Uint32 => ScalarValue::U32(
            u32::try_from(count).map_err(|_| SurgError::ArithmeticOverflow("block_count u32"))?,
        ),
        GgufType::Uint64 => ScalarValue::U64(count),
        GgufType::Int32 => ScalarValue::I32(
            i32::try_from(count).map_err(|_| SurgError::ArithmeticOverflow("block_count i32"))?,
        ),
        GgufType::Int64 => ScalarValue::I64(
            i64::try_from(count).map_err(|_| SurgError::ArithmeticOverflow("block_count i64"))?,
        ),
        other => {
            return Err(SurgError::InvalidArgument(format!(
                "unsupported block_count integer type {other:?}"
            )));
        }
    };
    Ok(encode_scalar_kv(key, &val))
}

struct MetadataAdjust {
    block_count_key: Option<String>,
    block_count_encoded: Option<Vec<u8>>,
    updated_block_count: Option<u64>,
    align_encoded: Option<Vec<u8>>,
    warnings: Vec<String>,
}

fn compute_metadata_adjust(
    view: &GgufView<'_>,
    final_layers: &[u32],
    override_align: Option<usize>,
) -> Result<MetadataAdjust, SurgError> {
    let align_encoded =
        override_align.map(|a| encode_scalar_kv("general.alignment", &ScalarValue::U32(a as u32)));

    let arch = match view.get_kv("general.architecture") {
        Some(GgufValueRef::Str(s)) => Some(s),
        _ => None,
    };
    let bc_key = arch.map(|a| format!("{a}.block_count"));
    let orig_bc: Option<(GgufType, u64)> = bc_key.as_deref().and_then(|k| {
        view.get_kv(k).and_then(|v| match v {
            GgufValueRef::U8(n) => Some((GgufType::Uint8, n as u64)),
            GgufValueRef::U16(n) => Some((GgufType::Uint16, n as u64)),
            GgufValueRef::U32(n) => Some((GgufType::Uint32, n as u64)),
            GgufValueRef::U64(n) => Some((GgufType::Uint64, n)),
            GgufValueRef::I32(n) if n >= 0 => Some((GgufType::Int32, n as u64)),
            GgufValueRef::I64(n) if n >= 0 => Some((GgufType::Int64, n as u64)),
            _ => None,
        })
    });

    let is_contiguous_prefix =
        !final_layers.is_empty() && final_layers.iter().enumerate().all(|(i, &l)| l == i as u32);

    let mut block_count_encoded = None;
    let mut updated_block_count = None;
    if let (Some(ref key), Some((orig_ty, orig_n))) = (&bc_key, orig_bc) {
        let new_n = final_layers.len() as u64;
        if is_contiguous_prefix && new_n != orig_n {
            block_count_encoded = Some(encode_int_preserving_type(key, orig_ty, new_n)?);
            updated_block_count = Some(new_n);
        }
    }

    let mut warnings = Vec::new();
    if let Some((_, orig_n)) = orig_bc {
        if orig_n > 0 && (final_layers.len() as u64) != orig_n {
            for kv in view.kvs() {
                if let GgufValueRef::Array(arr) = kv.value {
                    if arr.len == orig_n {
                        warnings.push(format!(
                            "metadata array '{}' has length {} matching source block_count; preserved verbatim and may require slicing for runtimes enforcing array.len == block_count",
                            kv.key, arr.len
                        ));
                    }
                }
            }
        }
    }

    Ok(MetadataAdjust {
        block_count_key: bc_key,
        block_count_encoded,
        updated_block_count,
        align_encoded,
        warnings,
    })
}

fn is_split_meta_key(k: &str) -> bool {
    matches!(k, "split.no" | "split.count" | "split.tensors.count")
}

/// Extracts a deterministic, standalone GGUF v3 checkpoint containing the selected layer/glob
/// tensor subset from a single GGUF file or multi-shard GGUF directory with bounded `<= 8 MiB` RSS.
pub fn extract_gguf_subset(
    src: &Path,
    dst: &Path,
    opts: &ExtractOptions,
) -> Result<ExtractReceipt, SurgError> {
    let override_align = validate_alignment_opt(opts.alignment)?;

    // Multi-shard GGUF directory path
    if src.is_dir() {
        let shards = discover_gguf_shard_set(src, None)?;
        if shards.len() > 1 {
            return extract_from_shards(&shards, dst, opts, override_align);
        }
        return extract_from_single(&shards[0], dst, opts, override_align);
    }
    extract_from_single(src, dst, opts, override_align)
}

fn extract_from_single(
    src: &Path,
    dst: &Path,
    opts: &ExtractOptions,
    override_align: Option<usize>,
) -> Result<ExtractReceipt, SurgError> {
    let mapped = GgufMmap::open(src)?;
    let view = mapped.view()?;
    let rep = view.validate(mapped.file_len());
    if !rep.valid {
        return Err(SurgError::ValidationFailed(rep.issues));
    }
    let data_base = view.data_base()?;
    let out_align = override_align.unwrap_or(view.alignment());
    let mut source_tensors: Vec<OwnedTensorSpec> = view
        .tensors()
        .iter()
        .map(|t| OwnedTensorSpec {
            src_path: src.to_path_buf(),
            abs_src_offset: data_base + t.rel_offset,
            name: t.name.to_owned(),
            n_dims: t.n_dims,
            ne: t.ne,
            ggml_type: t.ggml_type,
            rel_offset: t.rel_offset,
            byte_len: t
                .ggml_type
                .checked_tensor_bytes(t.name, t.n_dims, &t.ne)
                .expect("validated"),
        })
        .collect();
    source_tensors.sort_by_key(|t| t.rel_offset);
    let source_tensor_count = source_tensors.len();
    let SelectedTensors {
        kept,
        final_layers,
        reindexed_layers,
    } = select_tensors(source_tensors, opts)?;
    let adj = compute_metadata_adjust(&view, &final_layers, override_align)?;

    let raw_hdr = mapped.header_bytes();
    let mut has_align_kv = false;
    let mut kv_refs: Vec<&[u8]> = Vec::with_capacity(view.kvs().len() + 1);
    for kv in view.kvs() {
        if is_split_meta_key(kv.key) {
            continue;
        }
        if kv.key == "general.alignment" {
            has_align_kv = true;
            if let Some(ref enc) = adj.align_encoded {
                kv_refs.push(enc.as_slice());
                continue;
            }
        }
        if adj.block_count_key.as_deref() == Some(kv.key) {
            if let Some(ref enc) = adj.block_count_encoded {
                kv_refs.push(enc.as_slice());
                continue;
            }
        }
        kv_refs.push(&raw_hdr[kv.raw_range.0..kv.raw_range.1]);
    }
    if !has_align_kv {
        if let Some(ref enc) = adj.align_encoded {
            kv_refs.push(enc.as_slice());
        }
    }

    let (tmp, rel_offsets) = write_gguf_file_header(dst, 3, out_align, &kv_refs, &kept)?;
    // Drop mmap before allocating streaming payload buffer so multi-MiB headers never overlap.
    drop(kv_refs);
    drop(view);
    drop(mapped);

    let max_t = kept.iter().map(|t| t.byte_len).max().unwrap_or(4096) as usize;
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES.min(max_t.max(4096))];
    let extracted_bytes = write_gguf_file_payload(tmp, dst, &kept, &rel_offsets, &mut buf)?;

    Ok(ExtractReceipt {
        output_path: dst.to_path_buf(),
        source_tensor_count,
        extracted_tensor_count: kept.len(),
        extracted_bytes,
        alignment: out_align,
        reindexed_layers,
        updated_block_count: adj.updated_block_count,
        warnings: adj.warnings,
    })
}

fn extract_from_shards(
    shards: &[PathBuf],
    dst: &Path,
    opts: &ExtractOptions,
    override_align: Option<usize>,
) -> Result<ExtractReceipt, SurgError> {
    let GgufInputs {
        version: _,
        alignment: src_align,
        shard0_path,
        base_kvs,
        all_tensors,
    } = collect_gguf_inputs(shards, true)?;
    let out_align = override_align.unwrap_or(src_align);
    let source_tensor_count = all_tensors.len();
    let SelectedTensors {
        kept,
        final_layers,
        reindexed_layers,
    } = select_tensors(all_tensors, opts)?;

    // Inspect shard 0 header for block_count type + per-layer array warnings, then drop mmap.
    let adj = {
        let mapped0 = GgufMmap::open(&shard0_path)?;
        let view0 = mapped0.view()?;
        compute_metadata_adjust(&view0, &final_layers, override_align)?
    };

    let mut has_align_kv = false;
    let mut kv_refs: Vec<&[u8]> = Vec::with_capacity(base_kvs.len() + 1);
    for (k, raw) in &base_kvs {
        if is_split_meta_key(k) {
            continue;
        }
        if k == "general.alignment" {
            has_align_kv = true;
            if let Some(ref enc) = adj.align_encoded {
                kv_refs.push(enc.as_slice());
                continue;
            }
        }
        if adj.block_count_key.as_deref() == Some(k.as_str()) {
            if let Some(ref enc) = adj.block_count_encoded {
                kv_refs.push(enc.as_slice());
                continue;
            }
        }
        kv_refs.push(raw.as_slice());
    }
    if !has_align_kv {
        if let Some(ref enc) = adj.align_encoded {
            kv_refs.push(enc.as_slice());
        }
    }

    let (tmp, rel_offsets) = write_gguf_file_header(dst, 3, out_align, &kv_refs, &kept)?;
    drop(kv_refs);
    drop(base_kvs);

    let max_t = kept.iter().map(|t| t.byte_len).max().unwrap_or(4096) as usize;
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES.min(max_t.max(4096))];
    let extracted_bytes = write_gguf_file_payload(tmp, dst, &kept, &rel_offsets, &mut buf)?;

    Ok(ExtractReceipt {
        output_path: dst.to_path_buf(),
        source_tensor_count,
        extracted_tensor_count: kept.len(),
        extracted_bytes,
        alignment: out_align,
        reindexed_layers,
        updated_block_count: adj.updated_block_count,
        warnings: adj.warnings,
    })
}

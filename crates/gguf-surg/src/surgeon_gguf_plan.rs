//! Sequential GGUF metadata patch planner, critical-key guards, and zero-loss raw KV rekeying.

use crate::gguf_types::DEFAULT_GGUF_ALIGNMENT;
use crate::gguf_validate::align_up;
use crate::gguf_values::{GgufType, GgufValueRef};
use crate::patch_dsl::{
    gguf_type_label, PatchDiffEntry, PatchOp, PatchPlan, PatchSpec, ScalarValue,
};
use crate::surgeon_gguf_enc::{encode_gguf_str, tensor_desc_wire_len, OwnedTensorSpec};
use crate::surgeon_io::same_existing_file;
use crate::{GgufMmap, GgufView, SurgError};
use std::collections::HashMap;
use std::path::Path;

pub(crate) enum PlannedKvSource {
    Original(usize, usize),
    Rekeyed {
        new_key: String,
        val_start: usize,
        val_end: usize,
    },
    Encoded(Vec<u8>),
}

impl PlannedKvSource {
    pub(crate) fn byte_len(&self) -> usize {
        match self {
            Self::Original(s, e) => e - s,
            Self::Rekeyed {
                new_key,
                val_start,
                val_end,
            } => 8 + new_key.len() + (val_end - val_start),
            Self::Encoded(b) => b.len(),
        }
    }
}

pub(crate) struct PlannedKv {
    pub key: String,
    pub gguf_type: GgufType,
    pub u32_val: Option<u32>,
    pub orig_index: Option<usize>,
    pub origin_key: Option<String>,
    pub modified: bool,
    pub new_summary: Option<String>,
    pub source: PlannedKvSource,
}

pub(crate) struct GgufComputedPlan {
    pub version: u32,
    pub old_data_base: u64,
    pub new_data_base: u64,
    pub pad_bytes: u64,
    pub needs_repack: bool,
    pub would_patch_in_place: bool,
    pub kv_count_before: usize,
    pub kv_plan: Vec<PlannedKvSource>,
    pub tensors: Vec<OwnedTensorSpec>,
    pub repacked_offsets: Vec<u64>,
    pub plan: PatchPlan,
}

pub(crate) fn encode_scalar_kv(key: &str, val: &ScalarValue) -> Vec<u8> {
    let mut out = Vec::new();
    encode_gguf_str(&mut out, key);
    out.extend_from_slice(&(val.gguf_type() as u32).to_le_bytes());
    match val {
        ScalarValue::U8(v) => out.push(*v),
        ScalarValue::I8(v) => out.push(*v as u8),
        ScalarValue::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
        ScalarValue::I16(v) => out.extend_from_slice(&v.to_le_bytes()),
        ScalarValue::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
        ScalarValue::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
        ScalarValue::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
        ScalarValue::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
        ScalarValue::F32(v) => out.extend_from_slice(&v.to_bits().to_le_bytes()),
        ScalarValue::F64(v) => out.extend_from_slice(&v.to_bits().to_le_bytes()),
        ScalarValue::Bool(v) => out.push(u8::from(*v)),
        ScalarValue::Str(s) => encode_gguf_str(&mut out, s),
    }
    out
}

/// Re-keys an already-encoded raw KV buffer (`[u64 old_key_len][old_key][type+val...]`) verbatim.
pub(crate) fn rekey_raw_kv(raw: &[u8], old_key_len: usize, new_key: &str) -> Vec<u8> {
    let val_off = 8 + old_key_len;
    let mut out = Vec::with_capacity(8 + new_key.len() + raw.len().saturating_sub(val_off));
    encode_gguf_str(&mut out, new_key);
    out.extend_from_slice(&raw[val_off..]);
    out
}

fn value_ref_type(v: GgufValueRef<'_>) -> GgufType {
    match v {
        GgufValueRef::U8(_) => GgufType::Uint8,
        GgufValueRef::I8(_) => GgufType::Int8,
        GgufValueRef::U16(_) => GgufType::Uint16,
        GgufValueRef::I16(_) => GgufType::Int16,
        GgufValueRef::U32(_) => GgufType::Uint32,
        GgufValueRef::I32(_) => GgufType::Int32,
        GgufValueRef::F32(_) => GgufType::Float32,
        GgufValueRef::Bool(_) => GgufType::Bool,
        GgufValueRef::Str(_) => GgufType::String,
        GgufValueRef::Array(_) => GgufType::Array,
        GgufValueRef::U64(_) => GgufType::Uint64,
        GgufValueRef::I64(_) => GgufType::Int64,
        GgufValueRef::F64(_) => GgufType::Float64,
    }
}

fn is_split_key(key: &str) -> bool {
    matches!(key, "split.no" | "split.count" | "split.tensors.count")
}

fn check_split_type(key: &str, ty: GgufType) -> Result<(), SurgError> {
    match key {
        "split.no" | "split.count" => {
            if !matches!(ty, GgufType::Uint16 | GgufType::Uint32) {
                return Err(SurgError::TypeMismatch {
                    key: key.to_owned(),
                    expected: "u16|u32".to_owned(),
                    actual: gguf_type_label(ty).to_owned(),
                });
            }
        }
        "split.tensors.count" if !matches!(ty, GgufType::Int32 | GgufType::Uint32) => {
            return Err(SurgError::TypeMismatch {
                key: key.to_owned(),
                expected: "i32|u32".to_owned(),
                actual: gguf_type_label(ty).to_owned(),
            });
        }
        _ => {}
    }
    Ok(())
}

fn validate_alignment_u32(val: u32) -> Result<usize, SurgError> {
    if val >= 8 && val.is_power_of_two() && val <= (1 << 20) {
        Ok(val as usize)
    } else {
        Err(SurgError::InvalidAlignment(val as u64))
    }
}

pub(crate) fn compute_gguf_patch_plan(
    src: &Path,
    dst: Option<&Path>,
    view: &GgufView<'_>,
    file_len: u64,
    spec: &PatchSpec,
) -> Result<GgufComputedPlan, SurgError> {
    let version = view.version();
    let old_alignment = view.alignment();
    let old_data_base = view.data_base()?;
    let kv_count_before = view.kvs().len();

    let mut orig_by_key: HashMap<&str, usize> = HashMap::with_capacity(kv_count_before);
    let mut current: Vec<PlannedKv> = Vec::with_capacity(kv_count_before + spec.ops.len());
    for (idx, kv) in view.kvs().iter().enumerate() {
        orig_by_key.insert(kv.key, idx);
        let u32_val = match kv.value {
            GgufValueRef::U32(n) => Some(n),
            _ => None,
        };
        current.push(PlannedKv {
            key: kv.key.to_owned(),
            gguf_type: value_ref_type(kv.value),
            u32_val,
            orig_index: Some(idx),
            origin_key: Some(kv.key.to_owned()),
            modified: false,
            new_summary: None,
            source: PlannedKvSource::Original(kv.raw_range.0, kv.raw_range.1),
        });
    }

    let mut new_alignment = old_alignment;
    for op in &spec.ops {
        match op {
            PatchOp::ExpectType { key, expected } => {
                if key == "general.alignment" && *expected != GgufType::Uint32 {
                    return Err(SurgError::TypeMismatch {
                        key: key.clone(),
                        expected: "u32".to_owned(),
                        actual: gguf_type_label(*expected).to_owned(),
                    });
                }
                check_split_type(key, *expected)?;
                let found = current.iter().find(|e| e.key == *key);
                match found {
                    None => {
                        return Err(SurgError::TypeMismatch {
                            key: key.clone(),
                            expected: gguf_type_label(*expected).to_owned(),
                            actual: "<missing>".to_owned(),
                        });
                    }
                    Some(entry) if entry.gguf_type != *expected => {
                        return Err(SurgError::TypeMismatch {
                            key: key.clone(),
                            expected: gguf_type_label(*expected).to_owned(),
                            actual: gguf_type_label(entry.gguf_type).to_owned(),
                        });
                    }
                    Some(_) => {}
                }
            }
            PatchOp::Set { key, value } => {
                if key.is_empty() {
                    return Err(SurgError::InvalidArgument("empty metadata key".to_owned()));
                }
                value.validate_finite()?;
                let val_ty = value.gguf_type();
                if is_split_key(key) {
                    check_split_type(key, val_ty)?;
                    return Err(SurgError::InvalidArgument(format!(
                        "mutating shard-topology key '{key}' requires resharding"
                    )));
                }
                if key == "general.alignment" {
                    match value {
                        ScalarValue::U32(a) => new_alignment = validate_alignment_u32(*a)?,
                        _ => {
                            return Err(SurgError::TypeMismatch {
                                key: key.clone(),
                                expected: "u32".to_owned(),
                                actual: value.type_name().to_owned(),
                            });
                        }
                    }
                }
                let encoded = encode_scalar_kv(key, value);
                let u32_val = match value {
                    ScalarValue::U32(n) => Some(*n),
                    _ => None,
                };
                if let Some(entry) = current.iter_mut().find(|e| e.key == *key) {
                    if spec.strict_types && entry.gguf_type != val_ty {
                        return Err(SurgError::TypeMismatch {
                            key: key.clone(),
                            expected: gguf_type_label(entry.gguf_type).to_owned(),
                            actual: gguf_type_label(val_ty).to_owned(),
                        });
                    }
                    entry.gguf_type = val_ty;
                    entry.u32_val = u32_val;
                    entry.modified = true;
                    entry.new_summary = Some(value.summary());
                    entry.source = PlannedKvSource::Encoded(encoded);
                } else {
                    current.push(PlannedKv {
                        key: key.clone(),
                        gguf_type: val_ty,
                        u32_val,
                        orig_index: None,
                        origin_key: None,
                        modified: true,
                        new_summary: Some(value.summary()),
                        source: PlannedKvSource::Encoded(encoded),
                    });
                }
            }
            PatchOp::Delete { key } => {
                if key.is_empty() {
                    return Err(SurgError::InvalidArgument("empty metadata key".to_owned()));
                }
                if is_split_key(key) {
                    return Err(SurgError::InvalidArgument(format!(
                        "deleting shard-topology key '{key}' requires resharding"
                    )));
                }
                if let Some(pos) = current.iter().position(|e| e.key == *key) {
                    current.remove(pos);
                    if key == "general.alignment" {
                        new_alignment = DEFAULT_GGUF_ALIGNMENT;
                    }
                }
            }
            PatchOp::Rename { from, to } => {
                if from.is_empty() || to.is_empty() || from == to {
                    return Err(SurgError::InvalidArgument(format!(
                        "invalid rename '{from}' -> '{to}'"
                    )));
                }
                let Some(pos) = current.iter().position(|e| e.key == *from) else {
                    return Err(SurgError::InvalidArgument(format!(
                        "rename source key '{from}' not found"
                    )));
                };
                let src_ty = current[pos].gguf_type;
                let src_u32 = current[pos].u32_val;
                if is_split_key(to) {
                    check_split_type(to, src_ty)?;
                    return Err(SurgError::InvalidArgument(format!(
                        "renaming onto shard-topology key '{to}' requires resharding"
                    )));
                }
                if is_split_key(from) {
                    return Err(SurgError::InvalidArgument(format!(
                        "renaming shard-topology key '{from}' requires resharding"
                    )));
                }
                if current.iter().any(|e| e.key == *to) {
                    return Err(SurgError::DuplicateKey {
                        scope: "patch.rename",
                        key: to.clone(),
                    });
                }
                if to == "general.alignment" {
                    if src_ty != GgufType::Uint32 {
                        return Err(SurgError::TypeMismatch {
                            key: to.clone(),
                            expected: "u32".to_owned(),
                            actual: gguf_type_label(src_ty).to_owned(),
                        });
                    }
                    let a = src_u32.ok_or(SurgError::InvalidAlignment(0))?;
                    new_alignment = validate_alignment_u32(a)?;
                }
                if from == "general.alignment" {
                    new_alignment = DEFAULT_GGUF_ALIGNMENT;
                }
                let entry = &mut current[pos];
                let old_len = entry.key.len();
                entry.source =
                    match std::mem::replace(&mut entry.source, PlannedKvSource::Original(0, 0)) {
                        PlannedKvSource::Original(s, e) => PlannedKvSource::Rekeyed {
                            new_key: to.clone(),
                            val_start: s + 8 + old_len,
                            val_end: e,
                        },
                        PlannedKvSource::Rekeyed {
                            val_start, val_end, ..
                        } => PlannedKvSource::Rekeyed {
                            new_key: to.clone(),
                            val_start,
                            val_end,
                        },
                        PlannedKvSource::Encoded(raw) => {
                            PlannedKvSource::Encoded(rekey_raw_kv(&raw, old_len, to))
                        }
                    };
                entry.key = to.clone();
            }
        }
    }

    let mut tensors: Vec<OwnedTensorSpec> = view
        .tensors()
        .iter()
        .map(|t| OwnedTensorSpec {
            src_path: src.to_path_buf(),
            abs_src_offset: old_data_base + t.rel_offset,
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

    let needs_repack = new_alignment != old_alignment
        && tensors
            .iter()
            .any(|t| t.rel_offset % (new_alignment as u64) != 0);
    if needs_repack {
        tensors.sort_by_key(|t| t.rel_offset);
    }

    let mut repacked_offsets = Vec::with_capacity(tensors.len());
    let mut cur_rel = 0u64;
    let mut repack_copied = 0u64;
    for t in &tensors {
        let rel = if needs_repack {
            let aligned = align_up(cur_rel, new_alignment as u64)?;
            cur_rel = aligned
                .checked_add(t.byte_len)
                .ok_or(SurgError::ArithmeticOverflow("repack tensor offset"))?;
            repack_copied = repack_copied
                .checked_add(t.byte_len)
                .ok_or(SurgError::ArithmeticOverflow("repack copied bytes"))?;
            aligned
        } else {
            t.rel_offset
        };
        repacked_offsets.push(rel);
    }

    let mut new_hdr_unpadded = 24u64;
    for item in &current {
        new_hdr_unpadded = new_hdr_unpadded
            .checked_add(item.source.byte_len() as u64)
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

    let in_place_compatible_layout =
        !needs_repack && new_alignment == old_alignment && new_data_base == old_data_base;
    let would_patch_in_place =
        dst.is_some_and(|d| same_existing_file(src, d)) && in_place_compatible_layout;
    let estimated_payload_bytes_copied = if would_patch_in_place {
        0
    } else if needs_repack {
        repack_copied
    } else {
        file_len.saturating_sub(old_data_base)
    };

    // Build diff entries lazily (never hashing untouched array KVs)
    let mut surviving_origins: HashMap<&str, bool> = HashMap::with_capacity(current.len());
    for e in &current {
        if let Some(orig) = e.origin_key.as_deref() {
            surviving_origins.insert(orig, true);
        }
    }
    let mut diffs = Vec::new();
    for kv in view.kvs() {
        if !surviving_origins.contains_key(kv.key) {
            diffs.push(PatchDiffEntry {
                action: "delete".to_owned(),
                key: kv.key.to_owned(),
                old_type: Some(gguf_type_label(value_ref_type(kv.value)).to_owned()),
                new_type: None,
                old_summary: Some(kv.value.summary()),
                new_summary: None,
                renamed_from: None,
            });
        }
    }
    for e in &current {
        match e.origin_key.as_deref() {
            None => diffs.push(PatchDiffEntry {
                action: "add".to_owned(),
                key: e.key.clone(),
                old_type: None,
                new_type: Some(gguf_type_label(e.gguf_type).to_owned()),
                old_summary: None,
                new_summary: e.new_summary.clone(),
                renamed_from: None,
            }),
            Some(orig) if orig != e.key => {
                let orig_kv = e
                    .orig_index
                    .or_else(|| orig_by_key.get(orig).copied())
                    .map(|i| view.kvs()[i]);
                let old_sum = orig_kv.map(|k| k.value.summary());
                diffs.push(PatchDiffEntry {
                    action: "rename".to_owned(),
                    key: e.key.clone(),
                    old_type: orig_kv.map(|k| gguf_type_label(value_ref_type(k.value)).to_owned()),
                    new_type: Some(gguf_type_label(e.gguf_type).to_owned()),
                    old_summary: old_sum.clone(),
                    new_summary: e.new_summary.clone().or(old_sum),
                    renamed_from: Some(orig.to_owned()),
                });
            }
            Some(orig) if e.modified => {
                let orig_kv = e
                    .orig_index
                    .or_else(|| orig_by_key.get(orig).copied())
                    .map(|i| view.kvs()[i]);
                diffs.push(PatchDiffEntry {
                    action: "modify".to_owned(),
                    key: e.key.clone(),
                    old_type: orig_kv.map(|k| gguf_type_label(value_ref_type(k.value)).to_owned()),
                    new_type: Some(gguf_type_label(e.gguf_type).to_owned()),
                    old_summary: orig_kv.map(|k| k.value.summary()),
                    new_summary: e.new_summary.clone(),
                    renamed_from: None,
                });
            }
            Some(_) => {}
        }
    }

    let kv_count_after = current.len();
    let kv_plan = current.into_iter().map(|e| e.source).collect();
    let plan = PatchPlan {
        format: format!("gguf-v{version}"),
        in_place_compatible_layout,
        would_patch_in_place,
        needs_repack,
        old_alignment: Some(old_alignment),
        new_alignment: Some(new_alignment),
        old_data_base,
        new_data_base,
        estimated_payload_bytes_copied,
        kv_count_before,
        kv_count_after,
        diffs,
    };

    Ok(GgufComputedPlan {
        version,
        old_data_base,
        new_data_base,
        pad_bytes,
        needs_repack,
        would_patch_in_place,
        kv_count_before,
        kv_plan,
        tensors,
        repacked_offsets,
        plan,
    })
}

/// Computes a zero-write, zero-weight-read dry-run `PatchPlan` for a GGUF checkpoint.
pub(crate) fn plan_gguf_patch(
    src: &Path,
    dst: Option<&Path>,
    spec: &PatchSpec,
) -> Result<PatchPlan, SurgError> {
    let mapped = GgufMmap::open(src)?;
    let file_len = mapped.file_len();
    let view = mapped.view()?;
    let report = view.validate(file_len);
    if !report.valid {
        return Err(SurgError::ValidationFailed(report.issues));
    }
    let computed = compute_gguf_patch_plan(src, dst, &view, file_len, spec)?;
    Ok(computed.plan)
}

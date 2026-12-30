//! Cross-format GGUF <-> Safetensors structural, raw-digest, and element-synchronized dequant verifier.

use crate::checkpoint::{is_gguf_file, resolve_checkpoint_target};
use crate::dequant::{dequant_block, is_supported_dequant_type, safetensor_dtype_to_ggml};
use crate::diff::is_reversed_shape;
use crate::gguf_types::GgmlType;
use crate::gguf_values::GgufValueRef;
use crate::name_map::{canonicalize_tensor_name, resolve_preset, NameMapConfig, NameMapPreset};
use crate::safetensors::SafetensorsView;
use crate::safetensors_index::{validate_safetensors_index, SafetensorsIndex};
use crate::surgeon::discover_gguf_shard_set;
use crate::surgeon_gguf_shard::collect_gguf_inputs;
use crate::{GgufMmap, SurgError};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const RAW_HASH_BUF_BYTES: usize = 64 * 1024;
/// Multiple of 256 (LCM of block sizes 1, 32, 256): 32,768 elems -> 128 KiB f32 per side
/// (<= 512 KiB combined raw + decoded buffers across both sides).
const DEQUANT_CHUNK_ELEMS: usize = 32_768;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EquivMode {
    Structural,
    Raw,
    #[default]
    Dequant,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EquivOptions {
    pub mode: EquivMode,
    pub name_map: NameMapConfig,
    pub max_rmse: Option<f64>,
    pub max_abs_err: Option<f64>,
}

impl Default for EquivOptions {
    fn default() -> Self {
        Self {
            mode: EquivMode::Dequant,
            name_map: NameMapConfig::default(),
            max_rmse: None,
            max_abs_err: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShapeMatch {
    Exact,
    ReversedGgufOrder,
    Mismatch,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorEquivEntry {
    pub canonical_name: String,
    pub left_name: String,
    pub right_name: String,
    pub left_dtype: String,
    pub right_dtype: String,
    pub left_shape: Vec<u64>,
    pub right_shape: Vec<u64>,
    pub shape_match: ShapeMatch,
    pub equivalent: bool,
    pub has_non_finite: bool,
    pub left_raw_sha256: Option<String>,
    pub right_raw_sha256: Option<String>,
    pub left_dequant_sha256: Option<String>,
    pub right_dequant_sha256: Option<String>,
    pub max_abs_err: Option<f64>,
    pub rmse: Option<f64>,
    pub cosine_similarity: Option<f64>,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EquivReport {
    pub equivalent: bool,
    pub mode: EquivMode,
    pub left_format: String,
    pub right_format: String,
    pub effective_preset: NameMapPreset,
    pub matched_tensors: usize,
    pub mismatched_tensors: usize,
    pub left_only: Vec<String>,
    pub right_only: Vec<String>,
    pub tensors: Vec<TensorEquivEntry>,
}

struct EquivTensorLoc {
    file_path: PathBuf,
    name: String,
    dtype_name: String,
    ggml_type: Option<GgmlType>,
    shape: Vec<u64>,
    abs_offset: u64,
    byte_len: u64,
    element_count: u64,
}

struct LoadedSide {
    format: String,
    is_gguf: bool,
    arch: Option<String>,
    tensors: Vec<EquivTensorLoc>,
}

fn hex_encode(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn checked_elems(shape: &[u64]) -> Result<u64, SurgError> {
    shape
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .ok_or(SurgError::ArithmeticOverflow("equiv element count"))
}

fn read_exact_retry(f: &mut File, mut buf: &mut [u8]) -> Result<(), SurgError> {
    while !buf.is_empty() {
        match f.read(buf) {
            Ok(0) => {
                return Err(SurgError::UnexpectedEof {
                    context: "equiv tensor payload",
                    needed: buf.len(),
                    remaining: 0,
                });
            }
            Ok(n) => buf = &mut buf[n..],
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(SurgError::Io(e.to_string())),
        }
    }
    Ok(())
}

fn load_side(path: &Path) -> Result<LoadedSide, SurgError> {
    if path.is_dir() && !path.join("model.safetensors.index.json").is_file() {
        match discover_gguf_shard_set(path, None) {
            Ok(shards) if shards.len() > 1 => {
                let inputs = collect_gguf_inputs(&shards, true)?;
                let arch = {
                    let m = GgufMmap::open(&inputs.shard0_path)?;
                    let v = m.view()?;
                    match v.get_kv("general.architecture") {
                        Some(GgufValueRef::Str(s)) => Some(s.to_owned()),
                        _ => None,
                    }
                };
                let mut tensors = Vec::with_capacity(inputs.all_tensors.len());
                for t in inputs.all_tensors {
                    let shape = t.ne[..t.n_dims as usize].to_vec();
                    tensors.push(EquivTensorLoc {
                        file_path: t.src_path,
                        name: t.name,
                        dtype_name: t.ggml_type.name().to_owned(),
                        ggml_type: is_supported_dequant_type(t.ggml_type).then_some(t.ggml_type),
                        element_count: checked_elems(&shape)?,
                        shape,
                        abs_offset: t.abs_src_offset,
                        byte_len: t.byte_len,
                    });
                }
                return Ok(LoadedSide {
                    format: format!("gguf-v{}-sharded", inputs.version),
                    is_gguf: true,
                    arch,
                    tensors,
                });
            }
            Err(SurgError::PathTraversal(e)) => return Err(SurgError::PathTraversal(e)),
            _ => {}
        }
    }

    let target = resolve_checkpoint_target(path)?;
    let fname = target.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if fname.ends_with(".index.json") {
        let rep = validate_safetensors_index(&target, None)?;
        if !rep.valid {
            return Err(SurgError::ValidationFailed(rep.issues));
        }
        let idx = SafetensorsIndex::parse_file(&target)?;
        let parent = target.parent().unwrap_or_else(|| Path::new("."));
        let shards: BTreeSet<&str> = idx.weight_map.values().map(String::as_str).collect();
        let mut tensors = Vec::new();
        for shard in shards {
            let shard_path = parent.join(shard);
            let (view, _) = SafetensorsView::open_header(&shard_path)?;
            for t in view.tensors() {
                if idx.weight_map.get(&t.name).map(String::as_str) != Some(shard) {
                    continue;
                }
                tensors.push(EquivTensorLoc {
                    file_path: shard_path.clone(),
                    name: t.name.clone(),
                    dtype_name: t.dtype.clone(),
                    ggml_type: safetensor_dtype_to_ggml(&t.dtype),
                    element_count: checked_elems(&t.shape)?,
                    shape: t.shape.clone(),
                    abs_offset: view.data_base() + t.data_offsets[0],
                    byte_len: t.data_offsets[1] - t.data_offsets[0],
                });
            }
        }
        return Ok(LoadedSide {
            format: "safetensors-sharded".to_owned(),
            is_gguf: false,
            arch: None,
            tensors,
        });
    }

    if is_gguf_file(&target)? || fname.ends_with(".gguf") {
        let mapped = GgufMmap::open(&target)?;
        let view = mapped.view()?;
        let rep = view.validate(mapped.file_len());
        if !rep.valid {
            return Err(SurgError::ValidationFailed(rep.issues));
        }
        let format = format!("gguf-v{}", view.version());
        let arch = match view.get_kv("general.architecture") {
            Some(GgufValueRef::Str(s)) => Some(s.to_owned()),
            _ => None,
        };
        let data_base = view.data_base()?;
        let mut tensors = Vec::with_capacity(view.tensors().len());
        for t in view.tensors() {
            let shape = t.active_dims().to_vec();
            let byte_len = t
                .ggml_type
                .checked_tensor_bytes(t.name, t.n_dims, &t.ne)
                .expect("validated");
            tensors.push(EquivTensorLoc {
                file_path: target.clone(),
                name: t.name.to_owned(),
                dtype_name: t.ggml_type.name().to_owned(),
                ggml_type: is_supported_dequant_type(t.ggml_type).then_some(t.ggml_type),
                element_count: checked_elems(&shape)?,
                shape,
                abs_offset: data_base + t.rel_offset,
                byte_len,
            });
        }
        drop(mapped);
        return Ok(LoadedSide {
            format,
            is_gguf: true,
            arch,
            tensors,
        });
    }

    let (view, file_len) = SafetensorsView::open_header(&target)?;
    let rep = view.validate(file_len);
    if !rep.valid {
        return Err(SurgError::ValidationFailed(rep.issues));
    }
    let mut tensors = Vec::with_capacity(view.tensors().len());
    for t in view.tensors() {
        tensors.push(EquivTensorLoc {
            file_path: target.clone(),
            name: t.name.clone(),
            dtype_name: t.dtype.clone(),
            ggml_type: safetensor_dtype_to_ggml(&t.dtype),
            element_count: checked_elems(&t.shape)?,
            shape: t.shape.clone(),
            abs_offset: view.data_base() + t.data_offsets[0],
            byte_len: t.data_offsets[1] - t.data_offsets[0],
        });
    }
    Ok(LoadedSide {
        format: "safetensors".to_owned(),
        is_gguf: false,
        arch: None,
        tensors,
    })
}

fn sha256_raw_loc(
    open: &mut Option<(PathBuf, File)>,
    loc: &EquivTensorLoc,
    buf: &mut [u8],
) -> Result<String, SurgError> {
    if open
        .as_ref()
        .map(|(p, _)| p != &loc.file_path)
        .unwrap_or(true)
    {
        let f = File::open(&loc.file_path).map_err(|e| SurgError::Io(e.to_string()))?;
        *open = Some((loc.file_path.clone(), f));
    }
    let f = &mut open.as_mut().expect("opened").1;
    f.seek(SeekFrom::Start(loc.abs_offset))
        .map_err(|e| SurgError::Io(e.to_string()))?;
    let mut hasher = Sha256::new();
    let mut rem = loc.byte_len;
    while rem > 0 {
        let step = usize::try_from(rem).unwrap_or(usize::MAX).min(buf.len());
        read_exact_retry(f, &mut buf[..step])?;
        hasher.update(&buf[..step]);
        rem -= step as u64;
    }
    Ok(hex_encode(&hasher.finalize().into()))
}

fn decode_chunk(
    f: &mut File,
    ty: GgmlType,
    elems: usize,
    raw_buf: &mut Vec<u8>,
    out: &mut [f32],
) -> Result<(), SurgError> {
    let (bs, ts) = ty.block_geometry();
    let (bs_u, ts_u) = (bs as usize, ts as usize);
    if elems % bs_u != 0 {
        return Err(SurgError::InvalidArgument(format!(
            "chunk elems={elems} not divisible by {} block_size={bs_u}",
            ty.name()
        )));
    }
    let blocks = elems / bs_u;
    let raw_bytes = blocks * ts_u;
    if raw_buf.len() < raw_bytes {
        raw_buf.resize(raw_bytes, 0);
    }
    read_exact_retry(f, &mut raw_buf[..raw_bytes])?;
    for (idx, blk) in raw_buf[..raw_bytes].chunks_exact(ts_u).enumerate() {
        dequant_block(ty, blk, &mut out[idx * bs_u..(idx + 1) * bs_u])?;
    }
    Ok(())
}

struct DequantScratch {
    left_open: Option<(PathBuf, File)>,
    right_open: Option<(PathBuf, File)>,
    left_raw: Vec<u8>,
    right_raw: Vec<u8>,
    left_f32: Vec<f32>,
    right_f32: Vec<f32>,
    left_hash_bytes: Vec<u8>,
    right_hash_bytes: Vec<u8>,
}

impl DequantScratch {
    fn new() -> Self {
        Self {
            left_open: None,
            right_open: None,
            left_raw: Vec::new(),
            right_raw: Vec::new(),
            left_f32: vec![0.0f32; DEQUANT_CHUNK_ELEMS],
            right_f32: vec![0.0f32; DEQUANT_CHUNK_ELEMS],
            left_hash_bytes: Vec::with_capacity(DEQUANT_CHUNK_ELEMS * 4),
            right_hash_bytes: Vec::with_capacity(DEQUANT_CHUNK_ELEMS * 4),
        }
    }
}

fn open_at<'a>(
    slot: &'a mut Option<(PathBuf, File)>,
    path: &Path,
    offset: u64,
) -> Result<&'a mut File, SurgError> {
    if slot.as_ref().map(|(p, _)| p != path).unwrap_or(true) {
        let f = File::open(path).map_err(|e| SurgError::Io(e.to_string()))?;
        *slot = Some((path.to_path_buf(), f));
    }
    let f = &mut slot.as_mut().expect("opened").1;
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| SurgError::Io(e.to_string()))?;
    Ok(f)
}

struct DequantOutcome {
    equivalent: bool,
    has_non_finite: bool,
    left_sha256: String,
    right_sha256: String,
    max_abs_err: Option<f64>,
    rmse: Option<f64>,
    cosine_similarity: Option<f64>,
    reason: Option<String>,
}

fn compare_dequant(
    l: &EquivTensorLoc,
    r: &EquivTensorLoc,
    lty: GgmlType,
    rty: GgmlType,
    opts: &EquivOptions,
    sc: &mut DequantScratch,
) -> Result<DequantOutcome, SurgError> {
    let lf = open_at(&mut sc.left_open, &l.file_path, l.abs_offset)?;
    let rf = open_at(&mut sc.right_open, &r.file_path, r.abs_offset)?;

    let mut l_hasher = Sha256::new();
    let mut r_hasher = Sha256::new();
    let mut has_non_finite = false;
    let mut max_abs = 0.0f64;
    let (mut sum_sq, mut sum_sq_c) = (0.0f64, 0.0f64);
    let (mut dot, mut norm_l, mut norm_r) = (0.0f64, 0.0f64, 0.0f64);

    let total = l.element_count;
    let mut done = 0u64;
    while done < total {
        let step = (total - done).min(DEQUANT_CHUNK_ELEMS as u64) as usize;
        decode_chunk(lf, lty, step, &mut sc.left_raw, &mut sc.left_f32[..step])?;
        decode_chunk(rf, rty, step, &mut sc.right_raw, &mut sc.right_f32[..step])?;

        sc.left_hash_bytes.clear();
        sc.right_hash_bytes.clear();
        for i in 0..step {
            let lv = sc.left_f32[i];
            let rv = sc.right_f32[i];
            let lb = if lv == 0.0 { 0u32 } else { lv.to_bits() };
            let rb = if rv == 0.0 { 0u32 } else { rv.to_bits() };
            sc.left_hash_bytes.extend_from_slice(&lb.to_le_bytes());
            sc.right_hash_bytes.extend_from_slice(&rb.to_le_bytes());

            if lv.is_nan() || rv.is_nan() {
                has_non_finite = true;
            } else if lv.is_infinite() || rv.is_infinite() {
                if lv != rv {
                    has_non_finite = true;
                }
            } else {
                let lx = lv as f64;
                let rx = rv as f64;
                let diff = (lx - rx).abs();
                if diff > max_abs {
                    max_abs = diff;
                }
                let y = diff * diff - sum_sq_c;
                let t = sum_sq + y;
                sum_sq_c = (t - sum_sq) - y;
                sum_sq = t;
                dot += lx * rx;
                norm_l += lx * lx;
                norm_r += rx * rx;
            }
        }
        l_hasher.update(&sc.left_hash_bytes);
        r_hasher.update(&sc.right_hash_bytes);
        done += step as u64;
    }

    let l_hex = hex_encode(&l_hasher.finalize().into());
    let r_hex = hex_encode(&r_hasher.finalize().into());
    let rmse = (!has_non_finite && total > 0)
        .then(|| (sum_sq / (total as f64)).sqrt())
        .filter(|v| v.is_finite());
    let max_abs_opt = (!has_non_finite && total > 0)
        .then_some(max_abs)
        .filter(|v| v.is_finite());
    let cosine = if has_non_finite || total == 0 {
        None
    } else if norm_l > 0.0 && norm_r > 0.0 {
        Some(dot / (norm_l.sqrt() * norm_r.sqrt())).filter(|v| v.is_finite())
    } else if norm_l == 0.0 && norm_r == 0.0 {
        Some(1.0)
    } else {
        Some(0.0)
    };

    let (eq, reason) = if has_non_finite {
        (
            false,
            Some("non-finite element (NaN or mismatched Inf) fails Dequant equivalence".to_owned()),
        )
    } else {
        match (opts.max_rmse, opts.max_abs_err) {
            (None, None) => {
                if l_hex == r_hex {
                    (true, None)
                } else {
                    (false, Some("dequant SHA-256 mismatch".to_owned()))
                }
            }
            (Some(r_lim), None) => {
                if rmse.is_some_and(|v| v <= r_lim) {
                    (true, None)
                } else {
                    (
                        false,
                        Some(format!("rmse={rmse:?} exceeds max_rmse={r_lim}")),
                    )
                }
            }
            (None, Some(a_lim)) => {
                if max_abs_opt.is_some_and(|v| v <= a_lim) {
                    (true, None)
                } else {
                    (
                        false,
                        Some(format!(
                            "max_abs_err={max_abs_opt:?} exceeds max_abs_err={a_lim}"
                        )),
                    )
                }
            }
            (Some(r_lim), Some(a_lim)) => {
                let ok_r = rmse.is_some_and(|v| v <= r_lim);
                let ok_a = max_abs_opt.is_some_and(|v| v <= a_lim);
                if ok_r && ok_a {
                    (true, None)
                } else {
                    (
                        false,
                        Some(format!(
                            "tolerance exceeded: rmse={rmse:?} (lim {r_lim}), max_abs_err={max_abs_opt:?} (lim {a_lim})"
                        )),
                    )
                }
            }
        }
    };
    Ok(DequantOutcome {
        equivalent: eq,
        has_non_finite,
        left_sha256: l_hex,
        right_sha256: r_hex,
        max_abs_err: max_abs_opt,
        rmse,
        cosine_similarity: cosine,
        reason,
    })
}

fn validate_equiv_options(opts: &EquivOptions) -> Result<(), SurgError> {
    opts.name_map.validate_no_collisions()?;
    if let Some(r) = opts.max_rmse {
        if !r.is_finite() || r < 0.0 {
            return Err(SurgError::InvalidArgument(
                "max_rmse must be finite and >= 0.0".to_owned(),
            ));
        }
    }
    if let Some(a) = opts.max_abs_err {
        if !a.is_finite() || a < 0.0 {
            return Err(SurgError::InvalidArgument(
                "max_abs_err must be finite and >= 0.0".to_owned(),
            ));
        }
    }
    Ok(())
}

/// Verifies structural, raw-byte, or element-synchronized dequantized equivalence across single or
/// sharded GGUF and Safetensors checkpoints with bounded `<= 1 MiB` streaming buffers.
pub fn verify_checkpoint_equivalence(
    left: &Path,
    right: &Path,
    opts: &EquivOptions,
) -> Result<EquivReport, SurgError> {
    validate_equiv_options(opts)?;
    let l_side = load_side(left)?;
    let r_side = load_side(right)?;
    let cross_format = l_side.is_gguf != r_side.is_gguf;
    let detected_arch = l_side.arch.as_deref().or(r_side.arch.as_deref());
    let effective_preset = resolve_preset(
        opts.name_map.preset,
        l_side.is_gguf,
        r_side.is_gguf,
        detected_arch,
    );

    let mut l_map: BTreeMap<String, EquivTensorLoc> = BTreeMap::new();
    for t in l_side.tensors {
        let canon =
            canonicalize_tensor_name(&t.name, l_side.is_gguf, effective_preset, &opts.name_map);
        if l_map.insert(canon.clone(), t).is_some() {
            return Err(SurgError::DuplicateKey {
                scope: "name_map.collision",
                key: canon,
            });
        }
    }
    let mut r_map: BTreeMap<String, EquivTensorLoc> = BTreeMap::new();
    for t in r_side.tensors {
        let canon =
            canonicalize_tensor_name(&t.name, r_side.is_gguf, effective_preset, &opts.name_map);
        if r_map.insert(canon.clone(), t).is_some() {
            return Err(SurgError::DuplicateKey {
                scope: "name_map.collision",
                key: canon,
            });
        }
    }

    let mut left_only = Vec::new();
    let mut right_only = Vec::new();
    for k in l_map.keys() {
        if !r_map.contains_key(k) {
            left_only.push(k.clone());
        }
    }
    for k in r_map.keys() {
        if !l_map.contains_key(k) {
            right_only.push(k.clone());
        }
    }

    let mut raw_buf = if opts.mode == EquivMode::Raw {
        vec![0u8; RAW_HASH_BUF_BYTES]
    } else {
        Vec::new()
    };
    let mut l_raw_open: Option<(PathBuf, File)> = None;
    let mut r_raw_open: Option<(PathBuf, File)> = None;
    let mut deq = (opts.mode == EquivMode::Dequant).then(DequantScratch::new);

    let mut entries = Vec::new();
    let (mut matched, mut mismatched) = (0usize, 0usize);

    for (canon, l_loc) in &l_map {
        let Some(r_loc) = r_map.get(canon) else {
            continue;
        };
        let shape_match = if l_loc.shape == r_loc.shape {
            ShapeMatch::Exact
        } else if cross_format && is_reversed_shape(&l_loc.shape, &r_loc.shape) {
            ShapeMatch::ReversedGgufOrder
        } else {
            ShapeMatch::Mismatch
        };

        let mut entry = TensorEquivEntry {
            canonical_name: canon.clone(),
            left_name: l_loc.name.clone(),
            right_name: r_loc.name.clone(),
            left_dtype: l_loc.dtype_name.clone(),
            right_dtype: r_loc.dtype_name.clone(),
            left_shape: l_loc.shape.clone(),
            right_shape: r_loc.shape.clone(),
            shape_match,
            equivalent: false,
            has_non_finite: false,
            left_raw_sha256: None,
            right_raw_sha256: None,
            left_dequant_sha256: None,
            right_dequant_sha256: None,
            max_abs_err: None,
            rmse: None,
            cosine_similarity: None,
            reason: None,
        };

        if shape_match == ShapeMatch::Mismatch {
            entry.reason = Some(format!(
                "shape mismatch: {:?} vs {:?}",
                l_loc.shape, r_loc.shape
            ));
        } else {
            match opts.mode {
                EquivMode::Structural => {
                    if l_loc.dtype_name == r_loc.dtype_name {
                        entry.equivalent = true;
                    } else {
                        entry.reason = Some(format!(
                            "dtype mismatch: {} vs {}",
                            l_loc.dtype_name, r_loc.dtype_name
                        ));
                    }
                }
                EquivMode::Raw => {
                    let lh = sha256_raw_loc(&mut l_raw_open, l_loc, &mut raw_buf)?;
                    let rh = sha256_raw_loc(&mut r_raw_open, r_loc, &mut raw_buf)?;
                    let eq = l_loc.dtype_name == r_loc.dtype_name
                        && l_loc.byte_len == r_loc.byte_len
                        && lh == rh;
                    if !eq {
                        entry.reason = Some("raw dtype/length/digest mismatch".to_owned());
                    }
                    entry.left_raw_sha256 = Some(lh);
                    entry.right_raw_sha256 = Some(rh);
                    entry.equivalent = eq;
                }
                EquivMode::Dequant => match (l_loc.ggml_type, r_loc.ggml_type) {
                    (Some(lty), Some(rty)) if l_loc.element_count == r_loc.element_count => {
                        let sc = deq.as_mut().expect("dequant scratch");
                        let out = compare_dequant(l_loc, r_loc, lty, rty, opts, sc)?;
                        entry.equivalent = out.equivalent;
                        entry.has_non_finite = out.has_non_finite;
                        entry.left_dequant_sha256 = Some(out.left_sha256);
                        entry.right_dequant_sha256 = Some(out.right_sha256);
                        entry.max_abs_err = out.max_abs_err;
                        entry.rmse = out.rmse;
                        entry.cosine_similarity = out.cosine_similarity;
                        entry.reason = out.reason;
                    }
                    _ => {
                        entry.reason = Some(format!(
                            "unsupported dequant dtype pair ({}, {}) or element count mismatch",
                            l_loc.dtype_name, r_loc.dtype_name
                        ));
                    }
                },
            }
        }

        if entry.equivalent {
            matched += 1;
        } else {
            mismatched += 1;
        }
        entries.push(entry);
    }

    let equivalent = left_only.is_empty() && right_only.is_empty() && mismatched == 0;
    Ok(EquivReport {
        equivalent,
        mode: opts.mode,
        left_format: l_side.format,
        right_format: r_side.format,
        effective_preset,
        matched_tensors: matched,
        mismatched_tensors: mismatched,
        left_only,
        right_only,
        tensors: entries,
    })
}

//! Bounded-RSS streaming per-tensor health & quantization-block anomaly scanner (`gguf-surg audit`).

use crate::checkpoint::{is_gguf_file, resolve_checkpoint_target};
use crate::dequant::{dequant_block, is_supported_dequant_type, safetensor_dtype_to_ggml};
use crate::gguf_types::GgmlType;
use crate::glob_match::glob_match;
use crate::safetensors::SafetensorsView;
use crate::safetensors_index::{validate_safetensors_index, SafetensorsIndex};
use crate::surgeon::discover_gguf_shard_set;
use crate::surgeon_gguf_shard::collect_gguf_inputs;
use crate::{GgufMmap, SurgError};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const MAX_AUDIT_BUF_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, PartialEq)]
pub struct AuditOptions {
    pub tensor_globs: Vec<String>,
    pub outlier_sigma: f64,
    pub max_outlier_ratio: Option<f64>,
    pub max_zero_scale_ratio: Option<f64>,
}

impl Default for AuditOptions {
    fn default() -> Self {
        Self {
            tensor_globs: Vec::new(),
            outlier_sigma: 6.0,
            max_outlier_ratio: None,
            max_zero_scale_ratio: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditStatus {
    Healthy,
    Anomalous,
    UnsupportedDtype,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditAnomaly {
    pub code: String,
    pub severity: String,
    pub message: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorAuditReport {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub status: AuditStatus,
    pub element_count: u64,
    pub block_count: u64,
    pub nan_count: u64,
    pub inf_count: u64,
    pub zero_scale_blocks: u64,
    pub zero_scale_ratio: Option<f64>,
    pub non_finite_scale_blocks: u64,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub rms: Option<f64>,
    pub max_abs_rms_ratio: Option<f64>,
    pub outlier_count: u64,
    pub outlier_ratio: Option<f64>,
    pub anomalies: Vec<AuditAnomaly>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditReport {
    pub format: String,
    pub healthy: bool,
    pub audited_tensors: usize,
    pub unsupported_tensors: usize,
    pub anomalous_tensors: usize,
    pub total_nan_count: u64,
    pub total_inf_count: u64,
    pub total_zero_scale_blocks: u64,
    pub total_non_finite_scale_blocks: u64,
    pub total_outlier_count: u64,
    pub tensors: Vec<TensorAuditReport>,
}

struct AuditTensorSpec {
    file_path: PathBuf,
    name: String,
    dtype_name: String,
    ggml_type: Option<GgmlType>,
    shape: Vec<u64>,
    abs_offset: u64,
    byte_len: u64,
    element_count: u64,
}

fn validate_options(opts: &AuditOptions) -> Result<(), SurgError> {
    if !opts.outlier_sigma.is_finite() || opts.outlier_sigma <= 0.0 {
        return Err(SurgError::InvalidArgument(
            "outlier_sigma must be finite and > 0".to_owned(),
        ));
    }
    if let Some(r) = opts.max_outlier_ratio {
        if !r.is_finite() || !(0.0..=1.0).contains(&r) {
            return Err(SurgError::InvalidArgument(
                "max_outlier_ratio must be finite and in [0.0, 1.0]".to_owned(),
            ));
        }
    }
    if let Some(r) = opts.max_zero_scale_ratio {
        if !r.is_finite() || !(0.0..=1.0).contains(&r) {
            return Err(SurgError::InvalidArgument(
                "max_zero_scale_ratio must be finite and in [0.0, 1.0]".to_owned(),
            ));
        }
    }
    Ok(())
}

fn matches_filter(name: &str, patterns: &[String]) -> bool {
    patterns.is_empty() || patterns.iter().any(|p| glob_match(p, name))
}

fn checked_elem_count(shape: &[u64]) -> Result<u64, SurgError> {
    shape
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .ok_or(SurgError::ArithmeticOverflow("audit element count"))
}

fn read_exact_retry(f: &mut File, mut buf: &mut [u8]) -> Result<(), SurgError> {
    while !buf.is_empty() {
        match f.read(buf) {
            Ok(0) => {
                return Err(SurgError::UnexpectedEof {
                    context: "audit tensor payload",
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

fn collect_specs(
    path: &Path,
    opts: &AuditOptions,
) -> Result<(String, Vec<AuditTensorSpec>), SurgError> {
    if path.is_dir() && !path.join("model.safetensors.index.json").is_file() {
        match discover_gguf_shard_set(path, None) {
            Ok(shards) if shards.len() > 1 => {
                let inputs = collect_gguf_inputs(&shards, true)?;
                let mut specs = Vec::new();
                for t in inputs.all_tensors {
                    if !matches_filter(&t.name, &opts.tensor_globs) {
                        continue;
                    }
                    let shape = t.ne[..t.n_dims as usize].to_vec();
                    specs.push(AuditTensorSpec {
                        file_path: t.src_path,
                        name: t.name,
                        dtype_name: t.ggml_type.name().to_owned(),
                        ggml_type: is_supported_dequant_type(t.ggml_type).then_some(t.ggml_type),
                        element_count: checked_elem_count(&shape)?,
                        shape,
                        abs_offset: t.abs_src_offset,
                        byte_len: t.byte_len,
                    });
                }
                return Ok((format!("gguf-v{}-sharded", inputs.version), specs));
            }
            Err(SurgError::PathTraversal(msg)) => return Err(SurgError::PathTraversal(msg)),
            _ => {}
        }
    }
    let target = resolve_checkpoint_target(path)?;
    let name = target.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if name.ends_with(".index.json") {
        let rep = validate_safetensors_index(&target, None)?;
        if !rep.valid {
            return Err(SurgError::ValidationFailed(rep.issues));
        }
        let idx = SafetensorsIndex::parse_file(&target)?;
        let parent = target.parent().unwrap_or_else(|| Path::new("."));
        let shards: BTreeSet<&str> = idx.weight_map.values().map(String::as_str).collect();
        let mut specs = Vec::new();
        for shard in shards {
            let shard_path = parent.join(shard);
            let (view, _) = SafetensorsView::open_header(&shard_path)?;
            for t in view.tensors() {
                if idx.weight_map.get(&t.name).map(String::as_str) != Some(shard)
                    || !matches_filter(&t.name, &opts.tensor_globs)
                {
                    continue;
                }
                specs.push(AuditTensorSpec {
                    file_path: shard_path.clone(),
                    name: t.name.clone(),
                    dtype_name: t.dtype.clone(),
                    ggml_type: safetensor_dtype_to_ggml(&t.dtype),
                    shape: t.shape.clone(),
                    abs_offset: view.data_base() + t.data_offsets[0],
                    byte_len: t.data_offsets[1] - t.data_offsets[0],
                    element_count: checked_elem_count(&t.shape)?,
                });
            }
        }
        return Ok(("safetensors-sharded".to_owned(), specs));
    }
    if is_gguf_file(&target)? || name.ends_with(".gguf") {
        let mapped = GgufMmap::open(&target)?;
        let view = mapped.view()?;
        let rep = view.validate(mapped.file_len());
        if !rep.valid {
            return Err(SurgError::ValidationFailed(rep.issues));
        }
        let fmt = format!("gguf-v{}", view.version());
        let data_base = view.data_base()?;
        let mut specs = Vec::new();
        for t in view.tensors() {
            if !matches_filter(t.name, &opts.tensor_globs) {
                continue;
            }
            let byte_len = t
                .ggml_type
                .checked_tensor_bytes(t.name, t.n_dims, &t.ne)
                .expect("validated");
            let shape = t.active_dims().to_vec();
            specs.push(AuditTensorSpec {
                file_path: target.clone(),
                name: t.name.to_owned(),
                dtype_name: t.ggml_type.name().to_owned(),
                ggml_type: is_supported_dequant_type(t.ggml_type).then_some(t.ggml_type),
                element_count: checked_elem_count(&shape)?,
                shape,
                abs_offset: data_base + t.rel_offset,
                byte_len,
            });
        }
        drop(mapped);
        return Ok((fmt, specs));
    }
    let (view, file_len) = SafetensorsView::open_header(&target)?;
    let rep = view.validate(file_len);
    if !rep.valid {
        return Err(SurgError::ValidationFailed(rep.issues));
    }
    let mut specs = Vec::new();
    for t in view.tensors() {
        if !matches_filter(&t.name, &opts.tensor_globs) {
            continue;
        }
        specs.push(AuditTensorSpec {
            file_path: target.clone(),
            name: t.name.clone(),
            dtype_name: t.dtype.clone(),
            ggml_type: safetensor_dtype_to_ggml(&t.dtype),
            shape: t.shape.clone(),
            abs_offset: view.data_base() + t.data_offsets[0],
            byte_len: t.data_offsets[1] - t.data_offsets[0],
            element_count: checked_elem_count(&t.shape)?,
        });
    }
    Ok(("safetensors".to_owned(), specs))
}

fn stream_tensor_blocks<F>(
    file: &mut File,
    spec: &AuditTensorSpec,
    ty: GgmlType,
    buf: &mut [u8],
    mut visit: F,
) -> Result<(), SurgError>
where
    F: FnMut(crate::dequant::BlockScaleHealth, &[f32]),
{
    let (bs, ts) = ty.block_geometry();
    let (bs_u, ts_u) = (bs as usize, ts as usize);
    if spec.byte_len % ts != 0 {
        return Err(SurgError::InvalidArgument(format!(
            "tensor '{}' byte_len={} not divisible by type_size={ts}",
            spec.name, spec.byte_len
        )));
    }
    let chunk_cap = ((buf.len() / ts_u).max(1)) * ts_u;
    let mut scratch = [0.0f32; 256];
    file.seek(SeekFrom::Start(spec.abs_offset))
        .map_err(|e| SurgError::Io(e.to_string()))?;
    let mut remaining = spec.byte_len;
    while remaining > 0 {
        let to_read = usize::try_from(remaining)
            .unwrap_or(usize::MAX)
            .min(chunk_cap);
        let slice = &mut buf[..to_read];
        read_exact_retry(file, slice)?;
        for blk in slice.chunks_exact(ts_u) {
            let health = dequant_block(ty, blk, &mut scratch[..bs_u])?;
            visit(health, &scratch[..bs_u]);
        }
        remaining -= to_read as u64;
    }
    Ok(())
}

fn unsupported_report(spec: &AuditTensorSpec) -> TensorAuditReport {
    TensorAuditReport {
        name: spec.name.clone(),
        dtype: spec.dtype_name.clone(),
        shape: spec.shape.clone(),
        status: AuditStatus::UnsupportedDtype,
        element_count: spec.element_count,
        block_count: 0,
        nan_count: 0,
        inf_count: 0,
        zero_scale_blocks: 0,
        zero_scale_ratio: None,
        non_finite_scale_blocks: 0,
        min: None,
        max: None,
        rms: None,
        max_abs_rms_ratio: None,
        outlier_count: 0,
        outlier_ratio: None,
        anomalies: Vec::new(),
    }
}

fn audit_one_tensor(
    file: &mut File,
    spec: &AuditTensorSpec,
    ty: GgmlType,
    opts: &AuditOptions,
    buf: &mut [u8],
) -> Result<TensorAuditReport, SurgError> {
    let (bs, ts) = ty.block_geometry();
    let quantized = bs > 1;
    let block_count = if quantized { spec.byte_len / ts } else { 0 };
    let (mut nan_count, mut inf_count, mut finite_count) = (0u64, 0u64, 0u64);
    let (mut zero_scale_blocks, mut non_finite_scale_blocks) = (0u64, 0u64);
    let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut sum_sq, mut sum_sq_c) = (0.0f64, 0.0f64);

    stream_tensor_blocks(file, spec, ty, buf, |health, vals| {
        if quantized {
            zero_scale_blocks += u64::from(health.zero_scale);
            non_finite_scale_blocks += u64::from(health.non_finite_scale);
        }
        for &v in vals {
            if v.is_nan() {
                nan_count += 1;
            } else if v.is_infinite() {
                inf_count += 1;
            } else {
                let x = v as f64;
                finite_count += 1;
                if x < min_v {
                    min_v = x;
                }
                if x > max_v {
                    max_v = x;
                }
                let y = x * x - sum_sq_c;
                let t = sum_sq + y;
                sum_sq_c = (t - sum_sq) - y;
                sum_sq = t;
            }
        }
    })?;

    let (min, max, rms, max_abs_rms_ratio) = if finite_count > 0 {
        let rms_val = (sum_sq / (finite_count as f64)).sqrt();
        let max_abs = min_v.abs().max(max_v.abs());
        let ratio = if rms_val > 0.0 {
            Some(max_abs / rms_val).filter(|v| v.is_finite())
        } else {
            Some(0.0)
        };
        (
            Some(min_v).filter(|v| v.is_finite()),
            Some(max_v).filter(|v| v.is_finite()),
            Some(rms_val).filter(|v| v.is_finite()),
            ratio,
        )
    } else {
        (None, None, None, None)
    };

    let mut outlier_count = 0u64;
    if let (Some(r), Some(mn), Some(mx)) = (rms, min, max) {
        let threshold = opts.outlier_sigma * r;
        if r > 0.0 && mn.abs().max(mx.abs()) > threshold {
            stream_tensor_blocks(file, spec, ty, buf, |_, vals| {
                for &v in vals {
                    if v.is_finite() && (v as f64).abs() > threshold {
                        outlier_count += 1;
                    }
                }
            })?;
        }
    }

    let zero_scale_ratio = (block_count > 0).then(|| zero_scale_blocks as f64 / block_count as f64);
    let outlier_ratio =
        (spec.element_count > 0).then(|| outlier_count as f64 / spec.element_count as f64);

    let mut anomalies = Vec::new();
    let mut hard_fail = false;
    if nan_count > 0 {
        hard_fail = true;
        anomalies.push(AuditAnomaly {
            code: "NAN_VALUES".to_owned(),
            severity: "error".to_owned(),
            message: format!("tensor '{}' contains {nan_count} NaN element(s)", spec.name),
        });
    }
    if inf_count > 0 {
        hard_fail = true;
        anomalies.push(AuditAnomaly {
            code: "INF_VALUES".to_owned(),
            severity: "error".to_owned(),
            message: format!("tensor '{}' contains {inf_count} Inf element(s)", spec.name),
        });
    }
    if non_finite_scale_blocks > 0 {
        hard_fail = true;
        anomalies.push(AuditAnomaly {
            code: "NON_FINITE_SCALE_BLOCK".to_owned(),
            severity: "error".to_owned(),
            message: format!(
                "tensor '{}' contains {non_finite_scale_blocks} non-finite scale block(s)",
                spec.name
            ),
        });
    }
    if zero_scale_blocks > 0 {
        let ratio = zero_scale_ratio.unwrap_or(0.0);
        let exceeded = opts.max_zero_scale_ratio.is_some_and(|max_r| ratio > max_r);
        if exceeded {
            hard_fail = true;
        }
        anomalies.push(AuditAnomaly {
            code: "ZERO_SCALE_BLOCK".to_owned(),
            severity: if exceeded { "error" } else { "info" }.to_owned(),
            message: format!(
                "tensor '{}' has {zero_scale_blocks}/{block_count} zero-scale block(s) (ratio={ratio:.6})",
                spec.name
            ),
        });
    }
    if let (Some(max_r), Some(ratio)) = (opts.max_outlier_ratio, outlier_ratio) {
        if ratio > max_r {
            hard_fail = true;
            anomalies.push(AuditAnomaly {
                code: "HIGH_OUTLIER_RATIO".to_owned(),
                severity: "error".to_owned(),
                message: format!(
                    "tensor '{}' outlier_ratio={ratio:.6} exceeds max_outlier_ratio={max_r:.6}",
                    spec.name
                ),
            });
        }
    }

    Ok(TensorAuditReport {
        name: spec.name.clone(),
        dtype: spec.dtype_name.clone(),
        shape: spec.shape.clone(),
        status: if hard_fail {
            AuditStatus::Anomalous
        } else {
            AuditStatus::Healthy
        },
        element_count: spec.element_count,
        block_count,
        nan_count,
        inf_count,
        zero_scale_blocks,
        zero_scale_ratio,
        non_finite_scale_blocks,
        min,
        max,
        rms,
        max_abs_rms_ratio,
        outlier_count,
        outlier_ratio,
        anomalies,
    })
}

/// Streams a GGUF or Safetensors checkpoint through a `<= 1 MiB` buffer to detect numerical
/// corruption (NaN/Inf), quantization scale anomalies, and `> k*sigma` weight outliers.
pub fn audit_checkpoint(path: &Path, opts: &AuditOptions) -> Result<AuditReport, SurgError> {
    validate_options(opts)?;
    let (format, specs) = collect_specs(path, opts)?;
    let max_bytes = specs.iter().map(|s| s.byte_len).max().unwrap_or(4096);
    let buf_len = usize::try_from(max_bytes)
        .unwrap_or(MAX_AUDIT_BUF_BYTES)
        .clamp(4096, MAX_AUDIT_BUF_BYTES);
    let mut buf = vec![0u8; buf_len];
    let mut open_file: Option<(PathBuf, File)> = None;

    let mut report = AuditReport {
        format,
        healthy: true,
        audited_tensors: 0,
        unsupported_tensors: 0,
        anomalous_tensors: 0,
        total_nan_count: 0,
        total_inf_count: 0,
        total_zero_scale_blocks: 0,
        total_non_finite_scale_blocks: 0,
        total_outlier_count: 0,
        tensors: Vec::with_capacity(specs.len()),
    };

    for spec in &specs {
        let t_rep = if let Some(ty) = spec.ggml_type {
            if open_file
                .as_ref()
                .map(|(p, _)| p != &spec.file_path)
                .unwrap_or(true)
            {
                let f = File::open(&spec.file_path).map_err(|e| SurgError::Io(e.to_string()))?;
                open_file = Some((spec.file_path.clone(), f));
            }
            let f = &mut open_file.as_mut().expect("opened").1;
            audit_one_tensor(f, spec, ty, opts, &mut buf)?
        } else {
            unsupported_report(spec)
        };
        match t_rep.status {
            AuditStatus::Healthy => report.audited_tensors += 1,
            AuditStatus::Anomalous => {
                report.audited_tensors += 1;
                report.anomalous_tensors += 1;
                report.healthy = false;
            }
            AuditStatus::UnsupportedDtype => report.unsupported_tensors += 1,
        }
        report.total_nan_count += t_rep.nan_count;
        report.total_inf_count += t_rep.inf_count;
        report.total_zero_scale_blocks += t_rep.zero_scale_blocks;
        report.total_non_finite_scale_blocks += t_rep.non_finite_scale_blocks;
        report.total_outlier_count += t_rep.outlier_count;
        report.tensors.push(t_rep);
    }
    Ok(report)
}

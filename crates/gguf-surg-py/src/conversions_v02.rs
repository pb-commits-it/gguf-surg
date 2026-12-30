//! Structured Rust -> Python dictionary converters for `gguf_surg` v0.2 APIs.

use crate::conversions::to_py_err;
use gguf_surg_core::{
    AuditReport, AuditStatus, EquivMode, EquivReport, ExtractReceipt, NameMapConfig, NameMapPreset,
    PatchPlan, ShapeMatch,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};
use std::collections::BTreeMap;
use std::path::Path;

fn audit_status_str(s: AuditStatus) -> &'static str {
    match s {
        AuditStatus::Healthy => "healthy",
        AuditStatus::Anomalous => "anomalous",
        AuditStatus::UnsupportedDtype => "unsupported_dtype",
    }
}

fn equiv_mode_str(m: EquivMode) -> &'static str {
    match m {
        EquivMode::Structural => "structural",
        EquivMode::Raw => "raw",
        EquivMode::Dequant => "dequant",
    }
}

fn preset_str(p: NameMapPreset) -> &'static str {
    match p {
        NameMapPreset::Auto => "auto",
        NameMapPreset::Llama => "llama",
        NameMapPreset::Mistral => "mistral",
        NameMapPreset::Qwen2 => "qwen2",
        NameMapPreset::Identity => "identity",
    }
}

fn shape_match_str(s: ShapeMatch) -> &'static str {
    match s {
        ShapeMatch::Exact => "exact",
        ShapeMatch::ReversedGgufOrder => "reversed_gguf_order",
        ShapeMatch::Mismatch => "mismatch",
    }
}

pub(crate) fn parse_equiv_mode(raw: &str) -> PyResult<EquivMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "structural" => Ok(EquivMode::Structural),
        "raw" => Ok(EquivMode::Raw),
        "dequant" => Ok(EquivMode::Dequant),
        other => Err(PyValueError::new_err(format!(
            "unknown equiv mode '{other}' (expected structural|raw|dequant)"
        ))),
    }
}

pub(crate) fn parse_name_map_arg(
    arch_map: &str,
    name_map: Option<&Bound<'_, PyAny>>,
) -> PyResult<NameMapConfig> {
    let arch_preset = NameMapPreset::from_str_name(arch_map).map_err(to_py_err)?;
    let Some(obj) = name_map else {
        return Ok(NameMapConfig {
            preset: arch_preset,
            ..Default::default()
        });
    };
    if let Ok(path_str) = obj.cast::<PyString>() {
        let cow = path_str.to_cow()?;
        let mut cfg = NameMapConfig::parse_file(Path::new(cow.as_ref())).map_err(to_py_err)?;
        if arch_preset != NameMapPreset::Auto {
            cfg.preset = arch_preset;
        }
        return Ok(cfg);
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let preset = match dict.get_item("preset")? {
            Some(v) => NameMapPreset::from_str_name(&v.extract::<String>()?).map_err(to_py_err)?,
            None => arch_preset,
        };
        let exact = match dict.get_item("exact")? {
            Some(v) => v.extract::<BTreeMap<String, String>>()?,
            None => BTreeMap::new(),
        };
        let layer_suffixes = match dict.get_item("layer_suffixes")? {
            Some(v) => v.extract::<BTreeMap<String, String>>()?,
            None => BTreeMap::new(),
        };
        let cfg = NameMapConfig {
            preset,
            exact,
            layer_suffixes,
        };
        cfg.validate_no_collisions().map_err(to_py_err)?;
        return Ok(cfg);
    }
    Err(PyValueError::new_err(
        "name_map must be a JSON file path string or a dict",
    ))
}

pub(crate) fn audit_to_dict<'py>(py: Python<'py>, r: &AuditReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("format", &r.format)?;
    d.set_item("healthy", r.healthy)?;
    d.set_item("audited_tensors", r.audited_tensors)?;
    d.set_item("unsupported_tensors", r.unsupported_tensors)?;
    d.set_item("anomalous_tensors", r.anomalous_tensors)?;
    d.set_item("total_nan_count", r.total_nan_count)?;
    d.set_item("total_inf_count", r.total_inf_count)?;
    d.set_item("total_zero_scale_blocks", r.total_zero_scale_blocks)?;
    d.set_item(
        "total_non_finite_scale_blocks",
        r.total_non_finite_scale_blocks,
    )?;
    d.set_item("total_outlier_count", r.total_outlier_count)?;
    let tensors = PyList::empty(py);
    for t in &r.tensors {
        let td = PyDict::new(py);
        td.set_item("name", &t.name)?;
        td.set_item("dtype", &t.dtype)?;
        td.set_item("shape", &t.shape)?;
        td.set_item("status", audit_status_str(t.status))?;
        td.set_item("element_count", t.element_count)?;
        td.set_item("block_count", t.block_count)?;
        td.set_item("nan_count", t.nan_count)?;
        td.set_item("inf_count", t.inf_count)?;
        td.set_item("zero_scale_blocks", t.zero_scale_blocks)?;
        td.set_item("zero_scale_ratio", t.zero_scale_ratio)?;
        td.set_item("non_finite_scale_blocks", t.non_finite_scale_blocks)?;
        td.set_item("min", t.min)?;
        td.set_item("max", t.max)?;
        td.set_item("rms", t.rms)?;
        td.set_item("max_abs_rms_ratio", t.max_abs_rms_ratio)?;
        td.set_item("outlier_count", t.outlier_count)?;
        td.set_item("outlier_ratio", t.outlier_ratio)?;
        let anoms = PyList::empty(py);
        for a in &t.anomalies {
            let ad = PyDict::new(py);
            ad.set_item("code", &a.code)?;
            ad.set_item("severity", &a.severity)?;
            ad.set_item("message", &a.message)?;
            anoms.append(ad)?;
        }
        td.set_item("anomalies", anoms)?;
        tensors.append(td)?;
    }
    d.set_item("tensors", tensors)?;
    Ok(d)
}

pub(crate) fn extract_to_dict<'py>(
    py: Python<'py>,
    r: &ExtractReceipt,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("output_path", r.output_path.display().to_string())?;
    d.set_item("source_tensor_count", r.source_tensor_count)?;
    d.set_item("extracted_tensor_count", r.extracted_tensor_count)?;
    d.set_item("extracted_bytes", r.extracted_bytes)?;
    d.set_item("alignment", r.alignment)?;
    d.set_item("reindexed_layers", r.reindexed_layers)?;
    d.set_item("updated_block_count", r.updated_block_count)?;
    d.set_item("warnings", &r.warnings)?;
    Ok(d)
}

pub(crate) fn patch_plan_to_dict<'py>(
    py: Python<'py>,
    p: &PatchPlan,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("format", &p.format)?;
    d.set_item("in_place_compatible_layout", p.in_place_compatible_layout)?;
    d.set_item("would_patch_in_place", p.would_patch_in_place)?;
    d.set_item("needs_repack", p.needs_repack)?;
    d.set_item("old_alignment", p.old_alignment)?;
    d.set_item("new_alignment", p.new_alignment)?;
    d.set_item("old_data_base", p.old_data_base)?;
    d.set_item("new_data_base", p.new_data_base)?;
    d.set_item(
        "estimated_payload_bytes_copied",
        p.estimated_payload_bytes_copied,
    )?;
    d.set_item("kv_count_before", p.kv_count_before)?;
    d.set_item("kv_count_after", p.kv_count_after)?;
    let diffs = PyList::empty(py);
    for diff in &p.diffs {
        let dd = PyDict::new(py);
        dd.set_item("action", &diff.action)?;
        dd.set_item("key", &diff.key)?;
        dd.set_item("old_type", &diff.old_type)?;
        dd.set_item("new_type", &diff.new_type)?;
        dd.set_item("old_summary", &diff.old_summary)?;
        dd.set_item("new_summary", &diff.new_summary)?;
        dd.set_item("renamed_from", &diff.renamed_from)?;
        diffs.append(dd)?;
    }
    d.set_item("diffs", diffs)?;
    Ok(d)
}

pub(crate) fn equiv_to_dict<'py>(py: Python<'py>, r: &EquivReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("equivalent", r.equivalent)?;
    d.set_item("mode", equiv_mode_str(r.mode))?;
    d.set_item("left_format", &r.left_format)?;
    d.set_item("right_format", &r.right_format)?;
    d.set_item("effective_preset", preset_str(r.effective_preset))?;
    d.set_item("matched_tensors", r.matched_tensors)?;
    d.set_item("mismatched_tensors", r.mismatched_tensors)?;
    d.set_item("left_only", &r.left_only)?;
    d.set_item("right_only", &r.right_only)?;
    let tensors = PyList::empty(py);
    for t in &r.tensors {
        let td = PyDict::new(py);
        td.set_item("canonical_name", &t.canonical_name)?;
        td.set_item("left_name", &t.left_name)?;
        td.set_item("right_name", &t.right_name)?;
        td.set_item("left_dtype", &t.left_dtype)?;
        td.set_item("right_dtype", &t.right_dtype)?;
        td.set_item("left_shape", &t.left_shape)?;
        td.set_item("right_shape", &t.right_shape)?;
        td.set_item("shape_match", shape_match_str(t.shape_match))?;
        td.set_item("equivalent", t.equivalent)?;
        td.set_item("has_non_finite", t.has_non_finite)?;
        td.set_item("left_raw_sha256", &t.left_raw_sha256)?;
        td.set_item("right_raw_sha256", &t.right_raw_sha256)?;
        td.set_item("left_dequant_sha256", &t.left_dequant_sha256)?;
        td.set_item("right_dequant_sha256", &t.right_dequant_sha256)?;
        td.set_item("max_abs_err", t.max_abs_err)?;
        td.set_item("rmse", t.rmse)?;
        td.set_item("cosine_similarity", t.cosine_similarity)?;
        td.set_item("reason", &t.reason)?;
        tensors.append(td)?;
    }
    d.set_item("tensors", tensors)?;
    Ok(d)
}

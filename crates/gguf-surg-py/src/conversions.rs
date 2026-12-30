//! Structured Rust -> Python dictionary converters for `gguf_surg` PyO3 bindings.

use gguf_surg_core::{
    CheckpointSummary, DiffReport, PatchReceipt, ShardManifest, SurgError, ValidationReport,
};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

pub(crate) fn to_py_err(err: SurgError) -> PyErr {
    match err {
        SurgError::Io(msg) => PyIOError::new_err(msg),
        other => PyValueError::new_err(other.to_string()),
    }
}

pub(crate) fn summary_to_dict<'py>(
    py: Python<'py>,
    s: &CheckpointSummary,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("format", &s.format)?;
    d.set_item("alignment", s.alignment)?;
    d.set_item("data_base", s.data_base)?;
    d.set_item("total_tensor_bytes", s.total_tensor_bytes)?;
    d.set_item("metadata", &s.metadata)?;
    let tensors = PyDict::new(py);
    for (name, t) in &s.tensors {
        let td = PyDict::new(py);
        td.set_item("name", &t.name)?;
        td.set_item("dtype", &t.dtype)?;
        td.set_item("shape", &t.shape)?;
        td.set_item("byte_size", t.byte_size)?;
        td.set_item("rel_offset", t.rel_offset)?;
        tensors.set_item(name, td)?;
    }
    d.set_item("tensors", tensors)?;
    Ok(d)
}

pub(crate) fn validation_to_dict<'py>(
    py: Python<'py>,
    r: &ValidationReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("valid", r.valid)?;
    d.set_item("format", &r.format)?;
    d.set_item("tensor_count", r.tensor_count)?;
    d.set_item("total_tensor_bytes", r.total_tensor_bytes)?;
    d.set_item("data_base", r.data_base)?;
    d.set_item("alignment", r.alignment)?;
    let issues = PyList::empty(py);
    for iss in &r.issues {
        let id = PyDict::new(py);
        id.set_item("code", &iss.code)?;
        id.set_item("message", &iss.message)?;
        issues.append(id)?;
    }
    d.set_item("issues", issues)?;
    Ok(d)
}

pub(crate) fn diff_to_dict<'py>(py: Python<'py>, r: &DiffReport) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("identical", r.identical)?;
    d.set_item("left_format", &r.left_format)?;
    d.set_item("right_format", &r.right_format)?;
    d.set_item("alignment_change", r.alignment_change)?;
    d.set_item("kv_added", &r.kv_added)?;
    d.set_item("kv_removed", &r.kv_removed)?;
    let kv_changed = PyList::empty(py);
    for c in &r.kv_changed {
        let cd = PyDict::new(py);
        cd.set_item("key", &c.key)?;
        cd.set_item("left", &c.left)?;
        cd.set_item("right", &c.right)?;
        kv_changed.append(cd)?;
    }
    d.set_item("kv_changed", kv_changed)?;
    d.set_item("tensors_added", &r.tensors_added)?;
    d.set_item("tensors_removed", &r.tensors_removed)?;
    let t_diffs = PyList::empty(py);
    for td in &r.tensor_diffs {
        let item = PyDict::new(py);
        item.set_item("name", &td.name)?;
        item.set_item("left_dtype", &td.left_dtype)?;
        item.set_item("right_dtype", &td.right_dtype)?;
        item.set_item("left_shape", &td.left_shape)?;
        item.set_item("right_shape", &td.right_shape)?;
        item.set_item("left_bytes", td.left_bytes)?;
        item.set_item("right_bytes", td.right_bytes)?;
        item.set_item("transposed_equivalent", td.transposed_equivalent)?;
        t_diffs.append(item)?;
    }
    d.set_item("tensor_diffs", t_diffs)?;
    Ok(d)
}

pub(crate) fn patch_to_dict<'py>(
    py: Python<'py>,
    r: &PatchReceipt,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("in_place", r.in_place)?;
    d.set_item("old_data_base", r.old_data_base)?;
    d.set_item("new_data_base", r.new_data_base)?;
    d.set_item("payload_bytes_copied", r.payload_bytes_copied)?;
    d.set_item("kv_count_before", r.kv_count_before)?;
    d.set_item("kv_count_after", r.kv_count_after)?;
    Ok(d)
}

pub(crate) fn manifest_to_dict<'py>(
    py: Python<'py>,
    m: &ShardManifest,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("format", &m.format)?;
    let shards: Vec<String> = m.shards.iter().map(|p| p.display().to_string()).collect();
    d.set_item("shards", shards)?;
    d.set_item(
        "index_path",
        m.index_path.as_ref().map(|p| p.display().to_string()),
    )?;
    d.set_item("tensor_count", m.tensor_count)?;
    d.set_item("total_tensor_bytes", m.total_tensor_bytes)?;
    Ok(d)
}

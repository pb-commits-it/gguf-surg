//! PyO3 `abi3-py310` bindings for `gguf-surg` zero-copy header validation, diffing, and surgery.

mod conversions;

use conversions::{
    diff_to_dict, manifest_to_dict, patch_to_dict, summary_to_dict, to_py_err, validation_to_dict,
};
use gguf_surg_core::{
    diff_checkpoints, inspect_checkpoint, merge_checkpoint, patch_checkpoint_metadata,
    reshard_checkpoint, split_checkpoint, tensor_sha256_map, validate_checkpoint_with_options,
    KvEdit,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn hex_encode(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[allow(clippy::too_many_arguments)]
fn run_patch<'py>(
    py: Python<'py>,
    src: &str,
    dst: &str,
    set_kvs: Option<BTreeMap<String, String>>,
    set_u32: Option<BTreeMap<String, u32>>,
    set_f32: Option<BTreeMap<String, f32>>,
    set_bool: Option<BTreeMap<String, bool>>,
    delete_keys: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut edits = Vec::new();
    if let Some(m) = set_kvs {
        for (k, v) in m {
            edits.push(KvEdit::SetString(k, v));
        }
    }
    if let Some(m) = set_u32 {
        for (k, v) in m {
            edits.push(KvEdit::SetU32(k, v));
        }
    }
    if let Some(m) = set_f32 {
        for (k, v) in m {
            edits.push(KvEdit::SetF32(k, v));
        }
    }
    if let Some(m) = set_bool {
        for (k, v) in m {
            edits.push(KvEdit::SetBool(k, v));
        }
    }
    if let Some(dels) = delete_keys {
        for k in dels {
            edits.push(KvEdit::Delete(k));
        }
    }
    let src_p = PathBuf::from(src);
    let dst_p = PathBuf::from(dst);
    let receipt = py
        .detach(|| patch_checkpoint_metadata(&src_p, &dst_p, &edits))
        .map_err(to_py_err)?;
    patch_to_dict(py, &receipt)
}

#[pyfunction]
fn inspect<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let p = PathBuf::from(path);
    let summary = py.detach(|| inspect_checkpoint(&p)).map_err(to_py_err)?;
    summary_to_dict(py, &summary)
}

#[pyfunction]
#[pyo3(signature = (path, strict_align=None, page_align=None))]
fn validate<'py>(
    py: Python<'py>,
    path: &str,
    strict_align: Option<usize>,
    page_align: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = PathBuf::from(path);
    let rep = py
        .detach(|| validate_checkpoint_with_options(&p, strict_align, page_align))
        .map_err(to_py_err)?;
    validation_to_dict(py, &rep)
}

#[pyfunction]
fn diff<'py>(py: Python<'py>, left: &str, right: &str) -> PyResult<Bound<'py, PyDict>> {
    let lp = PathBuf::from(left);
    let rp = PathBuf::from(right);
    let rep = py
        .detach(|| diff_checkpoints(&lp, &rp))
        .map_err(to_py_err)?;
    diff_to_dict(py, &rep)
}

#[pyfunction]
#[pyo3(signature = (src, dst, set_kvs=None, set_u32=None, set_f32=None, set_bool=None, delete_keys=None))]
#[allow(clippy::too_many_arguments)]
fn patch_metadata<'py>(
    py: Python<'py>,
    src: &str,
    dst: &str,
    set_kvs: Option<BTreeMap<String, String>>,
    set_u32: Option<BTreeMap<String, u32>>,
    set_f32: Option<BTreeMap<String, f32>>,
    set_bool: Option<BTreeMap<String, bool>>,
    delete_keys: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    run_patch(
        py,
        src,
        dst,
        set_kvs,
        set_u32,
        set_f32,
        set_bool,
        delete_keys,
    )
}

#[pyfunction]
#[pyo3(signature = (src, dst, set_kvs=None, set_u32=None, set_f32=None, set_bool=None, delete_keys=None))]
#[allow(clippy::too_many_arguments)]
fn patch_kv<'py>(
    py: Python<'py>,
    src: &str,
    dst: &str,
    set_kvs: Option<BTreeMap<String, String>>,
    set_u32: Option<BTreeMap<String, u32>>,
    set_f32: Option<BTreeMap<String, f32>>,
    set_bool: Option<BTreeMap<String, bool>>,
    delete_keys: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    run_patch(
        py,
        src,
        dst,
        set_kvs,
        set_u32,
        set_f32,
        set_bool,
        delete_keys,
    )
}

#[pyfunction]
fn split_shards<'py>(
    py: Python<'py>,
    src: &str,
    out_dir: &str,
    max_shard_bytes: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let sp = PathBuf::from(src);
    let op = PathBuf::from(out_dir);
    let man = py
        .detach(|| split_checkpoint(&sp, &op, max_shard_bytes))
        .map_err(to_py_err)?;
    manifest_to_dict(py, &man)
}

#[pyfunction]
fn merge_shards(py: Python<'_>, src_dir_or_index: &str, dst: &str) -> PyResult<String> {
    let sp = PathBuf::from(src_dir_or_index);
    let dp = PathBuf::from(dst);
    let out = py
        .detach(|| merge_checkpoint(&sp, &dp))
        .map_err(to_py_err)?;
    Ok(out.display().to_string())
}

#[pyfunction]
fn reshard<'py>(
    py: Python<'py>,
    inputs: Vec<String>,
    out_dir: &str,
    max_shard_bytes: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let in_paths: Vec<PathBuf> = inputs.iter().map(PathBuf::from).collect();
    let op = Path::new(out_dir).to_path_buf();
    let man = py
        .detach(|| reshard_checkpoint(&in_paths, &op, max_shard_bytes))
        .map_err(to_py_err)?;
    manifest_to_dict(py, &man)
}

#[pyfunction]
fn tensor_sha256(py: Python<'_>, path: &str) -> PyResult<BTreeMap<String, String>> {
    let p = PathBuf::from(path);
    let raw = py.detach(|| tensor_sha256_map(&p)).map_err(to_py_err)?;
    Ok(raw.into_iter().map(|(k, v)| (k, hex_encode(&v))).collect())
}

#[pymodule]
fn gguf_surg(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(inspect, m)?)?;
    m.add_function(wrap_pyfunction!(validate, m)?)?;
    m.add_function(wrap_pyfunction!(diff, m)?)?;
    m.add_function(wrap_pyfunction!(patch_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(patch_kv, m)?)?;
    m.add_function(wrap_pyfunction!(split_shards, m)?)?;
    m.add_function(wrap_pyfunction!(merge_shards, m)?)?;
    m.add_function(wrap_pyfunction!(reshard, m)?)?;
    m.add_function(wrap_pyfunction!(tensor_sha256, m)?)?;
    Ok(())
}

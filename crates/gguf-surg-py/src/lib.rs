//! PyO3 `abi3-py310` bindings for `gguf-surg` zero-copy header validation, diffing, and surgery.

mod conversions;
mod conversions_v02;

use conversions::{
    diff_to_dict, manifest_to_dict, patch_to_dict, summary_to_dict, to_py_err, validation_to_dict,
};
use conversions_v02::{
    audit_to_dict, equiv_to_dict, extract_to_dict, parse_equiv_mode, parse_name_map_arg,
    patch_plan_to_dict,
};
use gguf_surg_core::{
    apply_checkpoint_patch, audit_checkpoint, diff_checkpoints, extract_gguf_subset,
    inspect_checkpoint, merge_checkpoint, parse_layer_spec, parse_patch_dsl, parse_patch_file,
    plan_checkpoint_patch, reshard_checkpoint, split_checkpoint, tensor_sha256_map,
    validate_checkpoint_with_options, verify_checkpoint_equivalence, AuditOptions, EquivOptions,
    ExtractOptions, PatchOp, PatchSpec, ScalarValue,
};
use pyo3::exceptions::PyValueError;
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

struct PatchArgs {
    set_kvs: Option<BTreeMap<String, String>>,
    set_u32: Option<BTreeMap<String, u32>>,
    set_f32: Option<BTreeMap<String, f32>>,
    set_bool: Option<BTreeMap<String, bool>>,
    delete_keys: Option<Vec<String>>,
    set_u8: Option<BTreeMap<String, u8>>,
    set_i8: Option<BTreeMap<String, i8>>,
    set_u16: Option<BTreeMap<String, u16>>,
    set_i16: Option<BTreeMap<String, i16>>,
    set_i32: Option<BTreeMap<String, i32>>,
    set_u64: Option<BTreeMap<String, u64>>,
    set_i64: Option<BTreeMap<String, i64>>,
    set_f64: Option<BTreeMap<String, f64>>,
    rename_keys: Option<BTreeMap<String, String>>,
    patch_script: Option<String>,
    patch_file: Option<String>,
    include_root: Option<String>,
    strict_types: bool,
    dry_run: bool,
}

fn build_patch_spec(args: PatchArgs) -> PyResult<PatchSpec> {
    let mut spec = PatchSpec {
        ops: Vec::new(),
        strict_types: args.strict_types,
    };
    if let Some(pf) = args.patch_file {
        let loaded = parse_patch_file(Path::new(&pf)).map_err(to_py_err)?;
        spec.strict_types |= loaded.strict_types;
        spec.ops.extend(loaded.ops);
    }
    if let Some(script) = args.patch_script {
        let root = args.include_root.as_deref().map(Path::new);
        let loaded = parse_patch_dsl(&script, root).map_err(to_py_err)?;
        spec.strict_types |= loaded.strict_types;
        spec.ops.extend(loaded.ops);
    }
    if let Some(m) = args.set_kvs {
        for (key, v) in m {
            spec.ops.push(PatchOp::Set {
                key,
                value: ScalarValue::Str(v),
            });
        }
    }
    if let Some(m) = args.set_u8 {
        for (key, v) in m {
            spec.ops.push(PatchOp::Set {
                key,
                value: ScalarValue::U8(v),
            });
        }
    }
    if let Some(m) = args.set_i8 {
        for (key, v) in m {
            spec.ops.push(PatchOp::Set {
                key,
                value: ScalarValue::I8(v),
            });
        }
    }
    if let Some(m) = args.set_u16 {
        for (key, v) in m {
            spec.ops.push(PatchOp::Set {
                key,
                value: ScalarValue::U16(v),
            });
        }
    }
    if let Some(m) = args.set_i16 {
        for (key, v) in m {
            spec.ops.push(PatchOp::Set {
                key,
                value: ScalarValue::I16(v),
            });
        }
    }
    if let Some(m) = args.set_u32 {
        for (key, v) in m {
            spec.ops.push(PatchOp::Set {
                key,
                value: ScalarValue::U32(v),
            });
        }
    }
    if let Some(m) = args.set_i32 {
        for (key, v) in m {
            spec.ops.push(PatchOp::Set {
                key,
                value: ScalarValue::I32(v),
            });
        }
    }
    if let Some(m) = args.set_u64 {
        for (key, v) in m {
            spec.ops.push(PatchOp::Set {
                key,
                value: ScalarValue::U64(v),
            });
        }
    }
    if let Some(m) = args.set_i64 {
        for (key, v) in m {
            spec.ops.push(PatchOp::Set {
                key,
                value: ScalarValue::I64(v),
            });
        }
    }
    if let Some(m) = args.set_f32 {
        for (key, v) in m {
            spec.ops.push(PatchOp::Set {
                key,
                value: ScalarValue::F32(v),
            });
        }
    }
    if let Some(m) = args.set_f64 {
        for (key, v) in m {
            spec.ops.push(PatchOp::Set {
                key,
                value: ScalarValue::F64(v),
            });
        }
    }
    if let Some(m) = args.set_bool {
        for (key, v) in m {
            spec.ops.push(PatchOp::Set {
                key,
                value: ScalarValue::Bool(v),
            });
        }
    }
    if let Some(dels) = args.delete_keys {
        for key in dels {
            spec.ops.push(PatchOp::Delete { key });
        }
    }
    if let Some(renames) = args.rename_keys {
        for (from, to) in renames {
            spec.ops.push(PatchOp::Rename { from, to });
        }
    }
    Ok(spec)
}

fn run_patch<'py>(
    py: Python<'py>,
    src: &str,
    dst: Option<&str>,
    args: PatchArgs,
) -> PyResult<Bound<'py, PyDict>> {
    let dry_run = args.dry_run;
    let spec = build_patch_spec(args)?;
    let src_p = PathBuf::from(src);
    let dst_p = dst.map(PathBuf::from);
    if dry_run {
        let plan = py
            .detach(|| plan_checkpoint_patch(&src_p, dst_p.as_deref(), &spec))
            .map_err(to_py_err)?;
        return patch_plan_to_dict(py, &plan);
    }
    let out_p = dst_p.ok_or_else(|| PyValueError::new_err("dst is required when dry_run=False"))?;
    let receipt = py
        .detach(|| apply_checkpoint_patch(&src_p, &out_p, &spec))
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
#[pyo3(signature = (
    src, dst=None, set_kvs=None, set_u32=None, set_f32=None, set_bool=None, delete_keys=None,
    *, set_u8=None, set_i8=None, set_u16=None, set_i16=None, set_i32=None, set_u64=None,
    set_i64=None, set_f64=None, rename_keys=None, patch_script=None, patch_file=None,
    include_root=None, strict_types=false, dry_run=false
))]
#[allow(clippy::too_many_arguments)]
fn patch_metadata<'py>(
    py: Python<'py>,
    src: &str,
    dst: Option<&str>,
    set_kvs: Option<BTreeMap<String, String>>,
    set_u32: Option<BTreeMap<String, u32>>,
    set_f32: Option<BTreeMap<String, f32>>,
    set_bool: Option<BTreeMap<String, bool>>,
    delete_keys: Option<Vec<String>>,
    set_u8: Option<BTreeMap<String, u8>>,
    set_i8: Option<BTreeMap<String, i8>>,
    set_u16: Option<BTreeMap<String, u16>>,
    set_i16: Option<BTreeMap<String, i16>>,
    set_i32: Option<BTreeMap<String, i32>>,
    set_u64: Option<BTreeMap<String, u64>>,
    set_i64: Option<BTreeMap<String, i64>>,
    set_f64: Option<BTreeMap<String, f64>>,
    rename_keys: Option<BTreeMap<String, String>>,
    patch_script: Option<String>,
    patch_file: Option<String>,
    include_root: Option<String>,
    strict_types: bool,
    dry_run: bool,
) -> PyResult<Bound<'py, PyDict>> {
    run_patch(
        py,
        src,
        dst,
        PatchArgs {
            set_kvs,
            set_u32,
            set_f32,
            set_bool,
            delete_keys,
            set_u8,
            set_i8,
            set_u16,
            set_i16,
            set_i32,
            set_u64,
            set_i64,
            set_f64,
            rename_keys,
            patch_script,
            patch_file,
            include_root,
            strict_types,
            dry_run,
        },
    )
}

#[pyfunction]
#[pyo3(signature = (
    src, dst=None, set_kvs=None, set_u32=None, set_f32=None, set_bool=None, delete_keys=None,
    *, set_u8=None, set_i8=None, set_u16=None, set_i16=None, set_i32=None, set_u64=None,
    set_i64=None, set_f64=None, rename_keys=None, patch_script=None, patch_file=None,
    include_root=None, strict_types=false, dry_run=false
))]
#[allow(clippy::too_many_arguments)]
fn patch_kv<'py>(
    py: Python<'py>,
    src: &str,
    dst: Option<&str>,
    set_kvs: Option<BTreeMap<String, String>>,
    set_u32: Option<BTreeMap<String, u32>>,
    set_f32: Option<BTreeMap<String, f32>>,
    set_bool: Option<BTreeMap<String, bool>>,
    delete_keys: Option<Vec<String>>,
    set_u8: Option<BTreeMap<String, u8>>,
    set_i8: Option<BTreeMap<String, i8>>,
    set_u16: Option<BTreeMap<String, u16>>,
    set_i16: Option<BTreeMap<String, i16>>,
    set_i32: Option<BTreeMap<String, i32>>,
    set_u64: Option<BTreeMap<String, u64>>,
    set_i64: Option<BTreeMap<String, i64>>,
    set_f64: Option<BTreeMap<String, f64>>,
    rename_keys: Option<BTreeMap<String, String>>,
    patch_script: Option<String>,
    patch_file: Option<String>,
    include_root: Option<String>,
    strict_types: bool,
    dry_run: bool,
) -> PyResult<Bound<'py, PyDict>> {
    run_patch(
        py,
        src,
        dst,
        PatchArgs {
            set_kvs,
            set_u32,
            set_f32,
            set_bool,
            delete_keys,
            set_u8,
            set_i8,
            set_u16,
            set_i16,
            set_i32,
            set_u64,
            set_i64,
            set_f64,
            rename_keys,
            patch_script,
            patch_file,
            include_root,
            strict_types,
            dry_run,
        },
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

#[pyfunction]
#[pyo3(signature = (path, *, tensor_globs=None, outlier_sigma=6.0, max_outlier_ratio=None, max_zero_scale_ratio=None))]
fn audit_tensors<'py>(
    py: Python<'py>,
    path: &str,
    tensor_globs: Option<Vec<String>>,
    outlier_sigma: f64,
    max_outlier_ratio: Option<f64>,
    max_zero_scale_ratio: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = PathBuf::from(path);
    let opts = AuditOptions {
        tensor_globs: tensor_globs.unwrap_or_default(),
        outlier_sigma,
        max_outlier_ratio,
        max_zero_scale_ratio,
    };
    let rep = py
        .detach(|| audit_checkpoint(&p, &opts))
        .map_err(to_py_err)?;
    audit_to_dict(py, &rep)
}

#[pyfunction]
#[pyo3(signature = (src, dst, *, layers=None, include_globs=None, exclude_globs=None, include_globals=true, reindex_layers=false, alignment=None))]
#[allow(clippy::too_many_arguments)]
fn extract_subset<'py>(
    py: Python<'py>,
    src: &str,
    dst: &str,
    layers: Option<String>,
    include_globs: Option<Vec<String>>,
    exclude_globs: Option<Vec<String>>,
    include_globals: bool,
    reindex_layers: bool,
    alignment: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let parsed_layers = layers
        .as_deref()
        .map(parse_layer_spec)
        .transpose()
        .map_err(to_py_err)?;
    let opts = ExtractOptions {
        layers: parsed_layers,
        include_globs: include_globs.unwrap_or_default(),
        exclude_globs: exclude_globs.unwrap_or_default(),
        include_globals,
        reindex_layers,
        alignment,
    };
    let sp = PathBuf::from(src);
    let dp = PathBuf::from(dst);
    let rcpt = py
        .detach(|| extract_gguf_subset(&sp, &dp, &opts))
        .map_err(to_py_err)?;
    extract_to_dict(py, &rcpt)
}

#[pyfunction]
#[pyo3(signature = (left, right, *, mode="dequant", arch_map="auto", name_map=None, max_rmse=None, max_abs_err=None))]
#[allow(clippy::too_many_arguments)]
fn verify_equivalence<'py>(
    py: Python<'py>,
    left: &str,
    right: &str,
    mode: &str,
    arch_map: &str,
    name_map: Option<&Bound<'py, PyAny>>,
    max_rmse: Option<f64>,
    max_abs_err: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let parsed_mode = parse_equiv_mode(mode)?;
    let parsed_map = parse_name_map_arg(arch_map, name_map)?;
    let opts = EquivOptions {
        mode: parsed_mode,
        name_map: parsed_map,
        max_rmse,
        max_abs_err,
    };
    let lp = PathBuf::from(left);
    let rp = PathBuf::from(right);
    let rep = py
        .detach(|| verify_checkpoint_equivalence(&lp, &rp, &opts))
        .map_err(to_py_err)?;
    equiv_to_dict(py, &rep)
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
    m.add_function(wrap_pyfunction!(audit_tensors, m)?)?;
    m.add_function(wrap_pyfunction!(extract_subset, m)?)?;
    m.add_function(wrap_pyfunction!(verify_equivalence, m)?)?;
    Ok(())
}

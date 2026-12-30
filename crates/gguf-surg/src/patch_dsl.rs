//! Declarative metadata-surgery `.surg` line DSL, JSON manifest parser, and confined `@path` loader.

use crate::gguf_values::GgufType;
use crate::surgeon_io::read_utf8_capped;
use crate::SurgError;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::path::{Component, Path};

pub const MAX_PATCH_FILE_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum ScalarValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
}

impl ScalarValue {
    pub fn gguf_type(&self) -> GgufType {
        match self {
            Self::U8(_) => GgufType::Uint8,
            Self::I8(_) => GgufType::Int8,
            Self::U16(_) => GgufType::Uint16,
            Self::I16(_) => GgufType::Int16,
            Self::U32(_) => GgufType::Uint32,
            Self::I32(_) => GgufType::Int32,
            Self::U64(_) => GgufType::Uint64,
            Self::I64(_) => GgufType::Int64,
            Self::F32(_) => GgufType::Float32,
            Self::F64(_) => GgufType::Float64,
            Self::Bool(_) => GgufType::Bool,
            Self::Str(_) => GgufType::String,
        }
    }

    pub fn type_name(&self) -> &'static str {
        gguf_type_label(self.gguf_type())
    }

    pub fn summary(&self) -> String {
        match self {
            Self::U8(v) => v.to_string(),
            Self::I8(v) => v.to_string(),
            Self::U16(v) => v.to_string(),
            Self::I16(v) => v.to_string(),
            Self::U32(v) => v.to_string(),
            Self::I32(v) => v.to_string(),
            Self::U64(v) => v.to_string(),
            Self::I64(v) => v.to_string(),
            Self::F32(v) => format!("{v:?}"),
            Self::F64(v) => format!("{v:?}"),
            Self::Bool(v) => v.to_string(),
            Self::Str(s) => s.clone(),
        }
    }

    pub fn validate_finite(&self) -> Result<(), SurgError> {
        match self {
            Self::F32(v) if !v.is_finite() => Err(SurgError::InvalidArgument(format!(
                "non-finite f32 value '{v}' rejected"
            ))),
            Self::F64(v) if !v.is_finite() => Err(SurgError::InvalidArgument(format!(
                "non-finite f64 value '{v}' rejected"
            ))),
            _ => Ok(()),
        }
    }
}

pub fn gguf_type_label(ty: GgufType) -> &'static str {
    match ty {
        GgufType::Uint8 => "u8",
        GgufType::Int8 => "i8",
        GgufType::Uint16 => "u16",
        GgufType::Int16 => "i16",
        GgufType::Uint32 => "u32",
        GgufType::Int32 => "i32",
        GgufType::Float32 => "f32",
        GgufType::Bool => "bool",
        GgufType::String => "str",
        GgufType::Array => "array",
        GgufType::Uint64 => "u64",
        GgufType::Int64 => "i64",
        GgufType::Float64 => "f64",
    }
}

pub fn parse_gguf_type_name(raw: &str) -> Result<GgufType, SurgError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "u8" | "uint8" => Ok(GgufType::Uint8),
        "i8" | "int8" => Ok(GgufType::Int8),
        "u16" | "uint16" => Ok(GgufType::Uint16),
        "i16" | "int16" => Ok(GgufType::Int16),
        "u32" | "uint32" => Ok(GgufType::Uint32),
        "i32" | "int32" => Ok(GgufType::Int32),
        "u64" | "uint64" => Ok(GgufType::Uint64),
        "i64" | "int64" => Ok(GgufType::Int64),
        "f32" | "float32" => Ok(GgufType::Float32),
        "f64" | "float64" => Ok(GgufType::Float64),
        "bool" => Ok(GgufType::Bool),
        "str" | "string" => Ok(GgufType::String),
        "array" => Ok(GgufType::Array),
        other => Err(SurgError::InvalidArgument(format!(
            "unknown GGUF value type '{other}'"
        ))),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum PatchOp {
    ExpectType { key: String, expected: GgufType },
    Set { key: String, value: ScalarValue },
    Delete { key: String },
    Rename { from: String, to: String },
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PatchSpec {
    pub ops: Vec<PatchOp>,
    pub strict_types: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchDiffEntry {
    pub action: String,
    pub key: String,
    pub old_type: Option<String>,
    pub new_type: Option<String>,
    pub old_summary: Option<String>,
    pub new_summary: Option<String>,
    pub renamed_from: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchPlan {
    pub format: String,
    pub in_place_compatible_layout: bool,
    pub would_patch_in_place: bool,
    pub needs_repack: bool,
    pub old_alignment: Option<usize>,
    pub new_alignment: Option<usize>,
    pub old_data_base: u64,
    pub new_data_base: u64,
    pub estimated_payload_bytes_copied: u64,
    pub kv_count_before: usize,
    pub kv_count_after: usize,
    pub diffs: Vec<PatchDiffEntry>,
}

fn read_confined_include(rel_path: &str, include_root: Option<&Path>) -> Result<String, SurgError> {
    let root = include_root.ok_or_else(|| {
        SurgError::PathTraversal(format!(
            "@path include '@{rel_path}' rejected without explicit include_root"
        ))
    })?;
    if rel_path.is_empty()
        || rel_path.contains('\0')
        || rel_path.contains('\\')
        || rel_path.starts_with('/')
    {
        return Err(SurgError::PathTraversal(rel_path.to_owned()));
    }
    let mut cur = root.to_path_buf();
    let mut count = 0usize;
    let comps: Vec<_> = Path::new(rel_path).components().collect();
    if comps.is_empty() {
        return Err(SurgError::PathTraversal(rel_path.to_owned()));
    }
    for (idx, comp) in comps.iter().enumerate() {
        let Component::Normal(seg) = comp else {
            return Err(SurgError::PathTraversal(rel_path.to_owned()));
        };
        cur.push(seg);
        let smeta = fs::symlink_metadata(&cur).map_err(|e| SurgError::Io(e.to_string()))?;
        if smeta.file_type().is_symlink() {
            return Err(SurgError::PathTraversal(format!(
                "symlink component in '@{rel_path}' rejected"
            )));
        }
        let is_last = idx + 1 == comps.len();
        if is_last && !smeta.is_file() {
            return Err(SurgError::PathTraversal(format!(
                "include target '@{rel_path}' is not a regular file"
            )));
        }
        if !is_last && !smeta.is_dir() {
            return Err(SurgError::PathTraversal(format!(
                "include parent in '@{rel_path}' is not a directory"
            )));
        }
        count += 1;
    }
    if count == 0 {
        return Err(SurgError::PathTraversal(rel_path.to_owned()));
    }
    let file = File::open(&cur).map_err(|e| SurgError::Io(e.to_string()))?;
    let fmeta = file.metadata().map_err(|e| SurgError::Io(e.to_string()))?;
    if !fmeta.is_file() {
        return Err(SurgError::PathTraversal(format!(
            "opened include '@{rel_path}' is not a regular file"
        )));
    }
    read_utf8_capped(file, MAX_PATCH_FILE_BYTES, rel_path)
}

/// Resolves a DSL string value: `@@...` escapes a literal leading `@` (F4); `@rel_path` loads a
/// confined file under `include_root` (B7).
fn resolve_str_value(raw: &str, include_root: Option<&Path>) -> Result<String, SurgError> {
    if let Some(escaped) = raw.strip_prefix("@@") {
        Ok(format!("@{escaped}"))
    } else if let Some(rel) = raw.strip_prefix('@') {
        read_confined_include(rel, include_root)
    } else {
        Ok(raw.to_owned())
    }
}

/// Parses a typed scalar string (`u8`..`f64`, `bool`, `str`) with finite-float checks and `@`/`@@`.
pub fn parse_typed_scalar(
    ty: GgufType,
    raw_val: &str,
    include_root: Option<&Path>,
) -> Result<ScalarValue, SurgError> {
    let t = raw_val.trim();
    let val = match ty {
        GgufType::Uint8 => ScalarValue::U8(
            t.parse()
                .map_err(|_| SurgError::InvalidArgument(format!("bad u8 '{t}'")))?,
        ),
        GgufType::Int8 => ScalarValue::I8(
            t.parse()
                .map_err(|_| SurgError::InvalidArgument(format!("bad i8 '{t}'")))?,
        ),
        GgufType::Uint16 => ScalarValue::U16(
            t.parse()
                .map_err(|_| SurgError::InvalidArgument(format!("bad u16 '{t}'")))?,
        ),
        GgufType::Int16 => ScalarValue::I16(
            t.parse()
                .map_err(|_| SurgError::InvalidArgument(format!("bad i16 '{t}'")))?,
        ),
        GgufType::Uint32 => ScalarValue::U32(
            t.parse()
                .map_err(|_| SurgError::InvalidArgument(format!("bad u32 '{t}'")))?,
        ),
        GgufType::Int32 => ScalarValue::I32(
            t.parse()
                .map_err(|_| SurgError::InvalidArgument(format!("bad i32 '{t}'")))?,
        ),
        GgufType::Uint64 => ScalarValue::U64(
            t.parse()
                .map_err(|_| SurgError::InvalidArgument(format!("bad u64 '{t}'")))?,
        ),
        GgufType::Int64 => ScalarValue::I64(
            t.parse()
                .map_err(|_| SurgError::InvalidArgument(format!("bad i64 '{t}'")))?,
        ),
        GgufType::Float32 => ScalarValue::F32(
            t.parse()
                .map_err(|_| SurgError::InvalidArgument(format!("bad f32 '{t}'")))?,
        ),
        GgufType::Float64 => ScalarValue::F64(
            t.parse()
                .map_err(|_| SurgError::InvalidArgument(format!("bad f64 '{t}'")))?,
        ),
        GgufType::Bool => ScalarValue::Bool(
            t.parse()
                .map_err(|_| SurgError::InvalidArgument(format!("bad bool '{t}'")))?,
        ),
        GgufType::String => {
            let unquoted = if t.starts_with('"') {
                serde_json::from_str::<String>(t)
                    .map_err(|e| SurgError::InvalidArgument(format!("bad quoted string: {e}")))?
            } else {
                t.to_owned()
            };
            ScalarValue::Str(resolve_str_value(&unquoted, include_root)?)
        }
        GgufType::Array => {
            return Err(SurgError::InvalidArgument(
                "cannot construct array literal in scalar set; use rename to preserve arrays"
                    .to_owned(),
            ));
        }
    };
    val.validate_finite()?;
    Ok(val)
}

#[derive(Deserialize)]
struct JsonManifest {
    #[serde(default)]
    strict_types: bool,
    ops: Vec<JsonOp>,
}

#[derive(Deserialize)]
struct JsonOp {
    op: String,
    key: Option<String>,
    #[serde(rename = "type")]
    val_type: Option<String>,
    value: Option<serde_json::Value>,
    value_file: Option<String>,
    from: Option<String>,
    to: Option<String>,
}

fn parse_json_manifest(text: &str, include_root: Option<&Path>) -> Result<PatchSpec, SurgError> {
    let manifest: JsonManifest =
        serde_json::from_str(text).map_err(|e| SurgError::JsonParse(e.to_string()))?;
    let mut ops = Vec::with_capacity(manifest.ops.len());
    for item in manifest.ops {
        match item.op.as_str() {
            "expect" | "expect_type" => {
                let key = item
                    .key
                    .filter(|k| !k.is_empty())
                    .ok_or_else(|| SurgError::InvalidArgument("expect missing key".to_owned()))?;
                let ty_s = item
                    .val_type
                    .ok_or_else(|| SurgError::InvalidArgument("expect missing type".to_owned()))?;
                ops.push(PatchOp::ExpectType {
                    key,
                    expected: parse_gguf_type_name(&ty_s)?,
                });
            }
            "set" => {
                let key = item
                    .key
                    .filter(|k| !k.is_empty())
                    .ok_or_else(|| SurgError::InvalidArgument("set missing key".to_owned()))?;
                let ty =
                    parse_gguf_type_name(item.val_type.as_deref().ok_or_else(|| {
                        SurgError::InvalidArgument("set missing type".to_owned())
                    })?)?;
                let value = if let Some(rel) = item.value_file {
                    if ty != GgufType::String {
                        return Err(SurgError::InvalidArgument(
                            "value_file is only valid for str type".to_owned(),
                        ));
                    }
                    ScalarValue::Str(read_confined_include(&rel, include_root)?)
                } else {
                    let jv = item.value.ok_or_else(|| {
                        SurgError::InvalidArgument("set missing value".to_owned())
                    })?;
                    match (ty, jv) {
                        (GgufType::String, serde_json::Value::String(s)) => {
                            ScalarValue::Str(resolve_str_value(&s, include_root)?)
                        }
                        (GgufType::Bool, serde_json::Value::Bool(b)) => ScalarValue::Bool(b),
                        (other, serde_json::Value::Number(n)) => {
                            parse_typed_scalar(other, &n.to_string(), include_root)?
                        }
                        (other, serde_json::Value::String(s)) => {
                            parse_typed_scalar(other, &s, include_root)?
                        }
                        _ => {
                            return Err(SurgError::InvalidArgument(format!(
                                "invalid JSON value for key '{key}'"
                            )));
                        }
                    }
                };
                value.validate_finite()?;
                ops.push(PatchOp::Set { key, value });
            }
            "del" | "delete" => {
                let key = item
                    .key
                    .filter(|k| !k.is_empty())
                    .ok_or_else(|| SurgError::InvalidArgument("del missing key".to_owned()))?;
                ops.push(PatchOp::Delete { key });
            }
            "rename" => {
                let from = item
                    .from
                    .filter(|k| !k.is_empty())
                    .ok_or_else(|| SurgError::InvalidArgument("rename missing from".to_owned()))?;
                let to = item
                    .to
                    .filter(|k| !k.is_empty())
                    .ok_or_else(|| SurgError::InvalidArgument("rename missing to".to_owned()))?;
                ops.push(PatchOp::Rename { from, to });
            }
            other => {
                return Err(SurgError::InvalidArgument(format!(
                    "unknown JSON patch op '{other}'"
                )));
            }
        }
    }
    Ok(PatchSpec {
        ops,
        strict_types: manifest.strict_types,
    })
}

/// Parses either a `.surg` line DSL script (full-line `#` comments only) or a JSON manifest
/// (auto-detected after optional UTF-8 BOM and leading whitespace).
pub fn parse_patch_dsl(script: &str, include_root: Option<&Path>) -> Result<PatchSpec, SurgError> {
    let no_bom = script.strip_prefix('\u{FEFF}').unwrap_or(script);
    if no_bom.trim_start().starts_with('{') {
        return parse_json_manifest(no_bom, include_root);
    }
    let mut spec = PatchSpec::default();
    for (idx, raw_line) in no_bom.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("expect ") {
            let (k, ty) = rest.split_once(':').ok_or_else(|| {
                SurgError::InvalidArgument(format!(
                    "line {line_no}: expected 'expect <k> : <type>'"
                ))
            })?;
            let key = k.trim();
            if key.is_empty() {
                return Err(SurgError::InvalidArgument(format!(
                    "line {line_no}: empty key"
                )));
            }
            spec.ops.push(PatchOp::ExpectType {
                key: key.to_owned(),
                expected: parse_gguf_type_name(ty)?,
            });
        } else if let Some(rest) = trimmed.strip_prefix("set ") {
            let (k, rhs) = rest.split_once(':').ok_or_else(|| {
                SurgError::InvalidArgument(format!(
                    "line {line_no}: expected 'set <k> : <type> = <val>'"
                ))
            })?;
            let (ty_s, val_s) = rhs.split_once('=').ok_or_else(|| {
                SurgError::InvalidArgument(format!(
                    "line {line_no}: expected 'set <k> : <type> = <val>'"
                ))
            })?;
            let key = k.trim();
            if key.is_empty() {
                return Err(SurgError::InvalidArgument(format!(
                    "line {line_no}: empty key"
                )));
            }
            let ty = parse_gguf_type_name(ty_s)?;
            let value = parse_typed_scalar(ty, val_s, include_root)?;
            spec.ops.push(PatchOp::Set {
                key: key.to_owned(),
                value,
            });
        } else if let Some(rest) = trimmed
            .strip_prefix("del ")
            .or_else(|| trimmed.strip_prefix("delete "))
        {
            let key = rest.trim();
            if key.is_empty() {
                return Err(SurgError::InvalidArgument(format!(
                    "line {line_no}: empty key"
                )));
            }
            spec.ops.push(PatchOp::Delete {
                key: key.to_owned(),
            });
        } else if let Some(rest) = trimmed.strip_prefix("rename ") {
            let (from_s, to_s) = rest.split_once("->").ok_or_else(|| {
                SurgError::InvalidArgument(format!(
                    "line {line_no}: expected 'rename <old> -> <new>'"
                ))
            })?;
            let (from, to) = (from_s.trim(), to_s.trim());
            if from.is_empty() || to.is_empty() {
                return Err(SurgError::InvalidArgument(format!(
                    "line {line_no}: empty rename key"
                )));
            }
            spec.ops.push(PatchOp::Rename {
                from: from.to_owned(),
                to: to.to_owned(),
            });
        } else if let Some(rest) = trimmed.strip_prefix("strict_types") {
            let rhs = rest
                .trim()
                .strip_prefix('=')
                .map(str::trim)
                .ok_or_else(|| {
                    SurgError::InvalidArgument(format!(
                        "line {line_no}: expected 'strict_types = true|false'"
                    ))
                })?;
            spec.strict_types = rhs.parse::<bool>().map_err(|_| {
                SurgError::InvalidArgument(format!("line {line_no}: bad bool '{rhs}'"))
            })?;
        } else {
            return Err(SurgError::InvalidArgument(format!(
                "line {line_no}: unrecognized patch directive '{trimmed}'"
            )));
        }
    }
    Ok(spec)
}

/// Loads a `.surg` or JSON patch file capped at `16 MiB` and confines `@rel_path` includes to its
/// parent directory.
pub fn parse_patch_file(path: &Path) -> Result<PatchSpec, SurgError> {
    let file = File::open(path).map_err(|e| SurgError::Io(e.to_string()))?;
    let label = path.display().to_string();
    let script = read_utf8_capped(file, MAX_PATCH_FILE_BYTES, &label)?;
    let root = path.parent().unwrap_or_else(|| Path::new("."));
    parse_patch_dsl(&script, Some(root))
}

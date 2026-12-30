//! CLI handler for `gguf-surg patch` (v0.1 flags + v0.2 `--plan`, `--patch-file`, `--rename`, `--set-typed`).

use crate::args::CliCmd;
use crate::args_helpers::{next_val, split_nonempty_key};
use gguf_surg::patch_dsl::{
    parse_gguf_type_name, parse_patch_file, parse_typed_scalar, MAX_PATCH_FILE_BYTES,
};
use gguf_surg::surgeon_io::read_utf8_capped;
use gguf_surg::{
    apply_checkpoint_patch, plan_checkpoint_patch, PatchOp, PatchSpec, ScalarValue, SurgError,
};
use std::fs::File;
use std::path::{Path, PathBuf};

fn parse_kv_str_op(spec: &str) -> Result<PatchOp, SurgError> {
    let (k, v) = split_nonempty_key(spec, "key=value")?;
    let resolved = if let Some(escaped) = v.strip_prefix("@@") {
        format!("@{escaped}")
    } else if let Some(file_path) = v.strip_prefix('@') {
        let f = File::open(file_path).map_err(|e| SurgError::Io(e.to_string()))?;
        let meta = f.metadata().map_err(|e| SurgError::Io(e.to_string()))?;
        if !meta.is_file() {
            return Err(SurgError::InvalidArgument(format!(
                "template path '{file_path}' is not a regular file"
            )));
        }
        read_utf8_capped(f, MAX_PATCH_FILE_BYTES, file_path)?
    } else {
        v.to_owned()
    };
    Ok(PatchOp::Set {
        key: k.to_owned(),
        value: ScalarValue::Str(resolved),
    })
}

fn parse_set_typed_op(spec: &str) -> Result<PatchOp, SurgError> {
    let (lhs, val_s) = spec
        .split_once('=')
        .ok_or_else(|| SurgError::InvalidArgument(format!("expected k:type=val, got '{spec}'")))?;
    let (k, ty_s) = lhs
        .rsplit_once(':')
        .ok_or_else(|| SurgError::InvalidArgument(format!("expected k:type=val, got '{spec}'")))?;
    if k.is_empty() {
        return Err(SurgError::InvalidArgument("empty metadata key".to_owned()));
    }
    let ty = parse_gguf_type_name(ty_s)?;
    let value = parse_typed_scalar(ty, val_s, None)?;
    Ok(PatchOp::Set {
        key: k.to_owned(),
        value,
    })
}

fn parse_rename_op(spec: &str) -> Result<PatchOp, SurgError> {
    let (from, to) = spec
        .split_once("->")
        .or_else(|| spec.split_once('='))
        .ok_or_else(|| {
            SurgError::InvalidArgument(format!("expected old=new or old->new, got '{spec}'"))
        })?;
    if from.is_empty() || to.is_empty() {
        return Err(SurgError::InvalidArgument("empty rename key".to_owned()));
    }
    Ok(PatchOp::Rename {
        from: from.to_owned(),
        to: to.to_owned(),
    })
}

pub fn parse_patch_args(tail: &[String]) -> Result<CliCmd, SurgError> {
    let mut src: Option<PathBuf> = None;
    let mut dst: Option<PathBuf> = None;
    let mut spec = PatchSpec::default();
    let mut plan_only = false;
    let mut json = false;
    let mut it = tail.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--json" => json = true,
            "--plan" => plan_only = true,
            "--strict-types" => spec.strict_types = true,
            "-o" | "--output" => dst = Some(PathBuf::from(next_val(&mut it, "-o")?)),
            "--patch-file" => {
                let pf = PathBuf::from(next_val(&mut it, "--patch-file")?);
                let loaded = parse_patch_file(&pf)?;
                spec.strict_types |= loaded.strict_types;
                spec.ops.extend(loaded.ops);
            }
            "--set" => spec.ops.push(parse_kv_str_op(next_val(&mut it, "--set")?)?),
            "--set-typed" => spec
                .ops
                .push(parse_set_typed_op(next_val(&mut it, "--set-typed")?)?),
            "--set-u32" => {
                let (k, v) = split_nonempty_key(next_val(&mut it, "--set-u32")?, "k=u32")?;
                let parsed = v
                    .parse()
                    .map_err(|_| SurgError::InvalidArgument("bad u32".to_owned()))?;
                spec.ops.push(PatchOp::Set {
                    key: k.to_owned(),
                    value: ScalarValue::U32(parsed),
                });
            }
            "--set-f32" => {
                let (k, v) = split_nonempty_key(next_val(&mut it, "--set-f32")?, "k=f32")?;
                let parsed: f32 = v
                    .parse()
                    .map_err(|_| SurgError::InvalidArgument("bad f32".to_owned()))?;
                let val = ScalarValue::F32(parsed);
                val.validate_finite()?;
                spec.ops.push(PatchOp::Set {
                    key: k.to_owned(),
                    value: val,
                });
            }
            "--set-bool" => {
                let (k, v) = split_nonempty_key(next_val(&mut it, "--set-bool")?, "k=bool")?;
                let parsed = v
                    .parse()
                    .map_err(|_| SurgError::InvalidArgument("bad bool".to_owned()))?;
                spec.ops.push(PatchOp::Set {
                    key: k.to_owned(),
                    value: ScalarValue::Bool(parsed),
                });
            }
            "--del" => {
                let k = next_val(&mut it, "--del")?;
                if k.is_empty() {
                    return Err(SurgError::InvalidArgument("empty metadata key".to_owned()));
                }
                spec.ops.push(PatchOp::Delete { key: k.to_owned() });
            }
            "--rename" => spec
                .ops
                .push(parse_rename_op(next_val(&mut it, "--rename")?)?),
            s if !s.starts_with('-') && src.is_none() => src = Some(PathBuf::from(s)),
            other => {
                return Err(SurgError::InvalidArgument(format!(
                    "unexpected arg '{other}'"
                )))
            }
        }
    }
    let src = src.ok_or_else(|| SurgError::InvalidArgument("missing <in>".to_owned()))?;
    if !plan_only && dst.is_none() {
        return Err(SurgError::InvalidArgument("missing -o <out>".to_owned()));
    }
    Ok(CliCmd::Patch {
        src,
        dst,
        spec,
        plan_only,
        json,
    })
}

pub fn run_patch(
    src: &Path,
    dst: Option<&Path>,
    spec: &PatchSpec,
    plan_only: bool,
    json: bool,
) -> Result<u8, SurgError> {
    if plan_only {
        let plan = plan_checkpoint_patch(src, dst, spec)?;
        if json {
            let s = serde_json::to_string_pretty(&plan)
                .map_err(|e| SurgError::JsonParse(e.to_string()))?;
            println!("{s}");
        } else {
            println!(
                "plan format={} in_place_compatible={} would_patch_in_place={} needs_repack={} kvs={}->{} data_base={}->{} est_copied_bytes={}",
                plan.format,
                plan.in_place_compatible_layout,
                plan.would_patch_in_place,
                plan.needs_repack,
                plan.kv_count_before,
                plan.kv_count_after,
                plan.old_data_base,
                plan.new_data_base,
                plan.estimated_payload_bytes_copied,
            );
            for d in &plan.diffs {
                println!(
                    "  [{}] {} ({:?} -> {:?})",
                    d.action, d.key, d.old_summary, d.new_summary
                );
            }
        }
        return Ok(0);
    }
    let out_path = dst.ok_or_else(|| SurgError::InvalidArgument("missing -o <out>".to_owned()))?;
    let receipt = apply_checkpoint_patch(src, out_path, spec)?;
    if json {
        let s = serde_json::to_string_pretty(&receipt)
            .map_err(|e| SurgError::JsonParse(e.to_string()))?;
        println!("{s}");
    } else {
        println!(
            "patched in_place={} kvs={}->{} data_base={}->{} copied_bytes={}",
            receipt.in_place,
            receipt.kv_count_before,
            receipt.kv_count_after,
            receipt.old_data_base,
            receipt.new_data_base,
            receipt.payload_bytes_copied
        );
    }
    Ok(0)
}

mod args;
mod args_helpers;
mod cmd_audit;

use args::{parse_args, CliCmd};
use args_helpers::usage;
use cmd_audit::run_audit;
use gguf_surg::{
    diff_checkpoints, inspect_checkpoint, merge_checkpoint, patch_checkpoint_metadata,
    split_checkpoint, validate_checkpoint_with_options, SurgError,
};
use serde_json::json;
use std::process::ExitCode;

fn print_json<T: serde::Serialize>(val: &T) -> Result<(), SurgError> {
    let s = serde_json::to_string_pretty(val).map_err(|e| SurgError::JsonParse(e.to_string()))?;
    println!("{s}");
    Ok(())
}

fn run(cmd: CliCmd) -> Result<u8, SurgError> {
    match cmd {
        CliCmd::Help => {
            println!("{}", usage());
            Ok(0)
        }
        CliCmd::Version => {
            println!("gguf-surg {}", env!("CARGO_PKG_VERSION"));
            Ok(0)
        }
        CliCmd::Inspect {
            path,
            json,
            tensors,
        } => {
            let mut summary = inspect_checkpoint(&path)?;
            if json {
                if !tensors {
                    summary.tensors.clear();
                }
                print_json(&summary)?;
            } else {
                println!(
                    "format={} alignment={:?} data_base={} tensors={} total_tensor_bytes={}",
                    summary.format,
                    summary.alignment,
                    summary.data_base,
                    summary.tensors.len(),
                    summary.total_tensor_bytes
                );
                for (k, v) in &summary.metadata {
                    println!("  kv {k} = {v}");
                }
                if tensors {
                    for t in summary.tensors.values() {
                        println!(
                            "  tensor {} dtype={} shape={:?} bytes={} rel_offset={}",
                            t.name, t.dtype, t.shape, t.byte_size, t.rel_offset
                        );
                    }
                }
            }
            Ok(0)
        }
        CliCmd::Validate {
            path,
            strict_align,
            page_align,
            json,
        } => {
            let report = validate_checkpoint_with_options(&path, strict_align, page_align)?;
            if json {
                print_json(&report)?;
            } else if report.valid {
                println!(
                    "VALID format={} tensors={} total_bytes={} alignment={}",
                    report.format, report.tensor_count, report.total_tensor_bytes, report.alignment
                );
            } else {
                println!(
                    "INVALID format={} issues={}",
                    report.format,
                    report.issues.len()
                );
                for iss in &report.issues {
                    println!("  [{}] {}", iss.code, iss.message);
                }
            }
            Ok(if report.valid { 0 } else { 1 })
        }
        CliCmd::Diff { left, right, json } => {
            let report = diff_checkpoints(&left, &right)?;
            if json {
                print_json(&report)?;
            } else {
                println!(
                    "identical={} ({} -> {})",
                    report.identical, report.left_format, report.right_format
                );
                for c in &report.kv_changed {
                    println!("  ~kv {}: {} -> {}", c.key, c.left, c.right);
                }
                for k in report.kv_added.keys() {
                    println!("  +kv {k}");
                }
                for k in report.kv_removed.keys() {
                    println!("  -kv {k}");
                }
                for t in &report.tensors_added {
                    println!("  +tensor {t}");
                }
                for t in &report.tensors_removed {
                    println!("  -tensor {t}");
                }
                for td in &report.tensor_diffs {
                    println!(
                        "  ~tensor {}: {} {:?} -> {} {:?}",
                        td.name, td.left_dtype, td.left_shape, td.right_dtype, td.right_shape
                    );
                }
            }
            Ok(0)
        }
        CliCmd::Patch {
            src,
            dst,
            edits,
            json,
        } => {
            let receipt = patch_checkpoint_metadata(&src, &dst, &edits)?;
            if json {
                print_json(&receipt)?;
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
        CliCmd::Split {
            src,
            out_dir,
            max_shard_bytes,
            json,
        } => {
            let manifest = split_checkpoint(&src, &out_dir, max_shard_bytes)?;
            if json {
                print_json(&manifest)?;
            } else {
                println!(
                    "split format={} shards={} tensors={} total_bytes={}",
                    manifest.format,
                    manifest.shards.len(),
                    manifest.tensor_count,
                    manifest.total_tensor_bytes
                );
            }
            Ok(0)
        }
        CliCmd::Merge { src, dst, json } => {
            let out = merge_checkpoint(&src, &dst)?;
            if json {
                print_json(&json!({ "output": out }))?;
            } else {
                println!("merged -> {}", out.display());
            }
            Ok(0)
        }
        CliCmd::Audit { path, opts, json } => run_audit(&path, &opts, json),
    }
}

fn main() -> ExitCode {
    let raw_args: Result<Vec<String>, SurgError> = std::env::args_os()
        .map(|os| {
            os.into_string()
                .map_err(|_| SurgError::InvalidArgument("non-UTF-8 CLI argument".to_owned()))
        })
        .collect();
    match raw_args.and_then(|a| parse_args(&a)).and_then(run) {
        Ok(code) => ExitCode::from(code),
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::from(2)
        }
    }
}

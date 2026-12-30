//! CLI handler for `gguf-surg audit`.

use crate::args::CliCmd;
use crate::args_helpers::next_val;
use gguf_surg::{audit_checkpoint, AuditOptions, SurgError};
use std::path::{Path, PathBuf};

fn parse_f64_flag(raw: &str, flag: &str) -> Result<f64, SurgError> {
    raw.parse::<f64>()
        .map_err(|_| SurgError::InvalidArgument(format!("bad f64 for {flag}: '{raw}'")))
}

pub fn parse_audit_args(tail: &[String]) -> Result<CliCmd, SurgError> {
    let mut path: Option<PathBuf> = None;
    let mut opts = AuditOptions::default();
    let mut json = false;
    let mut it = tail.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--json" => json = true,
            "--tensor" => opts
                .tensor_globs
                .push(next_val(&mut it, "--tensor")?.to_owned()),
            "--outlier-sigma" => {
                opts.outlier_sigma =
                    parse_f64_flag(next_val(&mut it, "--outlier-sigma")?, "--outlier-sigma")?;
            }
            "--max-outlier-ratio" => {
                opts.max_outlier_ratio = Some(parse_f64_flag(
                    next_val(&mut it, "--max-outlier-ratio")?,
                    "--max-outlier-ratio",
                )?);
            }
            "--max-zero-scale-ratio" => {
                opts.max_zero_scale_ratio = Some(parse_f64_flag(
                    next_val(&mut it, "--max-zero-scale-ratio")?,
                    "--max-zero-scale-ratio",
                )?);
            }
            s if !s.starts_with('-') && path.is_none() => path = Some(PathBuf::from(s)),
            other => {
                return Err(SurgError::InvalidArgument(format!(
                    "unexpected arg '{other}'"
                )))
            }
        }
    }
    Ok(CliCmd::Audit {
        path: path.ok_or_else(|| SurgError::InvalidArgument("missing <file_or_dir>".to_owned()))?,
        opts,
        json,
    })
}

pub fn run_audit(path: &Path, opts: &AuditOptions, json: bool) -> Result<u8, SurgError> {
    let report = audit_checkpoint(path, opts)?;
    if json {
        let s = serde_json::to_string_pretty(&report)
            .map_err(|e| SurgError::JsonParse(e.to_string()))?;
        println!("{s}");
    } else {
        let status = if report.healthy {
            "HEALTHY"
        } else {
            "ANOMALOUS"
        };
        println!(
            "{status} format={} audited={} anomalous={} unsupported={} nans={} infs={} zero_scale_blocks={} non_finite_scales={} outliers={}",
            report.format,
            report.audited_tensors,
            report.anomalous_tensors,
            report.unsupported_tensors,
            report.total_nan_count,
            report.total_inf_count,
            report.total_zero_scale_blocks,
            report.total_non_finite_scale_blocks,
            report.total_outlier_count,
        );
        for t in &report.tensors {
            for a in &t.anomalies {
                println!("  [{}][{}] {}: {}", a.severity, a.code, t.name, a.message);
            }
        }
    }
    Ok(if report.healthy { 0 } else { 1 })
}

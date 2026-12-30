//! CLI handler for `gguf-surg equiv`.

use crate::args::CliCmd;
use crate::args_helpers::next_val;
use gguf_surg::{
    verify_checkpoint_equivalence, EquivMode, EquivOptions, NameMapConfig, NameMapPreset, SurgError,
};
use std::path::{Path, PathBuf};

fn parse_mode(raw: &str) -> Result<EquivMode, SurgError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "structural" => Ok(EquivMode::Structural),
        "raw" => Ok(EquivMode::Raw),
        "dequant" => Ok(EquivMode::Dequant),
        other => Err(SurgError::InvalidArgument(format!(
            "unknown equiv mode '{other}' (expected structural|raw|dequant)"
        ))),
    }
}

fn parse_f64_flag(raw: &str, flag: &str) -> Result<f64, SurgError> {
    raw.parse::<f64>()
        .map_err(|_| SurgError::InvalidArgument(format!("bad f64 for {flag}: '{raw}'")))
}

pub fn parse_equiv_args(tail: &[String]) -> Result<CliCmd, SurgError> {
    let mut left: Option<PathBuf> = None;
    let mut right: Option<PathBuf> = None;
    let mut opts = EquivOptions::default();
    let mut arch_override: Option<NameMapPreset> = None;
    let mut name_map_file: Option<PathBuf> = None;
    let mut json = false;
    let mut it = tail.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--json" => json = true,
            "--mode" => opts.mode = parse_mode(next_val(&mut it, "--mode")?)?,
            "--arch-map" => {
                arch_override = Some(NameMapPreset::from_str_name(next_val(
                    &mut it,
                    "--arch-map",
                )?)?);
            }
            "--name-map" => name_map_file = Some(PathBuf::from(next_val(&mut it, "--name-map")?)),
            "--max-rmse" => {
                opts.max_rmse = Some(parse_f64_flag(
                    next_val(&mut it, "--max-rmse")?,
                    "--max-rmse",
                )?);
            }
            "--max-abs-err" => {
                opts.max_abs_err = Some(parse_f64_flag(
                    next_val(&mut it, "--max-abs-err")?,
                    "--max-abs-err",
                )?);
            }
            s if !s.starts_with('-') && left.is_none() => left = Some(PathBuf::from(s)),
            s if !s.starts_with('-') && right.is_none() => right = Some(PathBuf::from(s)),
            other => {
                return Err(SurgError::InvalidArgument(format!(
                    "unexpected arg '{other}'"
                )))
            }
        }
    }
    if let Some(map_path) = name_map_file {
        opts.name_map = NameMapConfig::parse_file(&map_path)?;
    }
    if let Some(preset) = arch_override {
        opts.name_map.preset = preset;
    }
    Ok(CliCmd::Equiv {
        left: left.ok_or_else(|| SurgError::InvalidArgument("missing <left>".to_owned()))?,
        right: right.ok_or_else(|| SurgError::InvalidArgument("missing <right>".to_owned()))?,
        opts,
        json,
    })
}

pub fn run_equiv(
    left: &Path,
    right: &Path,
    opts: &EquivOptions,
    json: bool,
) -> Result<u8, SurgError> {
    let report = verify_checkpoint_equivalence(left, right, opts)?;
    if json {
        let s = serde_json::to_string_pretty(&report)
            .map_err(|e| SurgError::JsonParse(e.to_string()))?;
        println!("{s}");
    } else {
        let status = if report.equivalent {
            "EQUIVALENT"
        } else {
            "MISMATCH"
        };
        println!(
            "{status} mode={:?} ({} <-> {}) preset={:?} matched={} mismatched={} left_only={} right_only={}",
            report.mode,
            report.left_format,
            report.right_format,
            report.effective_preset,
            report.matched_tensors,
            report.mismatched_tensors,
            report.left_only.len(),
            report.right_only.len(),
        );
        for t in &report.tensors {
            if !t.equivalent {
                println!(
                    "  [DIFF] {} ({} vs {}): {}",
                    t.canonical_name,
                    t.left_name,
                    t.right_name,
                    t.reason.as_deref().unwrap_or("mismatch")
                );
            }
        }
    }
    Ok(if report.equivalent { 0 } else { 1 })
}

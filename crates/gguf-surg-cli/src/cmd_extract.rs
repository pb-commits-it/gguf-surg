//! CLI handler for `gguf-surg extract`.

use crate::args::CliCmd;
use crate::args_helpers::next_val;
use gguf_surg::{extract_gguf_subset, parse_layer_spec, ExtractOptions, SurgError};
use std::path::{Path, PathBuf};

pub fn parse_extract_args(tail: &[String]) -> Result<CliCmd, SurgError> {
    let mut src: Option<PathBuf> = None;
    let mut dst: Option<PathBuf> = None;
    let mut opts = ExtractOptions::default();
    let mut json = false;
    let mut it = tail.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--json" => json = true,
            "-o" | "--output" => dst = Some(PathBuf::from(next_val(&mut it, "-o")?)),
            "--layers" => opts.layers = Some(parse_layer_spec(next_val(&mut it, "--layers")?)?),
            "--include" => opts
                .include_globs
                .push(next_val(&mut it, "--include")?.to_owned()),
            "--exclude" => opts
                .exclude_globs
                .push(next_val(&mut it, "--exclude")?.to_owned()),
            "--no-globals" => opts.include_globals = false,
            "--reindex-layers" => opts.reindex_layers = true,
            "--alignment" => {
                let raw = next_val(&mut it, "--alignment")?;
                let val: usize = raw.parse().map_err(|_| {
                    SurgError::InvalidArgument(format!("bad alignment value '{raw}'"))
                })?;
                opts.alignment = Some(val);
            }
            s if !s.starts_with('-') && src.is_none() => src = Some(PathBuf::from(s)),
            other => {
                return Err(SurgError::InvalidArgument(format!(
                    "unexpected arg '{other}'"
                )))
            }
        }
    }
    Ok(CliCmd::Extract {
        src: src
            .ok_or_else(|| SurgError::InvalidArgument("missing <in_file_or_dir>".to_owned()))?,
        dst: dst.ok_or_else(|| SurgError::InvalidArgument("missing -o <out.gguf>".to_owned()))?,
        opts,
        json,
    })
}

pub fn run_extract(
    src: &Path,
    dst: &Path,
    opts: &ExtractOptions,
    json: bool,
) -> Result<u8, SurgError> {
    let receipt = extract_gguf_subset(src, dst, opts)?;
    if json {
        let s = serde_json::to_string_pretty(&receipt)
            .map_err(|e| SurgError::JsonParse(e.to_string()))?;
        println!("{s}");
    } else {
        println!(
            "extracted {} -> {} ({}/{} tensors, {} bytes, alignment={})",
            src.display(),
            receipt.output_path.display(),
            receipt.extracted_tensor_count,
            receipt.source_tensor_count,
            receipt.extracted_bytes,
            receipt.alignment
        );
        for w in &receipt.warnings {
            eprintln!("warning: {w}");
        }
    }
    Ok(0)
}

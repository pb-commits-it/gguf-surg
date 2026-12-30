//! Value parsers for CLI byte sizes, `@file` metadata templates, and `patch` flags.

use crate::args::CliCmd;
use gguf_surg::{KvEdit, SurgError};
use std::fs;
use std::path::PathBuf;

const MAX_TEMPLATE_FILE_BYTES: u64 = 16 * 1024 * 1024;

pub fn usage() -> &'static str {
    "Usage:
  gguf-surg inspect <file_or_index> [--json] [--tensors]
  gguf-surg validate <file_or_dir> [--strict-align <N>] [--page-align <N>] [--json]
  gguf-surg diff <left> <right> [--json]
  gguf-surg patch <in> -o <out> [--set k=v|k=@file] [--set-u32 k=N] [--set-f32 k=F] [--set-bool k=B] [--del k] [--json]
  gguf-surg split <in> --max-shard-size <SIZE> -o <dir> [--json]
  gguf-surg merge <dir_or_index> -o <out> [--json]
  gguf-surg audit <file_or_dir> [--tensor <name>]... [--outlier-sigma <F>] [--max-outlier-ratio <F>] [--max-zero-scale-ratio <F>] [--json]"
}

pub fn next_val<'a>(
    it: &mut impl Iterator<Item = &'a String>,
    flag: &str,
) -> Result<&'a str, SurgError> {
    it.next()
        .map(String::as_str)
        .ok_or_else(|| SurgError::InvalidArgument(format!("missing value for {flag}")))
}

pub fn parse_byte_size(raw: &str) -> Result<u64, SurgError> {
    let s = raw.trim();
    let split_idx = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    if split_idx == 0 {
        return Err(SurgError::InvalidArgument(format!(
            "invalid byte size '{raw}'"
        )));
    }
    let num: u64 = s[..split_idx]
        .parse()
        .map_err(|_| SurgError::InvalidArgument(format!("invalid size number '{raw}'")))?;
    let unit = s[split_idx..].trim().to_ascii_lowercase();
    let mult: u64 = match unit.as_str() {
        "" | "b" => 1,
        "k" | "kb" | "kib" => 1024,
        "m" | "mb" | "mib" => 1024 * 1024,
        "g" | "gb" | "gib" => 1024 * 1024 * 1024,
        "t" | "tb" | "tib" => 1024u64 * 1024 * 1024 * 1024,
        _ => {
            return Err(SurgError::InvalidArgument(format!(
                "unknown size unit in '{raw}'"
            )))
        }
    };
    num.checked_mul(mult)
        .ok_or(SurgError::ArithmeticOverflow("parse_byte_size"))
}

fn split_nonempty_key<'a>(spec: &'a str, expected: &str) -> Result<(&'a str, &'a str), SurgError> {
    let (k, v) = spec
        .split_once('=')
        .ok_or_else(|| SurgError::InvalidArgument(format!("expected {expected}, got '{spec}'")))?;
    if k.is_empty() {
        return Err(SurgError::InvalidArgument("empty metadata key".to_owned()));
    }
    Ok((k, v))
}

fn parse_kv_str_arg(spec: &str) -> Result<KvEdit, SurgError> {
    let (k, v) = split_nonempty_key(spec, "key=value")?;
    let resolved = if let Some(file_path) = v.strip_prefix('@') {
        let meta = fs::metadata(file_path).map_err(|e| SurgError::Io(e.to_string()))?;
        if meta.len() > MAX_TEMPLATE_FILE_BYTES {
            return Err(SurgError::InvalidArgument(format!(
                "template file '{file_path}' exceeds 16 MiB cap"
            )));
        }
        fs::read_to_string(file_path).map_err(|e| SurgError::Io(e.to_string()))?
    } else {
        v.to_owned()
    };
    Ok(KvEdit::SetString(k.to_owned(), resolved))
}

pub fn parse_patch_args(tail: &[String]) -> Result<CliCmd, SurgError> {
    let (mut src, mut dst, mut edits, mut json) = (None, None, Vec::new(), false);
    let mut it = tail.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--json" => json = true,
            "-o" | "--output" => dst = Some(PathBuf::from(next_val(&mut it, "-o")?)),
            "--set" => edits.push(parse_kv_str_arg(next_val(&mut it, "--set")?)?),
            "--set-u32" => {
                let (k, v) = split_nonempty_key(next_val(&mut it, "--set-u32")?, "k=u32")?;
                let parsed = v
                    .parse()
                    .map_err(|_| SurgError::InvalidArgument("bad u32".to_owned()))?;
                edits.push(KvEdit::SetU32(k.to_owned(), parsed));
            }
            "--set-f32" => {
                let (k, v) = split_nonempty_key(next_val(&mut it, "--set-f32")?, "k=f32")?;
                let parsed = v
                    .parse()
                    .map_err(|_| SurgError::InvalidArgument("bad f32".to_owned()))?;
                edits.push(KvEdit::SetF32(k.to_owned(), parsed));
            }
            "--set-bool" => {
                let (k, v) = split_nonempty_key(next_val(&mut it, "--set-bool")?, "k=bool")?;
                let parsed = v
                    .parse()
                    .map_err(|_| SurgError::InvalidArgument("bad bool".to_owned()))?;
                edits.push(KvEdit::SetBool(k.to_owned(), parsed));
            }
            "--del" => {
                let k = next_val(&mut it, "--del")?;
                if k.is_empty() {
                    return Err(SurgError::InvalidArgument("empty metadata key".to_owned()));
                }
                edits.push(KvEdit::Delete(k.to_owned()));
            }
            s if !s.starts_with('-') && src.is_none() => src = Some(PathBuf::from(s)),
            other => {
                return Err(SurgError::InvalidArgument(format!(
                    "unexpected arg '{other}'"
                )))
            }
        }
    }
    Ok(CliCmd::Patch {
        src: src.ok_or_else(|| SurgError::InvalidArgument("missing <in>".to_owned()))?,
        dst: dst.ok_or_else(|| SurgError::InvalidArgument("missing -o <out>".to_owned()))?,
        edits,
        json,
    })
}

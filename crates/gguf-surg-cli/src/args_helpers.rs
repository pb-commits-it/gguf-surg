//! Value parsers for CLI byte sizes and shared usage/helper functions.

use gguf_surg::SurgError;

pub fn usage() -> &'static str {
    "Usage:
  gguf-surg inspect <file_or_index> [--json] [--tensors]
  gguf-surg validate <file_or_dir> [--strict-align <N>] [--page-align <N>] [--json]
  gguf-surg diff <left> <right> [--json]
  gguf-surg patch <in> [-o <out>] [--plan] [--patch-file <file>] [--strict-types] [--set k=v|k=@file] [--set-typed k:type=val] [--set-u32 k=N] [--set-f32 k=F] [--set-bool k=B] [--del k] [--rename old=new] [--json]
  gguf-surg split <in> --max-shard-size <SIZE> -o <dir> [--json]
  gguf-surg merge <dir_or_index> -o <out> [--json]
  gguf-surg audit <file_or_dir> [--tensor <glob>]... [--outlier-sigma <F>] [--max-outlier-ratio <F>] [--max-zero-scale-ratio <F>] [--json]
  gguf-surg extract <in_file_or_dir> -o <out.gguf> [--layers <spec>] [--include <glob>]... [--exclude <glob>]... [--no-globals] [--reindex-layers] [--alignment <N>] [--json]
  gguf-surg equiv <left> <right> [--mode structural|raw|dequant] [--arch-map auto|llama|mistral|qwen2|identity] [--name-map <file.json>] [--max-rmse <F>] [--max-abs-err <F>] [--json]"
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

pub fn split_nonempty_key<'a>(
    spec: &'a str,
    expected: &str,
) -> Result<(&'a str, &'a str), SurgError> {
    let (k, v) = spec
        .split_once('=')
        .ok_or_else(|| SurgError::InvalidArgument(format!("expected {expected}, got '{spec}'")))?;
    if k.is_empty() {
        return Err(SurgError::InvalidArgument("empty metadata key".to_owned()));
    }
    Ok((k, v))
}

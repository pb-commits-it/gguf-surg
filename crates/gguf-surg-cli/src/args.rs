//! Deterministic subcommand dispatcher for `gguf-surg`.

use crate::args_helpers::{next_val, parse_byte_size};
use crate::cmd_audit::parse_audit_args;
use crate::cmd_equiv::parse_equiv_args;
use crate::cmd_extract::parse_extract_args;
use crate::cmd_patch::parse_patch_args;
use gguf_surg::{AuditOptions, EquivOptions, ExtractOptions, PatchSpec, SurgError};
use std::path::PathBuf;

pub enum CliCmd {
    Help,
    Version,
    Inspect {
        path: PathBuf,
        json: bool,
        tensors: bool,
    },
    Validate {
        path: PathBuf,
        strict_align: Option<usize>,
        page_align: Option<usize>,
        json: bool,
    },
    Diff {
        left: PathBuf,
        right: PathBuf,
        json: bool,
    },
    Patch {
        src: PathBuf,
        dst: Option<PathBuf>,
        spec: PatchSpec,
        plan_only: bool,
        json: bool,
    },
    Split {
        src: PathBuf,
        out_dir: PathBuf,
        max_shard_bytes: u64,
        json: bool,
    },
    Merge {
        src: PathBuf,
        dst: PathBuf,
        json: bool,
    },
    Audit {
        path: PathBuf,
        opts: AuditOptions,
        json: bool,
    },
    Extract {
        src: PathBuf,
        dst: PathBuf,
        opts: ExtractOptions,
        json: bool,
    },
    Equiv {
        left: PathBuf,
        right: PathBuf,
        opts: EquivOptions,
        json: bool,
    },
}

pub fn parse_args(args: &[String]) -> Result<CliCmd, SurgError> {
    if args.len() <= 1 || args[1] == "--help" || args[1] == "-h" || args[1] == "help" {
        return Ok(CliCmd::Help);
    }
    if args[1] == "--version" || args[1] == "-V" {
        return Ok(CliCmd::Version);
    }
    let tail = &args[2..];
    match args[1].as_str() {
        "inspect" => {
            let (mut path, mut json, mut tensors) = (None, false, false);
            for a in tail {
                match a.as_str() {
                    "--json" => json = true,
                    "--tensors" => tensors = true,
                    s if !s.starts_with('-') && path.is_none() => path = Some(PathBuf::from(s)),
                    other => {
                        return Err(SurgError::InvalidArgument(format!(
                            "unexpected arg '{other}'"
                        )))
                    }
                }
            }
            Ok(CliCmd::Inspect {
                path: path.ok_or_else(|| {
                    SurgError::InvalidArgument("missing <file_or_index>".to_owned())
                })?,
                json,
                tensors,
            })
        }
        "validate" => {
            let (mut path, mut sa, mut pa, mut json) = (None, None, None, false);
            let mut it = tail.iter();
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--json" => json = true,
                    "--strict-align" => {
                        sa = Some(
                            next_val(&mut it, "--strict-align")?
                                .parse()
                                .map_err(|_| SurgError::InvalidArgument("bad align".to_owned()))?,
                        );
                    }
                    "--page-align" => {
                        pa = Some(
                            next_val(&mut it, "--page-align")?
                                .parse()
                                .map_err(|_| SurgError::InvalidArgument("bad align".to_owned()))?,
                        );
                    }
                    s if !s.starts_with('-') && path.is_none() => path = Some(PathBuf::from(s)),
                    other => {
                        return Err(SurgError::InvalidArgument(format!(
                            "unexpected arg '{other}'"
                        )))
                    }
                }
            }
            Ok(CliCmd::Validate {
                path: path.ok_or_else(|| {
                    SurgError::InvalidArgument("missing <file_or_dir>".to_owned())
                })?,
                strict_align: sa,
                page_align: pa,
                json,
            })
        }
        "diff" => {
            let (mut left, mut right, mut json) = (None, None, false);
            for a in tail {
                match a.as_str() {
                    "--json" => json = true,
                    s if !s.starts_with('-') && left.is_none() => left = Some(PathBuf::from(s)),
                    s if !s.starts_with('-') && right.is_none() => right = Some(PathBuf::from(s)),
                    other => {
                        return Err(SurgError::InvalidArgument(format!(
                            "unexpected arg '{other}'"
                        )))
                    }
                }
            }
            Ok(CliCmd::Diff {
                left: left
                    .ok_or_else(|| SurgError::InvalidArgument("missing <left>".to_owned()))?,
                right: right
                    .ok_or_else(|| SurgError::InvalidArgument("missing <right>".to_owned()))?,
                json,
            })
        }
        "patch" => parse_patch_args(tail),
        "split" => {
            let (mut src, mut out_dir, mut max_sz, mut json) = (None, None, None, false);
            let mut it = tail.iter();
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--json" => json = true,
                    "-o" | "--output" => out_dir = Some(PathBuf::from(next_val(&mut it, "-o")?)),
                    "--max-shard-size" => {
                        max_sz = Some(parse_byte_size(next_val(&mut it, "--max-shard-size")?)?)
                    }
                    s if !s.starts_with('-') && src.is_none() => src = Some(PathBuf::from(s)),
                    other => {
                        return Err(SurgError::InvalidArgument(format!(
                            "unexpected arg '{other}'"
                        )))
                    }
                }
            }
            Ok(CliCmd::Split {
                src: src.ok_or_else(|| SurgError::InvalidArgument("missing <in>".to_owned()))?,
                out_dir: out_dir
                    .ok_or_else(|| SurgError::InvalidArgument("missing -o <dir>".to_owned()))?,
                max_shard_bytes: max_sz.ok_or_else(|| {
                    SurgError::InvalidArgument("missing --max-shard-size".to_owned())
                })?,
                json,
            })
        }
        "merge" => {
            let (mut src, mut dst, mut json) = (None, None, false);
            let mut it = tail.iter();
            while let Some(a) = it.next() {
                match a.as_str() {
                    "--json" => json = true,
                    "-o" | "--output" => dst = Some(PathBuf::from(next_val(&mut it, "-o")?)),
                    s if !s.starts_with('-') && src.is_none() => src = Some(PathBuf::from(s)),
                    other => {
                        return Err(SurgError::InvalidArgument(format!(
                            "unexpected arg '{other}'"
                        )))
                    }
                }
            }
            Ok(CliCmd::Merge {
                src: src.ok_or_else(|| {
                    SurgError::InvalidArgument("missing <dir_or_index>".to_owned())
                })?,
                dst: dst
                    .ok_or_else(|| SurgError::InvalidArgument("missing -o <out>".to_owned()))?,
                json,
            })
        }
        "audit" => parse_audit_args(tail),
        "extract" => parse_extract_args(tail),
        "equiv" => parse_equiv_args(tail),
        other => Err(SurgError::InvalidArgument(format!(
            "unknown subcommand '{other}'"
        ))),
    }
}

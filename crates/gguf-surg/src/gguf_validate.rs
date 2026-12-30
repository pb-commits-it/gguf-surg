//! Structural bounds, block-geometry, alignment, and non-overlapping interval validator for GGUF.

use crate::{GgufView, SurgError, ValidationIssue, ValidationReport};
use std::collections::HashSet;

/// Aligns `offset` upward to `alignment` (power of two in `8..=(1 << 20)`), checking `u64` overflow.
pub fn align_up(offset: u64, alignment: u64) -> Result<u64, SurgError> {
    if alignment < 8 || !alignment.is_power_of_two() || alignment > (1 << 20) {
        return Err(SurgError::InvalidAlignment(alignment));
    }
    let mask = alignment - 1;
    let added = offset
        .checked_add(mask)
        .ok_or(SurgError::ArithmeticOverflow("align_up"))?;
    Ok(added & !mask)
}

pub(crate) fn validate_view(
    view: &GgufView<'_>,
    file_len: u64,
    strict_align: Option<usize>,
    page_align: Option<usize>,
) -> ValidationReport {
    let mut issues = Vec::new();
    let format = format!("gguf-v{}", view.version());
    let alignment = view.alignment();

    for (label, opt) in [("strict_align", strict_align), ("page_align", page_align)] {
        if let Some(a) = opt {
            if a == 0 || !a.is_power_of_two() {
                issues.push(ValidationIssue::new(
                    "INVALID_ALIGNMENT_OPTION",
                    format!("{label}={a} must be a non-zero power of two"),
                ));
            }
        }
    }

    let mut seen_kvs = HashSet::with_capacity(view.kvs().len());
    for kv in view.kvs() {
        if !seen_kvs.insert(kv.key) {
            issues.push(ValidationIssue::new(
                "DUPLICATE_KV_KEY",
                format!("duplicate metadata key '{}'", kv.key),
            ));
        }
    }

    let header_end = view.header_end() as u64;
    if header_end > file_len {
        issues.push(ValidationIssue::new(
            "HEADER_EXCEEDS_FILE",
            format!("header_end={header_end} exceeds file_len={file_len}"),
        ));
    }

    let data_base = match view.data_base() {
        Ok(db) => db,
        Err(_) => {
            issues.push(ValidationIssue::new(
                "ARITHMETIC_OVERFLOW",
                "data_base align_up overflow",
            ));
            return ValidationReport {
                valid: false,
                format,
                tensor_count: view.tensors().len(),
                total_tensor_bytes: 0,
                data_base: 0,
                alignment,
                issues,
            };
        }
    };

    if !view.tensors().is_empty() && data_base > file_len {
        issues.push(ValidationIssue::new(
            "DATA_BASE_EXCEEDS_FILE",
            format!("aligned data_base={data_base} exceeds file_len={file_len}"),
        ));
    }

    let mut seen_tensors = HashSet::with_capacity(view.tensors().len());
    let mut intervals: Vec<(u64, u64, &str)> = Vec::with_capacity(view.tensors().len());
    let mut total_tensor_bytes = 0u64;

    for t in view.tensors() {
        if !seen_tensors.insert(t.name) {
            issues.push(ValidationIssue::new(
                "DUPLICATE_TENSOR_NAME",
                format!("duplicate tensor '{}'", t.name),
            ));
        }
        let byte_len = match t.ggml_type.checked_tensor_bytes(t.name, t.n_dims, &t.ne) {
            Ok(sz) => sz,
            Err(issue) => {
                issues.push(issue);
                continue;
            }
        };
        match total_tensor_bytes.checked_add(byte_len) {
            Some(sum) => total_tensor_bytes = sum,
            None => issues.push(ValidationIssue::new(
                "ARITHMETIC_OVERFLOW",
                "cumulative tensor byte total overflowed u64",
            )),
        }
        let Some(abs_start) = data_base.checked_add(t.rel_offset) else {
            issues.push(ValidationIssue::new(
                "ARITHMETIC_OVERFLOW",
                format!("tensor '{}' data_base + rel_offset overflow", t.name),
            ));
            continue;
        };
        if abs_start % (alignment as u64) != 0 {
            issues.push(ValidationIssue::new(
                "UNALIGNED_TENSOR",
                format!(
                    "tensor '{}' abs_offset={abs_start} not aligned to {alignment}",
                    t.name
                ),
            ));
        }
        if let Some(sa) = strict_align.filter(|a| *a > 0 && a.is_power_of_two()) {
            if abs_start % (sa as u64) != 0 {
                issues.push(ValidationIssue::new(
                    "UNALIGNED_TENSOR",
                    format!(
                        "tensor '{}' abs_offset={abs_start} fails strict_align={sa}",
                        t.name
                    ),
                ));
            }
        }
        if let Some(pa) = page_align.filter(|a| *a > 0 && a.is_power_of_two()) {
            if abs_start % (pa as u64) != 0 {
                issues.push(ValidationIssue::new(
                    "PAGE_ALIGNMENT_MISMATCH",
                    format!(
                        "tensor '{}' abs_offset={abs_start} fails page_align={pa}",
                        t.name
                    ),
                ));
            }
        }
        let Some(abs_end) = abs_start.checked_add(byte_len) else {
            issues.push(ValidationIssue::new(
                "ARITHMETIC_OVERFLOW",
                format!("tensor '{}' abs_start + byte_len overflow", t.name),
            ));
            continue;
        };
        if abs_end > file_len {
            issues.push(ValidationIssue::new(
                "TENSOR_OUT_OF_BOUNDS",
                format!(
                    "tensor '{}' [{abs_start}..{abs_end}) exceeds file_len={file_len}",
                    t.name
                ),
            ));
        }
        intervals.push((abs_start, abs_end, t.name));
    }

    intervals.sort_unstable_by_key(|&(start, end, _)| (start, end));
    for pair in intervals.windows(2) {
        let (s0, e0, n0) = pair[0];
        let (s1, e1, n1) = pair[1];
        if e0 > s1 {
            issues.push(ValidationIssue::new(
                "TENSOR_OVERLAP",
                format!("tensor '{n0}' [{s0}..{e0}) overlaps '{n1}' [{s1}..{e1})"),
            ));
        }
    }

    ValidationReport {
        valid: issues.is_empty(),
        format,
        tensor_count: view.tensors().len(),
        total_tensor_bytes,
        data_base,
        alignment,
        issues,
    }
}

/// Parses a GGUF header slice and validates all structural, alignment, and interval invariants.
pub fn validate_gguf(
    bytes: &[u8],
    file_len: u64,
    page_align: Option<usize>,
) -> Result<ValidationReport, SurgError> {
    let view = GgufView::parse(bytes)?;
    Ok(view.validate_with_options(file_len, None, page_align))
}

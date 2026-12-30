//! Exact gap-free, non-overlapping partition validator for single Safetensors files.

use crate::safetensors::{safetensor_dtype_bytes, SafetensorsView};
use crate::{SurgError, ValidationIssue, ValidationReport};

pub(crate) fn validate_st_view(
    view: &SafetensorsView,
    file_len: u64,
    strict_align: Option<usize>,
) -> ValidationReport {
    let mut issues = Vec::new();
    if let Some(a) = strict_align {
        if a == 0 || !a.is_power_of_two() {
            issues.push(ValidationIssue::new(
                "INVALID_ALIGNMENT_OPTION",
                format!("strict_align={a} must be a non-zero power of two"),
            ));
        }
    }
    if view.data_base() > file_len {
        issues.push(ValidationIssue::new(
            "HEADER_EXCEEDS_FILE",
            format!("data_base={} exceeds file_len={file_len}", view.data_base()),
        ));
        return ValidationReport {
            valid: false,
            format: "safetensors".to_owned(),
            tensor_count: view.tensors().len(),
            total_tensor_bytes: 0,
            data_base: view.data_base(),
            alignment: 1,
            issues,
        };
    }
    let payload_len = file_len - view.data_base();
    let mut intervals: Vec<(u64, u64, &str)> = Vec::with_capacity(view.tensors().len());
    let mut total_bytes = 0u64;

    for t in view.tensors() {
        let [begin, end] = t.data_offsets;
        if begin > end {
            issues.push(ValidationIssue::new(
                "INVALID_DATA_OFFSETS",
                format!("tensor '{}' begin={begin} > end={end}", t.name),
            ));
            continue;
        }
        let Some(dw) = safetensor_dtype_bytes(&t.dtype) else {
            issues.push(ValidationIssue::new(
                "UNKNOWN_DTYPE",
                format!("tensor '{}' unsupported dtype '{}'", t.name, t.dtype),
            ));
            continue;
        };
        let Some(expected) = t.shape.iter().try_fold(dw, |acc, &d| acc.checked_mul(d)) else {
            issues.push(ValidationIssue::new(
                "ARITHMETIC_OVERFLOW",
                format!("tensor '{}' shape product overflow", t.name),
            ));
            continue;
        };
        let actual = end - begin;
        if actual != expected {
            issues.push(ValidationIssue::new(
                "TENSOR_SIZE_MISMATCH",
                format!("tensor '{}' span={actual} != expected={expected}", t.name),
            ));
        }
        if end > payload_len {
            issues.push(ValidationIssue::new(
                "TENSOR_OUT_OF_BOUNDS",
                format!("tensor '{}' end={end} > payload_len={payload_len}", t.name),
            ));
        }
        if let Some(sa) = strict_align.filter(|a| *a > 0 && a.is_power_of_two()) {
            let abs = view.data_base().saturating_add(begin);
            if abs % (sa as u64) != 0 {
                issues.push(ValidationIssue::new(
                    "UNALIGNED_TENSOR",
                    format!(
                        "tensor '{}' abs_offset={abs} fails strict_align={sa}",
                        t.name
                    ),
                ));
            }
        }
        match total_bytes.checked_add(actual) {
            Some(sum) => total_bytes = sum,
            None => issues.push(ValidationIssue::new(
                "ARITHMETIC_OVERFLOW",
                "cumulative safetensors byte total overflowed u64",
            )),
        }
        intervals.push((begin, end, t.name.as_str()));
    }

    intervals.sort_unstable_by_key(|&(b, e, _)| (b, e));
    let mut cursor = 0u64;
    for (begin, end, name) in intervals {
        match begin.cmp(&cursor) {
            std::cmp::Ordering::Greater => issues.push(ValidationIssue::new(
                "TENSOR_HOLE",
                format!(
                    "gap of {} bytes before tensor '{name}' at {begin}",
                    begin - cursor
                ),
            )),
            std::cmp::Ordering::Less => issues.push(ValidationIssue::new(
                "TENSOR_OVERLAP",
                format!("tensor '{name}' at {begin} overlaps previous end {cursor}"),
            )),
            std::cmp::Ordering::Equal => {}
        }
        cursor = cursor.max(end);
    }
    if cursor < payload_len {
        issues.push(ValidationIssue::new(
            "TRAILING_UNREFERENCED_BYTES",
            format!(
                "{} trailing unreferenced payload bytes",
                payload_len - cursor
            ),
        ));
    }

    ValidationReport {
        valid: issues.is_empty(),
        format: "safetensors".to_owned(),
        tensor_count: view.tensors().len(),
        total_tensor_bytes: total_bytes,
        data_base: view.data_base(),
        alignment: strict_align.unwrap_or(1),
        issues,
    }
}

pub fn validate_safetensors(
    bytes: &[u8],
    file_len: u64,
    strict_align: Option<usize>,
) -> Result<ValidationReport, SurgError> {
    let view = SafetensorsView::parse(bytes)?;
    Ok(view.validate_with_options(file_len, strict_align))
}

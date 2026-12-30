//! Iterative O(N*M) glob matcher (`*`, `?`), bounded `LayerRangeSet`, and GGUF layer-index parser.

use crate::SurgError;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

pub const MAX_LAYER_SPEC_ITEMS: usize = 256;

/// Iterative two-pointer wildcard matcher (`*` matches 0+ chars, `?` matches 1 char).
/// Zero recursion and zero exponential backtracking on adversarial multi-star inputs.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let pat: Vec<char> = pattern.chars().collect();
    let txt: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_pi, mut star_ti) = (None, 0usize);
    while ti < txt.len() {
        if pi < pat.len() && (pat[pi] == '?' || pat[pi] == txt[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == '*' {
        pi += 1;
    }
    pi == pat.len()
}

/// Bounded sorted-and-merged set of inclusive layer index ranges `(lo, hi)` (`O(1)` memory
/// regardless of span width; at most `256` ranges).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerRangeSet(Vec<(u32, u32)>);

impl LayerRangeSet {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn ranges(&self) -> &[(u32, u32)] {
        &self.0
    }

    pub fn contains(&self, layer: u32) -> bool {
        self.0
            .binary_search_by(|&(lo, hi)| {
                if layer < lo {
                    Ordering::Greater
                } else if layer > hi {
                    Ordering::Less
                } else {
                    Ordering::Equal
                }
            })
            .is_ok()
    }
}

fn parse_u32_item(raw: &str, context: &str) -> Result<u32, SurgError> {
    raw.trim().parse::<u32>().map_err(|_| {
        SurgError::InvalidArgument(format!("invalid layer number '{raw}' in {context}"))
    })
}

/// Parses comma-separated layer items (`N`, `A..B`, `A..=B`, `A-B`, capped at 256 items) into a
/// sorted, merged `LayerRangeSet` without expanding elements.
pub fn parse_layer_spec(raw: &str) -> Result<LayerRangeSet, SurgError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(SurgError::InvalidArgument("empty layer spec".to_owned()));
    }
    let items: Vec<&str> = trimmed.split(',').collect();
    if items.len() > MAX_LAYER_SPEC_ITEMS {
        return Err(SurgError::InvalidArgument(format!(
            "layer spec has {} items, exceeding cap of {MAX_LAYER_SPEC_ITEMS}",
            items.len()
        )));
    }
    let mut ranges: Vec<(u32, u32)> = Vec::with_capacity(items.len());
    for item in items {
        let s = item.trim();
        if s.is_empty() {
            return Err(SurgError::InvalidArgument(format!(
                "empty item in layer spec '{raw}'"
            )));
        }
        let pair = if let Some((a_s, b_s)) = s.split_once("..=") {
            let a = parse_u32_item(a_s, s)?;
            let b = parse_u32_item(b_s, s)?;
            if a > b {
                return Err(SurgError::InvalidArgument(format!(
                    "inverted inclusive layer range '{s}'"
                )));
            }
            (a, b)
        } else if let Some((a_s, b_s)) = s.split_once("..") {
            let a = parse_u32_item(a_s, s)?;
            let b = parse_u32_item(b_s, s)?;
            if b == 0 || a >= b {
                return Err(SurgError::InvalidArgument(format!(
                    "empty or inverted half-open layer range '{s}'"
                )));
            }
            (a, b - 1)
        } else if let Some((a_s, b_s)) = s.split_once('-') {
            let a = parse_u32_item(a_s, s)?;
            let b = parse_u32_item(b_s, s)?;
            if a > b {
                return Err(SurgError::InvalidArgument(format!(
                    "inverted hyphen layer range '{s}'"
                )));
            }
            (a, b)
        } else {
            let n = parse_u32_item(s, s)?;
            (n, n)
        };
        ranges.push(pair);
    }

    ranges.sort_unstable_by_key(|&(lo, hi)| (lo, hi));
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(ranges.len());
    for (lo, hi) in ranges {
        if let Some(last) = merged.last_mut() {
            if last.1.saturating_add(1) >= lo {
                if hi > last.1 {
                    last.1 = hi;
                }
                continue;
            }
        }
        merged.push((lo, hi));
    }
    Ok(LayerRangeSet(merged))
}

/// Extracts `(layer_index, suffix)` from canonical GGUF layer tensor names `blk.<L>.<suffix>`.
pub fn parse_gguf_layer_index(name: &str) -> Option<(u32, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (idx_str, suffix) = rest.split_once('.')?;
    if idx_str.is_empty() || suffix.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx = idx_str.parse::<u32>().ok()?;
    Some((idx, suffix))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_spec_handles_u32_max_bounds_in_constant_memory() {
        let half_open = parse_layer_spec("0..4294967295").unwrap();
        assert_eq!(half_open.ranges(), &[(0, u32::MAX - 1)]);
        assert!(half_open.contains(0));
        assert!(half_open.contains(u32::MAX - 1));
        assert!(!half_open.contains(u32::MAX));

        let inclusive = parse_layer_spec("0..=4294967295").unwrap();
        assert_eq!(inclusive.ranges(), &[(0, u32::MAX)]);
        assert!(inclusive.contains(u32::MAX));
    }

    #[test]
    fn parses_gguf_layer_index() {
        assert_eq!(
            parse_gguf_layer_index("blk.12.attn_q.weight"),
            Some((12, "attn_q.weight"))
        );
        assert_eq!(parse_gguf_layer_index("token_embd.weight"), None);
        assert_eq!(parse_gguf_layer_index("blk.x.weight"), None);
    }
}

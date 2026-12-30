//! Duplicate-key-safe `model.safetensors.index.json` parser, path confinement, and shard validator.

use crate::safetensors::SafetensorsView;

pub const MAX_SAFETENSORS_INDEX_LEN: u64 = 64 * 1024 * 1024;
use crate::safetensors_de::{map_json_err, visit_unique_string_map, DUP_PREFIX};
use crate::{SurgError, ValidationIssue, ValidationReport};
use serde::de::{self, Deserialize, Deserializer, MapAccess, Visitor};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;
use std::fs;
use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone)]
pub struct SafetensorsIndex {
    pub metadata: BTreeMap<String, serde_json::Value>,
    pub weight_map: BTreeMap<String, String>,
}

impl<'de> Deserialize<'de> for SafetensorsIndex {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct WeightMap(BTreeMap<String, String>);
        impl<'de> Deserialize<'de> for WeightMap {
            fn deserialize<D2: Deserializer<'de>>(d: D2) -> Result<Self, D2::Error> {
                struct V;
                impl<'de> Visitor<'de> for V {
                    type Value = WeightMap;
                    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                        f.write_str("weight_map object")
                    }
                    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                        Ok(WeightMap(visit_unique_string_map(
                            map,
                            "safetensors.weight_map",
                        )?))
                    }
                }
                d.deserialize_map(V)
            }
        }
        struct ValueMap(BTreeMap<String, serde_json::Value>);
        impl<'de> Deserialize<'de> for ValueMap {
            fn deserialize<D2: Deserializer<'de>>(d: D2) -> Result<Self, D2::Error> {
                struct V;
                impl<'de> Visitor<'de> for V {
                    type Value = ValueMap;
                    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                        f.write_str("index metadata object")
                    }
                    fn visit_map<A: MapAccess<'de>>(
                        self,
                        mut a: A,
                    ) -> Result<Self::Value, A::Error> {
                        let mut m = BTreeMap::new();
                        while let Some(k) = a.next_key::<String>()? {
                            let v = a.next_value::<serde_json::Value>()?;
                            if m.insert(k.clone(), v).is_some() {
                                return Err(de::Error::custom(format!(
                                    "{DUP_PREFIX}safetensors.index_metadata:{k}"
                                )));
                            }
                        }
                        Ok(ValueMap(m))
                    }
                }
                d.deserialize_map(V)
            }
        }
        struct IndexVisitor;
        impl<'de> Visitor<'de> for IndexVisitor {
            type Value = SafetensorsIndex;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a model.safetensors.index.json object")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut seen = HashSet::new();
                let mut metadata = None;
                let mut weight_map = None;
                while let Some(k) = map.next_key::<String>()? {
                    if !seen.insert(k.clone()) {
                        return Err(de::Error::custom(format!(
                            "{DUP_PREFIX}safetensors.index:{k}"
                        )));
                    }
                    match k.as_str() {
                        "metadata" => metadata = Some(map.next_value::<ValueMap>()?.0),
                        "weight_map" => weight_map = Some(map.next_value::<WeightMap>()?.0),
                        _ => {
                            let _: serde::de::IgnoredAny = map.next_value()?;
                        }
                    }
                }
                Ok(SafetensorsIndex {
                    metadata: metadata.unwrap_or_default(),
                    weight_map: weight_map.ok_or_else(|| de::Error::missing_field("weight_map"))?,
                })
            }
        }
        deserializer.deserialize_map(IndexVisitor)
    }
}

pub(crate) fn ensure_safe_shard_filename(name: &str) -> Result<(), SurgError> {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains('\0') {
        return Err(SurgError::PathTraversal(name.to_owned()));
    }
    let mut comps = Path::new(name).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => Ok(()),
        _ => Err(SurgError::PathTraversal(name.to_owned())),
    }
}

pub(crate) fn resolve_confined_shard(parent: &Path, name: &str) -> Result<PathBuf, SurgError> {
    ensure_safe_shard_filename(name)?;
    let joined = parent.join(name);
    if fs::symlink_metadata(&joined).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(SurgError::PathTraversal(format!(
            "symlink shard '{name}' rejected"
        )));
    }
    Ok(joined)
}

impl SafetensorsIndex {
    pub fn parse_file(index_path: &Path) -> Result<Self, SurgError> {
        let len = fs::metadata(index_path)
            .map_err(|e| SurgError::Io(e.to_string()))?
            .len();
        if len > MAX_SAFETENSORS_INDEX_LEN {
            return Err(SurgError::SafetensorsHeaderTooLarge(len));
        }
        let raw = fs::read_to_string(index_path).map_err(|e| SurgError::Io(e.to_string()))?;
        let parsed: Self = serde_json::from_str(&raw).map_err(map_json_err)?;
        let parent = index_path.parent().unwrap_or_else(|| Path::new("."));
        for shard in parsed.weight_map.values() {
            let _ = resolve_confined_shard(parent, shard)?;
        }
        Ok(parsed)
    }
}

pub fn validate_safetensors_index(
    index_path: &Path,
    strict_align: Option<usize>,
) -> Result<ValidationReport, SurgError> {
    let idx = SafetensorsIndex::parse_file(index_path)?;
    let parent = index_path.parent().unwrap_or_else(|| Path::new("."));
    let unique_shards: BTreeSet<&str> = idx.weight_map.values().map(String::as_str).collect();

    let mut issues = Vec::new();
    let mut shard_tensors: BTreeMap<String, HashSet<String>> = BTreeMap::new();
    let mut total_bytes = 0u64;

    for shard_name in unique_shards {
        let shard_path = resolve_confined_shard(parent, shard_name)?;
        match SafetensorsView::open_header(&shard_path) {
            Ok((view, file_len)) => {
                let sub = view.validate_with_options(file_len, strict_align);
                total_bytes = total_bytes.saturating_add(sub.total_tensor_bytes);
                for iss in sub.issues {
                    issues.push(ValidationIssue {
                        code: iss.code,
                        message: format!("{shard_name}: {}", iss.message),
                    });
                }
                let names = view.tensors().iter().map(|t| t.name.clone()).collect();
                shard_tensors.insert(shard_name.to_owned(), names);
            }
            Err(e) => issues.push(ValidationIssue::new(
                "MISSING_OR_CORRUPT_SHARD",
                format!("shard '{shard_name}': {e}"),
            )),
        }
    }

    let mut referenced_per_shard: BTreeMap<&str, usize> = BTreeMap::new();
    for (tensor, shard) in &idx.weight_map {
        *referenced_per_shard.entry(shard.as_str()).or_default() += 1;
        if let Some(present) = shard_tensors.get(shard) {
            if !present.contains(tensor) {
                issues.push(ValidationIssue::new(
                    "MISSING_SHARD_TENSOR",
                    format!("tensor '{tensor}' missing from shard '{shard}'"),
                ));
            }
        }
    }
    for (shard, present) in &shard_tensors {
        let ref_count = referenced_per_shard
            .get(shard.as_str())
            .copied()
            .unwrap_or(0);
        if present.len() != ref_count {
            let msg = format!(
                "shard '{shard}' has {} tensors, index maps {ref_count}",
                present.len()
            );
            issues.push(ValidationIssue::new("UNINDEXED_SHARD_TENSOR", msg));
        }
    }
    if let Some(exp) = idx.metadata.get("total_size").and_then(|v| v.as_u64()) {
        if exp != total_bytes {
            let msg = format!("metadata.total_size={exp} != actual={total_bytes}");
            issues.push(ValidationIssue::new("TOTAL_SIZE_MISMATCH", msg));
        }
    }
    Ok(ValidationReport {
        valid: issues.is_empty(),
        format: "safetensors-sharded".to_owned(),
        tensor_count: idx.weight_map.len(),
        total_tensor_bytes: total_bytes,
        data_base: 0,
        alignment: strict_align.unwrap_or(1),
        issues,
    })
}

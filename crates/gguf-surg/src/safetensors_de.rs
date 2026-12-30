//! Custom `serde::de` visitors rejecting duplicate JSON keys in Safetensors headers.

use crate::SurgError;
use serde::de::{self, Deserialize, Deserializer, MapAccess, Visitor};
use std::collections::{BTreeMap, HashSet};
use std::fmt;

pub(crate) const DUP_PREFIX: &str = "\x1fDUP_KEY\x1f";

pub(crate) fn map_json_err(err: serde_json::Error) -> SurgError {
    let msg = err.to_string();
    if let Some(rest) = msg.strip_prefix(DUP_PREFIX) {
        if let Some((scope_str, key_rest)) = rest.split_once(':') {
            let key = key_rest
                .split(" at line ")
                .next()
                .unwrap_or(key_rest)
                .to_owned();
            let scope = match scope_str {
                "safetensors.root" => "safetensors.root",
                "safetensors.metadata" => "safetensors.metadata",
                "safetensors.tensor" => "safetensors.tensor",
                "safetensors.index" => "safetensors.index",
                "safetensors.index_metadata" => "safetensors.index_metadata",
                "safetensors.weight_map" => "safetensors.weight_map",
                _ => "safetensors",
            };
            return SurgError::DuplicateKey { scope, key };
        }
    }
    SurgError::JsonParse(msg)
}

pub(crate) fn visit_unique_string_map<'de, A: MapAccess<'de>>(
    mut map: A,
    scope: &'static str,
) -> Result<BTreeMap<String, String>, A::Error> {
    let mut out = BTreeMap::new();
    while let Some(k) = map.next_key::<String>()? {
        let v = map.next_value::<String>()?;
        if out.insert(k.clone(), v).is_some() {
            return Err(de::Error::custom(format!("{DUP_PREFIX}{scope}:{k}")));
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub(crate) struct RawTensorEntry {
    pub dtype: String,
    pub shape: Vec<u64>,
    pub data_offsets: [u64; 2],
}

#[derive(Debug, Clone)]
pub(crate) struct RawSafetensorsHeader {
    pub metadata: BTreeMap<String, String>,
    pub tensors: Vec<(String, RawTensorEntry)>,
}

struct MetadataMap(BTreeMap<String, String>);

impl<'de> Deserialize<'de> for MetadataMap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = MetadataMap;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("string-to-string __metadata__ object")
            }
            fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                Ok(MetadataMap(visit_unique_string_map(
                    map,
                    "safetensors.metadata",
                )?))
            }
        }
        deserializer.deserialize_map(V)
    }
}

impl<'de> Deserialize<'de> for RawTensorEntry {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TensorVisitor;
        impl<'de> Visitor<'de> for TensorVisitor {
            type Value = RawTensorEntry;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a Safetensors tensor descriptor object")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut dtype: Option<String> = None;
                let mut shape: Option<Vec<u64>> = None;
                let mut data_offsets: Option<[u64; 2]> = None;
                while let Some(field) = map.next_key::<String>()? {
                    match field.as_str() {
                        "dtype" if dtype.is_none() => dtype = Some(map.next_value()?),
                        "shape" if shape.is_none() => shape = Some(map.next_value()?),
                        "data_offsets" if data_offsets.is_none() => {
                            data_offsets = Some(map.next_value()?)
                        }
                        "dtype" | "shape" | "data_offsets" => {
                            return Err(de::Error::custom(format!(
                                "{DUP_PREFIX}safetensors.tensor:{field}"
                            )));
                        }
                        other => {
                            return Err(de::Error::custom(format!(
                                "unknown tensor field '{other}'"
                            )))
                        }
                    }
                }
                Ok(RawTensorEntry {
                    dtype: dtype.ok_or_else(|| de::Error::missing_field("dtype"))?,
                    shape: shape.ok_or_else(|| de::Error::missing_field("shape"))?,
                    data_offsets: data_offsets
                        .ok_or_else(|| de::Error::missing_field("data_offsets"))?,
                })
            }
        }
        deserializer.deserialize_map(TensorVisitor)
    }
}

impl<'de> Deserialize<'de> for RawSafetensorsHeader {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RootVisitor;
        impl<'de> Visitor<'de> for RootVisitor {
            type Value = RawSafetensorsHeader;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a Safetensors root JSON object")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
                let mut seen = HashSet::new();
                let mut metadata = BTreeMap::new();
                let mut tensors = Vec::new();
                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(de::Error::custom(format!(
                            "{DUP_PREFIX}safetensors.root:{key}"
                        )));
                    }
                    if key == "__metadata__" {
                        metadata = map.next_value::<MetadataMap>()?.0;
                    } else {
                        tensors.push((key, map.next_value::<RawTensorEntry>()?));
                    }
                }
                Ok(RawSafetensorsHeader { metadata, tensors })
            }
        }
        deserializer.deserialize_map(RootVisitor)
    }
}

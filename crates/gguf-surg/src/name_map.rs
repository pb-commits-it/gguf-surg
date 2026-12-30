//! Deterministic bidirectional HF <-> GGUF tensor name mapper for unfused 1-to-1 architectures.

use crate::patch_dsl::MAX_PATCH_FILE_BYTES;
use crate::surgeon_io::read_utf8_capped;
use crate::SurgError;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NameMapPreset {
    #[default]
    Auto,
    Llama,
    Mistral,
    Qwen2,
    Identity,
}

impl NameMapPreset {
    pub fn from_str_name(raw: &str) -> Result<Self, SurgError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "llama" => Ok(Self::Llama),
            "mistral" => Ok(Self::Mistral),
            "qwen2" => Ok(Self::Qwen2),
            "identity" => Ok(Self::Identity),
            other => Err(SurgError::InvalidArgument(format!(
                "unknown arch-map preset '{other}' (expected auto|llama|mistral|qwen2|identity)"
            ))),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NameMapConfig {
    #[serde(default)]
    pub preset: NameMapPreset,
    #[serde(default)]
    pub exact: BTreeMap<String, String>,
    #[serde(default)]
    pub layer_suffixes: BTreeMap<String, String>,
}

impl NameMapConfig {
    pub fn parse_file(path: &Path) -> Result<Self, SurgError> {
        let f = File::open(path).map_err(|e| SurgError::Io(e.to_string()))?;
        let text = read_utf8_capped(f, MAX_PATCH_FILE_BYTES, &path.display().to_string())?;
        let cfg: Self =
            serde_json::from_str(&text).map_err(|e| SurgError::JsonParse(e.to_string()))?;
        cfg.validate_no_collisions()?;
        Ok(cfg)
    }

    pub fn validate_no_collisions(&self) -> Result<(), SurgError> {
        let mut seen_exact = HashSet::with_capacity(self.exact.len());
        for target in self.exact.values() {
            if !seen_exact.insert(target.as_str()) {
                return Err(SurgError::DuplicateKey {
                    scope: "name_map.exact",
                    key: target.clone(),
                });
            }
        }
        let mut seen_sfx = HashSet::with_capacity(self.layer_suffixes.len());
        for target in self.layer_suffixes.values() {
            if !seen_sfx.insert(target.as_str()) {
                return Err(SurgError::DuplicateKey {
                    scope: "name_map.layer_suffixes",
                    key: target.clone(),
                });
            }
        }
        Ok(())
    }
}

const GLOBAL_PAIRS: [(&str, &str); 3] = [
    ("model.embed_tokens.weight", "token_embd.weight"),
    ("model.norm.weight", "output_norm.weight"),
    ("lm_head.weight", "output.weight"),
];

const LAYER_PAIRS: [(&str, &str); 9] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
];

const QWEN2_BIAS_PAIRS: [(&str, &str); 4] = [
    ("self_attn.q_proj.bias", "attn_q.bias"),
    ("self_attn.k_proj.bias", "attn_k.bias"),
    ("self_attn.v_proj.bias", "attn_v.bias"),
    ("self_attn.o_proj.bias", "attn_output.bias"),
];

/// Resolves `NameMapPreset::Auto` from format polarity and detected GGUF `general.architecture`.
pub fn resolve_preset(
    preset: NameMapPreset,
    left_is_gguf: bool,
    right_is_gguf: bool,
    detected_arch: Option<&str>,
) -> NameMapPreset {
    if preset != NameMapPreset::Auto {
        return preset;
    }
    if left_is_gguf == right_is_gguf {
        return NameMapPreset::Identity;
    }
    match detected_arch.map(|a| a.to_ascii_lowercase()).as_deref() {
        Some("llama") => NameMapPreset::Llama,
        Some("mistral") => NameMapPreset::Mistral,
        Some("qwen2") => NameMapPreset::Qwen2,
        _ => NameMapPreset::Llama,
    }
}

fn parse_hf_layer(name: &str) -> Option<(u32, &str)> {
    let rest = name.strip_prefix("model.layers.")?;
    let (idx_s, sfx) = rest.split_once('.')?;
    if idx_s.is_empty() || sfx.is_empty() || !idx_s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((idx_s.parse().ok()?, sfx))
}

fn parse_gguf_layer(name: &str) -> Option<(u32, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (idx_s, sfx) = rest.split_once('.')?;
    if idx_s.is_empty() || sfx.is_empty() || !idx_s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((idx_s.parse().ok()?, sfx))
}

/// Maps an HF Safetensors tensor name into its canonical GGUF tensor name for `preset` + `config`.
pub fn map_hf_to_gguf(name: &str, preset: NameMapPreset, config: &NameMapConfig) -> String {
    if let Some(mapped) = config.exact.get(name) {
        return mapped.clone();
    }
    if let Some((layer, sfx)) = parse_hf_layer(name) {
        if let Some(custom_sfx) = config.layer_suffixes.get(sfx) {
            return format!("blk.{layer}.{custom_sfx}");
        }
        if matches!(
            preset,
            NameMapPreset::Llama | NameMapPreset::Mistral | NameMapPreset::Qwen2
        ) {
            for (hf, gguf) in LAYER_PAIRS {
                if sfx == hf {
                    return format!("blk.{layer}.{gguf}");
                }
            }
            if preset == NameMapPreset::Qwen2 {
                for (hf, gguf) in QWEN2_BIAS_PAIRS {
                    if sfx == hf {
                        return format!("blk.{layer}.{gguf}");
                    }
                }
            }
        }
    }
    if matches!(
        preset,
        NameMapPreset::Llama | NameMapPreset::Mistral | NameMapPreset::Qwen2
    ) {
        for (hf, gguf) in GLOBAL_PAIRS {
            if name == hf {
                return gguf.to_owned();
            }
        }
    }
    name.to_owned()
}

/// Maps a GGUF tensor name back into its canonical HF Safetensors name for `preset` + `config`.
pub fn map_gguf_to_hf(name: &str, preset: NameMapPreset, config: &NameMapConfig) -> String {
    for (hf, gguf) in &config.exact {
        if gguf == name {
            return hf.clone();
        }
    }
    if let Some((layer, sfx)) = parse_gguf_layer(name) {
        for (hf_sfx, gguf_sfx) in &config.layer_suffixes {
            if gguf_sfx == sfx {
                return format!("model.layers.{layer}.{hf_sfx}");
            }
        }
        if matches!(
            preset,
            NameMapPreset::Llama | NameMapPreset::Mistral | NameMapPreset::Qwen2
        ) {
            for (hf, gguf) in LAYER_PAIRS {
                if sfx == gguf {
                    return format!("model.layers.{layer}.{hf}");
                }
            }
            if preset == NameMapPreset::Qwen2 {
                for (hf, gguf) in QWEN2_BIAS_PAIRS {
                    if sfx == gguf {
                        return format!("model.layers.{layer}.{hf}");
                    }
                }
            }
        }
    }
    if matches!(
        preset,
        NameMapPreset::Llama | NameMapPreset::Mistral | NameMapPreset::Qwen2
    ) {
        for (hf, gguf) in GLOBAL_PAIRS {
            if name == gguf {
                return hf.to_owned();
            }
        }
    }
    name.to_owned()
}

/// Canonicalizes a tensor name for either side onto a shared canonical key space.
pub fn canonicalize_tensor_name(
    name: &str,
    is_gguf: bool,
    effective_preset: NameMapPreset,
    config: &NameMapConfig,
) -> String {
    if is_gguf {
        config
            .exact
            .get(name)
            .cloned()
            .unwrap_or_else(|| name.to_owned())
    } else {
        map_hf_to_gguf(name, effective_preset, config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bidirectional_llama_and_qwen2_mapping_roundtrips() {
        let cfg = NameMapConfig::default();
        for (hf, gguf) in [
            ("model.embed_tokens.weight", "token_embd.weight"),
            (
                "model.layers.3.self_attn.q_proj.weight",
                "blk.3.attn_q.weight",
            ),
            ("model.layers.3.self_attn.q_proj.bias", "blk.3.attn_q.bias"),
            (
                "model.layers.3.mlp.down_proj.weight",
                "blk.3.ffn_down.weight",
            ),
            ("model.norm.weight", "output_norm.weight"),
            ("lm_head.weight", "output.weight"),
        ] {
            assert_eq!(map_hf_to_gguf(hf, NameMapPreset::Qwen2, &cfg), gguf);
            assert_eq!(map_gguf_to_hf(gguf, NameMapPreset::Qwen2, &cfg), hf);
        }
    }
}

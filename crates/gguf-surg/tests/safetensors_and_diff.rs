use gguf_surg::{
    diff_checkpoints, validate_safetensors, validate_safetensors_index, GgmlType, SafetensorsView,
    SurgError,
};
use std::fs;
use tempfile::tempdir;

fn make_safetensors(json_header: &str, payload_len: usize) -> Vec<u8> {
    let hdr = json_header.as_bytes();
    let mut out = Vec::with_capacity(8 + hdr.len() + payload_len);
    out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    out.extend_from_slice(hdr);
    out.resize(out.len() + payload_len, 0x5A);
    out
}

fn make_gguf_quant(file_type_kv: &str, layers: &[(&str, GgmlType)]) -> Vec<u8> {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(layers.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&1u64.to_le_bytes());
    let key = b"general.quantization_preset";
    hdr.extend_from_slice(&(key.len() as u64).to_le_bytes());
    hdr.extend_from_slice(key);
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&(file_type_kv.len() as u64).to_le_bytes());
    hdr.extend_from_slice(file_type_kv.as_bytes());

    let mut rel_offset = 0u64;
    for &(name, qty) in layers {
        hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(name.as_bytes());
        hdr.extend_from_slice(&2u32.to_le_bytes());
        hdr.extend_from_slice(&256u64.to_le_bytes());
        hdr.extend_from_slice(&4u64.to_le_bytes());
        hdr.extend_from_slice(&(qty as u32).to_le_bytes());
        hdr.extend_from_slice(&rel_offset.to_le_bytes());
        let (_bs, ts) = qty.block_geometry();
        let sz = ts * 4;
        rel_offset += (sz + 31) & !31;
    }
    let rem = hdr.len() % 32;
    if rem != 0 {
        hdr.resize(hdr.len() + (32 - rem), 0);
    }
    hdr.resize(hdr.len() + rel_offset as usize, 0x11);
    hdr
}

#[test]
fn validates_clean_safetensors_and_catches_4_byte_interior_hole() {
    let clean = make_safetensors(
        r#"{"__metadata__":{"format":"pt"},"embed.weight":{"dtype":"BF16","shape":[4,8],"data_offsets":[0,64]},"norm.weight":{"dtype":"F32","shape":[8],"data_offsets":[64,96]}}"#,
        96,
    );
    let view = SafetensorsView::parse(&clean).expect("clean safetensors parses");
    assert_eq!(
        view.metadata().get("format").map(String::as_str),
        Some("pt")
    );
    let rep = view.validate(clean.len() as u64);
    assert!(rep.valid, "unexpected issues: {:?}", rep.issues);
    assert_eq!(rep.total_tensor_bytes, 96);

    // 4-byte interior hole between [0, 64] and [68, 100]
    let hole = make_safetensors(
        r#"{"embed.weight":{"dtype":"BF16","shape":[4,8],"data_offsets":[0,64]},"norm.weight":{"dtype":"F32","shape":[8],"data_offsets":[68,100]}}"#,
        100,
    );
    let hole_rep = validate_safetensors(&hole, hole.len() as u64, None).unwrap();
    assert!(!hole_rep.valid);
    assert!(hole_rep.issues.iter().any(|i| i.code == "TENSOR_HOLE"));
}

#[test]
fn rejects_duplicate_json_keys_in_tensors_and_metadata() {
    let dup_tensor = make_safetensors(
        r#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#,
        16,
    );
    assert!(matches!(
        SafetensorsView::parse(&dup_tensor),
        Err(SurgError::DuplicateKey {
            scope: "safetensors.root",
            ..
        })
    ));

    let dup_meta = make_safetensors(
        r#"{"__metadata__":{"a":"1","a":"2"},"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#,
        16,
    );
    assert!(matches!(
        SafetensorsView::parse(&dup_meta),
        Err(SurgError::DuplicateKey {
            scope: "safetensors.metadata",
            ..
        })
    ));

    let dup_field = make_safetensors(
        r#"{"w":{"dtype":"F32","dtype":"F16","shape":[4],"data_offsets":[0,16]}}"#,
        16,
    );
    assert!(matches!(
        SafetensorsView::parse(&dup_field),
        Err(SurgError::DuplicateKey {
            scope: "safetensors.tensor",
            ..
        })
    ));
}

#[test]
fn validates_sharded_index_and_blocks_path_traversal() {
    let dir = tempdir().unwrap();
    let s1 = make_safetensors(
        r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#,
        16,
    );
    let s2 = make_safetensors(
        r#"{"b":{"dtype":"BF16","shape":[8],"data_offsets":[0,16]}}"#,
        16,
    );
    fs::write(dir.path().join("model-00001-of-00002.safetensors"), &s1).unwrap();
    fs::write(dir.path().join("model-00002-of-00002.safetensors"), &s2).unwrap();

    let idx_path = dir.path().join("model.safetensors.index.json");
    fs::write(
        &idx_path,
        r#"{"metadata":{"total_size":32},"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#,
    )
    .unwrap();
    let rep = validate_safetensors_index(&idx_path, None).unwrap();
    assert!(rep.valid, "index issues: {:?}", rep.issues);
    assert_eq!(rep.tensor_count, 2);

    let bad_idx = dir.path().join("evil.index.json");
    fs::write(&bad_idx, r#"{"weight_map":{"a":"../outside.safetensors"}}"#).unwrap();
    assert!(matches!(
        validate_safetensors_index(&bad_idx, None),
        Err(SurgError::PathTraversal(_))
    ));
}

#[test]
fn diffs_q4_k_m_vs_q6_k_layers_and_gguf_against_safetensors() {
    let dir = tempdir().unwrap();
    let q4km = make_gguf_quant(
        "Q4_K_M",
        &[
            ("blk.0.attn_q.weight", GgmlType::Q4_K),
            ("blk.0.attn_v.weight", GgmlType::Q6_K),
            ("blk.0.ffn_down.weight", GgmlType::Q4_K),
        ],
    );
    let q6k = make_gguf_quant(
        "Q6_K",
        &[
            ("blk.0.attn_q.weight", GgmlType::Q6_K),
            ("blk.0.attn_v.weight", GgmlType::Q6_K),
            ("blk.0.ffn_down.weight", GgmlType::Q6_K),
        ],
    );
    let p_q4 = dir.path().join("left-q4km.gguf");
    let p_q6 = dir.path().join("right-q6k.gguf");
    fs::write(&p_q4, &q4km).unwrap();
    fs::write(&p_q6, &q6k).unwrap();

    let diff = diff_checkpoints(&p_q4, &p_q6).unwrap();
    assert!(!diff.identical);
    assert_eq!(diff.kv_changed.len(), 1);
    assert_eq!(diff.tensor_diffs.len(), 2);
    assert_eq!(diff.tensor_diffs[0].name, "blk.0.attn_q.weight");
    assert_eq!(diff.tensor_diffs[0].left_dtype, "Q4_K");
    assert_eq!(diff.tensor_diffs[0].right_dtype, "Q6_K");

    // Cross-format GGUF <-> Safetensors diff
    let st = make_safetensors(
        r#"{"blk.0.attn_q.weight":{"dtype":"BF16","shape":[4,256],"data_offsets":[0,2048]},"lm_head.weight":{"dtype":"BF16","shape":[8,256],"data_offsets":[2048,6144]}}"#,
        6144,
    );
    let p_st = dir.path().join("ref.safetensors");
    fs::write(&p_st, &st).unwrap();
    let cross = diff_checkpoints(&p_q4, &p_st).unwrap();
    assert_eq!(cross.tensors_added, vec!["lm_head.weight".to_owned()]);
    assert_eq!(cross.tensors_removed.len(), 2);
    let q_diff = cross
        .tensor_diffs
        .iter()
        .find(|d| d.name == "blk.0.attn_q.weight")
        .unwrap();
    assert!(q_diff.transposed_equivalent);
}

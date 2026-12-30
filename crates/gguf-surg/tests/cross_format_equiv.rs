use gguf_surg::dequant::{
    dequant_q4_0_block, dequant_q4_k_block, dequant_q6_k_block, dequant_q8_0_block,
};
use gguf_surg::{
    split_checkpoint, verify_checkpoint_equivalence, EquivMode, EquivOptions, GgmlType,
    NameMapConfig, NameMapPreset, ShapeMatch, SurgError,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::fs;
use tempfile::tempdir;

fn build_gguf(arch: &str, tensors: &[(&str, GgmlType, &[u64], Vec<u8>)]) -> Vec<u8> {
    let align = 32usize;
    let mut hdr = Vec::new();
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&2u64.to_le_bytes());

    push_str(&mut hdr, "general.architecture");
    hdr.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut hdr, arch);

    push_str(&mut hdr, "general.alignment");
    hdr.extend_from_slice(&4u32.to_le_bytes());
    hdr.extend_from_slice(&(align as u32).to_le_bytes());

    let mut rel = 0u64;
    let mut offs = Vec::new();
    for (name, qty, dims, payload) in tensors {
        push_str(&mut hdr, name);
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in *dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&(*qty as u32).to_le_bytes());
        hdr.extend_from_slice(&rel.to_le_bytes());
        offs.push(rel);
        rel = (rel + payload.len() as u64 + align as u64 - 1) & !(align as u64 - 1);
    }
    let rem = hdr.len() % align;
    if rem != 0 {
        hdr.resize(hdr.len() + (align - rem), 0);
    }
    let db = hdr.len();
    hdr.resize(db + rel as usize, 0);
    for (off, (_, _, _, payload)) in offs.into_iter().zip(tensors.iter()) {
        let s = db + off as usize;
        hdr[s..s + payload.len()].copy_from_slice(payload);
    }
    hdr
}

fn build_safetensors(tensors: &[(&str, &str, &[u64], Vec<u8>)]) -> Vec<u8> {
    let mut root = serde_json::Map::new();
    let mut off = 0u64;
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let end = off + bytes.len() as u64;
        root.insert(
            (*name).to_owned(),
            json!({ "dtype": dtype, "shape": shape, "data_offsets": [off, end] }),
        );
        payload.extend_from_slice(bytes);
        off = end;
    }
    let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(root)).unwrap();
    let mut out = (hdr_bytes.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&payload);
    out
}

#[test]
fn verifies_lossless_llama_and_qwen2_gguf_vs_single_and_sharded_safetensors_and_reversed_2d() {
    let dir = tempdir().unwrap();

    // Linear data for 2D [out=2, in=4] in Safetensors == GGUF [ne0=4, ne1=2]
    let w_f32: Vec<u8> = [1.0f32, -0.0, 2.5, -3.0, 4.0, 0.5, -1.25, 0.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    // Same values with +0.0 instead of -0.0 to test canonical zero handling
    let w_f32_pos0: Vec<u8> = [1.0f32, 0.0, 2.5, -3.0, 4.0, 0.5, -1.25, 0.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let norm_f16: Vec<u8> = [0x3C00u16, 0x4000, 0xBC00, 0x3800]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bias_bf16: Vec<u8> = [0x3F80u16, 0xBF80]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    // Qwen2 GGUF with attention bias + 2D reversed projection + F16 norm
    let gguf_path = dir.path().join("qwen2.gguf");
    fs::write(
        &gguf_path,
        build_gguf(
            "qwen2",
            &[
                ("blk.0.attn_q.weight", GgmlType::F32, &[4, 2], w_f32.clone()),
                ("blk.0.attn_q.bias", GgmlType::BF16, &[2], bias_bf16.clone()),
                (
                    "blk.0.attn_norm.weight",
                    GgmlType::F16,
                    &[4],
                    norm_f16.clone(),
                ),
            ],
        ),
    )
    .unwrap();

    // 2-shard Safetensors directory using HF Qwen2 names & reversed 2D shape [2, 4]
    let st_dir = dir.path().join("st_sharded");
    fs::create_dir_all(&st_dir).unwrap();
    let s1 = build_safetensors(&[(
        "model.layers.0.self_attn.q_proj.weight",
        "F32",
        &[2, 4],
        w_f32_pos0.clone(),
    )]);
    let s2 = build_safetensors(&[
        (
            "model.layers.0.self_attn.q_proj.bias",
            "BF16",
            &[2],
            bias_bf16.clone(),
        ),
        (
            "model.layers.0.input_layernorm.weight",
            "F16",
            &[4],
            norm_f16.clone(),
        ),
    ]);
    fs::write(st_dir.join("model-00001-of-00002.safetensors"), s1).unwrap();
    fs::write(st_dir.join("model-00002-of-00002.safetensors"), s2).unwrap();
    fs::write(
        st_dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({
            "metadata": {"total_size": 32 + 4 + 8},
            "weight_map": {
                "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.self_attn.q_proj.bias": "model-00002-of-00002.safetensors",
                "model.layers.0.input_layernorm.weight": "model-00002-of-00002.safetensors"
            }
        }))
        .unwrap(),
    )
    .unwrap();

    // Dequant mode canonicalizes -0.0 == +0.0 and matches reversed 2D shape!
    let rep = verify_checkpoint_equivalence(&gguf_path, &st_dir, &EquivOptions::default()).unwrap();
    assert!(rep.equivalent, "report: {rep:?}");
    assert_eq!(rep.effective_preset, NameMapPreset::Qwen2);
    assert_eq!(rep.matched_tensors, 3);
    let q_entry = rep
        .tensors
        .iter()
        .find(|t| t.canonical_name == "blk.0.attn_q.weight")
        .unwrap();
    assert_eq!(q_entry.shape_match, ShapeMatch::ReversedGgufOrder);
    assert_eq!(q_entry.left_dequant_sha256, q_entry.right_dequant_sha256);

    // Raw mode catches the 1-bit sign difference between -0.0 and +0.0!
    let raw_opts = EquivOptions {
        mode: EquivMode::Raw,
        ..Default::default()
    };
    let raw_rep = verify_checkpoint_equivalence(&gguf_path, &st_dir, &raw_opts).unwrap();
    assert!(!raw_rep.equivalent);

    // Multi-shard GGUF directory vs sharded Safetensors also works (A3)
    let g_shards = dir.path().join("gguf_shards");
    let man = split_checkpoint(&gguf_path, &g_shards, 240).unwrap();
    assert!(man.shards.len() >= 2);
    let sharded_rep =
        verify_checkpoint_equivalence(&g_shards, &st_dir, &EquivOptions::default()).unwrap();
    assert!(sharded_rep.equivalent);
}

#[test]
fn verifies_quantized_dequant_equivalence_tolerances_nan_fail_and_bitflip_detection() {
    let dir = tempdir().unwrap();

    // Build 1 block each of Q4_0, Q8_0, Q4_K, Q6_K and decode reference F32 arrays
    let mut q4_0 = [0x92u8; 18];
    q4_0[0..2].copy_from_slice(&[0x00, 0x38]); // d = 0.5
    let mut f_q4_0 = [0.0f32; 32];
    dequant_q4_0_block(&q4_0, &mut f_q4_0);

    let mut q8_0 = [3u8; 34];
    q8_0[0..2].copy_from_slice(&[0x00, 0x34]); // d = 0.25
    let mut f_q8_0 = [0.0f32; 32];
    dequant_q8_0_block(&q8_0, &mut f_q8_0);

    let mut q4_k = [0x25u8; 144];
    q4_k[0..2].copy_from_slice(&[0x00, 0x3C]); // d = 1.0
    q4_k[2..4].copy_from_slice(&[0x00, 0x38]); // dmin = 0.5
    q4_k[4] = 2;
    q4_k[8] = 3;
    let mut f_q4_k = [0.0f32; 256];
    dequant_q4_k_block(&q4_k, &mut f_q4_k);

    let mut q6_k = [0x31u8; 210];
    q6_k[192] = 2;
    q6_k[208..210].copy_from_slice(&[0x00, 0x38]);
    let mut f_q6_k = [0.0f32; 256];
    dequant_q6_k_block(&q6_k, &mut f_q6_k);

    let to_bytes = |s: &[f32]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };

    let g_path = dir.path().join("quant.gguf");
    fs::write(
        &g_path,
        build_gguf(
            "llama",
            &[
                ("blk.0.attn_q.weight", GgmlType::Q4_0, &[32], q4_0.to_vec()),
                ("blk.0.attn_k.weight", GgmlType::Q8_0, &[32], q8_0.to_vec()),
                ("blk.0.attn_v.weight", GgmlType::Q4_K, &[256], q4_k.to_vec()),
                (
                    "blk.0.attn_output.weight",
                    GgmlType::Q6_K,
                    &[256],
                    q6_k.to_vec(),
                ),
            ],
        ),
    )
    .unwrap();

    let st_exact = dir.path().join("exact.safetensors");
    fs::write(
        &st_exact,
        build_safetensors(&[
            (
                "model.layers.0.self_attn.q_proj.weight",
                "F32",
                &[32],
                to_bytes(&f_q4_0),
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                "F32",
                &[32],
                to_bytes(&f_q8_0),
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                "F32",
                &[256],
                to_bytes(&f_q4_k),
            ),
            (
                "model.layers.0.self_attn.o_proj.weight",
                "F32",
                &[256],
                to_bytes(&f_q6_k),
            ),
        ]),
    )
    .unwrap();

    // Exact dequant SHA-256 match across all 4 quantized types!
    let rep_exact =
        verify_checkpoint_equivalence(&g_path, &st_exact, &EquivOptions::default()).unwrap();
    assert!(rep_exact.equivalent);

    // Perturb one element by +0.05 -> fails exact, passes single max_rmse OR single max_abs_err
    let mut f_q4_0_pert = f_q4_0;
    f_q4_0_pert[0] += 0.05;
    let st_pert = dir.path().join("pert.safetensors");
    fs::write(
        &st_pert,
        build_safetensors(&[
            (
                "model.layers.0.self_attn.q_proj.weight",
                "F32",
                &[32],
                to_bytes(&f_q4_0_pert),
            ),
            (
                "model.layers.0.self_attn.k_proj.weight",
                "F32",
                &[32],
                to_bytes(&f_q8_0),
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                "F32",
                &[256],
                to_bytes(&f_q4_k),
            ),
            (
                "model.layers.0.self_attn.o_proj.weight",
                "F32",
                &[256],
                to_bytes(&f_q6_k),
            ),
        ]),
    )
    .unwrap();

    assert!(
        !verify_checkpoint_equivalence(&g_path, &st_pert, &EquivOptions::default())
            .unwrap()
            .equivalent
    );

    // Single --max-rmse threshold (rmse = 0.05 / sqrt(32) = 0.008839)
    let rmse_ok = EquivOptions {
        max_rmse: Some(0.01),
        ..Default::default()
    };
    assert!(
        verify_checkpoint_equivalence(&g_path, &st_pert, &rmse_ok)
            .unwrap()
            .equivalent
    );

    // Single --max-abs-err threshold (max_abs = 0.05)
    let abs_fail = EquivOptions {
        max_abs_err: Some(0.02),
        ..Default::default()
    };
    assert!(
        !verify_checkpoint_equivalence(&g_path, &st_pert, &abs_fail)
            .unwrap()
            .equivalent
    );
    let abs_ok = EquivOptions {
        max_abs_err: Some(0.06),
        ..Default::default()
    };
    assert!(
        verify_checkpoint_equivalence(&g_path, &st_pert, &abs_ok)
            .unwrap()
            .equivalent
    );

    // Both thresholds: fails if either fails
    let both_fail = EquivOptions {
        max_rmse: Some(0.01),
        max_abs_err: Some(0.02),
        ..Default::default()
    };
    assert!(
        !verify_checkpoint_equivalence(&g_path, &st_pert, &both_fail)
            .unwrap()
            .equivalent
    );

    // NaN unconditionally fails Dequant even when BOTH sides have identical NaNs + loose tolerances!
    let nan_bytes: Vec<u8> = [1.0f32, f32::NAN, 2.0, 3.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let g_nan = dir.path().join("nan.gguf");
    let st_nan = dir.path().join("nan.safetensors");
    fs::write(
        &g_nan,
        build_gguf(
            "llama",
            &[("output_norm.weight", GgmlType::F32, &[4], nan_bytes.clone())],
        ),
    )
    .unwrap();
    fs::write(
        &st_nan,
        build_safetensors(&[("model.norm.weight", "F32", &[4], nan_bytes)]),
    )
    .unwrap();
    let loose = EquivOptions {
        max_rmse: Some(1e9),
        max_abs_err: Some(1e9),
        ..Default::default()
    };
    let nan_rep = verify_checkpoint_equivalence(&g_nan, &st_nan, &loose).unwrap();
    assert!(!nan_rep.equivalent);
    assert!(nan_rep.tensors[0].has_non_finite);

    // Invalid negative/NaN tolerances rejected
    assert!(matches!(
        verify_checkpoint_equivalence(
            &g_path,
            &st_exact,
            &EquivOptions {
                max_rmse: Some(-0.1),
                ..Default::default()
            }
        ),
        Err(SurgError::InvalidArgument(_))
    ));
}

#[test]
fn supports_custom_name_map_and_rejects_mapping_collisions() {
    let dir = tempdir().unwrap();
    let bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let g = dir.path().join("c.gguf");
    let st = dir.path().join("c.safetensors");
    fs::write(
        &g,
        build_gguf(
            "custom",
            &[("custom.w", GgmlType::F32, &[4], bytes.clone())],
        ),
    )
    .unwrap();
    fs::write(
        &st,
        build_safetensors(&[("hf_custom_w", "F32", &[4], bytes.clone())]),
    )
    .unwrap();

    let mut exact = BTreeMap::new();
    exact.insert("hf_custom_w".to_owned(), "custom.w".to_owned());
    let opts = EquivOptions {
        name_map: NameMapConfig {
            preset: NameMapPreset::Identity,
            exact,
            layer_suffixes: BTreeMap::new(),
        },
        ..Default::default()
    };
    assert!(
        verify_checkpoint_equivalence(&g, &st, &opts)
            .unwrap()
            .equivalent
    );

    // Collision: two distinct keys mapping to the same target rejected!
    let mut bad_exact = BTreeMap::new();
    bad_exact.insert("a".to_owned(), "target".to_owned());
    bad_exact.insert("b".to_owned(), "target".to_owned());
    let bad_opts = EquivOptions {
        name_map: NameMapConfig {
            preset: NameMapPreset::Identity,
            exact: bad_exact,
            layer_suffixes: BTreeMap::new(),
        },
        ..Default::default()
    };
    assert!(matches!(
        verify_checkpoint_equivalence(&g, &st, &bad_opts),
        Err(SurgError::DuplicateKey { .. })
    ));
}

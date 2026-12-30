use gguf_surg::dequant::{
    bf16_bits_to_f32, dequant_block, dequant_q4_0_block, dequant_q4_k_block, dequant_q6_k_block,
    dequant_q8_0_block, f16_bits_to_f32,
};
use gguf_surg::{audit_checkpoint, AuditOptions, AuditStatus, GgmlType};
use serde_json::json;
use std::fs;
use tempfile::tempdir;

fn build_gguf(tensors: &[(&str, GgmlType, &[u64], Vec<u8>)]) -> Vec<u8> {
    let align = 32usize;
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&1u64.to_le_bytes()); // 1 KV

    let k = b"general.alignment";
    hdr.extend_from_slice(&(k.len() as u64).to_le_bytes());
    hdr.extend_from_slice(k);
    hdr.extend_from_slice(&4u32.to_le_bytes());
    hdr.extend_from_slice(&(align as u32).to_le_bytes());

    let mut rel_off = 0u64;
    let mut offsets = Vec::with_capacity(tensors.len());
    for (name, qty, dims, payload) in tensors {
        hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(name.as_bytes());
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in *dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&(*qty as u32).to_le_bytes());
        hdr.extend_from_slice(&rel_off.to_le_bytes());
        offsets.push(rel_off);
        rel_off = (rel_off + payload.len() as u64 + (align as u64 - 1)) & !(align as u64 - 1);
    }

    let rem = hdr.len() % align;
    if rem != 0 {
        hdr.resize(hdr.len() + (align - rem), 0);
    }
    let data_base = hdr.len();
    hdr.resize(data_base + rel_off as usize, 0);
    for (off, (_, _, _, payload)) in offsets.into_iter().zip(tensors.iter()) {
        let start = data_base + off as usize;
        hdr[start..start + payload.len()].copy_from_slice(payload);
    }
    hdr
}

fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
    (a - b).abs() <= eps
}

#[test]
fn golden_vectors_match_all_seven_supported_dtypes_within_1e_5() {
    // 1. F16 literal edge table
    assert_eq!(f16_bits_to_f32(0x0000).to_bits(), 0x0000_0000);
    assert_eq!(f16_bits_to_f32(0x8000).to_bits(), 0x8000_0000);
    assert!(approx_eq(f16_bits_to_f32(0x0001), 5.960_464_5e-8, 1e-12));
    assert!(approx_eq(f16_bits_to_f32(0x03FF), 6.097_555e-5, 1e-9));
    assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
    assert_eq!(f16_bits_to_f32(0x7BFF), 65_504.0);
    assert!(f16_bits_to_f32(0x7C00).is_infinite() && f16_bits_to_f32(0x7C00).is_sign_positive());
    assert!(f16_bits_to_f32(0xFC00).is_infinite() && f16_bits_to_f32(0xFC00).is_sign_negative());
    assert!(f16_bits_to_f32(0x7E00).is_nan());

    // 2. BF16 literal edge table
    assert_eq!(bf16_bits_to_f32(0x3F00), 0.5);
    assert_eq!(bf16_bits_to_f32(0x3F80), 1.0);
    assert_eq!(bf16_bits_to_f32(0xC000), -2.0);
    assert!(bf16_bits_to_f32(0x7F80).is_infinite());
    assert!(bf16_bits_to_f32(0x7FC0).is_nan());

    // 3. F32 literal single-element decode
    let mut f32_out = [0.0f32; 1];
    dequant_block(GgmlType::F32, &(-2.5f32).to_le_bytes(), &mut f32_out).unwrap();
    assert_eq!(f32_out[0], -2.5);

    // 4. Q4_0 literal 18-byte block: d = 0.5 (0x3800), qs[0] = 0x90 (low=0 -> -4.0, high=9 -> +0.5),
    // qs[1] = 0xF8 (low=8 -> 0.0, high=15 -> 3.5), rest 0x88 (0.0)
    let mut q4_0 = [0x88u8; 18];
    q4_0[0] = 0x00;
    q4_0[1] = 0x38;
    q4_0[2] = 0x90;
    q4_0[3] = 0xF8;
    let mut out32 = [0.0f32; 32];
    let h = dequant_q4_0_block(&q4_0, &mut out32);
    assert!(!h.zero_scale && !h.non_finite_scale);
    assert!(approx_eq(out32[0], -4.0, 1e-5));
    assert!(approx_eq(out32[16], 0.5, 1e-5));
    assert!(approx_eq(out32[1], 0.0, 1e-5));
    assert!(approx_eq(out32[17], 3.5, 1e-5));

    // 5. Q8_0 literal 34-byte block: d = 0.25 (0x3400), qs = [-128, -4, 0, 8, 127, 0..]
    let mut q8_0 = [0u8; 34];
    q8_0[0] = 0x00;
    q8_0[1] = 0x34;
    q8_0[2] = (-128i8) as u8;
    q8_0[3] = (-4i8) as u8;
    q8_0[4] = 0;
    q8_0[5] = 8;
    q8_0[6] = 127;
    let h = dequant_q8_0_block(&q8_0, &mut out32);
    assert!(!h.zero_scale && !h.non_finite_scale);
    assert!(approx_eq(out32[0], -32.0, 1e-5));
    assert!(approx_eq(out32[1], -1.0, 1e-5));
    assert!(approx_eq(out32[2], 0.0, 1e-5));
    assert!(approx_eq(out32[3], 2.0, 1e-5));
    assert!(approx_eq(out32[4], 31.75, 1e-5));

    // 6. Q4_K literal 144-byte discriminating vector (B6):
    // d = 1.0 (0x3C00), dmin = 0.5 (0x3800)
    // j=0: sc=2, m=3 -> d1=2.0, m1=1.5 -> q in {0, 1, 5, 15} gives [-1.5, 0.5, 8.5, 28.5]
    // j=4 (uses scales[8] & high bits of scales[0], scales[4]):
    //   set scales[0] = 2 | (1 << 6) = 0x42 -> j=0 sc=2, j=4 sc_hi=1
    //   set scales[4] = 3 | (2 << 6) = 0x83 -> j=0 m=3, j=4 m_hi=2
    //   set scales[8] = 0x54 (low=4, high=5) -> j=4 sc = 4 | (1<<4) = 20, m = 5 | (2<<4) = 37
    //   so for chunk=2 (j=4), d1=20.0, m1=18.5: q=3 -> 20*3 - 18.5 = 41.5
    let mut q4_k = [0u8; 144];
    q4_k[0] = 0x00;
    q4_k[1] = 0x3C; // d = 1.0
    q4_k[2] = 0x00;
    q4_k[3] = 0x38; // dmin = 0.5
    q4_k[4] = 0x42; // scales[0]
    q4_k[8] = 0x83; // scales[4]
    q4_k[12] = 0x54; // scales[8]
    q4_k[16] = 0x00; // chunk 0, l=0: low=0
    q4_k[17] = 0x01; // chunk 0, l=1: low=1
    q4_k[18] = 0x05; // chunk 0, l=2: low=5
    q4_k[19] = 0x0F; // chunk 0, l=3: low=15
    q4_k[16 + 64] = 0x03; // chunk 2, l=0: low=3
    let mut out256 = [0.0f32; 256];
    let h = dequant_q4_k_block(&q4_k, &mut out256);
    assert!(!h.zero_scale && !h.non_finite_scale);
    assert!(approx_eq(out256[0], -1.5, 1e-5));
    assert!(approx_eq(out256[1], 0.5, 1e-5));
    assert!(approx_eq(out256[2], 8.5, 1e-5));
    assert!(approx_eq(out256[3], 28.5, 1e-5));
    assert!(approx_eq(out256[128], 41.5, 1e-5));

    // 7. Q6_K literal 210-byte vector exercising all 4 groups, both halves, l=0,15,16,31, +/- scales
    let mut q6_k = [0u8; 210];
    // d = 0.5 (0x3800) at bytes [208..210]
    q6_k[208] = 0x00;
    q6_k[209] = 0x38;
    // half 0 scales (bytes 192..200): [2, -3, 4, -5, 6, -7, 8, -9]
    let sc0: [i8; 8] = [2, -3, 4, -5, 6, -7, 8, -9];
    for (i, s) in sc0.iter().enumerate() {
        q6_k[192 + i] = *s as u8;
    }
    // half 1 scales (bytes 200..208): [-2, 3, -4, 5, -6, 7, -8, 9]
    let sc1: [i8; 8] = [-2, 3, -4, 5, -6, 7, -8, 9];
    for (i, s) in sc1.iter().enumerate() {
        q6_k[200 + i] = *s as u8;
    }
    // half 0, l=0 (is=0):
    // ql[0] = 0xA5 (g0_lo=5, g2_lo=10), ql[32] = 0x3C (g1_lo=12, g3_lo=3)
    // qh[0] = 0b11_10_01_00 = 0xE4 (g0_hi=0, g1_hi=1, g2_hi=2, g3_hi=3)
    // q1 = (5 | 0) - 32 = -27 -> 0.5 * 2 * (-27) = -27.0
    // q2 = (12 | 16) - 32 = -4 -> 0.5 * 4 * (-4) = -8.0
    // q3 = (10 | 32) - 32 = +10 -> 0.5 * 6 * 10 = +30.0
    // q4 = (3 | 48) - 32 = +19 -> 0.5 * 8 * 19 = +76.0
    q6_k[0] = 0xA5;
    q6_k[32] = 0x3C;
    q6_k[128] = 0xE4;
    // half 0, l=16 (is=1):
    // ql[16] = 0x12 (g0_lo=2, g2_lo=1), ql[48] = 0x43 (g1_lo=3, g3_lo=4)
    // qh[16] = 0b00_11_10_01 = 0x39 (g0_hi=1, g1_hi=2, g2_hi=3, g3_hi=0)
    // q1 = (2|16)-32 = -14 -> 0.5 * (-3) * (-14) = +21.0
    // q2 = (3|32)-32 = +3 -> 0.5 * (-5) * 3 = -7.5
    // q3 = (1|48)-32 = +17 -> 0.5 * (-7) * 17 = -59.5
    // q4 = (4|0)-32 = -28 -> 0.5 * (-9) * (-28) = +126.0
    q6_k[16] = 0x12;
    q6_k[48] = 0x43;
    q6_k[128 + 16] = 0x39;
    // half 1, l=31 (is=1, y_base=128):
    // ql_h[31] = ql[64+31] = 0xF0 (g0_lo=0, g2_lo=15), ql_h[63] = ql[127] = 0x0F (g1_lo=15, g3_lo=0)
    // qh_h[31] = qh[32+31] = 0b10_01_00_11 = 0x93 (g0_hi=3, g1_hi=0, g2_hi=1, g3_hi=2)
    // q1 = (0|48)-32 = +16 -> 0.5 * 3 * 16 = +24.0
    // q2 = (15|0)-32 = -17 -> 0.5 * 5 * (-17) = -42.5
    // q3 = (15|16)-32 = -1 -> 0.5 * 7 * (-1) = -3.5
    // q4 = (0|32)-32 = 0 -> 0.5 * 9 * 0 = 0.0
    q6_k[64 + 31] = 0xF0;
    q6_k[127] = 0x0F;
    q6_k[128 + 32 + 31] = 0x93;

    let h = dequant_q6_k_block(&q6_k, &mut out256);
    assert!(!h.zero_scale && !h.non_finite_scale);
    assert!(approx_eq(out256[0], -27.0, 1e-5));
    assert!(approx_eq(out256[32], -8.0, 1e-5));
    assert!(approx_eq(out256[64], 30.0, 1e-5));
    assert!(approx_eq(out256[96], 76.0, 1e-5));
    assert!(approx_eq(out256[16], 21.0, 1e-5));
    assert!(approx_eq(out256[48], -7.5, 1e-5));
    assert!(approx_eq(out256[80], -59.5, 1e-5));
    assert!(approx_eq(out256[112], 126.0, 1e-5));
    assert!(approx_eq(out256[128 + 31], 24.0, 1e-5));
    assert!(approx_eq(out256[128 + 63], -42.5, 1e-5));
    assert!(approx_eq(out256[128 + 95], -3.5, 1e-5));
    assert!(approx_eq(out256[128 + 127], 0.0, 1e-5));
}

#[test]
fn audits_healthy_mixed_gguf_and_passes_through_unsupported_dtype() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("healthy.gguf");
    let f32_bytes: Vec<u8> = [1.0f32, -1.0, 2.0, -2.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let f16_bytes: Vec<u8> = [0x3C00u16, 0xBC00, 0x4000, 0xC000]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bf16_bytes: Vec<u8> = [0x3F80u16, 0xBF80, 0x4000, 0xC000]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut q4_0 = vec![0x88u8; 18];
    q4_0[0] = 0x00;
    q4_0[1] = 0x3C; // d = 1.0
    let mut q8_0 = vec![1u8; 34];
    q8_0[0] = 0x00;
    q8_0[1] = 0x3C;
    let mut q4_k = vec![0u8; 144];
    q4_k[0] = 0x00;
    q4_k[1] = 0x3C; // d = 1.0, dmin = 0.0 (NOT zero-scale)
    let mut q6_k = vec![0u8; 210];
    q6_k[208] = 0x00;
    q6_k[209] = 0x3C;
    let q5_0 = vec![0u8; 22]; // unsupported dtype pass-through

    let raw = build_gguf(&[
        ("w_f32", GgmlType::F32, &[4], f32_bytes),
        ("w_f16", GgmlType::F16, &[4], f16_bytes),
        ("w_bf16", GgmlType::BF16, &[4], bf16_bytes),
        ("w_q4_0", GgmlType::Q4_0, &[32], q4_0),
        ("w_q8_0", GgmlType::Q8_0, &[32], q8_0),
        ("w_q4_k", GgmlType::Q4_K, &[256], q4_k),
        ("w_q6_k", GgmlType::Q6_K, &[256], q6_k),
        ("w_q5_0", GgmlType::Q5_0, &[32], q5_0),
    ]);
    fs::write(&path, raw).unwrap();

    let rep = audit_checkpoint(&path, &AuditOptions::default()).unwrap();
    assert!(rep.healthy);
    assert_eq!(rep.audited_tensors, 7);
    assert_eq!(rep.unsupported_tensors, 1);
    assert_eq!(rep.anomalous_tensors, 0);
    assert_eq!(rep.total_zero_scale_blocks, 0);
    let q5 = rep.tensors.iter().find(|t| t.name == "w_q5_0").unwrap();
    assert_eq!(q5.status, AuditStatus::UnsupportedDtype);

    // Exact tensor filter in Commit 1
    let opts = AuditOptions {
        tensor_globs: vec!["w_q4_k".to_owned()],
        ..Default::default()
    };
    let filtered = audit_checkpoint(&path, &opts).unwrap();
    assert_eq!(filtered.tensors.len(), 1);
    assert_eq!(filtered.tensors[0].name, "w_q4_k");
}

#[test]
fn detects_nan_inf_non_finite_scale_zero_scale_policy_and_six_sigma_outliers() {
    let dir = tempdir().unwrap();

    // 1. Hard failures: NaN, Inf, non-finite scale block
    let bad_path = dir.path().join("bad.gguf");
    let f32_nan: Vec<u8> = [1.0f32, f32::NAN, f32::INFINITY, -2.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut q4k_bad_dmin = vec![0u8; 144];
    q4k_bad_dmin[0] = 0x00;
    q4k_bad_dmin[1] = 0x3C; // d = 1.0
    q4k_bad_dmin[2] = 0x00;
    q4k_bad_dmin[3] = 0x7E; // dmin = NaN
    fs::write(
        &bad_path,
        build_gguf(&[
            ("bad_f32", GgmlType::F32, &[4], f32_nan),
            ("bad_q4k", GgmlType::Q4_K, &[256], q4k_bad_dmin),
        ]),
    )
    .unwrap();

    let rep = audit_checkpoint(&bad_path, &AuditOptions::default()).unwrap();
    assert!(!rep.healthy);
    assert_eq!(rep.anomalous_tensors, 2);
    assert!(rep.total_nan_count >= 1);
    assert_eq!(rep.total_inf_count, 1);
    assert_eq!(rep.total_non_finite_scale_blocks, 1);
    let json_text = serde_json::to_string(&rep).unwrap();
    let _: serde_json::Value = serde_json::from_str(&json_text).unwrap();

    // 2. Zero-scale informational by default, hard failure when threshold exceeded
    let zs_path = dir.path().join("zero_scale.gguf");
    let mut two_q4_0 = vec![0x88u8; 36];
    two_q4_0[0] = 0x00;
    two_q4_0[1] = 0x3C; // block 0: d = 1.0
    two_q4_0[18] = 0x00;
    two_q4_0[19] = 0x00; // block 1: d = 0.0 (zero scale)
    fs::write(
        &zs_path,
        build_gguf(&[("embed", GgmlType::Q4_0, &[64], two_q4_0)]),
    )
    .unwrap();

    let rep_default = audit_checkpoint(&zs_path, &AuditOptions::default()).unwrap();
    assert!(
        rep_default.healthy,
        "ZERO_SCALE_BLOCK must be info by default"
    );
    assert_eq!(rep_default.total_zero_scale_blocks, 1);
    assert!(rep_default.tensors[0]
        .anomalies
        .iter()
        .any(|a| a.code == "ZERO_SCALE_BLOCK" && a.severity == "info"));

    let strict_zs = AuditOptions {
        max_zero_scale_ratio: Some(0.0),
        ..Default::default()
    };
    let rep_strict = audit_checkpoint(&zs_path, &strict_zs).unwrap();
    assert!(!rep_strict.healthy);
    assert!(rep_strict.tensors[0]
        .anomalies
        .iter()
        .any(|a| a.code == "ZERO_SCALE_BLOCK" && a.severity == "error"));

    // 3. Exact > 6 sigma outlier detection
    let out_path = dir.path().join("outliers.gguf");
    let mut vals = vec![1.0f32; 100];
    vals[42] = 50.0; // rms = sqrt((99 + 2500)/100) = 5.098, 6*rms = 30.588 -> exactly 1 outlier
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(
        &out_path,
        build_gguf(&[("spike", GgmlType::F32, &[100], bytes)]),
    )
    .unwrap();

    let rep_out = audit_checkpoint(&out_path, &AuditOptions::default()).unwrap();
    assert!(rep_out.healthy);
    assert_eq!(rep_out.tensors[0].outlier_count, 1);
    assert!((rep_out.tensors[0].outlier_ratio.unwrap() - 0.01).abs() < 1e-9);

    let strict_out = AuditOptions {
        max_outlier_ratio: Some(0.005),
        ..Default::default()
    };
    let rep_out_fail = audit_checkpoint(&out_path, &strict_out).unwrap();
    assert!(!rep_out_fail.healthy);
    assert!(rep_out_fail.tensors[0]
        .anomalies
        .iter()
        .any(|a| a.code == "HIGH_OUTLIER_RATIO"));
}

#[test]
fn audits_single_and_sharded_safetensors_checkpoints() {
    let dir = tempdir().unwrap();

    // Single safetensors with F32 + BF16 + I32 (unsupported)
    let st_path = dir.path().join("model.safetensors");
    let f32_raw: Vec<u8> = [1.0f32, -2.0, 3.0, -4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bf16_raw: Vec<u8> = [0x3F80u16, 0x7FC0] // 1.0, NaN
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let i32_raw = [0u8; 8];
    let hdr = json!({
        "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
        "b": {"dtype": "BF16", "shape": [2], "data_offsets": [16, 20]},
        "c": {"dtype": "I32", "shape": [2], "data_offsets": [20, 28]}
    });
    let hdr_bytes = serde_json::to_vec(&hdr).unwrap();
    let mut file_bytes = (hdr_bytes.len() as u64).to_le_bytes().to_vec();
    file_bytes.extend_from_slice(&hdr_bytes);
    file_bytes.extend_from_slice(&f32_raw);
    file_bytes.extend_from_slice(&bf16_raw);
    file_bytes.extend_from_slice(&i32_raw);
    fs::write(&st_path, file_bytes).unwrap();

    let rep = audit_checkpoint(&st_path, &AuditOptions::default()).unwrap();
    assert!(!rep.healthy);
    assert_eq!(rep.audited_tensors, 2);
    assert_eq!(rep.unsupported_tensors, 1);
    assert_eq!(rep.total_nan_count, 1);

    // Sharded safetensors directory
    let sdir = dir.path().join("sharded_st");
    fs::create_dir_all(&sdir).unwrap();
    let make_shard = |name: &str, vals: &[f32]| {
        let h = json!({ name: {"dtype": "F32", "shape": [vals.len()], "data_offsets": [0, vals.len() * 4]} });
        let hb = serde_json::to_vec(&h).unwrap();
        let mut out = (hb.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&hb);
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };
    fs::write(
        sdir.join("model-00001-of-00002.safetensors"),
        make_shard("t0", &[1.0, 2.0, 3.0, 4.0]),
    )
    .unwrap();
    fs::write(
        sdir.join("model-00002-of-00002.safetensors"),
        make_shard("t1", &[-1.0, -2.0, -3.0, -4.0]),
    )
    .unwrap();
    fs::write(
        sdir.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({
            "metadata": {"total_size": 32},
            "weight_map": {
                "t0": "model-00001-of-00002.safetensors",
                "t1": "model-00002-of-00002.safetensors"
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let srep = audit_checkpoint(&sdir, &AuditOptions::default()).unwrap();
    assert!(srep.healthy);
    assert_eq!(srep.audited_tensors, 2);
}

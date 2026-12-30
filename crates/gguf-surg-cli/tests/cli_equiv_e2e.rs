use gguf_surg::GgmlType;
use serde_json::json;
use std::fs;
use std::process::Command;
use tempfile::tempdir;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_gguf-surg")
}

fn make_gguf_f32(vals: &[f32]) -> Vec<u8> {
    let mut b = Vec::new();
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    push_str(&mut b, "general.architecture");
    b.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut b, "llama");

    push_str(&mut b, "output_norm.weight");
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    b.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    let rem = b.len() % 32;
    if rem != 0 {
        b.resize(b.len() + (32 - rem), 0);
    }
    for v in vals {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

fn make_st_f32(vals: &[f32]) -> Vec<u8> {
    let hdr = json!({
        "model.norm.weight": { "dtype": "F32", "shape": [vals.len()], "data_offsets": [0, vals.len() * 4] }
    });
    let hb = serde_json::to_vec(&hdr).unwrap();
    let mut out = (hb.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&hb);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn cli_equiv_exit_codes_match_mismatch_and_invalid_tolerance() {
    let dir = tempdir().unwrap();
    let g = dir.path().join("a.gguf");
    let st_ok = dir.path().join("ok.safetensors");
    let st_flip = dir.path().join("flip.safetensors");
    fs::write(&g, make_gguf_f32(&[1.0, 2.0, 3.0, 4.0])).unwrap();
    fs::write(&st_ok, make_st_f32(&[1.0, 2.0, 3.0, 4.0])).unwrap();
    // 1-bit flip in LSB of 4.0f32
    let flipped = f32::from_bits(4.0f32.to_bits() ^ 1);
    fs::write(&st_flip, make_st_f32(&[1.0, 2.0, 3.0, flipped])).unwrap();

    // Exit 0 on equivalent
    let ok = Command::new(bin())
        .args([
            "equiv",
            g.to_str().unwrap(),
            st_ok.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(ok.status.code(), Some(0));
    let v0: serde_json::Value = serde_json::from_slice(&ok.stdout).unwrap();
    assert_eq!(v0["equivalent"], true);

    // Exit 1 on 1-bit flip mismatch
    let bad = Command::new(bin())
        .args([
            "equiv",
            g.to_str().unwrap(),
            st_flip.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(1));
    let v1: serde_json::Value = serde_json::from_slice(&bad.stdout).unwrap();
    assert_eq!(v1["equivalent"], false);

    // Exit 2 on invalid negative tolerance
    let err = Command::new(bin())
        .args([
            "equiv",
            g.to_str().unwrap(),
            st_ok.to_str().unwrap(),
            "--max-rmse",
            "-1.0",
        ])
        .output()
        .unwrap();
    assert_eq!(err.status.code(), Some(2));
}

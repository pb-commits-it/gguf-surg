use gguf_surg::GgmlType;
use std::fs;
use std::process::Command;
use tempfile::tempdir;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_gguf-surg")
}

fn make_f32_gguf(vals: &[f32]) -> Vec<u8> {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&1u64.to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes());
    let name = b"blk.0.attn_norm.weight";
    hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
    hdr.extend_from_slice(name);
    hdr.extend_from_slice(&1u32.to_le_bytes());
    hdr.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
    hdr.extend_from_slice(&0u64.to_le_bytes());
    let rem = hdr.len() % 32;
    if rem != 0 {
        hdr.resize(hdr.len() + (32 - rem), 0);
    }
    for v in vals {
        hdr.extend_from_slice(&v.to_le_bytes());
    }
    hdr
}

#[test]
fn cli_audit_exit_codes_json_and_thresholds() {
    let dir = tempdir().unwrap();
    let healthy = dir.path().join("healthy.gguf");
    let nan_file = dir.path().join("nan.gguf");
    let corrupt = dir.path().join("corrupt.gguf");

    let mut spike_vals = vec![1.0f32; 64];
    spike_vals[0] = 40.0;
    fs::write(&healthy, make_f32_gguf(&spike_vals)).unwrap();
    fs::write(&nan_file, make_f32_gguf(&[1.0, f32::NAN, 2.0, 3.0])).unwrap();
    fs::write(&corrupt, b"NOT_GGUF_DATA").unwrap();

    // Exit 0 on healthy checkpoint with --json
    let out0 = Command::new(bin())
        .args(["audit", healthy.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(out0.status.code(), Some(0));
    let v0: serde_json::Value = serde_json::from_slice(&out0.stdout).unwrap();
    assert_eq!(v0["healthy"], true);
    assert_eq!(v0["total_outlier_count"], 1);

    // Exit 1 when --max-outlier-ratio is exceeded
    let out_thresh = Command::new(bin())
        .args([
            "audit",
            healthy.to_str().unwrap(),
            "--max-outlier-ratio",
            "0.001",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out_thresh.status.code(), Some(1));
    let vt: serde_json::Value = serde_json::from_slice(&out_thresh.stdout).unwrap();
    assert_eq!(vt["healthy"], false);

    // Exit 1 on NaN hard anomaly
    let out1 = Command::new(bin())
        .args(["audit", nan_file.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(out1.status.code(), Some(1));
    let v1: serde_json::Value = serde_json::from_slice(&out1.stdout).unwrap();
    assert_eq!(v1["healthy"], false);
    assert_eq!(v1["total_nan_count"], 1);

    // Exit 2 on corrupt or missing file
    let out2 = Command::new(bin())
        .args(["audit", corrupt.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(out2.status.code(), Some(2));
}

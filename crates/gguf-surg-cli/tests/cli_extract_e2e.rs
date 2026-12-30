use gguf_surg::GgmlType;
use std::fs;
use std::process::Command;
use tempfile::tempdir;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_gguf-surg")
}

fn make_2layer_gguf() -> Vec<u8> {
    let mut b = Vec::new();
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&4u64.to_le_bytes()); // 4 tensors
    b.extend_from_slice(&3u64.to_le_bytes()); // 3 KVs

    push_str(&mut b, "general.architecture");
    b.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut b, "llama");

    push_str(&mut b, "general.alignment");
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&64u32.to_le_bytes());

    push_str(&mut b, "llama.block_count");
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&2u32.to_le_bytes());

    for (i, name) in [
        "token_embd.weight",
        "blk.0.attn_q.weight",
        "blk.1.attn_q.weight",
        "output_norm.weight",
    ]
    .iter()
    .enumerate()
    {
        push_str(&mut b, name);
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&16u64.to_le_bytes());
        b.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
        b.extend_from_slice(&((i * 64) as u64).to_le_bytes());
    }
    let rem = b.len() % 64;
    if rem != 0 {
        b.resize(b.len() + (64 - rem), 0);
    }
    for i in 0..64 {
        b.extend_from_slice(&(i as f32).to_le_bytes());
    }
    b
}

#[test]
fn cli_extract_validate_and_inspect_e2e() {
    let dir = tempdir().unwrap();
    let src = dir.path().join("src.gguf");
    let dst = dir.path().join("subset.gguf");
    fs::write(&src, make_2layer_gguf()).unwrap();

    let ex = Command::new(bin())
        .args([
            "extract",
            src.to_str().unwrap(),
            "-o",
            dst.to_str().unwrap(),
            "--layers",
            "1",
            "--reindex-layers",
            "--alignment",
            "128",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        ex.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&ex.stderr)
    );
    let v: serde_json::Value = serde_json::from_slice(&ex.stdout).unwrap();
    assert_eq!(v["extracted_tensor_count"], 3);
    assert_eq!(v["alignment"], 128);
    assert_eq!(v["updated_block_count"], 1);

    let val = Command::new(bin())
        .args(["validate", dst.to_str().unwrap(), "--strict-align", "128"])
        .status()
        .unwrap();
    assert_eq!(val.code(), Some(0));

    let ins = Command::new(bin())
        .args(["inspect", dst.to_str().unwrap(), "--tensors", "--json"])
        .output()
        .unwrap();
    assert_eq!(ins.status.code(), Some(0));
    let iv: serde_json::Value = serde_json::from_slice(&ins.stdout).unwrap();
    assert!(iv["tensors"].get("blk.0.attn_q.weight").is_some());
    assert!(iv["tensors"].get("blk.1.attn_q.weight").is_none());
}

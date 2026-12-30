use gguf_surg::GgmlType;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn make_gguf_fixture(align: u32, rel_offset: u64, tpl: &str) -> Vec<u8> {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&2u64.to_le_bytes());
    hdr.extend_from_slice(&3u64.to_le_bytes());

    let k1 = b"general.alignment";
    hdr.extend_from_slice(&(k1.len() as u64).to_le_bytes());
    hdr.extend_from_slice(k1);
    hdr.extend_from_slice(&4u32.to_le_bytes());
    hdr.extend_from_slice(&align.to_le_bytes());

    let k2 = b"tokenizer.chat_template";
    hdr.extend_from_slice(&(k2.len() as u64).to_le_bytes());
    hdr.extend_from_slice(k2);
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&(tpl.len() as u64).to_le_bytes());
    hdr.extend_from_slice(tpl.as_bytes());

    let k3 = b"general.license.link";
    let v3 = b"https://example.org/lic";
    hdr.extend_from_slice(&(k3.len() as u64).to_le_bytes());
    hdr.extend_from_slice(k3);
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&(v3.len() as u64).to_le_bytes());
    hdr.extend_from_slice(v3);

    for (idx, name) in ["blk.0.attn_q.weight", "blk.0.attn_k.weight"]
        .iter()
        .enumerate()
    {
        let off = if idx == 0 {
            rel_offset
        } else {
            rel_offset + 576
        };
        hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(name.as_bytes());
        hdr.extend_from_slice(&2u32.to_le_bytes());
        hdr.extend_from_slice(&256u64.to_le_bytes());
        hdr.extend_from_slice(&4u64.to_le_bytes());
        hdr.extend_from_slice(&(GgmlType::Q4_K as u32).to_le_bytes());
        hdr.extend_from_slice(&off.to_le_bytes());
    }
    let rem = hdr.len() % (align as usize);
    if rem != 0 {
        hdr.resize(hdr.len() + ((align as usize) - rem), 0);
    }
    hdr.resize(hdr.len() + (rel_offset as usize) + 1152, 0x3C);
    hdr
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_gguf-surg")
}

#[test]
fn cli_inspect_validate_diff_patch_split_and_merge_human_and_json() {
    let dir: PathBuf =
        std::env::temp_dir().join(format!("gguf-surg-cli-e2e-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let good = dir.join("good.gguf");
    let bad = dir.join("unaligned.gguf");
    let tpl_file = dir.join("tpl.jinja");
    fs::write(&good, make_gguf_fixture(64, 0, "old-tpl")).unwrap();
    fs::write(&bad, make_gguf_fixture(64, 16, "old-tpl")).unwrap();
    fs::write(&tpl_file, "<|user|>{{ prompt }}<|assistant|>").unwrap();

    // inspect --json --tensors
    let ins = Command::new(bin())
        .args(["inspect", good.to_str().unwrap(), "--json", "--tensors"])
        .output()
        .unwrap();
    assert_eq!(
        ins.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&ins.stderr)
    );
    let ins_str = String::from_utf8(ins.stdout).unwrap();
    assert!(ins_str.contains("blk.0.attn_q.weight"));

    // validate exit 0 (valid), 1 (invariant failure), 2 (missing/corrupt)
    let v_ok = Command::new(bin())
        .args(["validate", good.to_str().unwrap(), "--strict-align", "64"])
        .status()
        .unwrap();
    assert_eq!(v_ok.code(), Some(0));

    let v_fail = Command::new(bin())
        .args(["validate", bad.to_str().unwrap()])
        .status()
        .unwrap();
    assert_eq!(v_fail.code(), Some(1));

    let v_err = Command::new(bin())
        .args(["validate", dir.join("nonexistent.gguf").to_str().unwrap()])
        .status()
        .unwrap();
    assert_eq!(v_err.code(), Some(2));

    // patch with @file template + --del
    let patched = dir.join("patched.gguf");
    let tpl_arg = format!("tokenizer.chat_template=@{}", tpl_file.display());
    let p_out = Command::new(bin())
        .args([
            "patch",
            good.to_str().unwrap(),
            "-o",
            patched.to_str().unwrap(),
            "--set",
            &tpl_arg,
            "--del",
            "general.license.link",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        p_out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&p_out.stderr)
    );

    // diff --json
    let d_out = Command::new(bin())
        .args([
            "diff",
            good.to_str().unwrap(),
            patched.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(d_out.status.code(), Some(0));
    let d_str = String::from_utf8(d_out.stdout).unwrap();
    assert!(d_str.contains("tokenizer.chat_template"));

    // split --max-shard-size 900B -> 2 shards, then merge
    let shard_dir = dir.join("shards");
    let s_out = Command::new(bin())
        .args([
            "split",
            patched.to_str().unwrap(),
            "--max-shard-size",
            "900B",
            "-o",
            shard_dir.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert_eq!(s_out.code(), Some(0));

    let merged = dir.join("merged.gguf");
    let m_out = Command::new(bin())
        .args([
            "merge",
            shard_dir.to_str().unwrap(),
            "-o",
            merged.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert_eq!(m_out.code(), Some(0));

    let v_merged = Command::new(bin())
        .args(["validate", merged.to_str().unwrap(), "--strict-align", "64"])
        .status()
        .unwrap();
    assert_eq!(v_merged.code(), Some(0));

    let _ = fs::remove_dir_all(&dir);
}

use gguf_surg::{inspect_checkpoint, tensor_sha256_map, validate_checkpoint_path, GgmlType};
use std::fs;
use std::process::Command;
use tempfile::tempdir;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_gguf-surg")
}

fn make_gguf() -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&2u64.to_le_bytes());

    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    push_str(&mut b, "general.alignment");
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&64u32.to_le_bytes());

    push_str(&mut b, "llama.rope.freq_base");
    b.extend_from_slice(&6u32.to_le_bytes());
    b.extend_from_slice(&10000.0f32.to_le_bytes());

    push_str(&mut b, "blk.0.w");
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&16u64.to_le_bytes());
    b.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());

    let rem = b.len() % 64;
    if rem != 0 {
        b.resize(b.len() + (64 - rem), 0);
    }
    b.extend((0..64u8).map(|i| i.wrapping_mul(7)));
    b
}

#[test]
fn cli_patch_plan_writes_zero_files_and_patch_file_applies_cleanly() {
    let dir = tempdir().unwrap();
    let src = dir.path().join("src.gguf");
    fs::write(&src, make_gguf()).unwrap();
    let orig_sha = tensor_sha256_map(&src).unwrap();

    fs::write(dir.path().join("tpl.jinja"), "{# hi #}{{ prompt }}").unwrap();
    let recipe = dir.path().join("edit.surg");
    fs::write(
        &recipe,
        "expect llama.rope.freq_base : f32\n\
         set llama.rope.freq_base : f32 = 500000.0\n\
         set tokenizer.chat_template : str = @tpl.jinja\n",
    )
    .unwrap();

    // 1. --plan without -o writes 0 files and reports would_patch_in_place = false
    let p0 = Command::new(bin())
        .args([
            "patch",
            src.to_str().unwrap(),
            "--patch-file",
            recipe.to_str().unwrap(),
            "--plan",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        p0.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&p0.stderr)
    );
    let v0: serde_json::Value = serde_json::from_slice(&p0.stdout).unwrap();
    assert_eq!(v0["would_patch_in_place"], false);
    assert_eq!(v0["kv_count_after"], 3);

    // 2. --plan with -o also writes 0 files
    let out = dir.path().join("patched.gguf");
    let p1 = Command::new(bin())
        .args([
            "patch",
            src.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "--patch-file",
            recipe.to_str().unwrap(),
            "--plan",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(p1.status.code(), Some(0));
    assert!(!out.exists(), "--plan with -o must not write output file");

    // 3. Live apply with --patch-file
    let live = Command::new(bin())
        .args([
            "patch",
            src.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
            "--patch-file",
            recipe.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        live.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&live.stderr)
    );
    assert!(validate_checkpoint_path(&out, Some(64)).unwrap().valid);
    assert_eq!(tensor_sha256_map(&out).unwrap(), orig_sha);
    let info = inspect_checkpoint(&out).unwrap();
    assert_eq!(
        info.metadata
            .get("tokenizer.chat_template")
            .map(String::as_str),
        Some("{# hi #}{{ prompt }}")
    );
}

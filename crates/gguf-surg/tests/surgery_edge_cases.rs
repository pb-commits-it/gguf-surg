use gguf_surg::{
    diff_checkpoints, inspect_checkpoint, merge_checkpoint, patch_gguf_metadata,
    patch_safetensors_metadata, reshard_checkpoint, split_checkpoint, tensor_sha256_map,
    validate_checkpoint_path, validate_safetensors_index, GgmlType, KvEdit, SafetensorsView,
    SurgError,
};
use std::fs;
use tempfile::tempdir;

fn make_gguf_3t(alignment: u32, tpl: &str) -> Vec<u8> {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&3u64.to_le_bytes());
    hdr.extend_from_slice(&2u64.to_le_bytes());

    for (k, is_u32) in [
        ("general.alignment", true),
        ("tokenizer.chat_template", false),
    ] {
        hdr.extend_from_slice(&(k.len() as u64).to_le_bytes());
        hdr.extend_from_slice(k.as_bytes());
        if is_u32 {
            hdr.extend_from_slice(&4u32.to_le_bytes());
            hdr.extend_from_slice(&alignment.to_le_bytes());
        } else {
            hdr.extend_from_slice(&8u32.to_le_bytes());
            hdr.extend_from_slice(&(tpl.len() as u64).to_le_bytes());
            hdr.extend_from_slice(tpl.as_bytes());
        }
    }
    let align = alignment as u64;
    let mut rel = 0u64;
    for i in 0..3u64 {
        let name = format!("blk.{i}.weight");
        hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(name.as_bytes());
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&256u64.to_le_bytes());
        hdr.extend_from_slice(&(GgmlType::Q4_K as u32).to_le_bytes());
        hdr.extend_from_slice(&rel.to_le_bytes());
        rel = ((rel + 144) + (align - 1)) & !(align - 1);
    }
    let rem = hdr.len() % (alignment as usize);
    if rem != 0 {
        hdr.resize(hdr.len() + ((alignment as usize) - rem), 0);
    }
    let db = hdr.len();
    hdr.resize(db + rel as usize, 0);
    for (idx, b) in hdr[db..].iter_mut().enumerate() {
        *b = (idx.wrapping_mul(31) & 0xFF) as u8;
    }
    hdr
}

#[test]
fn rejects_missing_or_contaminated_shards_and_sorts_misordered_splits() {
    let dir = tempdir().unwrap();
    let src = dir.path().join("model.gguf");
    fs::write(&src, make_gguf_3t(32, "keep-this-template")).unwrap();
    let orig_sha = tensor_sha256_map(&src).unwrap();

    let shard_dir = dir.path().join("shards");
    let manifest = split_checkpoint(&src, &shard_dir, 420).unwrap();
    assert_eq!(manifest.shards.len(), 3);

    // Reverse shard order passed to reshard_checkpoint still uses split.no==0 metadata & order
    let mut reversed = manifest.shards.clone();
    reversed.reverse();
    let remerged_dir = dir.path().join("remerged");
    let re_man = reshard_checkpoint(&reversed, &remerged_dir, 1_000_000).unwrap();
    assert_eq!(re_man.shards.len(), 1);
    let summary = inspect_checkpoint(&re_man.shards[0]).unwrap();
    assert_eq!(
        summary
            .metadata
            .get("tokenizer.chat_template")
            .map(String::as_str),
        Some("keep-this-template")
    );
    assert_eq!(tensor_sha256_map(&re_man.shards[0]).unwrap(), orig_sha);

    // Unrelated .gguf in shard directory must fail merge
    let stray = shard_dir.join("unrelated.gguf");
    fs::write(&stray, make_gguf_3t(32, "stray")).unwrap();
    assert!(merge_checkpoint(&shard_dir, &dir.path().join("bad1.gguf")).is_err());
    fs::remove_file(&stray).unwrap();

    // Deleting one shard (middle or first) must fail merge rather than silently dropping tensors
    fs::remove_file(&manifest.shards[1]).unwrap();
    assert!(merge_checkpoint(&shard_dir, &dir.path().join("bad2.gguf")).is_err());
}

#[test]
fn repacks_alignment_patches_safetensors_in_place_preserves_mode_and_blocks_symlinks() {
    let dir = tempdir().unwrap();
    let src = dir.path().join("repack.gguf");
    fs::write(&src, make_gguf_3t(32, "v1")).unwrap();
    let before = tensor_sha256_map(&src).unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&src, fs::Permissions::from_mode(0o644)).unwrap();
    }

    // Repack 32 -> 128 alignment on src == dst
    let rep = patch_gguf_metadata(
        &src,
        &src,
        &[KvEdit::SetU32("general.alignment".to_owned(), 128)],
    )
    .unwrap();
    assert!(!rep.in_place);
    assert!(validate_checkpoint_path(&src, Some(128)).unwrap().valid);
    assert_eq!(tensor_sha256_map(&src).unwrap(), before);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&src).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o644);
    }

    // Safetensors in-place patch within existing whitespace padding
    let st_hdr = r#"{"__metadata__":{"tag":"long_initial_value"},"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}        "#;
    let mut st = (st_hdr.len() as u64).to_le_bytes().to_vec();
    st.extend_from_slice(st_hdr.as_bytes());
    st.extend_from_slice(&[7u8; 16]);
    let st_path = dir.path().join("in_place.safetensors");
    fs::write(&st_path, &st).unwrap();
    let st_r = patch_safetensors_metadata(
        &st_path,
        &st_path,
        &[KvEdit::SetString("tag".to_owned(), "short".to_owned())],
    )
    .unwrap();
    assert!(st_r.in_place);
    assert_eq!(st_r.payload_bytes_copied, 0);
    assert!(validate_checkpoint_path(&st_path, None).unwrap().valid);

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&st_path, dir.path().join("sym.safetensors")).unwrap();
        let idx = dir.path().join("sym.index.json");
        fs::write(&idx, r#"{"weight_map":{"w":"sym.safetensors"}}"#).unwrap();
        assert!(matches!(
            validate_safetensors_index(&idx, None),
            Err(SurgError::PathTraversal(_))
        ));

        // GGUF shard discovery also rejects symlinked shards consistently
        let g_dir = dir.path().join("gguf-sym-dir");
        fs::create_dir_all(&g_dir).unwrap();
        std::os::unix::fs::symlink(&src, g_dir.join("m-00001-of-00001.gguf")).unwrap();
        assert!(matches!(
            merge_checkpoint(&g_dir, &dir.path().join("out.gguf")),
            Err(SurgError::PathTraversal(_))
        ));
    }

    // Spoofed DUPLICATE_KEY: string in an unknown tensor field stays JsonParse, not DuplicateKey
    let spoof = br#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16],"DUPLICATE_KEY:safetensors.tensor:dtype":1}}"#;
    let mut spoof_st = (spoof.len() as u64).to_le_bytes().to_vec();
    spoof_st.extend_from_slice(spoof);
    spoof_st.extend_from_slice(&[0u8; 16]);
    assert!(matches!(
        SafetensorsView::parse(&spoof_st),
        Err(SurgError::JsonParse(_))
    ));

    // Same-length GGUF array KV edit changes SHA-256 fingerprint in diff_checkpoints
    let make_arr_gguf = |tok: &[u8; 3]| -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        let k = b"tokenizer.ggml.tokens";
        b.extend_from_slice(&(k.len() as u64).to_le_bytes());
        b.extend_from_slice(k);
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&3u64.to_le_bytes());
        b.extend_from_slice(tok);
        b
    };
    let a1 = dir.path().join("a1.gguf");
    let a2 = dir.path().join("a2.gguf");
    fs::write(&a1, make_arr_gguf(b"foo")).unwrap();
    fs::write(&a2, make_arr_gguf(b"bar")).unwrap();
    assert!(!diff_checkpoints(&a1, &a2).unwrap().identical);
}

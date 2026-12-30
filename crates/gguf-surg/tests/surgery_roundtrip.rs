use gguf_surg::{
    merge_checkpoint, patch_gguf_metadata, patch_safetensors_metadata, reshard_checkpoint,
    split_checkpoint, tensor_sha256_map, validate_checkpoint_path, GgmlType, GgufMmap,
    GgufValueRef, KvEdit,
};
use std::fs;
use tempfile::tempdir;

fn build_multi_tensor_gguf(alignment: u32, template: &str) -> Vec<u8> {
    let tensors: [(&str, GgmlType, [u64; 2], u8); 6] = [
        ("blk.0.attn_q.weight", GgmlType::Q4_K, [256, 4], 0x11),
        ("blk.0.attn_k.weight", GgmlType::Q4_K, [256, 4], 0x22),
        ("blk.0.ffn_up.weight", GgmlType::Q6_K, [256, 4], 0x33),
        ("blk.1.attn_q.weight", GgmlType::Q4_K, [256, 4], 0x44),
        ("blk.1.attn_k.weight", GgmlType::Q4_K, [256, 4], 0x55),
        ("output_norm.weight", GgmlType::F32, [256, 1], 0x66),
    ];
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&3u64.to_le_bytes());

    // KV 1: general.alignment
    let k_align = b"general.alignment";
    hdr.extend_from_slice(&(k_align.len() as u64).to_le_bytes());
    hdr.extend_from_slice(k_align);
    hdr.extend_from_slice(&4u32.to_le_bytes());
    hdr.extend_from_slice(&alignment.to_le_bytes());

    // KV 2: tokenizer.chat_template
    let k_tpl = b"tokenizer.chat_template";
    hdr.extend_from_slice(&(k_tpl.len() as u64).to_le_bytes());
    hdr.extend_from_slice(k_tpl);
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&(template.len() as u64).to_le_bytes());
    hdr.extend_from_slice(template.as_bytes());

    // KV 3: general.license.link
    let k_lic = b"general.license.link";
    let v_lic = b"https://example.org/license";
    hdr.extend_from_slice(&(k_lic.len() as u64).to_le_bytes());
    hdr.extend_from_slice(k_lic);
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&(v_lic.len() as u64).to_le_bytes());
    hdr.extend_from_slice(v_lic);

    let align = alignment as u64;
    let mut rel_offset = 0u64;
    let mut payloads: Vec<(u64, Vec<u8>)> = Vec::new();
    for (idx, (name, qty, dims, seed)) in tensors.iter().enumerate() {
        hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(name.as_bytes());
        hdr.extend_from_slice(&2u32.to_le_bytes());
        hdr.extend_from_slice(&dims[0].to_le_bytes());
        hdr.extend_from_slice(&dims[1].to_le_bytes());
        hdr.extend_from_slice(&(*qty as u32).to_le_bytes());
        hdr.extend_from_slice(&rel_offset.to_le_bytes());

        let (bs, ts) = qty.block_geometry();
        let sz = ((dims[0] / bs) * ts * dims[1]) as usize;
        let data: Vec<u8> = (0..sz)
            .map(|i| seed.wrapping_add((i as u8).wrapping_mul((idx as u8) + 3)))
            .collect();
        payloads.push((rel_offset, data));
        rel_offset = ((rel_offset + sz as u64) + (align - 1)) & !(align - 1);
    }

    let rem = hdr.len() % (alignment as usize);
    if rem != 0 {
        hdr.resize(hdr.len() + ((alignment as usize) - rem), 0);
    }
    let data_base = hdr.len();
    hdr.resize(data_base + rel_offset as usize, 0);
    for (off, bytes) in payloads {
        let s = data_base + off as usize;
        hdr[s..s + bytes.len()].copy_from_slice(&bytes);
    }
    hdr
}

#[test]
fn patches_gguf_in_place_within_padding_and_streams_when_header_grows() {
    let dir = tempdir().unwrap();
    let src = dir.path().join("model.gguf");
    // Use 64-byte alignment so minor template edits stay within the same 64-byte header quantum
    let raw = build_multi_tensor_gguf(64, "{{ messages[0].content }}");
    fs::write(&src, &raw).unwrap();
    let digests_before = tensor_sha256_map(&src).unwrap();

    // 1. Same-size / within-padding edit on src == dst -> in_place == true, 0 weight bytes copied
    let r_inplace = patch_gguf_metadata(
        &src,
        &src,
        &[KvEdit::SetString(
            "tokenizer.chat_template".to_owned(),
            "{{ messages[1].content }}".to_owned(),
        )],
    )
    .unwrap();
    assert!(r_inplace.in_place);
    assert_eq!(r_inplace.payload_bytes_copied, 0);
    assert!(validate_checkpoint_path(&src, Some(64)).unwrap().valid);
    assert_eq!(tensor_sha256_map(&src).unwrap(), digests_before);

    // 2. Large chat_template expansion + delete key -> streaming atomic rewrite
    let dst = dir.path().join("patched-large.gguf");
    let long_tpl =
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
            .repeat(8);
    let r_stream = patch_gguf_metadata(
        &src,
        &dst,
        &[
            KvEdit::SetString("tokenizer.chat_template".to_owned(), long_tpl.clone()),
            KvEdit::Delete("general.license.link".to_owned()),
            KvEdit::SetU32("general.context_length".to_owned(), 32768),
        ],
    )
    .unwrap();
    assert!(!r_stream.in_place);
    assert!(validate_checkpoint_path(&dst, Some(64)).unwrap().valid);
    assert_eq!(tensor_sha256_map(&dst).unwrap(), digests_before);

    let mapped = GgufMmap::open(&dst).unwrap();
    let view = mapped.view().unwrap();
    assert!(
        matches!(view.get_kv("tokenizer.chat_template"), Some(GgufValueRef::Str(s)) if s == long_tpl)
    );
    assert!(view.get_kv("general.license.link").is_none());
}

#[test]
fn splits_into_3_shards_merges_back_and_preserves_exact_tensor_sha256() {
    let dir = tempdir().unwrap();
    let src = dir.path().join("unit.gguf");
    fs::write(&src, build_multi_tensor_gguf(64, "chatml")).unwrap();
    let before = tensor_sha256_map(&src).unwrap();

    // Split GGUF into 3 shards (~2 tensors per shard)
    let shard_dir = dir.path().join("gguf-shards");
    let manifest = split_checkpoint(&src, &shard_dir, 2200).unwrap();
    assert_eq!(manifest.shards.len(), 3, "shards: {:?}", manifest.shards);
    for shard in &manifest.shards {
        assert!(validate_checkpoint_path(shard, Some(64)).unwrap().valid);
    }

    let merged = dir.path().join("merged.gguf");
    merge_checkpoint(&shard_dir, &merged).unwrap();
    assert!(validate_checkpoint_path(&merged, Some(64)).unwrap().valid);
    assert_eq!(tensor_sha256_map(&merged).unwrap(), before);

    // Safetensors metadata patch + 3-shard split/reshard/merge roundtrip
    let st_hdr = r#"{"__metadata__":{"format":"pt"},"t0":{"dtype":"F32","shape":[128],"data_offsets":[0,512]},"t1":{"dtype":"F32","shape":[128],"data_offsets":[512,1024]},"t2":{"dtype":"F32","shape":[128],"data_offsets":[1024,1536]}}"#;
    let mut st_bytes = (st_hdr.len() as u64).to_le_bytes().to_vec();
    st_bytes.extend_from_slice(st_hdr.as_bytes());
    st_bytes.extend((0..1536u32).map(|i| (i.wrapping_mul(17) & 0xFF) as u8));
    let st_src = dir.path().join("model.safetensors");
    fs::write(&st_src, &st_bytes).unwrap();
    let st_before = tensor_sha256_map(&st_src).unwrap();

    let st_patched = dir.path().join("patched.safetensors");
    patch_safetensors_metadata(
        &st_src,
        &st_patched,
        &[KvEdit::SetString(
            "chat_template".to_owned(),
            "jinja".to_owned(),
        )],
    )
    .unwrap();
    let st_shards = dir.path().join("st-shards");
    let st_man = reshard_checkpoint(&[st_patched], &st_shards, 700).unwrap();
    assert_eq!(st_man.shards.len(), 3);
    assert!(validate_checkpoint_path(&st_shards, None).unwrap().valid);

    let st_merged = dir.path().join("st-merged.safetensors");
    merge_checkpoint(&st_shards, &st_merged).unwrap();
    assert!(validate_checkpoint_path(&st_merged, None).unwrap().valid);
    assert_eq!(tensor_sha256_map(&st_merged).unwrap(), st_before);
}

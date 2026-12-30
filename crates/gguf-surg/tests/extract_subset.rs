use gguf_surg::{
    audit_checkpoint, extract_gguf_subset, glob_match, inspect_checkpoint, parse_layer_spec,
    split_checkpoint, tensor_sha256_map, validate_checkpoint_path, AuditOptions, ExtractOptions,
    GgmlType, GgufMmap, GgufValueRef, SurgError,
};
use std::fs;
use std::time::Instant;
use tempfile::tempdir;

fn build_4_layer_gguf(version: u32, align: u32, block_count_u16: bool) -> Vec<u8> {
    let mut hdr = Vec::new();
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };

    // 15 tensors: token_embd, 4 layers * 3 tensors, output_norm, output
    let mut tensor_specs: Vec<(String, GgmlType, Vec<u64>, Vec<u8>)> = Vec::new();
    let make_f32 = |n: usize, seed: f32| -> Vec<u8> {
        (0..n)
            .flat_map(|i| (seed + (i as f32) * 0.125).to_le_bytes())
            .collect()
    };
    tensor_specs.push((
        "token_embd.weight".into(),
        GgmlType::F32,
        vec![16],
        make_f32(16, 1.0),
    ));
    for l in 0..4u32 {
        tensor_specs.push((
            format!("blk.{l}.attn_q.weight"),
            GgmlType::F32,
            vec![16],
            make_f32(16, 10.0 + l as f32),
        ));
        tensor_specs.push((
            format!("blk.{l}.attn_k.weight"),
            GgmlType::F32,
            vec![16],
            make_f32(16, 20.0 + l as f32),
        ));
        tensor_specs.push((
            format!("blk.{l}.ffn_up.weight"),
            GgmlType::F32,
            vec![16],
            make_f32(16, 30.0 + l as f32),
        ));
    }
    tensor_specs.push((
        "output_norm.weight".into(),
        GgmlType::F32,
        vec![16],
        make_f32(16, 90.0),
    ));
    tensor_specs.push((
        "output.weight".into(),
        GgmlType::F32,
        vec![16],
        make_f32(16, 99.0),
    ));

    // 4 KVs: general.architecture, general.alignment, llama.block_count, llama.per_layer_scales (len=4 array)
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&version.to_le_bytes());
    hdr.extend_from_slice(&(tensor_specs.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&4u64.to_le_bytes());

    push_str(&mut hdr, "general.architecture");
    hdr.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut hdr, "llama");

    push_str(&mut hdr, "general.alignment");
    hdr.extend_from_slice(&4u32.to_le_bytes());
    hdr.extend_from_slice(&align.to_le_bytes());

    push_str(&mut hdr, "llama.block_count");
    if block_count_u16 {
        hdr.extend_from_slice(&2u32.to_le_bytes()); // Uint16
        hdr.extend_from_slice(&4u16.to_le_bytes());
    } else {
        hdr.extend_from_slice(&4u32.to_le_bytes()); // Uint32
        hdr.extend_from_slice(&4u32.to_le_bytes());
    }

    // Per-layer metadata array of length 4 (matching block_count)
    push_str(&mut hdr, "llama.per_layer_factors");
    hdr.extend_from_slice(&9u32.to_le_bytes()); // Array
    hdr.extend_from_slice(&6u32.to_le_bytes()); // Float32
    hdr.extend_from_slice(&4u64.to_le_bytes());
    for f in [1.0f32, 1.1, 1.2, 1.3] {
        hdr.extend_from_slice(&f.to_le_bytes());
    }

    let align_u = align as u64;
    let mut rel = 0u64;
    let mut offs = Vec::new();
    for (name, qty, dims, payload) in &tensor_specs {
        push_str(&mut hdr, name);
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&(*qty as u32).to_le_bytes());
        hdr.extend_from_slice(&rel.to_le_bytes());
        offs.push(rel);
        rel = (rel + payload.len() as u64 + align_u - 1) & !(align_u - 1);
    }
    let rem = hdr.len() % (align as usize);
    if rem != 0 {
        hdr.resize(hdr.len() + (align as usize - rem), 0);
    }
    let db = hdr.len();
    hdr.resize(db + rel as usize, 0);
    for (off, (_, _, _, payload)) in offs.into_iter().zip(tensor_specs.iter()) {
        let s = db + off as usize;
        hdr[s..s + payload.len()].copy_from_slice(payload);
    }
    hdr
}

#[test]
fn layer_range_set_is_o1_memory_on_u32_max_and_glob_match_works() {
    let t0 = Instant::now();
    let huge = parse_layer_spec("0..4294967295").unwrap();
    let elapsed = t0.elapsed();
    assert!(elapsed.as_millis() < 10, "took {elapsed:?}");
    assert!(huge.contains(0));
    assert!(huge.contains(1_000_000));
    assert!(huge.contains(u32::MAX - 1));
    assert!(!huge.contains(u32::MAX));

    let full = parse_layer_spec("0..=4294967295").unwrap();
    assert!(full.contains(u32::MAX));
    assert_eq!(full.ranges().len(), 1);

    let merged = parse_layer_spec("3,1-2,0..2,5..=7,6").unwrap();
    assert_eq!(merged.ranges(), &[(0, 3), (5, 7)]);

    // Invalid ranges rejected
    assert!(parse_layer_spec("0..0").is_err());
    assert!(parse_layer_spec("5..3").is_err());
    assert!(parse_layer_spec("5-3").is_err());
    assert!(parse_layer_spec("").is_err());
    let too_many: String = (0..257)
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(",");
    assert!(parse_layer_spec(&too_many).is_err());

    // Glob matcher handles multi-star patterns without exponential backtracking
    assert!(glob_match("blk.*.attn_?.weight", "blk.12.attn_q.weight"));
    assert!(!glob_match(
        "blk.*.attn_?.weight",
        "blk.12.attn_output.weight"
    ));
    assert!(!glob_match("*a*a*a*a*a*a*a*b", &"a".repeat(200)));
}

#[test]
fn extracts_layer_subset_deterministically_with_alignment_rewrite_type_preservation_and_warnings() {
    let dir = tempdir().unwrap();
    let src = dir.path().join("v2_u16.gguf");
    fs::write(&src, build_4_layer_gguf(2, 32, true)).unwrap();
    let orig_sha = tensor_sha256_map(&src).unwrap();

    // 1. Extract layers 0..2 with --alignment 128 -> promotes to v3, preserves U16 block_count=2, warns on per-layer array
    let out1 = dir.path().join("out1.gguf");
    let out2 = dir.path().join("out2.gguf");
    let opts = ExtractOptions {
        layers: Some(parse_layer_spec("0..2").unwrap()),
        alignment: Some(128),
        ..Default::default()
    };
    let r1 = extract_gguf_subset(&src, &out1, &opts).unwrap();
    let r2 = extract_gguf_subset(&src, &out2, &opts).unwrap();
    assert_eq!(
        fs::read(&out1).unwrap(),
        fs::read(&out2).unwrap(),
        "must be byte-identical"
    );
    assert_eq!(r1.alignment, 128);
    assert_eq!(r1.extracted_tensor_count, 9); // 3 globals + 2*3 layers
    assert_eq!(r1.updated_block_count, Some(2));
    assert_eq!(r1.extracted_bytes, r2.extracted_bytes);
    assert_eq!(r1.warnings, r2.warnings);
    assert!(
        r1.warnings
            .iter()
            .any(|w| w.contains("llama.per_layer_factors")),
        "expected per-layer metadata array warning, got {:?}",
        r1.warnings
    );

    assert!(validate_checkpoint_path(&out1, Some(128)).unwrap().valid);
    let mapped = GgufMmap::open(&out1).unwrap();
    let view = mapped.view().unwrap();
    assert_eq!(view.version(), 3);
    assert_eq!(view.alignment(), 128);
    assert!(matches!(
        view.get_kv("general.alignment"),
        Some(GgufValueRef::U32(128))
    ));
    assert!(
        matches!(view.get_kv("llama.block_count"), Some(GgufValueRef::U16(2))),
        "must preserve original Uint16 type for block_count"
    );
    drop(mapped);

    let ext_sha = tensor_sha256_map(&out1).unwrap();
    for (k, v) in &ext_sha {
        assert_eq!(orig_sha.get(k), Some(v), "tensor {k} digest mismatch");
    }

    // 2. Extract layers 1-2 with --no-globals, --include/*exclude, and --reindex-layers
    let out_re = dir.path().join("reindexed.gguf");
    let re_opts = ExtractOptions {
        layers: Some(parse_layer_spec("1-2").unwrap()),
        include_globs: vec!["*attn_*".to_owned()],
        exclude_globs: vec!["*attn_k*".to_owned()],
        include_globals: false,
        reindex_layers: true,
        alignment: None,
    };
    let rr = extract_gguf_subset(&src, &out_re, &re_opts).unwrap();
    assert_eq!(rr.extracted_tensor_count, 2);
    assert_eq!(rr.reindexed_layers, Some(2));
    assert_eq!(rr.updated_block_count, Some(2));
    let re_sha = tensor_sha256_map(&out_re).unwrap();
    assert_eq!(
        re_sha.get("blk.0.attn_q.weight"),
        orig_sha.get("blk.1.attn_q.weight")
    );
    assert_eq!(
        re_sha.get("blk.1.attn_q.weight"),
        orig_sha.get("blk.2.attn_q.weight")
    );

    // 3. Empty selection rejected
    let empty_opts = ExtractOptions {
        include_globs: vec!["does_not_exist*".to_owned()],
        ..Default::default()
    };
    assert!(matches!(
        extract_gguf_subset(&src, &dir.path().join("empty.gguf"), &empty_opts),
        Err(SurgError::InvalidArgument(_))
    ));

    // 4. src == dst atomic safety
    let inplace_copy = dir.path().join("self.gguf");
    fs::copy(&src, &inplace_copy).unwrap();
    extract_gguf_subset(&inplace_copy, &inplace_copy, &opts).unwrap();
    assert!(
        validate_checkpoint_path(&inplace_copy, Some(128))
            .unwrap()
            .valid
    );
    assert_eq!(tensor_sha256_map(&inplace_copy).unwrap(), ext_sha);
}

#[test]
fn extracts_and_audits_multi_shard_gguf_directory_and_audit_globs() {
    let dir = tempdir().unwrap();
    let src = dir.path().join("model.gguf");
    fs::write(&src, build_4_layer_gguf(3, 64, false)).unwrap();
    let orig_sha = tensor_sha256_map(&src).unwrap();

    // Split into multi-shard GGUF directory
    let shard_dir = dir.path().join("shards");
    let man = split_checkpoint(&src, &shard_dir, 900).unwrap();
    assert!(man.shards.len() >= 2);

    // Extract from sharded GGUF dir strips split.* and preserves exact tensor digests
    let extracted = dir.path().join("from_shards.gguf");
    let opts = ExtractOptions {
        layers: Some(parse_layer_spec("2..4").unwrap()),
        include_globals: false,
        ..Default::default()
    };
    let rcpt = extract_gguf_subset(&shard_dir, &extracted, &opts).unwrap();
    assert_eq!(rcpt.extracted_tensor_count, 6);
    assert!(
        validate_checkpoint_path(&extracted, Some(64))
            .unwrap()
            .valid
    );
    let info = inspect_checkpoint(&extracted).unwrap();
    assert!(!info.metadata.contains_key("split.no"));
    assert!(!info.metadata.contains_key("split.count"));
    assert!(!info.metadata.contains_key("split.tensors.count"));
    let ext_sha = tensor_sha256_map(&extracted).unwrap();
    for (k, v) in &ext_sha {
        assert_eq!(orig_sha.get(k), Some(v));
    }

    // Mandatory A2 + A3: audit handles multi-shard GGUF directory AND glob patterns
    let audit_all = audit_checkpoint(&shard_dir, &AuditOptions::default()).unwrap();
    assert!(audit_all.healthy);
    assert_eq!(audit_all.audited_tensors, 15);

    let audit_glob = audit_checkpoint(
        &shard_dir,
        &AuditOptions {
            tensor_globs: vec!["blk.?.attn_q.*".to_owned(), "blk.0.attn_k.*".to_owned()],
            ..Default::default()
        },
    )
    .unwrap();
    assert!(audit_glob.healthy);
    assert_eq!(audit_glob.audited_tensors, 5); // 4 attn_q + blk.0.attn_k
}

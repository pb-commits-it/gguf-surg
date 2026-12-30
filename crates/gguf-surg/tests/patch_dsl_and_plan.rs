use gguf_surg::patch_dsl::parse_patch_file;
use gguf_surg::surgeon_io::read_utf8_capped;
use gguf_surg::{
    apply_checkpoint_patch, inspect_checkpoint, parse_patch_dsl, plan_checkpoint_patch,
    tensor_sha256_map, validate_checkpoint_path, GgmlType, GgufMmap, GgufType, GgufValueRef,
    PatchOp, PatchSpec, ScalarValue, SurgError,
};
use std::fs::{self, File};
use tempfile::tempdir;

fn build_gguf_with_array_and_rope(align: u32) -> Vec<u8> {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
    hdr.extend_from_slice(&5u64.to_le_bytes()); // 5 KVs

    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };

    // KV 0: general.alignment = align (u32)
    push_str(&mut hdr, "general.alignment");
    hdr.extend_from_slice(&4u32.to_le_bytes());
    hdr.extend_from_slice(&align.to_le_bytes());

    // KV 1: llama.rope.freq_base = 10000.0 (f32)
    push_str(&mut hdr, "llama.rope.freq_base");
    hdr.extend_from_slice(&6u32.to_le_bytes());
    hdr.extend_from_slice(&10000.0f32.to_le_bytes());

    // KV 2: tokenizer.chat_template = "v1" (str)
    push_str(&mut hdr, "tokenizer.chat_template");
    hdr.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut hdr, "v1");

    // KV 3: tokenizer.ggml.tokens = Array<String> ["<s>", "</s>", "hello"]
    push_str(&mut hdr, "tokenizer.ggml.tokens");
    hdr.extend_from_slice(&9u32.to_le_bytes());
    hdr.extend_from_slice(&8u32.to_le_bytes());
    hdr.extend_from_slice(&3u64.to_le_bytes());
    for tok in ["<s>", "</s>", "hello"] {
        push_str(&mut hdr, tok);
    }

    // KV 4: custom.align_candidate = 128 (u32)
    push_str(&mut hdr, "custom.align_candidate");
    hdr.extend_from_slice(&4u32.to_le_bytes());
    hdr.extend_from_slice(&128u32.to_le_bytes());

    // 2 tensors: F32 [16] (64 B) each
    let align_u = align as u64;
    let t1_off = (64 + align_u - 1) & !(align_u - 1);
    for (name, rel) in [("blk.0.w", 0u64), ("blk.1.w", t1_off)] {
        push_str(&mut hdr, name);
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&16u64.to_le_bytes());
        hdr.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
        hdr.extend_from_slice(&rel.to_le_bytes());
    }

    let rem = hdr.len() % (align as usize);
    if rem != 0 {
        hdr.resize(hdr.len() + (align as usize - rem), 0);
    }
    let db = hdr.len();
    hdr.resize(db + (t1_off as usize) + 64, 0);
    for (i, b) in hdr[db..].iter_mut().enumerate() {
        *b = ((i * 19 + 3) & 0xFF) as u8;
    }
    hdr
}

#[test]
fn parses_surg_dsl_with_jinja_comments_literal_at_escape_and_bom_json() {
    let dir = tempdir().unwrap();
    let tpl_path = dir.path().join("chatml.jinja");
    fs::write(
        &tpl_path,
        "{# jinja comment #}{% for m in messages %}{{ m.content }}{% endfor %}",
    )
    .unwrap();

    // 1. .surg DSL with full-line # comment, inline {# jinja #} preserved, @@ literal escape, and @path include
    let recipe_path = dir.path().join("recipe.surg");
    fs::write(
        &recipe_path,
        "# full-line comment\n\
         expect llama.rope.freq_base : f32\n\
         set llama.rope.freq_base : f32 = 500000.0\n\
         set tokenizer.chat_template : str = @chatml.jinja\n\
         set custom.jinja_inline : str = {# keep #} hello # world\n\
         set custom.handle : str = @@pb-commits-it\n\
         set custom.u64 : u64 = 9000000000\n\
         rename tokenizer.ggml.tokens -> tokenizer.ggml.tokens_backup\n",
    )
    .unwrap();
    let spec = parse_patch_file(&recipe_path).unwrap();
    assert_eq!(spec.ops.len(), 7);
    assert!(matches!(
        &spec.ops[2],
        PatchOp::Set { key, value: ScalarValue::Str(s) }
        if key == "tokenizer.chat_template" && s.starts_with("{# jinja comment #}")
    ));
    assert!(matches!(
        &spec.ops[3],
        PatchOp::Set { key, value: ScalarValue::Str(s) }
        if key == "custom.jinja_inline" && s == "{# keep #} hello # world"
    ));
    assert!(matches!(
        &spec.ops[4],
        PatchOp::Set { key, value: ScalarValue::Str(s) }
        if key == "custom.handle" && s == "@pb-commits-it"
    ));

    // 2. JSON manifest with leading UTF-8 BOM + whitespace + @@ literal escape
    let json_script = "\u{FEFF}  \n{\"strict_types\": true, \"ops\": [{\"op\": \"set\", \"key\": \"author\", \"type\": \"str\", \"value\": \"@@literal_at\"}]}";
    let jspec = parse_patch_dsl(json_script, None).unwrap();
    assert!(jspec.strict_types);
    assert!(matches!(
        &jspec.ops[0],
        PatchOp::Set { key, value: ScalarValue::Str(s) } if key == "author" && s == "@literal_at"
    ));

    // 3. Reject NaN/Inf floats
    assert!(matches!(
        parse_patch_dsl("set x : f32 = NaN\n", None),
        Err(SurgError::InvalidArgument(_))
    ));
    assert!(matches!(
        parse_patch_dsl("set x : f64 = inf\n", None),
        Err(SurgError::InvalidArgument(_))
    ));
}

#[test]
fn enforces_confined_at_path_and_read_utf8_capped_overflow_safety() {
    let dir = tempdir().unwrap();
    let outside = dir.path().join("secret.txt");
    fs::write(&outside, "outside-data").unwrap();
    let sub = dir.path().join("recipes");
    fs::create_dir_all(&sub).unwrap();
    fs::write(sub.join("good.txt"), "ok").unwrap();

    // Inline script without include_root rejects @path
    assert!(matches!(
        parse_patch_dsl("set k : str = @good.txt\n", None),
        Err(SurgError::PathTraversal(_))
    ));
    // Absolute path rejected
    assert!(matches!(
        parse_patch_dsl(
            &format!("set k : str = @{}\n", outside.display()),
            Some(&sub)
        ),
        Err(SurgError::PathTraversal(_))
    ));
    // Parent traversal rejected
    assert!(matches!(
        parse_patch_dsl("set k : str = @../secret.txt\n", Some(&sub)),
        Err(SurgError::PathTraversal(_))
    ));
    // CurDir '.' rejected
    assert!(matches!(
        parse_patch_dsl("set k : str = @./good.txt\n", Some(&sub)),
        Err(SurgError::PathTraversal(_))
    ));

    #[cfg(unix)]
    {
        // Symlink file rejected
        std::os::unix::fs::symlink(&outside, sub.join("sym.txt")).unwrap();
        assert!(matches!(
            parse_patch_dsl("set k : str = @sym.txt\n", Some(&sub)),
            Err(SurgError::PathTraversal(_))
        ));
        // Symlink parent directory rejected
        let real_ext_dir = dir.path().join("ext_dir");
        fs::create_dir_all(&real_ext_dir).unwrap();
        fs::write(real_ext_dir.join("inner.txt"), "nope").unwrap();
        std::os::unix::fs::symlink(&real_ext_dir, sub.join("symdir")).unwrap();
        assert!(matches!(
            parse_patch_dsl("set k : str = @symdir/inner.txt\n", Some(&sub)),
            Err(SurgError::PathTraversal(_))
        ));
    }

    // F3: read_utf8_capped(u64::MAX) does not overflow or wrap to 0
    let small = sub.join("good.txt");
    let got = read_utf8_capped(File::open(&small).unwrap(), u64::MAX, "good.txt").unwrap();
    assert_eq!(got, "ok");

    // > cap rejected without TOCTOU
    let big = sub.join("over.txt");
    fs::write(&big, "0123456789").unwrap();
    assert!(matches!(
        read_utf8_capped(File::open(&big).unwrap(), 5, "over.txt"),
        Err(SurgError::InvalidArgument(_))
    ));
}

#[test]
fn dry_run_plan_matches_live_apply_preserves_array_rename_and_guards_critical_keys() {
    let dir = tempdir().unwrap();
    let src = dir.path().join("model.gguf");
    fs::write(&src, build_gguf_with_array_and_rope(64)).unwrap();
    let sha_before = tensor_sha256_map(&src).unwrap();
    let orig_tokens_summary = inspect_checkpoint(&src)
        .unwrap()
        .metadata
        .get("tokenizer.ggml.tokens")
        .cloned()
        .unwrap();

    // 1. Dry-run without dst reports would_patch_in_place = false and writes 0 files
    let in_place_spec =
        parse_patch_dsl("set llama.rope.freq_base : f32 = 500000.0\n", None).unwrap();
    let plan_no_dst = plan_checkpoint_patch(&src, None, &in_place_spec).unwrap();
    assert!(plan_no_dst.in_place_compatible_layout);
    assert!(!plan_no_dst.would_patch_in_place);

    let plan_same_dst = plan_checkpoint_patch(&src, Some(&src), &in_place_spec).unwrap();
    assert!(plan_same_dst.in_place_compatible_layout);
    assert!(plan_same_dst.would_patch_in_place);
    assert_eq!(plan_same_dst.estimated_payload_bytes_copied, 0);

    // 2. Zero-loss Array rename + scalar edits + plan matches live receipt
    let dst = dir.path().join("patched.gguf");
    let spec = parse_patch_dsl(
        "expect llama.rope.freq_base : f32\n\
         set llama.rope.freq_base : f32 = 500000.0\n\
         set custom.i64 : i64 = -42\n\
         rename tokenizer.ggml.tokens -> tokenizer.ggml.tokens_v2\n",
        None,
    )
    .unwrap();
    let plan = plan_checkpoint_patch(&src, Some(&dst), &spec).unwrap();
    assert!(!dst.exists(), "--plan must write 0 files");

    let receipt = apply_checkpoint_patch(&src, &dst, &spec).unwrap();
    assert_eq!(receipt.old_data_base, plan.old_data_base);
    assert_eq!(receipt.new_data_base, plan.new_data_base);
    assert_eq!(receipt.kv_count_before, plan.kv_count_before);
    assert_eq!(receipt.kv_count_after, plan.kv_count_after);
    assert_eq!(
        receipt.payload_bytes_copied,
        plan.estimated_payload_bytes_copied
    );
    assert!(validate_checkpoint_path(&dst, Some(64)).unwrap().valid);
    assert_eq!(tensor_sha256_map(&dst).unwrap(), sha_before);

    // Renamed array preserves exact SHA-256 fingerprint verbatim
    let summary_after = inspect_checkpoint(&dst).unwrap();
    assert!(!summary_after.metadata.contains_key("tokenizer.ggml.tokens"));
    assert_eq!(
        summary_after.metadata.get("tokenizer.ggml.tokens_v2"),
        Some(&orig_tokens_summary)
    );

    // 3. TypeMismatch on ExpectType and strict_types
    let bad_expect = parse_patch_dsl("expect llama.rope.freq_base : u32\n", None).unwrap();
    assert!(matches!(
        plan_checkpoint_patch(&src, None, &bad_expect),
        Err(SurgError::TypeMismatch { .. })
    ));
    let mut strict_mismatch =
        parse_patch_dsl("set llama.rope.freq_base : u32 = 1\n", None).unwrap();
    strict_mismatch.strict_types = true;
    assert!(matches!(
        plan_checkpoint_patch(&src, None, &strict_mismatch),
        Err(SurgError::TypeMismatch { .. })
    ));

    // 4. Critical-key guards (A4): general.alignment rename/type & split.* guards
    let bad_align_rename = PatchSpec {
        ops: vec![
            PatchOp::Delete {
                key: "general.alignment".to_owned(),
            },
            PatchOp::Rename {
                from: "tokenizer.chat_template".to_owned(),
                to: "general.alignment".to_owned(),
            },
        ],
        strict_types: false,
    };
    assert!(matches!(
        plan_checkpoint_patch(&src, None, &bad_align_rename),
        Err(SurgError::TypeMismatch { .. })
    ));

    // Valid rename of u32=128 into general.alignment triggers repack and validates at 128
    let good_align_rename = PatchSpec {
        ops: vec![
            PatchOp::Delete {
                key: "general.alignment".to_owned(),
            },
            PatchOp::Rename {
                from: "custom.align_candidate".to_owned(),
                to: "general.alignment".to_owned(),
            },
        ],
        strict_types: false,
    };
    let repack_dst = dir.path().join("repacked128.gguf");
    let repack_plan = plan_checkpoint_patch(&src, Some(&repack_dst), &good_align_rename).unwrap();
    assert_eq!(repack_plan.new_alignment, Some(128));
    assert!(repack_plan.needs_repack);
    apply_checkpoint_patch(&src, &repack_dst, &good_align_rename).unwrap();
    assert!(
        validate_checkpoint_path(&repack_dst, Some(128))
            .unwrap()
            .valid
    );
    assert_eq!(tensor_sha256_map(&repack_dst).unwrap(), sha_before);

    // split.* mutations rejected
    let split_set = parse_patch_dsl("set split.count : u16 = 2\n", None).unwrap();
    assert!(matches!(
        plan_checkpoint_patch(&src, None, &split_set),
        Err(SurgError::InvalidArgument(_))
    ));
    let split_bad_ty = parse_patch_dsl("set split.count : str = two\n", None).unwrap();
    assert!(matches!(
        plan_checkpoint_patch(&src, None, &split_bad_ty),
        Err(SurgError::TypeMismatch { .. })
    ));

    // 5. Safetensors plan + rename + apply
    let st_src = dir.path().join("m.safetensors");
    let st_hdr = r#"{"__metadata__":{"old_k":"hello"},"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}        "#;
    let mut st_raw = (st_hdr.len() as u64).to_le_bytes().to_vec();
    st_raw.extend_from_slice(st_hdr.as_bytes());
    st_raw.extend_from_slice(&[5u8; 16]);
    fs::write(&st_src, st_raw).unwrap();
    let st_spec = parse_patch_dsl("rename old_k -> new_k\n", None).unwrap();
    let st_plan = plan_checkpoint_patch(&st_src, Some(&st_src), &st_spec).unwrap();
    assert!(st_plan.would_patch_in_place);
    let st_rcpt = apply_checkpoint_patch(&st_src, &st_src, &st_spec).unwrap();
    assert!(st_rcpt.in_place);
    let st_info = inspect_checkpoint(&st_src).unwrap();
    assert_eq!(
        st_info.metadata.get("new_k").map(String::as_str),
        Some("hello")
    );
    assert!(!st_info.metadata.contains_key("old_k"));

    // Verify typed scalar round-trip on patched GGUF
    let mapped = GgufMmap::open(&dst).unwrap();
    let view = mapped.view().unwrap();
    assert!(matches!(
        view.get_kv("custom.i64"),
        Some(GgufValueRef::I64(-42))
    ));
    assert!(matches!(
        view.get_kv("llama.rope.freq_base"),
        Some(GgufValueRef::F32(v)) if (v - 500_000.0).abs() < 1e-3
    ));
    let _ = GgufType::Uint32;
}

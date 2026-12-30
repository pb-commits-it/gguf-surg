use gguf_surg::dequant::dequant_block;
use gguf_surg::{
    apply_checkpoint_patch, audit_checkpoint, extract_gguf_subset, merge_checkpoint,
    plan_checkpoint_patch, split_checkpoint, validate_checkpoint_path,
    verify_checkpoint_equivalence, AuditOptions, EquivOptions, ExtractOptions, GgmlType, GgufMmap,
    PatchOp, PatchSpec, ScalarValue,
};
use proptest::prelude::*;
use std::collections::HashSet;
use std::fs;
use tempfile::tempdir;

fn make_minimal_gguf(
    alignment: u32,
    extra_kvs: &[(&str, ScalarValue)],
    tensors: &[(&str, GgmlType, u64, u64)],
    payload_bytes: &[u8],
) -> Vec<u8> {
    let mut b = Vec::new();
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    b.extend_from_slice(&((1 + extra_kvs.len()) as u64).to_le_bytes());

    push_str(&mut b, "general.alignment");
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&alignment.to_le_bytes());

    for (k, v) in extra_kvs {
        push_str(&mut b, k);
        b.extend_from_slice(&(v.gguf_type() as u32).to_le_bytes());
        match v {
            ScalarValue::U16(n) => b.extend_from_slice(&n.to_le_bytes()),
            ScalarValue::U32(n) => b.extend_from_slice(&n.to_le_bytes()),
            ScalarValue::I32(n) => b.extend_from_slice(&n.to_le_bytes()),
            ScalarValue::F32(f) => b.extend_from_slice(&f.to_bits().to_le_bytes()),
            ScalarValue::Str(s) => push_str(&mut b, s),
            _ => unreachable!(),
        }
    }
    for &(name, qty, dim0, rel) in tensors {
        push_str(&mut b, name);
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&dim0.to_le_bytes());
        b.extend_from_slice(&(qty as u32).to_le_bytes());
        b.extend_from_slice(&rel.to_le_bytes());
    }
    let align_u = (alignment as usize).max(1);
    let rem = b.len() % align_u;
    if rem != 0 {
        b.resize(b.len() + (align_u - rem), 0);
    }
    b.extend_from_slice(payload_bytes);
    b
}

#[test]
fn hostile_shard_counts_and_crafted_filenames_never_panic_or_oom() {
    let dir = tempdir().unwrap();

    // 1. Crafted filenames with hostile shard indices/totals
    for fname in [
        "model-00000-of-00001.gguf",
        "model-00001-of-99999.gguf",
        "model-00002-of-00001.gguf",
        "model-00001-of-00000.gguf",
    ] {
        let sub = dir.path().join(fname.replace('.', "_"));
        fs::create_dir_all(&sub).unwrap();
        let bytes = make_minimal_gguf(32, &[], &[("w", GgmlType::F32, 8, 0)], &[0u8; 32]);
        fs::write(sub.join(fname), &bytes).unwrap();
        let out = dir.path().join("merged.gguf");
        // Must never panic or OOM; valid single unnumbered may succeed only if unnumbered,
        // whereas invalid shard totals (00001-of-99999) MUST fail cleanly.
        let res = merge_checkpoint(&sub, &out);
        if fname == "model-00001-of-99999.gguf" {
            assert!(res.is_err(), "{fname} must fail cleanly");
        }
    }

    // 2. Hostile split.* KV combinations
    let split_cases: Vec<(ScalarValue, ScalarValue, ScalarValue)> = vec![
        (
            ScalarValue::U16(0),
            ScalarValue::U16(0),
            ScalarValue::I32(1),
        ),
        (
            ScalarValue::U16(u16::MAX),
            ScalarValue::U16(u16::MAX),
            ScalarValue::I32(i32::MAX),
        ),
        (
            ScalarValue::U32(0),
            ScalarValue::U32(u32::MAX),
            ScalarValue::I32(-1),
        ),
        (
            ScalarValue::U32(1),
            ScalarValue::U32(1),
            ScalarValue::I32(i32::MIN),
        ),
        (
            ScalarValue::U32(0),
            ScalarValue::U32(2),
            ScalarValue::U32(u32::MAX),
        ),
    ];
    for (i, (sno, scnt, stot)) in split_cases.into_iter().enumerate() {
        let sub = dir.path().join(format!("split_case_{i}"));
        fs::create_dir_all(&sub).unwrap();
        let raw = make_minimal_gguf(
            32,
            &[
                ("split.no", sno),
                ("split.count", scnt),
                ("split.tensors.count", stot),
            ],
            &[("w", GgmlType::F32, 8, 0)],
            &[0u8; 32],
        );
        fs::write(sub.join("m-00001-of-00001.gguf"), raw).unwrap();
        assert!(merge_checkpoint(&sub, &dir.path().join(format!("out_{i}.gguf"))).is_err());
    }

    // 3. Boundary max_shard_bytes (0, 1, u64::MAX)
    let valid_src = dir.path().join("valid.gguf");
    fs::write(
        &valid_src,
        make_minimal_gguf(32, &[], &[("w", GgmlType::F32, 8, 0)], &[0u8; 32]),
    )
    .unwrap();
    assert!(split_checkpoint(&valid_src, &dir.path().join("s0"), 0).is_err());
    assert!(split_checkpoint(&valid_src, &dir.path().join("s1"), 1).is_ok());
    assert!(split_checkpoint(&valid_src, &dir.path().join("smax"), u64::MAX).is_ok());
}

#[test]
fn mid_block_truncations_and_overlaps_rejected_across_all_v02_ops() {
    let dir = tempdir().unwrap();
    let cases = [
        (GgmlType::Q4_K, 256u64, 143usize),
        (GgmlType::Q6_K, 256u64, 209usize),
        (GgmlType::Q8_0, 32u64, 33usize),
        (GgmlType::Q4_0, 32u64, 17usize),
    ];
    for (idx, (qty, dim0, trunc_len)) in cases.into_iter().enumerate() {
        let p = dir.path().join(format!("trunc_{idx}.gguf"));
        let raw = make_minimal_gguf(32, &[], &[("w", qty, dim0, 0)], &vec![0u8; trunc_len]);
        fs::write(&p, raw).unwrap();
        assert!(!validate_checkpoint_path(&p, None).unwrap().valid);
        assert!(audit_checkpoint(&p, &AuditOptions::default()).is_err());
        assert!(
            extract_gguf_subset(&p, &dir.path().join("ex.gguf"), &ExtractOptions::default())
                .is_err()
        );
        assert!(plan_checkpoint_patch(&p, None, &PatchSpec::default()).is_err());
        assert!(verify_checkpoint_equivalence(&p, &p, &EquivOptions::default()).is_err());
    }

    // Overlapping tensor intervals
    let ov = dir.path().join("overlap.gguf");
    let raw = make_minimal_gguf(
        32,
        &[],
        &[
            ("a", GgmlType::F32, 16, 0),
            ("b", GgmlType::F32, 16, 32), // overlaps [0..64)
        ],
        &[0u8; 128],
    );
    fs::write(&ov, raw).unwrap();
    assert!(!validate_checkpoint_path(&ov, None).unwrap().valid);
    assert!(audit_checkpoint(&ov, &AuditOptions::default()).is_err());
    assert!(extract_gguf_subset(
        &ov,
        &dir.path().join("ex2.gguf"),
        &ExtractOptions::default()
    )
    .is_err());
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 512,
        max_shrink_iters: 32,
        .. ProptestConfig::default()
    })]

    #[test]
    fn arbitrary_patch_op_sequences_never_panic_and_preserve_unique_valid_output(
        raw_ops in proptest::collection::vec((0u8..4, 0u8..6, 0u8..6, any::<u32>()), 1..12),
    ) {
        let keys = [
            "k0",
            "k1",
            "k2",
            "k3",
            "general.alignment",
            "split.count",
        ];
        let mut ops = Vec::with_capacity(raw_ops.len());
        for (kind, k1, k2, val) in raw_ops {
            let a = keys[k1 as usize].to_owned();
            let b = keys[k2 as usize].to_owned();
            match kind {
                0 => ops.push(PatchOp::Set { key: a, value: ScalarValue::U32(val) }),
                1 => ops.push(PatchOp::Set { key: a, value: ScalarValue::Str(format!("v{val}")) }),
                2 => ops.push(PatchOp::Delete { key: a }),
                _ => ops.push(PatchOp::Rename { from: a, to: b }),
            }
        }
        let spec = PatchSpec { ops, strict_types: false };
        let dir = tempdir().unwrap();
        let src = dir.path().join("s.gguf");
        let dst = dir.path().join("d.gguf");
        let raw = make_minimal_gguf(
            64,
            &[
                ("k0", ScalarValue::U32(1)),
                ("k1", ScalarValue::Str("abc".to_owned())),
                ("k2", ScalarValue::F32(1.5)),
            ],
            &[("blk.0.w", GgmlType::F32, 16, 0)],
            &[0u8; 64],
        );
        fs::write(&src, raw).unwrap();
        if let Ok(plan) = plan_checkpoint_patch(&src, Some(&dst), &spec) {
            let receipt = apply_checkpoint_patch(&src, &dst, &spec).unwrap();
            prop_assert_eq!(receipt.kv_count_after, plan.kv_count_after);
            prop_assert!(validate_checkpoint_path(&dst, None).unwrap().valid);
            let mapped = GgufMmap::open(&dst).unwrap();
            let view = mapped.view().unwrap();
            let unique: HashSet<&str> = view.kvs().iter().map(|kv| kv.key).collect();
            prop_assert_eq!(unique.len(), view.kvs().len());
        }
    }

    #[test]
    fn random_bytes_dequantizer_invariants_across_all_seven_dtypes(
        dtype_idx in 0u8..7,
        bytes in proptest::collection::vec(any::<u8>(), 210..=210),
    ) {
        let dtypes = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::Q4_0,
            GgmlType::Q8_0,
            GgmlType::Q4_K,
            GgmlType::Q6_K,
        ];
        let ty = dtypes[dtype_idx as usize];
        let (bs, ts) = ty.block_geometry();
        let mut out = [0.0f32; 256];
        let _ = dequant_block(ty, &bytes[..ts as usize], &mut out[..bs as usize]).unwrap();
        let (mut nan_c, mut inf_c, mut fin_c) = (0u64, 0u64, 0u64);
        let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
        for &v in &out[..bs as usize] {
            if v.is_nan() {
                nan_c += 1;
            } else if v.is_infinite() {
                inf_c += 1;
            } else {
                fin_c += 1;
                if v < mn { mn = v; }
                if v > mx { mx = v; }
            }
        }
        prop_assert_eq!(nan_c + inf_c + fin_c, bs);
        if fin_c > 0 {
            prop_assert!(mn <= mx);
        }
    }
}

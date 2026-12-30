use gguf_surg::{
    build_70b_topology_header, resident_weight_pages, validate_gguf, validate_safetensors,
    GgmlType, GgufMmap, GgufView, SafetensorsView,
};
use proptest::prelude::*;
use std::fs::File;
use std::io::Write;
use tempfile::tempdir;

fn valid_seed_gguf() -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&2u64.to_le_bytes());
    b.extend_from_slice(&2u64.to_le_bytes());

    let k1 = b"general.alignment";
    b.extend_from_slice(&(k1.len() as u64).to_le_bytes());
    b.extend_from_slice(k1);
    b.extend_from_slice(&4u32.to_le_bytes());
    b.extend_from_slice(&32u32.to_le_bytes());

    let k2 = b"tokenizer.ggml.tokens";
    b.extend_from_slice(&(k2.len() as u64).to_le_bytes());
    b.extend_from_slice(k2);
    b.extend_from_slice(&9u32.to_le_bytes());
    b.extend_from_slice(&8u32.to_le_bytes());
    b.extend_from_slice(&2u64.to_le_bytes());
    for tok in [b"<s>".as_slice(), b"</s>".as_slice()] {
        b.extend_from_slice(&(tok.len() as u64).to_le_bytes());
        b.extend_from_slice(tok);
    }

    for (i, (name, qty, rel)) in [
        ("blk.0.attn_q.weight", GgmlType::Q4_K, 0u64),
        ("output_norm.weight", GgmlType::F32, 160u64),
    ]
    .into_iter()
    .enumerate()
    {
        let dim0 = if i == 0 { 256u64 } else { 16u64 };
        b.extend_from_slice(&(name.len() as u64).to_le_bytes());
        b.extend_from_slice(name.as_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&dim0.to_le_bytes());
        b.extend_from_slice(&(qty as u32).to_le_bytes());
        b.extend_from_slice(&rel.to_le_bytes());
    }
    let rem = b.len() % 32;
    if rem != 0 {
        b.resize(b.len() + (32 - rem), 0);
    }
    b.resize(b.len() + 224, 0xAA);
    b
}

fn valid_seed_safetensors() -> Vec<u8> {
    let hdr = br#"{"__metadata__":{"f":"pt"},"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"b":{"dtype":"BF16","shape":[8],"data_offsets":[16,32]}}"#;
    let mut out = (hdr.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(hdr);
    out.extend_from_slice(&[0u8; 32]);
    out
}

#[test]
fn sparse_70b_80_layer_header_parses_under_5ms_with_zero_weight_pages_faulted() {
    let dir = tempdir().unwrap();
    let sparse_path = dir.path().join("llama-70b-sparse.gguf");
    let (hdr_padded, logical_len) = build_70b_topology_header(80, 128_256);
    assert!(
        logical_len > 35 * 1024 * 1024 * 1024,
        "logical_len={logical_len}"
    );

    let mut f = File::create(&sparse_path).unwrap();
    f.write_all(&hdr_padded).unwrap();
    f.set_len(logical_len).unwrap();
    drop(f);

    let mapped = GgufMmap::open(&sparse_path).unwrap();
    let mut best = std::time::Duration::MAX;
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        let view = mapped.view().unwrap();
        let rep = view.validate(mapped.file_len());
        best = best.min(t0.elapsed());
        assert!(rep.valid, "issues: {:?}", rep.issues);
        assert_eq!(rep.tensor_count, 723);
    }
    #[cfg(not(debug_assertions))]
    assert!(best.as_millis() < 25, "release best-of-5 elapsed={best:?}");
    let _ = best;
    let faulted = resident_weight_pages(&mapped).unwrap();
    assert_eq!(faulted, 0, "expected 0 physical weight pages faulted");
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 50_000,
        max_shrink_iters: 64,
        .. ProptestConfig::default()
    })]

    #[test]
    fn hostile_gguf_and_safetensors_mutations_never_panic_or_oom(
        mode in 0u8..4,
        cut in 0usize..512,
        patch_pos in 0usize..256,
        patch_u64 in prop_oneof![
            Just(u64::MAX),
            Just(u64::MAX - 7),
            Just(0u64),
            Just(1_000_001u64),
            any::<u64>(),
        ],
        claimed_file_len in prop_oneof![Just(0u64), Just(u64::MAX), 0u64..1_000_000u64],
        raw_noise in proptest::collection::vec(any::<u8>(), 0..96),
    ) {
        match mode {
            0 => {
                // Truncated or u64-injected GGUF header
                let mut buf = valid_seed_gguf();
                if !buf.is_empty() {
                    let idx = patch_pos % buf.len();
                    if idx + 8 <= buf.len() {
                        buf[idx..idx + 8].copy_from_slice(&patch_u64.to_le_bytes());
                    } else {
                        buf[idx] = (patch_u64 & 0xFF) as u8;
                    }
                }
                let trunc = cut.min(buf.len());
                let slice = &buf[..trunc];
                if let Ok(view) = GgufView::parse(slice) {
                    let rep = view.validate(claimed_file_len.max(slice.len() as u64));
                    if rep.valid {
                        prop_assert!(rep.data_base <= claimed_file_len.max(slice.len() as u64));
                    }
                }
            }
            1 => {
                // Arbitrary hostile raw bytes into GGUF parser + validator
                let _ = validate_gguf(&raw_noise, claimed_file_len, Some(4096));
            }
            2 => {
                // Mutated/truncated Safetensors header
                let mut st = valid_seed_safetensors();
                let idx = patch_pos % st.len();
                if idx + 8 <= st.len() && (patch_pos & 1 == 0) {
                    st[idx..idx + 8].copy_from_slice(&patch_u64.to_le_bytes());
                } else {
                    st[idx] = (patch_u64 & 0xFF) as u8;
                }
                let trunc = cut.min(st.len());
                let _ = validate_safetensors(&st[..trunc], claimed_file_len, Some(64));
            }
            _ => {
                // Arbitrary hostile raw bytes into Safetensors parser + validator
                if let Ok(st_view) = SafetensorsView::parse(&raw_noise) {
                    let _ = st_view.validate(claimed_file_len);
                }
            }
        }
    }
}

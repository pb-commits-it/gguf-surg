use gguf_surg::{align_up, validate_gguf, GgmlType, GgufMmap, GgufValueRef, GgufView, SurgError};
use std::io::Write;
use tempfile::NamedTempFile;

struct GgufBuilder {
    buf: Vec<u8>,
}

impl GgufBuilder {
    fn new(version: u32, tensor_count: u64, kv_count: u64) -> Self {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&version.to_le_bytes());
        buf.extend_from_slice(&tensor_count.to_le_bytes());
        buf.extend_from_slice(&kv_count.to_le_bytes());
        Self { buf }
    }
    fn push_str(&mut self, s: &str) {
        self.buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        self.buf.extend_from_slice(s.as_bytes());
    }
    fn kv_str(&mut self, key: &str, val: &str) {
        self.push_str(key);
        self.buf.extend_from_slice(&8u32.to_le_bytes());
        self.push_str(val);
    }
    fn kv_u32(&mut self, key: &str, val: u32) {
        self.push_str(key);
        self.buf.extend_from_slice(&4u32.to_le_bytes());
        self.buf.extend_from_slice(&val.to_le_bytes());
    }
    fn kv_bool(&mut self, key: &str, raw_byte: u8) {
        self.push_str(key);
        self.buf.extend_from_slice(&7u32.to_le_bytes());
        self.buf.push(raw_byte);
    }
    fn kv_str_array(&mut self, key: &str, items: &[&str]) {
        self.push_str(key);
        self.buf.extend_from_slice(&9u32.to_le_bytes());
        self.buf.extend_from_slice(&8u32.to_le_bytes());
        self.buf
            .extend_from_slice(&(items.len() as u64).to_le_bytes());
        for item in items {
            self.push_str(item);
        }
    }
    fn tensor(&mut self, name: &str, dims: &[u64], ggml_type: u32, rel_offset: u64) {
        self.push_str(name);
        self.buf
            .extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            self.buf.extend_from_slice(&d.to_le_bytes());
        }
        self.buf.extend_from_slice(&ggml_type.to_le_bytes());
        self.buf.extend_from_slice(&rel_offset.to_le_bytes());
    }
    fn pad_and_fill(mut self, alignment: usize, payload_bytes: usize) -> Vec<u8> {
        let rem = self.buf.len() % alignment;
        if rem != 0 {
            self.buf.resize(self.buf.len() + (alignment - rem), 0);
        }
        self.buf.resize(self.buf.len() + payload_bytes, 0xA5);
        self.buf
    }
}

#[test]
fn parses_and_validates_v2_and_v3_checkpoints_and_mmap() {
    for version in [2u32, 3u32] {
        let mut b = GgufBuilder::new(version, 3, 4);
        b.kv_str("general.architecture", "llama");
        b.kv_u32("general.alignment", 64);
        b.kv_bool("general.quantized", 1);
        b.kv_str_array("tokenizer.ggml.tokens", &["<s>", "</s>", "hello"]);
        // Tensor 0: Q4_K [256, 4] -> 4 blocks * 144 = 576 bytes (64-aligned: 576 % 64 == 0)
        b.tensor("blk.0.attn_q.weight", &[256, 4], GgmlType::Q4_K as u32, 0);
        // Tensor 1: IQ4_XS [256, 2] -> 2 blocks * 136 = 272 bytes; next 64-aligned offset = 576 + 320 = 896
        b.tensor(
            "blk.0.ffn_down.weight",
            &[256, 2],
            GgmlType::IQ4_XS as u32,
            576,
        );
        // Tensor 2: BF16 [128] -> 256 bytes at rel_offset 896 (end = 1152)
        b.tensor("output_norm.weight", &[128], GgmlType::BF16 as u32, 896);

        let bytes = b.pad_and_fill(64, 1152);
        let view = GgufView::parse(&bytes).expect("valid GGUF should parse");
        assert_eq!(view.version(), version);
        assert_eq!(view.alignment(), 64);
        assert!(matches!(
            view.get_kv("general.architecture"),
            Some(GgufValueRef::Str("llama"))
        ));
        assert_eq!(view.tensors().len(), 3);

        let report = view.validate(bytes.len() as u64);
        assert!(report.valid, "issues: {:?}", report.issues);
        assert_eq!(report.total_tensor_bytes, 576 + 272 + 256);

        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(&bytes).unwrap();
        let mapped = GgufMmap::open(tmp.path()).expect("mmap open");
        let mview = mapped.view().expect("mmap view");
        assert!(mview.validate(mapped.file_len()).valid);
    }
}

#[test]
fn covers_full_ggml_type_block_table_and_rejects_deprecated_or_unknown() {
    let cases = [
        (0, GgmlType::F32, 1, 4),
        (1, GgmlType::F16, 1, 2),
        (2, GgmlType::Q4_0, 32, 18),
        (8, GgmlType::Q8_0, 32, 34),
        (12, GgmlType::Q4_K, 256, 144),
        (14, GgmlType::Q6_K, 256, 210),
        (15, GgmlType::Q8_K, 256, 292),
        (19, GgmlType::IQ1_S, 256, 50),
        (23, GgmlType::IQ4_XS, 256, 136),
        (30, GgmlType::BF16, 1, 2),
        (34, GgmlType::TQ1_0, 256, 54),
        (39, GgmlType::MXFP4, 32, 17),
    ];
    for (raw, expected, bs, ts) in cases {
        let ty = GgmlType::from_u32(raw).unwrap();
        assert_eq!(ty, expected);
        assert_eq!(ty.block_geometry(), (bs, ts));
    }
    assert!(matches!(
        GgmlType::from_u32(4),
        Err(SurgError::DeprecatedGgmlType(4))
    ));
    assert!(matches!(
        GgmlType::from_u32(999),
        Err(SurgError::UnknownGgmlType(999))
    ));
    assert_eq!(align_up(70, 32).unwrap(), 96);
}

#[test]
fn rejects_unaligned_offsets_block_remainder_overlap_and_page_align() {
    // 1. Unaligned tensor rel_offset (16 not divisible by default 32)
    let mut b1 = GgufBuilder::new(3, 1, 0);
    b1.tensor("w", &[32], GgmlType::F32 as u32, 16);
    let bytes1 = b1.pad_and_fill(32, 256);
    let rep1 = validate_gguf(&bytes1, bytes1.len() as u64, None).unwrap();
    assert!(!rep1.valid);
    assert!(rep1.issues.iter().any(|i| i.code == "UNALIGNED_TENSOR"));

    // 2. ne[0] % block_size != 0 (Q4_K requires multiple of 256)
    let mut b2 = GgufBuilder::new(3, 1, 0);
    b2.tensor("bad_q4k", &[250, 2], GgmlType::Q4_K as u32, 0);
    let bytes2 = b2.pad_and_fill(32, 1024);
    let rep2 = validate_gguf(&bytes2, bytes2.len() as u64, None).unwrap();
    assert!(!rep2.valid);
    assert!(rep2.issues.iter().any(|i| i.code == "BLOCK_SIZE_MISMATCH"));

    // 3. Overlapping tensors + strict page-align 4096 failure
    let mut b3 = GgufBuilder::new(3, 2, 0);
    b3.tensor("t0", &[64], GgmlType::F32 as u32, 0); // 256 bytes [0..256)
    b3.tensor("t1", &[64], GgmlType::F32 as u32, 128); // overlaps [128..384)
    let bytes3 = b3.pad_and_fill(32, 512);
    let rep3 = validate_gguf(&bytes3, bytes3.len() as u64, Some(4096)).unwrap();
    assert!(!rep3.valid);
    assert!(rep3.issues.iter().any(|i| i.code == "TENSOR_OVERLAP"));
    assert!(rep3
        .issues
        .iter()
        .any(|i| i.code == "PAGE_ALIGNMENT_MISMATCH"));
}

#[test]
fn rejects_u64_max_overflows_dos_counts_and_invalid_bool() {
    // DoS tensor_count = u64::MAX
    let b_dos = GgufBuilder::new(3, u64::MAX, 0);
    assert!(matches!(
        GgufView::parse(&b_dos.buf),
        Err(SurgError::CountExceedsCap { .. })
    ));

    // Dimension product u64::MAX overflow in validate_gguf
    let mut b_ovf = GgufBuilder::new(3, 1, 0);
    b_ovf.tensor("ovf", &[256, u64::MAX], GgmlType::Q8_K as u32, 0);
    let bytes_ovf = b_ovf.pad_and_fill(32, 64);
    let rep_ovf = validate_gguf(&bytes_ovf, bytes_ovf.len() as u64, None).unwrap();
    assert!(!rep_ovf.valid);
    assert!(rep_ovf
        .issues
        .iter()
        .any(|i| i.code == "ARITHMETIC_OVERFLOW"));

    // Offset u64::MAX addition overflow
    let mut b_off = GgufBuilder::new(3, 1, 0);
    b_off.tensor("off", &[8], GgmlType::F32 as u32, u64::MAX - 7);
    let bytes_off = b_off.pad_and_fill(32, 64);
    let rep_off = validate_gguf(&bytes_off, bytes_off.len() as u64, None).unwrap();
    assert!(!rep_off.valid);
    assert!(rep_off
        .issues
        .iter()
        .any(|i| i.code == "ARITHMETIC_OVERFLOW"));

    // Invalid BOOL byte (2)
    let mut b_bool = GgufBuilder::new(3, 0, 1);
    b_bool.kv_bool("bad.bool", 2);
    assert!(matches!(
        GgufView::parse(&b_bool.buf),
        Err(SurgError::InvalidBoolByte(2))
    ));
}

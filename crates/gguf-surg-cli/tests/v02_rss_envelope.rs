mod support;

use gguf_surg::GgmlType;
use serde_json::{json, Map, Value};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use support::{assert_rss_within_limit, run_cli_and_measure_peak_rss};
use tempfile::tempdir;

const COMPACT_RSS_LIMIT: u64 = 16 * 1024 * 1024;
const MULTI_MIB_RSS_LIMIT: u64 = 32 * 1024 * 1024;
const ALIGN: u32 = 64;

fn write_counted(out: &mut BufWriter<File>, written: &mut u64, buf: &[u8]) {
    out.write_all(buf).unwrap();
    *written += buf.len() as u64;
}

fn write_gguf_str(out: &mut BufWriter<File>, written: &mut u64, s: &[u8]) {
    write_counted(out, written, &(s.len() as u64).to_le_bytes());
    write_counted(out, written, s);
}

/// Builds a compact `< 4 KiB` header dense multi-dtype GGUF (`66.125 MiB` across `F32`, `F16`,
/// `BF16`, and `Q8_0`) and a mathematically equivalent Safetensors file (`F32`, `F16`, `BF16`) for
/// `audit`, `extract`, `patch --plan`, and `equiv --mode dequant`.
fn build_compact_64mib_pair(gguf_path: &Path, st_path: &Path) {
    let f32_bytes: usize = 16 * 1024 * 1024; // 4,194,304 elems
    let f16_bytes: usize = 16 * 1024 * 1024; // 8,388,608 elems
    let bf16_bytes: usize = 16 * 1024 * 1024; // 8,388,608 elems
    let q8_blocks: usize = 65_536; // 2,097,152 elems -> 2,228,224 B Q8_0 (divisible by 64), 8 MiB F32
    let q8_bytes: usize = q8_blocks * 34;
    let q8_f32_bytes: usize = q8_blocks * 32 * 4;

    let specs: [(&str, &str, GgmlType, &str, u64, usize, usize); 5] = [
        (
            "blk.0.attn_q.weight",
            "model.layers.0.self_attn.q_proj.weight",
            GgmlType::F32,
            "F32",
            (f32_bytes / 4) as u64,
            f32_bytes,
            f32_bytes,
        ),
        (
            "blk.0.attn_k.weight",
            "model.layers.0.self_attn.k_proj.weight",
            GgmlType::F16,
            "F16",
            (f16_bytes / 2) as u64,
            f16_bytes,
            f16_bytes,
        ),
        (
            "blk.1.attn_q.weight",
            "model.layers.1.self_attn.q_proj.weight",
            GgmlType::BF16,
            "BF16",
            (bf16_bytes / 2) as u64,
            bf16_bytes,
            bf16_bytes,
        ),
        (
            "blk.1.attn_k.weight",
            "model.layers.1.self_attn.k_proj.weight",
            GgmlType::F32,
            "F32",
            (f32_bytes / 4) as u64,
            f32_bytes,
            f32_bytes,
        ),
        (
            "blk.1.ffn_down.weight",
            "model.layers.1.mlp.down_proj.weight",
            GgmlType::Q8_0,
            "F32",
            (q8_blocks * 32) as u64,
            q8_bytes,
            q8_f32_bytes,
        ),
    ];

    let mut f32_chunk = vec![0u8; 64 * 1024];
    for (idx, slot) in f32_chunk.chunks_exact_mut(4).enumerate() {
        let v = ((idx % 127) as f32 - 63.0) * 0.015_625;
        slot.copy_from_slice(&v.to_le_bytes());
    }
    let mut f16_chunk = vec![0u8; 64 * 1024];
    let f16_pat: [u16; 4] = [0x3C00, 0x4000, 0xBC00, 0x3800];
    for (idx, slot) in f16_chunk.chunks_exact_mut(2).enumerate() {
        slot.copy_from_slice(&f16_pat[idx % 4].to_le_bytes());
    }
    let mut bf16_chunk = vec![0u8; 64 * 1024];
    let bf16_pat: [u16; 4] = [0x3F80, 0x4000, 0xBF80, 0x3F00];
    for (idx, slot) in bf16_chunk.chunks_exact_mut(2).enumerate() {
        slot.copy_from_slice(&bf16_pat[idx % 4].to_le_bytes());
    }
    let mut q8_blk = [1u8; 34]; // d = 1.0 (0x3C00), qs = [1i8; 32] -> exact 1.0f32
    q8_blk[0] = 0x00;
    q8_blk[1] = 0x3C;
    let q8_chunk: Vec<u8> = q8_blk.repeat(1024); // 34 KiB per chunk
    let mut ones_f32_chunk = vec![0u8; 64 * 1024];
    for slot in ones_f32_chunk.chunks_exact_mut(4) {
        slot.copy_from_slice(&1.0f32.to_le_bytes());
    }

    // 1. GGUF v3 compact header (< 1 KiB) + 66.125 MiB dense multi-dtype payload
    {
        let f = File::create(gguf_path).unwrap();
        let mut w = BufWriter::with_capacity(64 * 1024, f);
        let mut written = 0u64;
        write_counted(&mut w, &mut written, b"GGUF");
        write_counted(&mut w, &mut written, &3u32.to_le_bytes());
        write_counted(&mut w, &mut written, &(specs.len() as u64).to_le_bytes());
        write_counted(&mut w, &mut written, &3u64.to_le_bytes());

        write_gguf_str(&mut w, &mut written, b"general.architecture");
        write_counted(&mut w, &mut written, &8u32.to_le_bytes());
        write_gguf_str(&mut w, &mut written, b"llama");

        write_gguf_str(&mut w, &mut written, b"general.alignment");
        write_counted(&mut w, &mut written, &4u32.to_le_bytes());
        write_counted(&mut w, &mut written, &ALIGN.to_le_bytes());

        write_gguf_str(&mut w, &mut written, b"llama.block_count");
        write_counted(&mut w, &mut written, &4u32.to_le_bytes());
        write_counted(&mut w, &mut written, &2u32.to_le_bytes());

        let mut rel = 0u64;
        for &(g_name, _, qty, _, elems, g_len, _) in &specs {
            assert_eq!(rel % (ALIGN as u64), 0);
            write_gguf_str(&mut w, &mut written, g_name.as_bytes());
            write_counted(&mut w, &mut written, &1u32.to_le_bytes());
            write_counted(&mut w, &mut written, &elems.to_le_bytes());
            write_counted(&mut w, &mut written, &(qty as u32).to_le_bytes());
            write_counted(&mut w, &mut written, &rel.to_le_bytes());
            rel += g_len as u64;
        }
        let rem = (written as usize) % (ALIGN as usize);
        if rem != 0 {
            let pad = vec![0u8; (ALIGN as usize) - rem];
            write_counted(&mut w, &mut written, &pad);
        }
        assert!(
            written < 4096,
            "compact header expected < 4 KiB, got {written}"
        );
        assert!(
            rel >= 64 * 1024 * 1024,
            "expected >= 64 MiB payload, got {rel}"
        );

        for &(_, _, qty, _, _, g_len, _) in &specs {
            match qty {
                GgmlType::F32 => {
                    for _ in 0..(g_len / f32_chunk.len()) {
                        w.write_all(&f32_chunk).unwrap();
                    }
                }
                GgmlType::F16 => {
                    for _ in 0..(g_len / f16_chunk.len()) {
                        w.write_all(&f16_chunk).unwrap();
                    }
                }
                GgmlType::BF16 => {
                    for _ in 0..(g_len / bf16_chunk.len()) {
                        w.write_all(&bf16_chunk).unwrap();
                    }
                }
                GgmlType::Q8_0 => {
                    for _ in 0..(q8_blocks / 1024) {
                        w.write_all(&q8_chunk).unwrap();
                    }
                }
                _ => unreachable!(),
            }
        }
        w.flush().unwrap();
    }

    // 2. Matching Safetensors file (exact dequant equivalence across F32, F16, BF16, and Q8_0->F32)
    {
        let mut root = Map::new();
        let mut off = 0u64;
        for &(_, hf_name, _, st_dt, elems, _, st_len) in &specs {
            let end = off + st_len as u64;
            root.insert(
                hf_name.to_owned(),
                json!({ "dtype": st_dt, "shape": [elems], "data_offsets": [off, end] }),
            );
            off = end;
        }
        let hdr_bytes = serde_json::to_vec(&Value::Object(root)).unwrap();
        let f = File::create(st_path).unwrap();
        let mut w = BufWriter::with_capacity(64 * 1024, f);
        w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .unwrap();
        w.write_all(&hdr_bytes).unwrap();
        for &(_, _, qty, _, _, _, st_len) in &specs {
            match qty {
                GgmlType::F32 => {
                    for _ in 0..(st_len / f32_chunk.len()) {
                        w.write_all(&f32_chunk).unwrap();
                    }
                }
                GgmlType::F16 => {
                    for _ in 0..(st_len / f16_chunk.len()) {
                        w.write_all(&f16_chunk).unwrap();
                    }
                }
                GgmlType::BF16 => {
                    for _ in 0..(st_len / bf16_chunk.len()) {
                        w.write_all(&bf16_chunk).unwrap();
                    }
                }
                GgmlType::Q8_0 => {
                    for _ in 0..(st_len / ones_f32_chunk.len()) {
                        w.write_all(&ones_f32_chunk).unwrap();
                    }
                }
                _ => unreachable!(),
            }
        }
        w.flush().unwrap();
    }
}

/// Builds a `10.0 MiB` vocabulary-header GGUF (`655,360` tokens + `16 MiB` dense payload).
fn build_10mib_header_gguf(path: &Path) {
    let vocab_tokens: u64 = 655_360;
    let tensor_bytes: usize = 8 * 1024 * 1024;
    let elems: u64 = (tensor_bytes / 4) as u64;

    let f = File::create(path).unwrap();
    let mut w = BufWriter::with_capacity(64 * 1024, f);
    let mut written = 0u64;
    write_counted(&mut w, &mut written, b"GGUF");
    write_counted(&mut w, &mut written, &3u32.to_le_bytes());
    write_counted(&mut w, &mut written, &2u64.to_le_bytes());
    write_counted(&mut w, &mut written, &3u64.to_le_bytes());

    write_gguf_str(&mut w, &mut written, b"general.architecture");
    write_counted(&mut w, &mut written, &8u32.to_le_bytes());
    write_gguf_str(&mut w, &mut written, b"llama");

    write_gguf_str(&mut w, &mut written, b"general.alignment");
    write_counted(&mut w, &mut written, &4u32.to_le_bytes());
    write_counted(&mut w, &mut written, &ALIGN.to_le_bytes());

    write_gguf_str(&mut w, &mut written, b"tokenizer.ggml.tokens");
    write_counted(&mut w, &mut written, &9u32.to_le_bytes());
    write_counted(&mut w, &mut written, &8u32.to_le_bytes());
    write_counted(&mut w, &mut written, &vocab_tokens.to_le_bytes());
    for idx in 0..vocab_tokens {
        let mut tok = *b"t0000000";
        let mut n = idx;
        for slot in (1..8).rev() {
            tok[slot] = b'0' + (n % 10) as u8;
            n /= 10;
        }
        write_gguf_str(&mut w, &mut written, &tok);
    }

    for (i, name) in ["blk.0.weight", "blk.1.weight"].iter().enumerate() {
        let rel = (i * tensor_bytes) as u64;
        write_gguf_str(&mut w, &mut written, name.as_bytes());
        write_counted(&mut w, &mut written, &1u32.to_le_bytes());
        write_counted(&mut w, &mut written, &elems.to_le_bytes());
        write_counted(&mut w, &mut written, &(GgmlType::F32 as u32).to_le_bytes());
        write_counted(&mut w, &mut written, &rel.to_le_bytes());
    }
    let rem = (written as usize) % (ALIGN as usize);
    if rem != 0 {
        let pad = vec![0u8; (ALIGN as usize) - rem];
        write_counted(&mut w, &mut written, &pad);
    }
    assert!(written >= 10 * 1024 * 1024);

    let mut chunk = vec![0u8; 64 * 1024];
    for chunk_f in chunk.chunks_exact_mut(4) {
        chunk_f.copy_from_slice(&1.0f32.to_le_bytes());
    }
    for _ in 0..2 {
        for _ in 0..(tensor_bytes / chunk.len()) {
            w.write_all(&chunk).unwrap();
        }
    }
    w.flush().unwrap();
}

#[test]
fn v02_streaming_commands_stay_within_documented_rss_envelopes_with_negative_control() {
    let dir = tempdir().unwrap();
    let gguf_64m = dir.path().join("compact64m.gguf");
    let st_64m = dir.path().join("compact64m.safetensors");
    build_compact_64mib_pair(&gguf_64m, &st_64m);

    // 1. Compact-header 66.125 MiB dense multi-dtype checkpoint: audit, extract, patch --plan, equiv < 16 MiB
    let audit_rss = run_cli_and_measure_peak_rss(&["audit", gguf_64m.to_str().unwrap(), "--json"]);
    let extracted = dir.path().join("extracted64m.gguf");
    let extract_rss = run_cli_and_measure_peak_rss(&[
        "extract",
        gguf_64m.to_str().unwrap(),
        "--layers",
        "0",
        "-o",
        extracted.to_str().unwrap(),
    ]);
    let plan_rss = run_cli_and_measure_peak_rss(&[
        "patch",
        gguf_64m.to_str().unwrap(),
        "--plan",
        "--set",
        "custom.note=dry-run-rss-check",
        "--json",
    ]);
    let equiv_rss = run_cli_and_measure_peak_rss(&[
        "equiv",
        gguf_64m.to_str().unwrap(),
        st_64m.to_str().unwrap(),
        "--mode",
        "dequant",
        "--json",
    ]);

    // 2. 10.0 MiB vocabulary-header checkpoint: audit and extract <= 32 MiB
    let vocab_10m = dir.path().join("vocab10m.gguf");
    build_10mib_header_gguf(&vocab_10m);
    let vocab_audit_rss =
        run_cli_and_measure_peak_rss(&["audit", vocab_10m.to_str().unwrap(), "--json"]);
    let vocab_ext = dir.path().join("vocab10m_ext.gguf");
    let vocab_extract_rss = run_cli_and_measure_peak_rss(&[
        "extract",
        vocab_10m.to_str().unwrap(),
        "--layers",
        "0",
        "-o",
        vocab_ext.to_str().unwrap(),
    ]);

    if let (Some(a), Some(ex), Some(pl), Some(eq), Some(va), Some(vex)) = (
        audit_rss,
        extract_rss,
        plan_rss,
        equiv_rss,
        vocab_audit_rss,
        vocab_extract_rss,
    ) {
        // Negative control (A14): 1 KiB ceiling MUST fail deterministically!
        assert!(
            assert_rss_within_limit(a, 1024, "negative-control").is_err(),
            "1 KiB negative-control RSS ceiling must trip"
        );

        let to_mib = |b: u64| (b as f64) / (1024.0 * 1024.0);
        eprintln!(
            "v0.2 compact-header 66.1 MiB multi-dtype RSS (wait4): audit={:.2} MiB, extract={:.2} MiB, patch_plan={:.2} MiB, equiv={:.2} MiB (limit < 16.00 MiB)",
            to_mib(a),
            to_mib(ex),
            to_mib(pl),
            to_mib(eq),
        );
        eprintln!(
            "v0.2 10.0 MiB header RSS (wait4): audit={:.2} MiB, extract={:.2} MiB (limit <= 32.00 MiB)",
            to_mib(va),
            to_mib(vex),
        );

        assert_rss_within_limit(a, COMPACT_RSS_LIMIT - 1, "compact-64m audit").unwrap();
        assert_rss_within_limit(ex, COMPACT_RSS_LIMIT - 1, "compact-64m extract").unwrap();
        assert_rss_within_limit(pl, COMPACT_RSS_LIMIT - 1, "compact-64m patch --plan").unwrap();
        assert_rss_within_limit(eq, COMPACT_RSS_LIMIT - 1, "compact-64m equiv").unwrap();
        assert_rss_within_limit(va, MULTI_MIB_RSS_LIMIT, "10m-header audit").unwrap();
        assert_rss_within_limit(vex, MULTI_MIB_RSS_LIMIT, "10m-header extract").unwrap();
    }
}

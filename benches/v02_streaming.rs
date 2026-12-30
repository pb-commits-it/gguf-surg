use criterion::{black_box, criterion_group, criterion_main, Criterion};
use gguf_surg::{
    audit_checkpoint, build_70b_topology_header, extract_gguf_subset, parse_layer_spec,
    parse_patch_dsl, plan_checkpoint_patch, resident_weight_pages, verify_checkpoint_equivalence,
    AuditOptions, EquivMode, EquivOptions, ExtractOptions, GgmlType, GgufMmap,
};
use serde_json::{json, Map, Value};
use std::fs::{self, File};
use std::io::Write;
use tempfile::tempdir;

fn build_mixed_quant_gguf(layers: u32) -> Vec<u8> {
    let align = 64usize;
    let mut hdr = Vec::new();
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    let mut specs: Vec<(String, GgmlType, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut q4k_blk = [0x35u8; 144];
    q4k_blk[0..2].copy_from_slice(&[0x00, 0x3C]);
    q4k_blk[2..4].copy_from_slice(&[0x00, 0x38]);
    q4k_blk[4] = 2;
    q4k_blk[8] = 3;
    let mut q6k_blk = [0x22u8; 210];
    q6k_blk[192] = 2;
    q6k_blk[208..210].copy_from_slice(&[0x00, 0x38]);
    let f32_vec: Vec<u8> = (0..4096)
        .flat_map(|i| (((i % 31) as f32) * 0.0625).to_le_bytes())
        .collect();
    let q4k_payload: Vec<u8> = q4k_blk.repeat(256); // 65,536 elems
    let q6k_payload: Vec<u8> = q6k_blk.repeat(256); // 65,536 elems

    for l in 0..layers {
        specs.push((
            format!("blk.{l}.attn_norm.weight"),
            GgmlType::F32,
            vec![4096],
            f32_vec.clone(),
        ));
        specs.push((
            format!("blk.{l}.attn_q.weight"),
            GgmlType::Q4_K,
            vec![256, 256],
            q4k_payload.clone(),
        ));
        specs.push((
            format!("blk.{l}.ffn_down.weight"),
            GgmlType::Q6_K,
            vec![256, 256],
            q6k_payload.clone(),
        ));
    }

    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(specs.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&3u64.to_le_bytes());

    push_str(&mut hdr, "general.architecture");
    hdr.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut hdr, "llama");

    push_str(&mut hdr, "general.alignment");
    hdr.extend_from_slice(&4u32.to_le_bytes());
    hdr.extend_from_slice(&(align as u32).to_le_bytes());

    push_str(&mut hdr, "llama.block_count");
    hdr.extend_from_slice(&4u32.to_le_bytes());
    hdr.extend_from_slice(&layers.to_le_bytes());

    let mut rel = 0u64;
    let mut offs = Vec::new();
    for (name, qty, dims, payload) in &specs {
        push_str(&mut hdr, name);
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&(*qty as u32).to_le_bytes());
        hdr.extend_from_slice(&rel.to_le_bytes());
        offs.push(rel);
        rel = (rel + payload.len() as u64 + align as u64 - 1) & !(align as u64 - 1);
    }
    let rem = hdr.len() % align;
    if rem != 0 {
        hdr.resize(hdr.len() + (align - rem), 0);
    }
    let db = hdr.len();
    hdr.resize(db + rel as usize, 0);
    for (off, (_, _, _, payload)) in offs.into_iter().zip(specs.iter()) {
        let s = db + off as usize;
        hdr[s..s + payload.len()].copy_from_slice(payload);
    }
    hdr
}

fn build_equiv_f32_pair(dir: &std::path::Path) -> (std::path::PathBuf, std::path::PathBuf) {
    let elems = 262_144usize; // 1.0 MiB F32 per tensor * 4 tensors = 4.0 MiB
    let payload: Vec<u8> = (0..elems)
        .flat_map(|i| (((i % 64) as f32 - 31.5) * 0.031_25).to_le_bytes())
        .collect();
    let names = [
        (
            "blk.0.attn_q.weight",
            "model.layers.0.self_attn.q_proj.weight",
        ),
        (
            "blk.0.attn_k.weight",
            "model.layers.0.self_attn.k_proj.weight",
        ),
        (
            "blk.0.attn_v.weight",
            "model.layers.0.self_attn.v_proj.weight",
        ),
        (
            "blk.0.attn_output.weight",
            "model.layers.0.self_attn.o_proj.weight",
        ),
    ];

    let g_path = dir.join("equiv.gguf");
    let mut g = Vec::new();
    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };
    g.extend_from_slice(b"GGUF");
    g.extend_from_slice(&3u32.to_le_bytes());
    g.extend_from_slice(&(names.len() as u64).to_le_bytes());
    g.extend_from_slice(&2u64.to_le_bytes());
    push_str(&mut g, "general.architecture");
    g.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut g, "llama");
    push_str(&mut g, "general.alignment");
    g.extend_from_slice(&4u32.to_le_bytes());
    g.extend_from_slice(&64u32.to_le_bytes());
    for (i, (gn, _)) in names.iter().enumerate() {
        push_str(&mut g, gn);
        g.extend_from_slice(&1u32.to_le_bytes());
        g.extend_from_slice(&(elems as u64).to_le_bytes());
        g.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
        g.extend_from_slice(&((i * payload.len()) as u64).to_le_bytes());
    }
    let rem = g.len() % 64;
    if rem != 0 {
        g.resize(g.len() + (64 - rem), 0);
    }
    for _ in 0..names.len() {
        g.extend_from_slice(&payload);
    }
    fs::write(&g_path, g).unwrap();

    let st_path = dir.join("equiv.safetensors");
    let mut root = Map::new();
    for (i, (_, hfn)) in names.iter().enumerate() {
        let s = (i * payload.len()) as u64;
        root.insert(
            (*hfn).to_owned(),
            json!({ "dtype": "F32", "shape": [elems], "data_offsets": [s, s + payload.len() as u64] }),
        );
    }
    let hb = serde_json::to_vec(&Value::Object(root)).unwrap();
    let mut sf = File::create(&st_path).unwrap();
    sf.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
    sf.write_all(&hb).unwrap();
    for _ in 0..names.len() {
        sf.write_all(&payload).unwrap();
    }
    (g_path, st_path)
}

fn bench_v02_streaming(c: &mut Criterion) {
    let dir = tempdir().expect("bench tempdir");

    // 1. patch --plan on 41.89 GiB sparse 70B GGUF (zero weight reads, 0 mincore faulted pages)
    let sparse_70b = dir.path().join("llama3-70b-80l-128kvocab.gguf");
    let (hdr_full, len_full) = build_70b_topology_header(80, 128_256);
    {
        let mut f = File::create(&sparse_70b).unwrap();
        f.write_all(&hdr_full).unwrap();
        f.set_len(len_full).unwrap();
    }
    let spec = parse_patch_dsl(
        "set tokenizer.chat_template : str = {% for m in messages %}{{ m.content }}{% endfor %}\n\
         set llama.rope.freq_base : f32 = 500000.0\n",
        None,
    )
    .unwrap();
    let plan_check = plan_checkpoint_patch(&sparse_70b, None, &spec).unwrap();
    assert_eq!(plan_check.kv_count_after, 10);
    let check_map = GgufMmap::open(&sparse_70b).unwrap();
    assert_eq!(resident_weight_pages(&check_map).unwrap(), 0);
    drop(check_map);

    c.bench_function("patch_plan_70b_80layer_128k_vocab", |b| {
        b.iter(|| {
            let p = plan_checkpoint_patch(black_box(&sparse_70b), None, black_box(&spec)).unwrap();
            black_box(p.new_data_base)
        });
    });

    // 2. Streaming audit on mixed-quant (F32 + Q4_K + Q6_K) checkpoint
    let mixed_path = dir.path().join("mixed_quant.gguf");
    fs::write(&mixed_path, build_mixed_quant_gguf(4)).unwrap();
    let audit_opts = AuditOptions::default();
    c.bench_function("audit_streaming_mixed_quants", |b| {
        b.iter(|| {
            let rep = audit_checkpoint(black_box(&mixed_path), black_box(&audit_opts)).unwrap();
            assert!(rep.healthy);
            black_box(rep.audited_tensors)
        });
    });

    // 3. Streaming extract subset
    let ext_out = dir.path().join("subset.gguf");
    let ext_opts = ExtractOptions {
        layers: Some(parse_layer_spec("0..2").unwrap()),
        ..Default::default()
    };
    c.bench_function("extract_streaming_layer_subset", |b| {
        b.iter(|| {
            let r = extract_gguf_subset(
                black_box(&mixed_path),
                black_box(&ext_out),
                black_box(&ext_opts),
            )
            .unwrap();
            black_box(r.extracted_bytes)
        });
    });

    // 4. Streaming cross-format dequant equivalence
    let (eq_g, eq_st) = build_equiv_f32_pair(dir.path());
    let eq_opts = EquivOptions {
        mode: EquivMode::Dequant,
        ..Default::default()
    };
    c.bench_function("equiv_cross_format_dequant", |b| {
        b.iter(|| {
            let r = verify_checkpoint_equivalence(
                black_box(&eq_g),
                black_box(&eq_st),
                black_box(&eq_opts),
            )
            .unwrap();
            assert!(r.equivalent);
            black_box(r.matched_tensors)
        });
    });
}

criterion_group!(benches, bench_v02_streaming);
criterion_main!(benches);

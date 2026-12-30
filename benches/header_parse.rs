use criterion::{black_box, criterion_group, criterion_main, Criterion};
use gguf_surg::{
    build_70b_topology_header, resident_weight_pages, validate_safetensors_index, GgufMmap,
};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use tempfile::tempdir;

fn bench_sparse_70b_headers(c: &mut Criterion) {
    let dir = tempdir().expect("bench tempdir");

    // 1. Full 80-layer 70B GGUF v3 with 128,256-token vocab (2.00 MiB header, 41.89 GiB sparse weights)
    let gguf_full_path = dir.path().join("llama3-70b-80l-128kvocab.gguf");
    let (hdr_full, len_full) = build_70b_topology_header(80, 128_256);
    {
        let mut f = File::create(&gguf_full_path).unwrap();
        f.write_all(&hdr_full).unwrap();
        f.set_len(len_full).unwrap();
    }
    let check_map = GgufMmap::open(&gguf_full_path).unwrap();
    assert_eq!(resident_weight_pages(&check_map).unwrap(), 0);
    drop(check_map);

    c.bench_function("gguf_70b_80layer_128k_vocab_mmap_parse_validate", |b| {
        b.iter(|| {
            let mapped = GgufMmap::open(black_box(&gguf_full_path)).unwrap();
            let view = mapped.view().unwrap();
            let rep = view.validate(mapped.file_len());
            assert!(rep.valid);
            black_box(rep.total_tensor_bytes)
        });
    });

    // 2. 80-layer 70B GGUF v3 tensor-table-only header (42.6 KiB header, 41.89 GiB sparse weights)
    let gguf_compact_path = dir.path().join("llama3-70b-80l-compact.gguf");
    let (hdr_compact, len_compact) = build_70b_topology_header(80, 0);
    {
        let mut f = File::create(&gguf_compact_path).unwrap();
        f.write_all(&hdr_compact).unwrap();
        f.set_len(len_compact).unwrap();
    }
    c.bench_function("gguf_70b_80layer_compact_mmap_parse_validate", |b| {
        b.iter(|| {
            let mapped = GgufMmap::open(black_box(&gguf_compact_path)).unwrap();
            let view = mapped.view().unwrap();
            let rep = view.validate(mapped.file_len());
            assert!(rep.valid);
            black_box(rep.total_tensor_bytes)
        });
    });

    // 3. 80-layer 70B sharded Safetensors (8 sparse shards + model.safetensors.index.json)
    let st_dir = dir.path().join("st-70b");
    std::fs::create_dir_all(&st_dir).unwrap();
    let mut weight_map = BTreeMap::new();
    let mut total_st_bytes = 0u64;
    for shard_idx in 0..8u32 {
        let sname = format!("model-{:05}-of-00008.safetensors", shard_idx + 1);
        let mut root = Map::new();
        let mut off = 0u64;
        for local_l in 0..10u32 {
            let l = shard_idx * 10 + local_l;
            for (suffix, shape) in [
                ("self_attn.q_proj.weight", vec![8192u64, 8192]),
                ("self_attn.k_proj.weight", vec![1024, 8192]),
                ("self_attn.v_proj.weight", vec![1024, 8192]),
                ("self_attn.o_proj.weight", vec![8192, 8192]),
                ("mlp.gate_proj.weight", vec![28672, 8192]),
                ("mlp.up_proj.weight", vec![28672, 8192]),
                ("mlp.down_proj.weight", vec![8192, 28672]),
            ] {
                let tname = format!("model.layers.{l}.{suffix}");
                let sz = shape[0] * shape[1] * 2;
                root.insert(
                    tname.clone(),
                    json!({ "dtype": "BF16", "shape": shape, "data_offsets": [off, off + sz] }),
                );
                weight_map.insert(tname, sname.clone());
                off += sz;
            }
        }
        total_st_bytes += off;
        let hdr_bytes = serde_json::to_vec(&Value::Object(root)).unwrap();
        let spath = st_dir.join(&sname);
        let mut sf = File::create(&spath).unwrap();
        sf.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .unwrap();
        sf.write_all(&hdr_bytes).unwrap();
        sf.set_len(8 + hdr_bytes.len() as u64 + off).unwrap();
    }
    let idx_path = st_dir.join("model.safetensors.index.json");
    std::fs::write(
        &idx_path,
        serde_json::to_vec_pretty(&json!({
            "metadata": { "total_size": total_st_bytes },
            "weight_map": weight_map,
        }))
        .unwrap(),
    )
    .unwrap();

    c.bench_function("safetensors_70b_8shard_index_validate", |b| {
        b.iter(|| {
            let rep = validate_safetensors_index(black_box(&idx_path), None).unwrap();
            assert!(rep.valid);
            black_box(rep.total_tensor_bytes)
        });
    });
}

criterion_group!(benches, bench_sparse_70b_headers);
criterion_main!(benches);

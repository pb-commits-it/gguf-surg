# gguf-surg

Zero-copy **GGUF v2/v3** and **Safetensors** header validator, cross-format structural diff engine, and bounded-payload-RSS (`8 MiB` streaming weight buffer + `O(header)` metadata overhead; `< 16 MiB` measured on compact-header `1.00 GiB` checkpoints) checkpoint surgeon in Rust, with a standalone CLI (`gguf-surg`) and `abi3` Python wheel (`gguf_surg`, Python `3.10+`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/gguf-surg-plate-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/gguf-surg-plate.svg">
  <img alt="gguf-surg zero-copy header memory map, invariant traps, and measured CPU latency and RSS charts" src="assets/gguf-surg-plate.svg" width="100%">
</picture>

## Why This Exists

Editing a `tokenizer.chat_template`, auditing quantization mixes across layers (`Q4_K_M` vs `Q6_K`), or re-sharding a `70B` checkpoint in Python typically deserializes tens of gigabytes of weights into RAM or relies on permissive parsers that miss subtle binary corruption. `gguf-surg` separates header inspection from weight I/O:

- **Zero weight reads on inspection, validation, and diffing:** `GgufMmap` maps the file read-only, bounds `header_end` during open without self-referential `unsafe` lifetime casts, and borrows `&mmap[..header_end]`. On a `41.89 GiB` `80`-layer `70B` GGUF v3 layout (`723` tensors + `128,256`-token vocabulary), OS `mincore(2)` confirms **`0 / 10,981,276` physical `4 KiB` weight pages faulted**.
- **Strict structural and security invariants:** Overflow-checked `u64` sizing across all `32` `GgmlType` quantization block geometries (`F32..BF16`, `Q4_0..Q8_K`, `IQ1_S..IQ4_XS`, `TQ1_0/TQ2_0`, `MXFP4`), custom `serde::de::Visitor` maps rejecting duplicate JSON keys in Safetensors headers and `model.safetensors.index.json`, exact gap-free `[0 .. payload_len]` partition checks, and `Component::Normal` + non-symlink shard path confinement.
- **Mathematically sound in-place vs. streaming surgery:** Rewrites metadata in-place with zero weight copies when `data_base` is invariant, scrubs residual header padding (`0x00` in GGUF, `0x20` in Safetensors) so deleted keys leave zero plaintext in raw bytes, and falls back to an `8 MiB`-chunked atomic sibling `.tmp` stream (`fsync` + `rename` + directory `fsync`) whenever header offsets shift.

---

## Measured CPU Performance & Memory Envelope

Recorded on an **8-core / 16-thread x86_64 Linux desktop CPU** (DDR5, NVMe, `rustc 1.100.1 --release`; GPU: `[not measured]`).

### 1. `80`-Layer `70B` Sparse Checkpoint Parse + Full Structural Validation (`Criterion`, `n = 100` samples)

Measured via `Criterion` (`benches/header_parse.rs`, `cargo bench --bench header_parse`, `3 s` warmup + `n = 100` samples): each GGUF iteration times the full `GgufMmap::open` (`File::open` + `mmap` + header bounds pass) + `GgufView::parse` + `GgufView::validate` path end-to-end (the `proptest_hostile_headers` integration smoke test separately checks `view` + `validate` best-of-5 in `--release`); each Safetensors iteration times `SafetensorsIndex::parse_file` + `8 × SafetensorsView::open_header` + partition validation.

| Workload | Logical Payload | Header Size | Median (`p50`) | IQR (`p25–p75`) | `p95` | `mincore(2)` Weight Pages Faulted |
|---|---:|---:|---:|---:|---:|---:|
| GGUF v3 `70B` (`723` tensors + `128,256` vocab tokens) | `41.89 GiB` | `2.00 MiB` | **`1.95 ms`** | `1.90–2.11 ms` | `2.28 ms` | `0 / 10,981,276` |
| Safetensors `70B` (`8` shards + `index.json`, `560` BF16 tensors) | `127.50 GiB` | `8 × ~8.0 KiB` | **`0.83 ms`** | `0.70–0.97 ms` | `1.11 ms` | `0` (`read_exact` prefix only) |
| GGUF v3 `70B` (`723` tensors, compact metadata) | `41.89 GiB` | `42.6 KiB` | **`0.044 ms`** (`43.7 µs`) | `42.6–46.1 µs` | `52.3 µs` | `0 / 10,981,276` |

### 2. Dense `1.00 GiB` Checkpoint Surgery Peak Process RSS (Compact `< 4 KiB` Header, `/usr/bin/time -v` `VmHWM`, `n = 5` runs)

| CLI Operation (`16 × 64 MiB` tensors = `1,073,741,824 B`, compact `< 4 KiB` header) | Median Time | Median Peak RSS | Max Peak RSS | Weight Payload Integrity |
|---|---:|---:|---:|---|
| `gguf-surg inspect --json` | `0.72 ms` | **`2.70 MiB`** | `2.71 MiB` | Read-only (`0` weight reads) |
| `gguf-surg validate --strict-align 64` | `0.68 ms` | **`2.70 MiB`** | `2.74 MiB` | Read-only (`0` weight reads) |
| `gguf-surg patch` (in-place within `64 B` alignment pad) | `1.57 ms` | **`2.65 MiB`** | `2.70 MiB` | `0` weight bytes copied |
| `gguf-surg split --max-shard-size 260MiB` (`4` shards + `fsync`) | `2.77 s` | **`10.69 MiB`** | `10.72 MiB` | Per-shard `validate` PASS |
| `gguf-surg merge` (`4` shards -> `1.00 GiB` + `fsync`) | `7.82 s` | **`10.67 MiB`** | `10.78 MiB` | `16/16` tensor SHA-256 bit-exact |

> **Multi-MiB header scaling (`O(header) + 8 MiB` stream buffer):** Weight payload streaming uses a fixed `8 MiB` buffer (`O(1)` in weight size) and releases header mappings/buffers before payload I/O, while metadata parsing remains `O(header)`. On a synthetic `10.0 MiB` vocabulary-header GGUF (`655,360` tokens + `16 MiB` dense tensors), `crates/gguf-surg-cli/tests/multi_mib_header_rss.rs` enforces peak child `ru_maxrss <= 32.0 MiB` (measured: `~13.1 MiB` streaming `patch`, `~22.6 MiB` `split`, `~22.7 MiB` `merge`).

---

## Engineering Notes: What Did Not Work & Edge Cases Caught

1. **Why arbitrary in-place GGUF header shrinking corrupts checkpoints:**
   Safetensors prefixes its JSON header with an explicit `header_len: u64`, so any shorter replacement header can be padded with trailing `0x20` ASCII spaces to keep `8 + old_header_len` unchanged. GGUF v2/v3 has **no** explicit `data_base` header field; readers compute `data_base = align_up(header_end, general.alignment)`. Shrinking a GGUF header by `>= alignment` bytes moves `data_base` backward by an alignment quantum while tensor payloads remain at `old_data_base`, silently corrupting every tensor slice. `patch_gguf_metadata` therefore permits in-place header overwrite **iff** `(src_ino == dst_ino) && (new_alignment == old_alignment) && (new_data_base == old_data_base)`.
2. **Safetensors duplicate JSON keys (`serde_json` default overwrite hazard):**
   Deserializing a Safetensors header into a standard `HashMap` or `serde_json::Value` silently lets duplicate keys overwrite earlier entries, hiding shadowed or unaligned tensor slices from naive validators. `crates/gguf-surg/src/safetensors_de.rs` implements custom `serde::de::Visitor` state machines that reject duplicate keys across the root map, `__metadata__`, tensor descriptor fields, and `model.safetensors.index.json`.
3. **Silent layer loss when merging GGUF shard globs:**
   Sorting `*.gguf` directory entries alphabetically and concatenating tensors silently produces a structurally valid GGUF missing middle layers if one shard was omitted, or drops model metadata if `split.no == 0` was not first. `merge_checkpoint` parses `<stem>-NNNNN-of-MMMMM.gguf` sets, rejects stray `.gguf` files, verifies every shard agrees on `split.count` and `split.tensors.count`, orders shards strictly by `split.no` (`0..count`), and checks merged tensor conservation.
4. **Adversarial header fuzzing & directory confinement:**
   `crates/gguf-surg/tests/proptest_hostile_headers.rs` runs `50,000` truncated, bit-flipped, and `u64::MAX`-injected mutations across both GGUF and Safetensors parsers (`0` panics, `0` OOMs; `tensor_count` and `metadata_kv_count` capped at `1,000,000`, nested arrays capped at depth `4` and `10,000,000` cumulative elements). Multi-shard discovery rejects `..`, path separators, and symlinked shard entries so untrusted model directories cannot read outside their root (when inspecting symlinked Hugging Face `snapshots/*` caches, pass resolved blob paths or materialized files).

---

## Quickstart

### CLI (`gguf-surg`)

```bash
# Inspect metadata and normalized tensor descriptors (GGUF, Safetensors, or index.json)
gguf-surg inspect model.gguf --tensors
gguf-surg inspect model.safetensors.index.json --json

# Validate bounds, block divisibility, and alignment (exit 0=valid, 1=invalid, 2=I/O or parse error)
gguf-surg validate model.gguf --strict-align 64 --page-align 4096

# Structural diff across quantization variants or GGUF <-> Safetensors conversions
gguf-surg diff llama-q4_k_m.gguf llama-q6_k.gguf
gguf-surg diff llama-q4_k_m.gguf ./hf-safetensors-dir --json

# Patch chat template in-place (zero weight I/O when src == dst and data_base is unchanged)
gguf-surg patch model.gguf -o model.gguf \
  --set tokenizer.chat_template=@chatml.jinja

# Or stream into a new atomic checkpoint while deleting a metadata key
gguf-surg patch model.gguf -o patched.gguf \
  --set tokenizer.chat_template=@chatml.jinja \
  --del general.license.link

# Bounded-RSS (8 MiB stream buffer + O(header)) shard split and lossless merge
gguf-surg split patched.gguf --max-shard-size 4GiB -o ./shards
gguf-surg merge ./shards -o merged.gguf
```

### Rust Library (`gguf-surg`)

```rust
use gguf_surg::{patch_gguf_metadata, GgufMmap, KvEdit};
use std::path::Path;

let mapped = GgufMmap::open(Path::new("model.gguf"))?;
let view = mapped.view()?;
let report = view.validate(mapped.file_len());
assert!(report.valid, "validation issues: {:?}", report.issues);

let receipt = patch_gguf_metadata(
    Path::new("model.gguf"),
    Path::new("model-patched.gguf"),
    &[KvEdit::SetString("tokenizer.chat_template".into(), "{{ messages }}".into())],
)?;
```

### Python (`gguf_surg`, `abi3` for Python `3.10–3.13`)

```python
import gguf_surg

report = gguf_surg.validate("model.gguf", strict_align=64)
assert report["valid"], report["issues"]

delta = gguf_surg.diff("model-q4_k_m.gguf", "model-q6_k.gguf")
receipt = gguf_surg.patch_metadata(
    "model.gguf",
    "patched.gguf",
    set_kvs={"tokenizer.chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"},
    delete_keys=["general.license.link"],
)
```

---

## Reproduce Verification & Benchmarks

```bash
# Primary offline local verification entrypoint (pass --strict to require all optional scanners)
CARGO_NET_OFFLINE=true ./scripts/verify.sh

# Or run individual Rust, Python, and Criterion suites directly
cargo test --workspace --locked --release
maturin develop --release -m crates/gguf-surg-py/Cargo.toml && python3 -m pytest python/tests -v
cargo bench --bench header_parse -- --quick
```

## License

MIT (`Copyright (c) 2026 pb-commits-it`). See [`LICENSE`](LICENSE).

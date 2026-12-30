# gguf-surg

Zero-copy **GGUF v2/v3** and **Safetensors** header validator, cross-format structural & tensor-digest equivalence verifier, streaming quantization anomaly auditor, and bounded-payload-RSS (`8 MiB` streaming weight buffer + `O(header)` metadata overhead; `< 16 MiB` measured on compact-header checkpoints) checkpoint surgeon in Rust, with a standalone CLI (`gguf-surg`) and `abi3` Python wheel (`gguf_surg`, Python `3.10+`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/gguf-surg-plate-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/gguf-surg-plate.svg">
  <img alt="gguf-surg zero-copy header memory map, invariant traps, and measured CPU latency and RSS charts" src="assets/gguf-surg-plate.svg" width="100%">
</picture>

## Why This Exists

Editing a `tokenizer.chat_template`, auditing quantized tensors for `NaN`/`Inf` or `> 6σ` outlier spikes, pruning layers for smoke checkpoints, verifying GGUF ↔ Safetensors conversion fidelity, or re-sharding a `70B` checkpoint in Python typically deserializes tens of gigabytes of weights into RAM or relies on permissive parsers that miss subtle binary corruption. `gguf-surg` separates header inspection from bounded-buffer weight streaming:

- **Zero weight reads on inspection, validation, diffing, and `patch --plan`:** `GgufMmap` maps the file read-only, bounds `header_end` during open without self-referential `unsafe` lifetime casts, and borrows `&mmap[..header_end]`. On a `41.89 GiB` `80`-layer `70B` GGUF v3 layout (`723` tensors + `128,256`-token vocabulary), OS `mincore(2)` confirms **`0 / 10,981,276` physical `4 KiB` weight pages faulted**.
- **Strict structural and security invariants:** Overflow-checked `u64` sizing across all `32` `GgmlType` quantization block geometries (`F32..BF16`, `Q4_0..Q8_K`, `IQ1_S..IQ4_XS`, `TQ1_0/TQ2_0`, `MXFP4`), custom `serde::de::Visitor` maps rejecting duplicate JSON keys in Safetensors headers and `model.safetensors.index.json`, exact gap-free `[0 .. payload_len]` partition checks, `Component::Normal` + non-symlink shard and `@path` include confinement, and `Read::take(16 MiB + 1)` capped file reads.
- **Streaming v0.2 surgery & verification suite (`<= 1 MiB` audit/equiv, `<= 8 MiB` writeback):**
  - `audit`: Pure-Rust IEEE-754 `F16`/`BF16` and canonical `ggml-common.h` block decoders (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`) scanning NaN/Inf, non-finite scales, optional zero-scale thresholds, and `> k·σ` outliers across single or sharded GGUF and Safetensors checkpoints.
  - `patch --plan` + `.surg` / JSON DSL: Zero-write dry-run plan preview, typed scalar edits (`u8..f64`, `bool`, `str`), zero-loss raw-wire `rename` (preserving array KVs verbatim), `expect` type guards, critical-key protection (`general.alignment`, `split.*`), confined `@rel_path` includes, and `@@` literal `@` escaping.
  - `extract`: Deterministic standalone GGUF v3 layer-range pruning (`--layers 0..4,8-10` using O(1)-memory interval sets), O(N·M) `--include`/`--exclude` globs, `--reindex-layers`, `--alignment` header rewrite, original-type `<arch>.block_count` preservation, and per-layer metadata array warnings.
  - `equiv`: Cross-format GGUF ↔ Safetensors (single or sharded) equivalence verifier in `structural`, `raw`, or 256-element-synchronized `dequant` mode (`-0.0`/`+0.0` canonicalized SHA-256, `f64` RMSE / max-abs-error / cosine similarity, unconditional NaN failure) with honest 1-to-1 presets (`auto`, `llama`, `mistral`, `qwen2`, `identity`) and custom JSON `--name-map` (fused architectures such as Phi-3 and weight-transformed architectures such as Gemma are intentionally outside built-in presets).

---

## Measured CPU Performance & Memory Envelope

### 1. v0.1 Reference Baseline (`8-core / 16-thread x86_64 Linux desktop CPU`, `rustc 1.100.1 --release`)

Measured via `Criterion` (`benches/header_parse.rs`, `n = 100` samples) and `/usr/bin/time -v` (`VmHWM`, `n = 5` runs):

| Workload | Logical Payload | Header Size | Median (`p50`) | IQR (`p25–p75`) | `p95` | `mincore(2)` Weight Pages Faulted |
|---|---:|---:|---:|---:|---:|---:|
| GGUF v3 `70B` (`723` tensors + `128,256` vocab tokens) | `41.89 GiB` | `2.00 MiB` | **`1.95 ms`** | `1.90–2.11 ms` | `2.28 ms` | `0 / 10,981,276` |
| Safetensors `70B` (`8` shards + `index.json`, `560` BF16 tensors) | `127.50 GiB` | `8 × ~8.0 KiB` | **`0.83 ms`** | `0.70–0.97 ms` | `1.11 ms` | `0` (`read_exact` prefix only) |
| GGUF v3 `70B` (`723` tensors, compact metadata) | `41.89 GiB` | `42.6 KiB` | **`0.044 ms`** (`43.7 µs`) | `42.6–46.1 µs` | `52.3 µs` | `0 / 10,981,276` |

| Dense `1.00 GiB` CLI Operation (`16 × 64 MiB` tensors, compact `< 4 KiB` header) | Median Time | Median Peak RSS | Max Peak RSS | Weight Payload Integrity |
|---|---:|---:|---:|---|
| `gguf-surg inspect --json` | `0.72 ms` | **`2.70 MiB`** | `2.71 MiB` | Read-only (`0` weight reads) |
| `gguf-surg validate --strict-align 64` | `0.68 ms` | **`2.70 MiB`** | `2.74 MiB` | Read-only (`0` weight reads) |
| `gguf-surg patch` (in-place within `64 B` alignment pad) | `1.57 ms` | **`2.65 MiB`** | `2.70 MiB` | `0` weight bytes copied |
| `gguf-surg split --max-shard-size 260MiB` (`4` shards + `fsync`) | `2.77 s` | **`10.69 MiB`** | `10.72 MiB` | Per-shard `validate` PASS |
| `gguf-surg merge` (`4` shards -> `1.00 GiB` + `fsync`) | `7.82 s` | **`10.67 MiB`** | `10.78 MiB` | `16/16` tensor SHA-256 bit-exact |

### 2. v0.2 Streaming Benchmarks & `wait4(2)` Peak RSS (`x86_64 Linux CPU`, `rustc 1.100.1 --release`)

Measured via `cargo bench --bench header_parse -- --quick`, `cargo bench --bench v02_streaming -- --quick`, and `crates/gguf-surg-cli/tests/v02_rss_envelope.rs` (`wait4(2)` `ru_maxrss`, including a deterministic `1 KiB` negative-control ceiling test):

| Criterion Benchmark (`--release --quick`) | Median Estimate | Confidence Interval | Notes |
|---|---:|---:|---|
| `gguf_70b_80layer_128k_vocab_mmap_parse_validate` (same host) | **`5.37 ms`** | `5.26–5.40 ms` | `41.89 GiB` sparse GGUF, `0 / 10,981,276` faulted pages |
| `patch_plan_70b_80layer_128k_vocab` | **`6.10 ms`** | `6.06–6.25 ms` | **`1.14×`** parse+validate (`<= 1.25×` gate), `0` faulted pages |
| `audit_streaming_mixed_quants` (`4` layers `F32`/`Q4_K`/`Q6_K`) | **`2.85 ms`** | `2.80–2.86 ms` | Streaming dequant + Kahan `f64` RMS + outlier fast-path |
| `extract_streaming_layer_subset` (`layers 0..2`) | **`84.6 µs`** | `84.1–86.5 µs` | Deterministic standalone GGUF v3 atomic write |
| `equiv_cross_format_dequant` (`4 MiB` GGUF ↔ Safetensors) | **`16.70 ms`** | `16.64–16.93 ms` | Synchronized 256-elem chunk SHA-256 + `f64` metrics |

| v0.2 CLI Operation (`wait4(2)` `ru_maxrss`, `--release`) | Compact `< 4 KiB` Header (`66.1 MiB` `F32`/`F16`/`BF16`/`Q8_0`) | `10.0 MiB` Vocab Header (`655,360` tokens + `16 MiB` payload) | Enforced Ceiling |
|---|---:|---:|---|
| `gguf-surg audit --json` | **`3.66 MiB`** | **`12.71 MiB`** | `< 16.0 MiB` compact / `<= 32.0 MiB` 10 MiB hdr |
| `gguf-surg extract --layers 0` | **`10.90 MiB`** | **`12.91 MiB`** | `< 16.0 MiB` compact / `<= 32.0 MiB` 10 MiB hdr |
| `gguf-surg patch --plan --json` | **`2.96 MiB`** | — | `< 16.0 MiB` compact (zero weight reads) |
| `gguf-surg equiv --mode dequant --json` | **`3.75 MiB`** | — | `< 16.0 MiB` compact (`<= 1 MiB` combined buffers) |

> **Multi-MiB header scaling (`O(header) + 8 MiB` stream buffer):** Weight payload streaming uses a fixed `8 MiB` writeback buffer (`<= 1 MiB` for `audit` / `equiv`) and releases header mappings/buffers before payload I/O, while metadata parsing remains `O(header)`. On a synthetic `10.0 MiB` vocabulary-header GGUF (`655,360` tokens + `16 MiB` dense tensors), `multi_mib_header_rss.rs` and `v02_rss_envelope.rs` enforce peak child `ru_maxrss <= 32.0 MiB` (measured: `12.71 MiB` `audit`, `12.91 MiB` `extract`, `13.08 MiB` streaming `patch`, `22.68 MiB` `split`, `22.86 MiB` `merge`).

---

## Engineering Notes: What Did Not Work & Edge Cases Caught

1. **Why arbitrary in-place GGUF header shrinking corrupts checkpoints:**
   Safetensors prefixes its JSON header with an explicit `header_len: u64`, so any shorter replacement header can be padded with trailing `0x20` ASCII spaces to keep `8 + old_header_len` unchanged. GGUF v2/v3 has **no** explicit `data_base` header field; readers compute `data_base = align_up(header_end, general.alignment)`. Shrinking a GGUF header by `>= alignment` bytes moves `data_base` backward by an alignment quantum while tensor payloads remain at `old_data_base`, silently corrupting every tensor slice. `patch_gguf_metadata` therefore permits in-place header overwrite **iff** `(src_ino == dst_ino) && (new_alignment == old_alignment) && (new_data_base == old_data_base)`.
2. **Safetensors duplicate JSON keys (`serde_json` default overwrite hazard):**
   Deserializing a Safetensors header into a standard `HashMap` or `serde_json::Value` silently lets duplicate keys overwrite earlier entries, hiding shadowed or unaligned tensor slices from naive validators. `crates/gguf-surg/src/safetensors_de.rs` implements custom `serde::de::Visitor` state machines that reject duplicate keys across the root map, `__metadata__`, tensor descriptor fields, and `model.safetensors.index.json`.
3. **Silent layer loss when merging GGUF shard globs:**
   Sorting `*.gguf` directory entries alphabetically and concatenating tensors silently produces a structurally valid GGUF missing middle layers if one shard was omitted, or drops model metadata if `split.no == 0` was not first. `merge_checkpoint` parses `<stem>-NNNNN-of-MMMMM.gguf` sets, verifies `numbered.len() == total` before allocating, rejects stray `.gguf` files, checks every shard agrees on `split.count` and `split.tensors.count`, orders shards strictly by `split.no` (`0..count`), and validates merged tensor conservation.
4. **Canonical `Q4_K` / `Q6_K` block dequantization & adversarial fuzzing:**
   `dequant.rs` implements pure-Rust IEEE-754 `F16`/`BF16` decoding and exact `ggml-common.h` formulas (`y = d1 * q - m1` for `Q4_K` with `get_scale_min_k4`; all four 32-element groups across both halves for `Q6_K`), verified against literal-byte golden vectors. `proptest_hostile_headers.rs` and `proptest_v02_adversarial.rs` fuzz truncated/bit-flipped headers, overflowed shard counts, cyclic metadata patch sequences, mid-block truncations, and random dequant blocks with `0` panics and `0` OOMs. Multi-shard discovery and DSL `@rel_path` includes enforce `Component::Normal`, reject symlinks along every path segment, and read through `Read::take(16 MiB + 1)`.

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

# Streaming tensor health & quantization-block anomaly audit (exit 0=healthy, 1=anomalous, 2=error)
gguf-surg audit model.gguf --tensor 'blk.*.attn_*' --outlier-sigma 6.0 --max-zero-scale-ratio 0.0 --json

# Dry-run declarative metadata patch plan (zero writes, zero weight reads) & live apply
# Supports .surg scripts (full-line # comments, confined @rel_path, @@ literal @) and JSON manifests
gguf-surg patch model.gguf --patch-file rope-and-chat.surg --plan --json
gguf-surg patch model.gguf -o patched.gguf --patch-file rope-and-chat.surg --strict-types

# Deterministic layer-range pruning & tensor-subset extraction (standalone GGUF v3)
gguf-surg extract model.gguf -o smoke-2l.gguf --layers 0..2 --alignment 128 --reindex-layers --json

# Cross-format GGUF <-> Safetensors equivalence verification (structural, raw, or dequant)
gguf-surg equiv model.gguf ./hf-safetensors-dir --mode dequant --arch-map auto --max-rmse 1e-2 --json

# Bounded-RSS (8 MiB stream buffer + O(header)) shard split and lossless merge
gguf-surg split patched.gguf --max-shard-size 4GiB -o ./shards
gguf-surg merge ./shards -o merged.gguf
```

### Rust Library (`gguf-surg`)

```rust
use gguf_surg::{
    apply_checkpoint_patch, audit_checkpoint, extract_gguf_subset, parse_layer_spec,
    parse_patch_dsl, plan_checkpoint_patch, verify_checkpoint_equivalence, AuditOptions,
    EquivOptions, ExtractOptions,
};
use std::path::Path;

let audit = audit_checkpoint(Path::new("model.gguf"), &AuditOptions::default())?;
assert!(audit.healthy, "anomalous tensors: {}", audit.anomalous_tensors);

let spec = parse_patch_dsl("expect llama.rope.freq_base : f32\nset llama.rope.freq_base : f32 = 500000.0\n", None)?;
let plan = plan_checkpoint_patch(Path::new("model.gguf"), Some(Path::new("patched.gguf")), &spec)?;
let receipt = apply_checkpoint_patch(Path::new("model.gguf"), Path::new("patched.gguf"), &spec)?;

let subset = extract_gguf_subset(
    Path::new("model.gguf"),
    Path::new("smoke.gguf"),
    &ExtractOptions { layers: Some(parse_layer_spec("0..2")?), alignment: Some(128), ..Default::default() },
)?;
let equiv = verify_checkpoint_equivalence(Path::new("model.gguf"), Path::new("./hf-dir"), &EquivOptions::default())?;
```

### Python (`gguf_surg`, `abi3` for Python `3.10–3.13`)

```python
import gguf_surg

health = gguf_surg.audit_tensors("model.gguf", tensor_globs=["blk.*.attn_*"], max_zero_scale_ratio=0.0)
assert health["healthy"], health["anomalous_tensors"]

plan = gguf_surg.patch_metadata(
    "model.gguf",
    None,
    set_f32={"llama.rope.freq_base": 500000.0},
    rename_keys={"old.key": "new.key"},
    strict_types=True,
    dry_run=True,
)
receipt = gguf_surg.patch_metadata(
    "model.gguf",
    "patched.gguf",
    patch_file="rope-and-chat.surg",
)
sub = gguf_surg.extract_subset("model.gguf", "smoke.gguf", layers="0..2", reindex_layers=True, alignment=128)
eq = gguf_surg.verify_equivalence("model.gguf", "./hf-dir", mode="dequant", arch_map="auto")
assert eq["equivalent"]
```

---

## Reproduce Verification & Benchmarks

```bash
# Primary offline local verification entrypoint (pass --strict to require all optional scanners)
CARGO_NET_OFFLINE=true ./scripts/verify.sh

# Individual Rust, offline PyO3, RSS envelope, and Criterion benchmark suites
CARGO_NET_OFFLINE=true cargo test --workspace --locked --release
CARGO_NET_OFFLINE=true cargo test --workspace --locked --release --test v02_rss_envelope -- --nocapture
CARGO_NET_OFFLINE=true cargo bench --offline --locked --bench header_parse -- --quick
CARGO_NET_OFFLINE=true cargo bench --offline --locked --bench v02_streaming -- --quick
```

## License

MIT (`Copyright (c) 2026 pb-commits-it`). See [`LICENSE`](LICENSE).

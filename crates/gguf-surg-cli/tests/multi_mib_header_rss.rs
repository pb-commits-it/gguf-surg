use gguf_surg::{inspect_checkpoint, tensor_sha256_map, validate_checkpoint_path, GgmlType};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use tempfile::tempdir;

const VOCAB_TOKENS: u64 = 655_360; // 655,360 * (8-byte len + 8-byte token) = 10.0 MiB exact
const TENSOR_BYTES: usize = 8 * 1024 * 1024; // 8.0 MiB per tensor (2 tensors = 16.0 MiB payload)
const ALIGNMENT: u32 = 64;
const MAX_RSS_BYTES: u64 = 32 * 1024 * 1024; // <= 2.2 * 10 MiB + 10 MiB

fn write_counted(out: &mut BufWriter<File>, written: &mut u64, buf: &[u8]) {
    out.write_all(buf).unwrap();
    *written += buf.len() as u64;
}

fn write_gguf_str(out: &mut BufWriter<File>, written: &mut u64, s: &[u8]) {
    write_counted(out, written, &(s.len() as u64).to_le_bytes());
    write_counted(out, written, s);
}

fn build_multi_mib_header_gguf(path: &Path) -> u64 {
    let f = File::create(path).unwrap();
    let mut w = BufWriter::with_capacity(64 * 1024, f);
    let mut written = 0u64;

    // Prefix: magic + version 3 + 2 tensors + 3 KVs
    write_counted(&mut w, &mut written, b"GGUF");
    write_counted(&mut w, &mut written, &3u32.to_le_bytes());
    write_counted(&mut w, &mut written, &2u64.to_le_bytes());
    write_counted(&mut w, &mut written, &3u64.to_le_bytes());

    // KV 0: general.alignment = 64
    write_gguf_str(&mut w, &mut written, b"general.alignment");
    write_counted(&mut w, &mut written, &4u32.to_le_bytes());
    write_counted(&mut w, &mut written, &ALIGNMENT.to_le_bytes());

    // KV 1: tokenizer.chat_template
    write_gguf_str(&mut w, &mut written, b"tokenizer.chat_template");
    write_counted(&mut w, &mut written, &8u32.to_le_bytes());
    write_gguf_str(&mut w, &mut written, b"initial-template");

    // KV 2: tokenizer.ggml.tokens = string array of 655,360 8-byte tokens (~10.0 MiB)
    write_gguf_str(&mut w, &mut written, b"tokenizer.ggml.tokens");
    write_counted(&mut w, &mut written, &9u32.to_le_bytes()); // Array
    write_counted(&mut w, &mut written, &8u32.to_le_bytes()); // Elem type: String
    write_counted(&mut w, &mut written, &VOCAB_TOKENS.to_le_bytes());
    for idx in 0..VOCAB_TOKENS {
        let mut tok = *b"t0000000";
        let mut n = idx;
        for slot in (1..8).rev() {
            tok[slot] = b'0' + (n % 10) as u8;
            n /= 10;
        }
        write_gguf_str(&mut w, &mut written, &tok);
    }

    // 2 dense F32 tensors of 8.0 MiB each (2,097,152 floats)
    let elems = (TENSOR_BYTES / 4) as u64;
    for (i, name) in ["blk.0.weight", "blk.1.weight"].iter().enumerate() {
        let rel = (i * TENSOR_BYTES) as u64;
        write_gguf_str(&mut w, &mut written, name.as_bytes());
        write_counted(&mut w, &mut written, &1u32.to_le_bytes());
        write_counted(&mut w, &mut written, &elems.to_le_bytes());
        write_counted(&mut w, &mut written, &(GgmlType::F32 as u32).to_le_bytes());
        write_counted(&mut w, &mut written, &rel.to_le_bytes());
    }

    let align = ALIGNMENT as u64;
    let rem = written % align;
    if rem != 0 {
        let pad = vec![0u8; (align - rem) as usize];
        write_counted(&mut w, &mut written, &pad);
    }
    let header_bytes = written;

    // Write 16 MiB deterministic payload in 64 KiB chunks to keep test-process RSS tiny
    let mut chunk = vec![0u8; 64 * 1024];
    for tensor_idx in 0u8..2 {
        for block in 0..(TENSOR_BYTES / chunk.len()) {
            let seed = tensor_idx.wrapping_mul(73).wrapping_add(block as u8);
            for (j, b) in chunk.iter_mut().enumerate() {
                *b = seed.wrapping_add((j as u8).wrapping_mul(17));
            }
            w.write_all(&chunk).unwrap();
        }
    }
    w.flush().unwrap();
    header_bytes
}

#[cfg(unix)]
fn run_cli_and_measure_peak_rss(args: &[&str]) -> Option<u64> {
    use std::mem::MaybeUninit;

    let child = Command::new(env!("CARGO_BIN_EXE_gguf-surg"))
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn gguf-surg");
    let pid = child.id() as libc::pid_t;

    let mut status: libc::c_int = 0;
    let mut rusage = MaybeUninit::<libc::rusage>::zeroed();
    let waited = loop {
        // SAFETY: Valid pid of our own unwaited child, valid output pointers.
        let rc = unsafe { libc::wait4(pid, &mut status, 0, rusage.as_mut_ptr()) };
        if rc == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        break rc;
    };
    assert_eq!(
        waited,
        pid,
        "wait4 failed: {}",
        std::io::Error::last_os_error()
    );
    drop(child);

    assert!(
        libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
        "gguf-surg {args:?} failed with wait status {status:#x}"
    );
    // SAFETY: wait4 succeeded and initialized rusage.
    let ru = unsafe { rusage.assume_init() };
    let raw = ru.ru_maxrss as u64;
    #[cfg(target_os = "macos")]
    {
        Some(raw)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Some(raw * 1024)
    }
}

#[cfg(not(unix))]
fn run_cli_and_measure_peak_rss(args: &[&str]) -> Option<u64> {
    let status = Command::new(env!("CARGO_BIN_EXE_gguf-surg"))
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .status()
        .expect("run gguf-surg");
    assert!(status.success(), "gguf-surg {args:?} failed: {status}");
    None
}

#[test]
fn cli_patch_split_and_merge_multi_mib_header_stays_within_documented_rss_envelope() {
    let dir = tempdir().unwrap();
    let src = dir.path().join("vocab10m.gguf");
    let header_bytes = build_multi_mib_header_gguf(&src);
    assert!(
        header_bytes >= 10 * 1024 * 1024,
        "expected >= 10 MiB header, got {header_bytes} B"
    );
    assert!(validate_checkpoint_path(&src, Some(64)).unwrap().valid);
    let orig_sha = tensor_sha256_map(&src).unwrap();
    let orig_tokens_summary = inspect_checkpoint(&src)
        .unwrap()
        .metadata
        .get("tokenizer.ggml.tokens")
        .cloned()
        .expect("vocab tokens kv");

    // 1. Streaming patch (src != dst)
    let patched = dir.path().join("patched.gguf");
    let patch_rss = run_cli_and_measure_peak_rss(&[
        "patch",
        src.to_str().unwrap(),
        "-o",
        patched.to_str().unwrap(),
        "--set",
        "tokenizer.chat_template=patched-multi-mib-header-template",
    ]);
    assert!(validate_checkpoint_path(&patched, Some(64)).unwrap().valid);
    assert_eq!(tensor_sha256_map(&patched).unwrap(), orig_sha);

    // 2. Split into 2 shards (shard 0 holds 10 MiB header + 8 MiB tensor 0; shard 1 holds 8 MiB tensor 1)
    let shard_dir = dir.path().join("shards");
    let split_rss = run_cli_and_measure_peak_rss(&[
        "split",
        patched.to_str().unwrap(),
        "--max-shard-size",
        "20MiB",
        "-o",
        shard_dir.to_str().unwrap(),
    ]);
    let shards: Vec<_> = fs::read_dir(&shard_dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("gguf"))
        .collect();
    assert_eq!(shards.len(), 2, "expected 2 shards, got {shards:?}");
    for shard in &shards {
        assert!(validate_checkpoint_path(shard, Some(64)).unwrap().valid);
    }

    // 3. Merge shards back into single GGUF
    let merged = dir.path().join("merged.gguf");
    let merge_rss = run_cli_and_measure_peak_rss(&[
        "merge",
        shard_dir.to_str().unwrap(),
        "-o",
        merged.to_str().unwrap(),
    ]);
    assert!(validate_checkpoint_path(&merged, Some(64)).unwrap().valid);
    assert_eq!(tensor_sha256_map(&merged).unwrap(), orig_sha);
    let merged_meta = inspect_checkpoint(&merged).unwrap().metadata;
    assert_eq!(
        merged_meta
            .get("tokenizer.chat_template")
            .map(String::as_str),
        Some("patched-multi-mib-header-template")
    );
    assert_eq!(
        merged_meta.get("tokenizer.ggml.tokens"),
        Some(&orig_tokens_summary)
    );

    if let (Some(p), Some(s), Some(m)) = (patch_rss, split_rss, merge_rss) {
        let to_mib = |b: u64| (b as f64) / (1024.0 * 1024.0);
        eprintln!(
            "10.0 MiB header CLI peak RSS (wait4 ru_maxrss): patch={:.2} MiB, split={:.2} MiB, merge={:.2} MiB (limit={:.2} MiB)",
            to_mib(p),
            to_mib(s),
            to_mib(m),
            to_mib(MAX_RSS_BYTES),
        );
        assert!(
            p <= MAX_RSS_BYTES,
            "streaming patch peak RSS {:.2} MiB exceeded {:.2} MiB ceiling",
            to_mib(p),
            to_mib(MAX_RSS_BYTES)
        );
        assert!(
            s <= MAX_RSS_BYTES,
            "split peak RSS {:.2} MiB exceeded {:.2} MiB ceiling",
            to_mib(s),
            to_mib(MAX_RSS_BYTES)
        );
        assert!(
            m <= MAX_RSS_BYTES,
            "merge peak RSS {:.2} MiB exceeded {:.2} MiB ceiling",
            to_mib(m),
            to_mib(MAX_RSS_BYTES)
        );
    }
}

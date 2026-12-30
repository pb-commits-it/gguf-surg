//! `70B`-topology sparse GGUF header builder and Unix `mincore(2)` resident-page verifier.

use crate::gguf_types::GgmlType;
use crate::{GgufMmap, SurgError};

fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn push_kv_u32(out: &mut Vec<u8>, key: &str, val: u32) {
    push_str(out, key);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&val.to_le_bytes());
}

fn push_kv_str(out: &mut Vec<u8>, key: &str, val: &str) {
    push_str(out, key);
    out.extend_from_slice(&8u32.to_le_bytes());
    push_str(out, val);
}

fn push_tensor(out: &mut Vec<u8>, name: &str, dims: &[u64], qty: GgmlType, rel_off: &mut u64) {
    push_str(out, name);
    out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    let (bs, ts) = qty.block_geometry();
    let mut bytes = (dims[0] / bs) * ts;
    for (idx, &d) in dims.iter().enumerate() {
        out.extend_from_slice(&d.to_le_bytes());
        if idx > 0 {
            bytes *= d;
        }
    }
    out.extend_from_slice(&(qty as u32).to_le_bytes());
    out.extend_from_slice(&rel_off.to_le_bytes());
    *rel_off = ((*rel_off + bytes) + 63) & !63;
}

/// Builds a synthetic `80`-layer Llama-3-70B-topology GGUF v3 header (`alignment=64`)
/// and returns `(padded_header_bytes, logical_file_len)` suitable for sparse file creation.
pub fn build_70b_topology_header(layers: u32, vocab_tokens: u32) -> (Vec<u8>, u64) {
    let tensor_count = 3u64 + 9u64 * (layers as u64);
    let kv_count = if vocab_tokens > 0 { 9u64 } else { 8u64 };
    let mut buf = Vec::with_capacity(64 * 1024 + (vocab_tokens as usize) * 15);

    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&tensor_count.to_le_bytes());
    buf.extend_from_slice(&kv_count.to_le_bytes());

    push_kv_str(&mut buf, "general.architecture", "llama");
    push_kv_u32(&mut buf, "general.alignment", 64);
    push_kv_u32(&mut buf, "llama.block_count", layers);
    push_kv_u32(&mut buf, "llama.embedding_length", 8192);
    push_kv_u32(&mut buf, "llama.feed_forward_length", 28672);
    push_kv_u32(&mut buf, "llama.attention.head_count", 64);
    push_kv_u32(&mut buf, "llama.attention.head_count_kv", 8);
    push_kv_str(
        &mut buf,
        "tokenizer.chat_template",
        "{% for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n{{ m.content }}<|eot_id|>{% endfor %}",
    );

    if vocab_tokens > 0 {
        push_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(vocab_tokens as u64).to_le_bytes());
        for i in 0..vocab_tokens {
            let tok = [
                b't',
                b'k',
                b'_',
                b'0' + ((i / 10000) % 10) as u8,
                b'0' + ((i / 1000) % 10) as u8,
                b'0' + ((i / 100) % 10) as u8,
                b'0' + ((i / 10) % 10) as u8,
                b'0' + (i % 10) as u8,
            ];
            buf.extend_from_slice(&8u64.to_le_bytes());
            buf.extend_from_slice(&tok);
        }
    }

    let vocab_dim = (vocab_tokens.max(128_256)) as u64;
    let mut rel_off = 0u64;
    push_tensor(
        &mut buf,
        "token_embd.weight",
        &[8192, vocab_dim],
        GgmlType::Q4_K,
        &mut rel_off,
    );
    for l in 0..layers {
        let specs: [(&str, &[u64], GgmlType); 9] = [
            ("attn_norm.weight", &[8192], GgmlType::F32),
            ("attn_q.weight", &[8192, 8192], GgmlType::Q4_K),
            ("attn_k.weight", &[8192, 1024], GgmlType::Q4_K),
            ("attn_v.weight", &[8192, 1024], GgmlType::Q6_K),
            ("attn_output.weight", &[8192, 8192], GgmlType::Q4_K),
            ("ffn_norm.weight", &[8192], GgmlType::F32),
            ("ffn_gate.weight", &[8192, 28672], GgmlType::Q4_K),
            ("ffn_up.weight", &[8192, 28672], GgmlType::Q4_K),
            ("ffn_down.weight", &[28672, 8192], GgmlType::Q6_K),
        ];
        for (sfx, dims, qty) in specs {
            push_tensor(&mut buf, &format!("blk.{l}.{sfx}"), dims, qty, &mut rel_off);
        }
    }
    push_tensor(
        &mut buf,
        "output_norm.weight",
        &[8192],
        GgmlType::F32,
        &mut rel_off,
    );
    push_tensor(
        &mut buf,
        "output.weight",
        &[8192, vocab_dim],
        GgmlType::Q6_K,
        &mut rel_off,
    );

    let rem = buf.len() % 64;
    if rem != 0 {
        buf.resize(buf.len() + (64 - rem), 0);
    }
    let logical_len = (buf.len() as u64) + rel_off;
    (buf, logical_len)
}

/// Queries OS `mincore(2)` over all pure weight pages `[page_ceil(data_base) .. file_len)`
/// to count how many physical weight pages are resident in RAM.
pub fn resident_weight_pages(mapped: &GgufMmap) -> Result<usize, SurgError> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        let view = mapped.view()?;
        let data_base = view.data_base()? as usize;
        let bytes = mapped.bytes();
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no memory-safety preconditions.
        let page_sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page_sz <= 0 {
            return Err(SurgError::Io("sysconf(_SC_PAGESIZE) failed".to_owned()));
        }
        let ps = page_sz as usize;
        let start = data_base.div_ceil(ps) * ps;
        if start >= bytes.len() {
            return Ok(0);
        }
        let chunk_pages = 4096usize;
        let chunk_bytes = chunk_pages * ps;
        let mut vec_buf = vec![0u8; chunk_pages];
        let mut resident = 0usize;
        let mut off = start;
        while off < bytes.len() {
            let span = (bytes.len() - off).min(chunk_bytes);
            let pages = span.div_ceil(ps);
            // SAFETY: `off < bytes.len()`, so `bytes.as_ptr().add(off)` stays within the mapped allocation.
            let base_ptr = unsafe { bytes.as_ptr().add(off) };
            // SAFETY: `base_ptr` is page-aligned inside `mapped.bytes()` with `span` valid mapped
            // bytes, and `vec_buf` holds at least `pages` entries (`div_ceil(span, ps)`).
            #[cfg(target_os = "linux")]
            let rc =
                unsafe { libc::mincore(base_ptr as *mut libc::c_void, span, vec_buf.as_mut_ptr()) };
            #[cfg(target_os = "macos")]
            let rc = unsafe {
                libc::mincore(
                    base_ptr as *const libc::c_void,
                    span,
                    vec_buf.as_mut_ptr().cast::<libc::c_char>(),
                )
            };
            if rc != 0 {
                return Err(SurgError::Io(std::io::Error::last_os_error().to_string()));
            }
            resident += vec_buf[..pages].iter().filter(|&&b| (b & 1) != 0).count();
            off += span;
        }
        Ok(resident)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = mapped;
        Ok(0)
    }
}

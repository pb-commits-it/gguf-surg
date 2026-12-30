from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import gguf_surg
import pytest


def _gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def build_gguf(path: Path, template: str = "chatml-v1", align: int = 64) -> dict[str, str]:
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, 2, 2)
    # KV 0: general.alignment = align
    buf += _gguf_str("general.alignment") + struct.pack("<II", 4, align)
    # KV 1: tokenizer.chat_template = template
    buf += _gguf_str("tokenizer.chat_template") + struct.pack("<I", 8) + _gguf_str(template)

    # Tensor 0: Q4_K (12) [256, 2] -> 2 * 144 = 288 bytes -> padded to next multiple of align
    t0 = bytes((i * 7 + 3) & 0xFF for i in range(288))
    t1_off = ((len(t0) + align - 1) // align) * align
    # Tensor 1: F32 (0) [64] -> 256 bytes at rel_offset t1_off
    t1 = bytes((i * 13 + 9) & 0xFF for i in range(256))

    buf = bytearray()
    buf += b"GGUF" + struct.pack("<IQQ", 3, 2, 2)
    buf += _gguf_str("general.alignment") + struct.pack("<II", 4, align)
    buf += _gguf_str("tokenizer.chat_template") + struct.pack("<I", 8) + _gguf_str(template)
    buf += _gguf_str("blk.0.attn_q.weight") + struct.pack("<IQQIQ", 2, 256, 2, 12, 0)
    buf += _gguf_str("output_norm.weight") + struct.pack("<IQIQ", 1, 64, 0, t1_off)

    rem = len(buf) % align
    if rem:
        buf += b"\x00" * (align - rem)
    buf += t0 + (b"\x00" * (t1_off - len(t0))) + t1
    path.write_bytes(bytes(buf))
    return {
        "blk.0.attn_q.weight": hashlib.sha256(t0).hexdigest(),
        "output_norm.weight": hashlib.sha256(t1).hexdigest(),
    }


def build_safetensors(path: Path, hole: bool = False) -> None:
    hdr_obj = {
        "__metadata__": {"format": "pt"},
        "a": {"dtype": "F32", "shape": [8], "data_offsets": [0, 32]},
        "b": {"dtype": "BF16", "shape": [16], "data_offsets": [36 if hole else 32, 68 if hole else 64]},
    }
    hdr = json.dumps(hdr_obj).encode("utf-8")
    payload = b"\x42" * (68 if hole else 64)
    path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + payload)


def test_inspect_validate_and_diff(tmp_path: Path) -> None:
    left = tmp_path / "left.gguf"
    right = tmp_path / "right.gguf"
    build_gguf(left, template="v1")
    build_gguf(right, template="v2")

    info = gguf_surg.inspect(str(left))
    assert info["format"] == "gguf-v3"
    assert info["alignment"] == 64
    assert "blk.0.attn_q.weight" in info["tensors"]

    rep = gguf_surg.validate(str(left), strict_align=64)
    assert rep["valid"] is True
    assert rep["issues"] == []

    st_hole = tmp_path / "hole.safetensors"
    build_safetensors(st_hole, hole=True)
    hole_rep = gguf_surg.validate(str(st_hole))
    assert hole_rep["valid"] is False
    assert any(i["code"] == "TENSOR_HOLE" for i in hole_rep["issues"])

    delta = gguf_surg.diff(str(left), str(right))
    assert delta["identical"] is False
    assert any(c["key"] == "tokenizer.chat_template" for c in delta["kv_changed"])


def test_patch_split_merge_and_reshard_roundtrip(tmp_path: Path) -> None:
    src = tmp_path / "src.gguf"
    expected_digests = build_gguf(src, template="initial")
    patched = tmp_path / "patched.gguf"

    receipt = gguf_surg.patch_metadata(
        str(src),
        str(patched),
        set_kvs={"tokenizer.chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"},
        set_u32={"general.context_length": 16384},
    )
    assert receipt["kv_count_after"] == 3
    assert gguf_surg.validate(str(patched), strict_align=64)["valid"] is True

    # Alias patch_kv also works
    inplace_receipt = gguf_surg.patch_kv(
        str(src),
        str(src),
        set_kvs={"tokenizer.chat_template": "in-place"},
    )
    assert inplace_receipt["in_place"] is True

    shard_dir = tmp_path / "shards"
    manifest = gguf_surg.split_shards(str(patched), str(shard_dir), max_shard_bytes=550)
    assert len(manifest["shards"]) == 2

    merged = tmp_path / "merged.gguf"
    out_path = gguf_surg.merge_shards(str(shard_dir), str(merged))
    assert Path(out_path).is_file()
    assert gguf_surg.validate(str(merged), strict_align=64)["valid"] is True
    assert gguf_surg.tensor_sha256(str(merged)) == expected_digests

    # Safetensors reshard check
    st = tmp_path / "clean.safetensors"
    build_safetensors(st, hole=False)
    st_out = tmp_path / "st_shards"
    st_man = gguf_surg.reshard([str(st)], str(st_out), max_shard_bytes=120)
    assert len(st_man["shards"]) == 2
    assert gguf_surg.validate(str(st_out))["valid"] is True


def test_rejects_corrupt_magic_and_scrubs_deleted_inplace_canary(tmp_path: Path) -> None:
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOT_GGUF_HEADER_0123456789ABCDEF")
    with pytest.raises(ValueError):
        gguf_surg.inspect(str(bad))

    # Regression: in-place delete/shrink must zero-fill/space-fill residual header bytes
    gguf_p = tmp_path / "canary.gguf"
    build_gguf(gguf_p, template="CANARY_MARKER_99182", align=128)
    assert b"CANARY_MARKER_99182" in gguf_p.read_bytes()
    r_g = gguf_surg.patch_kv(str(gguf_p), str(gguf_p), delete_keys=["tokenizer.chat_template"])
    assert r_g["in_place"] is True
    assert b"CANARY_MARKER_99182" not in gguf_p.read_bytes()

    st_hdr = json.dumps({
        "__metadata__": {"canary": "ST_CANARY_88271"},
        "w": {"dtype": "F32", "shape": [8], "data_offsets": [0, 32]},
    }).encode("utf-8") + (b" " * 16)
    st_p = tmp_path / "canary.safetensors"
    st_p.write_bytes(struct.pack("<Q", len(st_hdr)) + st_hdr + (b"\x01" * 32))
    assert b"ST_CANARY_88271" in st_p.read_bytes()
    r_st = gguf_surg.patch_kv(str(st_p), str(st_p), delete_keys=["canary"])
    assert r_st["in_place"] is True
    assert b"ST_CANARY_88271" not in st_p.read_bytes()


def test_multi_mib_header_patch_split_merge_roundtrip(tmp_path: Path) -> None:
    align = 64
    vocab_tokens = 262_144  # 262,144 * (8-byte len + 8-byte token) = 4.0 MiB exact
    tensor_bytes = 256 * 1024  # 256 KiB F32 tensor (65,536 floats)
    t0 = bytes(((i * 11 + 5) & 0xFF) for i in range(tensor_bytes))
    t1 = bytes(((i * 19 + 7) & 0xFF) for i in range(tensor_bytes))
    expected_digests = {
        "blk.0.weight": hashlib.sha256(t0).hexdigest(),
        "blk.1.weight": hashlib.sha256(t1).hexdigest(),
    }

    src = tmp_path / "vocab4m.gguf"
    buf = bytearray()
    buf += b"GGUF" + struct.pack("<IQQ", 3, 2, 3)
    buf += _gguf_str("general.alignment") + struct.pack("<II", 4, align)
    buf += _gguf_str("tokenizer.chat_template") + struct.pack("<I", 8) + _gguf_str("initial-4m")
    buf += _gguf_str("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, vocab_tokens)
    buf += (struct.pack("<Q", 8) + b"tok00000") * vocab_tokens
    elems = tensor_bytes // 4
    buf += _gguf_str("blk.0.weight") + struct.pack("<IQIQ", 1, elems, 0, 0)
    buf += _gguf_str("blk.1.weight") + struct.pack("<IQIQ", 1, elems, 0, tensor_bytes)
    rem = len(buf) % align
    if rem:
        buf += b"\x00" * (align - rem)
    assert len(buf) >= 4 * 1024 * 1024
    buf += t0 + t1
    src.write_bytes(bytes(buf))

    assert gguf_surg.validate(str(src), strict_align=align)["valid"] is True
    assert gguf_surg.tensor_sha256(str(src)) == expected_digests

    patched = tmp_path / "vocab4m_patched.gguf"
    receipt = gguf_surg.patch_metadata(
        str(src),
        str(patched),
        set_kvs={"tokenizer.chat_template": "patched-4m-chat-template"},
    )
    assert receipt["in_place"] is False
    assert gguf_surg.validate(str(patched), strict_align=align)["valid"] is True
    assert gguf_surg.tensor_sha256(str(patched)) == expected_digests

    shard_dir = tmp_path / "vocab4m_shards"
    # Shard 0 holds ~4.0 MiB header + 256 KiB tensor 0 (~4.25 MiB); shard 1 holds 256 KiB tensor 1
    manifest = gguf_surg.split_shards(str(patched), str(shard_dir), max_shard_bytes=4_600_000)
    assert len(manifest["shards"]) == 2
    for shard in manifest["shards"]:
        assert gguf_surg.validate(shard, strict_align=align)["valid"] is True

    merged = tmp_path / "vocab4m_merged.gguf"
    gguf_surg.merge_shards(str(shard_dir), str(merged))
    assert gguf_surg.validate(str(merged), strict_align=align)["valid"] is True
    assert gguf_surg.tensor_sha256(str(merged)) == expected_digests

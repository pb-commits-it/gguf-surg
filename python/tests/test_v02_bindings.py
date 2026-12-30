from __future__ import annotations

import json
import struct
from pathlib import Path

import gguf_surg
import pytest


def _gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def build_v02_gguf(path: Path, values: list[float] | None = None) -> None:
    vals = values if values is not None else [1.0, -2.0, 3.0, -4.0]
    align = 64
    buf = bytearray()
    buf += b"GGUF" + struct.pack("<IQQ", 3, 3, 4)
    # 4 KVs
    buf += _gguf_str("general.architecture") + struct.pack("<I", 8) + _gguf_str("llama")
    buf += _gguf_str("general.alignment") + struct.pack("<II", 4, align)
    buf += _gguf_str("llama.block_count") + struct.pack("<II", 4, 2)
    buf += _gguf_str("llama.rope.freq_base") + struct.pack("<If", 6, 10000.0)

    payload_one = b"".join(struct.pack("<f", v) for v in vals)
    stride = ((len(payload_one) + align - 1) // align) * align
    tensors = [
        ("token_embd.weight", 0),
        ("blk.0.attn_q.weight", stride),
        ("blk.1.attn_q.weight", stride * 2),
    ]
    for name, rel in tensors:
        buf += _gguf_str(name) + struct.pack("<IQIQ", 1, len(vals), 0, rel)
    rem = len(buf) % align
    if rem:
        buf += b"\x00" * (align - rem)
    for i in range(len(tensors)):
        buf += payload_one
        if i + 1 < len(tensors):
            buf += b"\x00" * (stride - len(payload_one))
    path.write_bytes(bytes(buf))


def build_matching_st(path: Path, values: list[float] | None = None) -> None:
    vals = values if values is not None else [1.0, -2.0, 3.0, -4.0]
    payload = b"".join(struct.pack("<f", v) for v in vals)
    n = len(payload)
    hdr = json.dumps({
        "model.embed_tokens.weight": {"dtype": "F32", "shape": [len(vals)], "data_offsets": [0, n]},
        "model.layers.0.self_attn.q_proj.weight": {"dtype": "F32", "shape": [len(vals)], "data_offsets": [n, 2 * n]},
        "model.layers.1.self_attn.q_proj.weight": {"dtype": "F32", "shape": [len(vals)], "data_offsets": [2 * n, 3 * n]},
    }).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + payload * 3)


def test_patch_metadata_and_patch_kv_preserve_v01_positional_calls(tmp_path: Path) -> None:
    src = tmp_path / "src.gguf"
    dst1 = tmp_path / "pos1.gguf"
    dst2 = tmp_path / "pos2.gguf"
    build_v02_gguf(src)

    # Exact v0.1 positional call order: (src, dst, set_kvs, set_u32, set_f32, set_bool, delete_keys)
    r1 = gguf_surg.patch_metadata(
        str(src),
        str(dst1),
        {"custom.s": "hello"},
        {"custom.u": 7},
        {"llama.rope.freq_base": 500000.0},
        {"custom.b": True},
        [],
    )
    assert r1["kv_count_after"] == 7
    assert gguf_surg.validate(str(dst1))["valid"] is True

    r2 = gguf_surg.patch_kv(
        str(src),
        str(dst2),
        {"custom.s": "world"},
        {"custom.u": 9},
        {"llama.rope.freq_base": 250000.0},
        {"custom.b": False},
        [],
    )
    assert r2["kv_count_after"] == 7
    assert gguf_surg.validate(str(dst2))["valid"] is True


def test_patch_v02_dry_run_dst_none_strict_types_and_confined_includes(tmp_path: Path) -> None:
    src = tmp_path / "model.gguf"
    build_v02_gguf(src)

    # dst=None with dry_run=False raises ValueError
    with pytest.raises(ValueError):
        gguf_surg.patch_metadata(str(src), None, set_kvs={"a": "b"}, dry_run=False)
    with pytest.raises(ValueError):
        gguf_surg.patch_kv(str(src), None, set_kvs={"a": "b"}, dry_run=False)

    # dst=None with dry_run=True returns PatchPlan dict with would_patch_in_place=False
    plan = gguf_surg.patch_metadata(
        str(src),
        None,
        set_i64={"custom.i64": -123456789},
        rename_keys={"llama.rope.freq_base": "llama.rope.freq_base_old"},
        dry_run=True,
    )
    assert plan["would_patch_in_place"] is False
    assert plan["kv_count_after"] == 5
    assert any(d["action"] == "rename" for d in plan["diffs"])

    # strict_types=True raises ValueError on type mismatch
    with pytest.raises(ValueError):
        gguf_surg.patch_metadata(
            str(src),
            None,
            set_u32={"llama.rope.freq_base": 42},
            strict_types=True,
            dry_run=True,
        )

    # Inline patch_script rejects @path without include_root (B7)
    inc_dir = tmp_path / "inc"
    inc_dir.mkdir()
    (inc_dir / "tpl.jinja").write_text("{# comment #}{{ messages }}", encoding="utf-8")
    with pytest.raises(ValueError):
        gguf_surg.patch_metadata(
            str(src),
            None,
            patch_script="set tokenizer.chat_template : str = @tpl.jinja\n",
            dry_run=True,
        )

    # With explicit include_root, confined @rel_path succeeds while traversal is rejected
    ok_plan = gguf_surg.patch_metadata(
        str(src),
        None,
        patch_script="set tokenizer.chat_template : str = @tpl.jinja\nset handle : str = @@pb\n",
        include_root=str(inc_dir),
        dry_run=True,
    )
    assert ok_plan["kv_count_after"] == 6
    with pytest.raises(ValueError):
        gguf_surg.patch_metadata(
            str(src),
            None,
            patch_script="set k : str = @../model.gguf\n",
            include_root=str(inc_dir),
            dry_run=True,
        )


def test_audit_extract_and_verify_equivalence_bindings(tmp_path: Path) -> None:
    gguf_p = tmp_path / "m.gguf"
    st_p = tmp_path / "m.safetensors"
    build_v02_gguf(gguf_p)
    build_matching_st(st_p)

    # audit_tensors
    rep = gguf_surg.audit_tensors(str(gguf_p), tensor_globs=["blk.*.attn_q.*"])
    assert rep["healthy"] is True
    assert rep["audited_tensors"] == 2
    assert rep["total_nan_count"] == 0

    nan_p = tmp_path / "nan.gguf"
    build_v02_gguf(nan_p, values=[1.0, float("nan"), 2.0, 3.0])
    nan_rep = gguf_surg.audit_tensors(str(nan_p))
    assert nan_rep["healthy"] is False
    assert nan_rep["total_nan_count"] == 3

    # extract_subset
    sub_p = tmp_path / "subset.gguf"
    ex = gguf_surg.extract_subset(
        str(gguf_p),
        str(sub_p),
        layers="1",
        reindex_layers=True,
        alignment=128,
    )
    assert ex["extracted_tensor_count"] == 2  # token_embd + reindexed blk.0
    assert ex["alignment"] == 128
    assert ex["updated_block_count"] == 1
    assert gguf_surg.validate(str(sub_p), strict_align=128)["valid"] is True

    # verify_equivalence
    eq = gguf_surg.verify_equivalence(str(gguf_p), str(st_p), mode="dequant", arch_map="auto")
    assert eq["equivalent"] is True
    assert eq["matched_tensors"] == 3

    # Perturbed safetensors fails exact, passes tolerance
    st_pert = tmp_path / "pert.safetensors"
    build_matching_st(st_pert, values=[1.01, -2.0, 3.0, -4.0])
    assert gguf_surg.verify_equivalence(str(gguf_p), str(st_pert))["equivalent"] is False
    assert (
        gguf_surg.verify_equivalence(str(gguf_p), str(st_pert), max_abs_err=0.02)["equivalent"]
        is True
    )

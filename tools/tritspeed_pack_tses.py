#!/usr/bin/env python3
"""Lossless GGUF v3 `split_gear_fused` -> `.tses` v2 (16 KiB) Remux Tool (`tritspeed-pack-tses`).

Repacks routed MoE experts from a canonical `split_gear_fused` GGUF v3 shard
into a contiguous 16 KiB-aligned `.tses` v2 store (`TRITSES2`, exact ABI match
to `kernels/include/tritspeed_common.h`) for:
  1. Giant 100B-671B SSD-bound MoEs (1-SQE reads)
  2. Non-4 KiB-multiple expert slices
  3. 8 GB edge HOBBIT `TQ1_0` miss-shadow deployments (`--hobbit-shadow`)
  4. Full hot-path CRC32C verification on external USB/SD storage
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Exact ABI constants synced with kernels/include/tritspeed_common.h
TS_SSD_ALIGN = 16384
TS_SSD_STORE_MAGIC_V2 = 0x3253455354524954  # "TRITSES2" LE
TS_SSD_BLOCK_MAGIC = 0x42455354             # "TSEB" LE
TS_SSD_FORMAT_VER = 2

TS_SSD_FLAG_HAS_HOBBIT_SHADOW = 1 << 0
TS_SSD_FLAG_GATE_UP_FUSED = 1 << 1

TS_PACK_TQ1_0 = 2
TS_PACK_TS_LM9 = 3
TS_PACK_TS_LM16 = 4
TS_ROT_SIGNED_H2048_S404 = 3

GGUF_MAGIC = 0x46554747
# Complete llama.cpp b13085 + TritSpeed v2 GGML type trait table (name, qk, block_bytes)
GGML_TYPE_TRAITS: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
    200: ("TS_LM9", 256, 106),
    201: ("TS_LM16", 256, 130),
    202: ("TS_TP2_0", 128, 68),
    203: ("TS_PTQ1_0", 128, 28),
    204: ("TS_PTQ2_0", 128, 56),
    205: ("TS_V5_PLE", 128, 0),
}

# Struct formats matching kernels/include/tritspeed_common.h byte-for-byte
STORE_HDR_CORE_FMT = "<QIIIIIIIIQQQ32sII4II"
STORE_HDR_FULL_FMT = STORE_HDR_CORE_FMT + "I"
INDEX_ENTRY_FMT = "<IIQIIIHHHBBBBBBIIQ2I"
BLOCK_HDR_FMT = "<IIIIIIIIIIBBBBBBH3fI9I9I9I9IQI9I"

assert struct.calcsize(STORE_HDR_FULL_FMT) == 128
assert struct.calcsize(INDEX_ENTRY_FMT) == 64
assert struct.calcsize(BLOCK_HDR_FMT) == 256


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


# Exact Castagnoli CRC32C (HW-accelerated via libts_direct_io / libts_ssd_store ctypes, SW fallback)
def _build_crc32c_table() -> list[int]:
    tbl = [0] * 256
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ 0x82F63B78 if (c & 1) else (c >> 1)
        tbl[i] = c
    return tbl


_CRC_T0 = _build_crc32c_table()


def _load_hw_crc32c():
    here = Path(__file__).resolve().parent
    cands = [
        (here.parent / "kernels" / "build" / "libts_direct_io.so", "ts_crc32c_hw_update"),
        (here.parent / "kernels" / "build" / "libts_direct_io.dylib", "ts_crc32c_hw_update"),
        (here.parent / "kernels" / "build" / "libts_ssd_store.so", "ts_ssd_crc32c_update"),
        (Path("libts_direct_io.so"), "ts_crc32c_hw_update"),
        (Path("libts_direct_io.dylib"), "ts_crc32c_hw_update"),
    ]
    for path, sym in cands:
        try:
            lib = ctypes.CDLL(str(path))
            fn = getattr(lib, sym)
            fn.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t]
            fn.restype = ctypes.c_uint32
            # Smoke-test standard CRC32C check value
            if fn(0, b"123456789", 9) == 0xE3069283:
                return fn
        except (OSError, AttributeError):
            continue
    return None


_HW_CRC32C_FN = _load_hw_crc32c()


def crc32c(data: bytes | bytearray | memoryview, init: int = 0) -> int:
    if _HW_CRC32C_FN is not None:
        if isinstance(data, bytes):
            return int(_HW_CRC32C_FN(init & 0xFFFFFFFF, data, len(data))) & 0xFFFFFFFF
        mv = memoryview(data)
        n = mv.nbytes
        if n == 0:
            return init & 0xFFFFFFFF
        buf = (ctypes.c_char * n).from_buffer(data) if isinstance(data, bytearray) else bytes(mv)
        return int(_HW_CRC32C_FN(init & 0xFFFFFFFF, buf, n)) & 0xFFFFFFFF
    c = (~init) & 0xFFFFFFFF
    tbl = _CRC_T0
    for b in data:
        c = tbl[(c ^ b) & 0xFF] ^ (c >> 8)
    return (~c) & 0xFFFFFFFF


def _read_gguf_str(fp: Any) -> str:
    (n,) = struct.unpack("<Q", fp.read(8))
    return fp.read(n).decode("utf-8")


def _read_gguf_val(fp: Any, vtype: int) -> Any:
    simple = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    if vtype in simple:
        fmt = simple[vtype]
        return struct.unpack(fmt, fp.read(struct.calcsize(fmt)))[0]
    if vtype == 8:
        return _read_gguf_str(fp)
    if vtype == 9:
        sub, cnt = struct.unpack("<IQ", fp.read(12))
        if sub in simple:
            fmt = simple[sub]
            esz = struct.calcsize(fmt)
            fp.seek(cnt * esz, os.SEEK_CUR)
            return None
        for _ in range(cnt):
            _read_gguf_val(fp, sub)
        return None
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def parse_gguf_v3(path: str | Path) -> dict[str, Any]:
    with open(path, "rb") as fp:
        magic, ver, n_tensors, n_kv = struct.unpack("<IIQQ", fp.read(24))
        if magic != GGUF_MAGIC or ver != 3:
            raise ValueError(f"Not a GGUF v3 file: magic=0x{magic:08x}, version={ver}")
        kvs: dict[str, Any] = {}
        for _ in range(n_kv):
            k = _read_gguf_str(fp)
            (vt,) = struct.unpack("<I", fp.read(4))
            kvs[k] = _read_gguf_val(fp, vt)

        alignment = int(kvs.get("general.alignment", 32))
        tensors: dict[str, dict[str, Any]] = {}
        for _ in range(n_tensors):
            name = _read_gguf_str(fp)
            (n_dims,) = struct.unpack("<I", fp.read(4))
            dims = [struct.unpack("<Q", fp.read(8))[0] for _ in range(n_dims)]
            gtype, rel_off = struct.unpack("<IQ", fp.read(12))
            if gtype not in GGML_TYPE_TRAITS:
                raise ValueError(f"Unsupported GGML type ID {gtype} on tensor {name!r}")
            _, qk, bsz = GGML_TYPE_TRAITS[gtype]
            rows = 1
            for d in dims[1:]:
                rows *= d
            nbytes = rows * (dims[0] // qk) * bsz if qk > 0 else 0
            tensors[name] = {
                "dims": dims,
                "ggml_type": gtype,
                "rel_offset": rel_off,
                "nbytes": nbytes,
            }
        data_start = align_up(fp.tell(), alignment)
        # P0-8: Real SHA-256 of GGUF header + KV + tensor info bytes (not filename!)
        fp.seek(0)
        hdr_hash = hashlib.sha256(fp.read(data_start)).digest()
    return {
        "kvs": kvs,
        "alignment": alignment,
        "data_start": data_start,
        "tensors": tensors,
        "header_sha256": hdr_hash,
    }


def _pack_expert_block(
    *,
    layer_id: int,
    expert_id: int,
    hidden_dim: int,
    expert_width: int,
    packing: int,
    gu_bytes: bytes,
    dn_bytes: bytes,
    align_bytes: int,
    shadow_file_offset: int = 0,
    shadow_block_bytes: int = 0,
) -> tuple[bytes, int, int]:
    gu_off = 256
    dn_off = align_up(gu_off + len(gu_bytes), 64)
    payload_bytes = dn_off + len(dn_bytes)
    block_bytes = align_up(payload_bytes, align_bytes)

    packed_off = [0] * 9
    packed_len = [0] * 9
    scale_off = [0] * 9
    scale_len = [0] * 9
    packed_off[0] = gu_off
    packed_len[0] = len(gu_bytes)
    packed_off[6] = dn_off   # projection 2 (down), plane 0 -> 2*3 + 0 = 6
    packed_len[6] = len(dn_bytes)

    flags = TS_SSD_FLAG_GATE_UP_FUSED | (TS_SSD_FLAG_HAS_HOBBIT_SHADOW if shadow_block_bytes > 0 else 0)
    hdr_zero_crc = struct.pack(
        BLOCK_HDR_FMT,
        TS_SSD_BLOCK_MAGIC,
        TS_SSD_FORMAT_VER,
        layer_id,
        expert_id,
        hidden_dim,
        expert_width,
        256,
        payload_bytes,
        block_bytes,
        0,  # checksum_crc32c zeroed during CRC calculation
        packing,
        TS_ROT_SIGNED_H2048_S404,
        1, 0, 1,
        flags,
        0,
        1.0, 1.0, 1.0,
        align_bytes,
        *packed_off,
        *packed_len,
        *scale_off,
        *scale_len,
        shadow_file_offset,
        shadow_block_bytes,
        *([0] * 9),
    )

    buf = bytearray(block_bytes)
    buf[0:256] = hdr_zero_crc
    buf[gu_off : gu_off + len(gu_bytes)] = gu_bytes
    buf[dn_off : dn_off + len(dn_bytes)] = dn_bytes
    crc = crc32c(memoryview(buf)[:payload_bytes])
    struct.pack_into("<I", buf, 36, crc)
    return bytes(buf), payload_bytes, crc


def remux_gguf_to_tses_v2(
    gguf_path: str | Path,
    out_path: str | Path,
    *,
    align_bytes: int = TS_SSD_ALIGN,
    hobbit_shadow_gguf: str | Path | None = None,
    crc_mode: int = 0,
) -> dict[str, Any]:
    """Losslessly remux a `split_gear_fused` GGUF v3 file into `.tses` v2 (`align_bytes = 16384`)."""
    if align_bytes < 4096 or (align_bytes & (align_bytes - 1)) != 0:
        raise ValueError(f"align_bytes must be a power of 2 >= 4096, got {align_bytes}")

    meta = parse_gguf_v3(gguf_path)
    tensors = meta["tensors"]
    data_start = meta["data_start"]
    kvs = meta["kvs"]

    shadow_meta = parse_gguf_v3(hobbit_shadow_gguf) if hobbit_shadow_gguf else None

    layer_ids = sorted(
        int(name.split(".")[1])
        for name in tensors
        if name.startswith("blk.") and name.endswith(".ffn_exp_map")
    )
    if not layer_ids:
        raise ValueError("No blk.*.ffn_exp_map tensors found in input GGUF")

    n_layers = max(layer_ids) + 1
    first_map = tensors[f"blk.{layer_ids[0]}.ffn_exp_map"]
    n_experts = int(first_map["dims"][0])
    hidden_dim = int(kvs.get("qwen4exp.embedding_length", 2048))
    expert_width = int(kvs.get("qwen4exp.expert_feed_forward_length", 512))

    total_experts = len(layer_ids) * n_experts
    index_offset = align_bytes
    index_bytes = total_experts * 64
    data_offset = align_up(index_offset + index_bytes, align_bytes)

    gear_info = {0: ("tq1_0", TS_PACK_TQ1_0), 1: ("lm9", TS_PACK_TS_LM9), 2: ("lm16", TS_PACK_TS_LM16)}

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    entries_bytes = bytearray()

    with open(gguf_path, "rb") as src_fp, open(out_p, "wb") as dst_fp:
        sh_fp = open(hobbit_shadow_gguf, "rb") if hobbit_shadow_gguf else None
        try:
            dst_fp.write(bytes(data_offset))
            cur_off = data_offset
            written_blocks = 0
            written_shadows = 0

            for li in layer_ids:
                map_t = tensors[f"blk.{li}.ffn_exp_map"]
                if map_t["ggml_type"] != 25:
                    raise ValueError(f"blk.{li}.ffn_exp_map must be I16 (25), got {map_t['ggml_type']}")
                src_fp.seek(data_start + map_t["rel_offset"])
                exp_map = np.frombuffer(src_fp.read(n_experts * 2), dtype="<i2")

                # P0-8: Read shadow GGUF's own ffn_exp_map if present so permuted experts map accurately!
                sh_exp_map: np.ndarray | None = None
                if shadow_meta is not None and sh_fp is not None:
                    s_map_t = shadow_meta["tensors"].get(f"blk.{li}.ffn_exp_map")
                    if s_map_t is not None:
                        sh_fp.seek(shadow_meta["data_start"] + s_map_t["rel_offset"])
                        sh_exp_map = np.frombuffer(sh_fp.read(n_experts * 2), dtype="<i2")

                for e in range(n_experts):
                    code = int(exp_map[e])
                    if code < 0:
                        raise ValueError(f"Unmapped expert code {code} at L{li} E{e}")
                    gid = (code >> 12) & 0x7
                    loc = code & 0x0FFF
                    if gid not in gear_info:
                        raise ValueError(f"Unsupported gear_id {gid} at L{li} E{e}")
                    suf, packing = gear_info[gid]

                    gu_t = tensors[f"blk.{li}.ffn_gate_up_exps.{suf}"]
                    dn_t = tensors[f"blk.{li}.ffn_down_exps.{suf}"]
                    ne_gu = int(gu_t["dims"][-1])
                    ne_dn = int(dn_t["dims"][-1])
                    if loc >= ne_gu or loc >= ne_dn:
                        raise ValueError(f"local_i={loc} out of bounds for L{li} gear={suf} ({ne_gu}/{ne_dn})")
                    gu_sz = gu_t["nbytes"] // ne_gu
                    dn_sz = dn_t["nbytes"] // ne_dn

                    src_fp.seek(data_start + gu_t["rel_offset"] + loc * gu_sz)
                    gu_raw = src_fp.read(gu_sz)
                    src_fp.seek(data_start + dn_t["rel_offset"] + loc * dn_sz)
                    dn_raw = src_fp.read(dn_sz)

                    sh_off = 0
                    sh_blk_bytes = 0
                    if shadow_meta is not None and sh_fp is not None and packing != TS_PACK_TQ1_0:
                        s_gu = shadow_meta["tensors"].get(f"blk.{li}.ffn_gate_up_exps.tq1_0")
                        s_dn = shadow_meta["tensors"].get(f"blk.{li}.ffn_down_exps.tq1_0")
                        if s_gu and s_dn:
                            if sh_exp_map is not None:
                                scode = int(sh_exp_map[e])
                                if scode < 0 or ((scode >> 12) & 0x7) != 0:
                                    raise ValueError(f"Shadow GGUF L{li} E{e} must map to tq1_0 (gid=0), got code={scode}")
                                s_loc = scode & 0x0FFF
                            else:
                                s_loc = e
                            s_ne_gu = int(s_gu["dims"][-1])
                            s_ne_dn = int(s_dn["dims"][-1])
                            if s_loc >= s_ne_gu or s_loc >= s_ne_dn:
                                raise ValueError(f"Shadow local_i={s_loc} out of bounds at L{li} E{e}")
                            s_gu_sz = s_gu["nbytes"] // s_ne_gu
                            s_dn_sz = s_dn["nbytes"] // s_ne_dn
                            sh_fp.seek(shadow_meta["data_start"] + s_gu["rel_offset"] + s_loc * s_gu_sz)
                            s_gu_raw = sh_fp.read(s_gu_sz)
                            sh_fp.seek(shadow_meta["data_start"] + s_dn["rel_offset"] + s_loc * s_dn_sz)
                            s_dn_raw = sh_fp.read(s_dn_sz)
                            sh_blob, _, _ = _pack_expert_block(
                                layer_id=li, expert_id=e,
                                hidden_dim=hidden_dim, expert_width=expert_width,
                                packing=TS_PACK_TQ1_0, gu_bytes=s_gu_raw, dn_bytes=s_dn_raw,
                                align_bytes=align_bytes,
                            )
                            sh_off = cur_off
                            sh_blk_bytes = len(sh_blob)
                            dst_fp.write(sh_blob)
                            cur_off += sh_blk_bytes
                            written_shadows += 1

                    blk_blob, pay_bytes, crc = _pack_expert_block(
                        layer_id=li, expert_id=e,
                        hidden_dim=hidden_dim, expert_width=expert_width,
                        packing=packing, gu_bytes=gu_raw, dn_bytes=dn_raw,
                        align_bytes=align_bytes,
                        shadow_file_offset=sh_off, shadow_block_bytes=sh_blk_bytes,
                    )
                    blk_off = cur_off
                    dst_fp.write(blk_blob)
                    cur_off += len(blk_blob)
                    written_blocks += 1

                    eflags = TS_SSD_FLAG_GATE_UP_FUSED | (TS_SSD_FLAG_HAS_HOBBIT_SHADOW if sh_blk_bytes > 0 else 0)
                    entries_bytes += struct.pack(
                        INDEX_ENTRY_FMT,
                        li, e, blk_off, len(blk_blob), pay_bytes, crc,
                        hidden_dim, expert_width, 256,
                        packing, TS_ROT_SIGNED_H2048_S404,
                        1, 0, 1, eflags,
                        loc, sh_blk_bytes, sh_off,
                        0, 0,
                    )
        finally:
            if sh_fp is not None:
                sh_fp.close()

        idx_crc = crc32c(entries_bytes)
        model_digest = meta["header_sha256"]
        store_flags = TS_SSD_FLAG_GATE_UP_FUSED | (TS_SSD_FLAG_HAS_HOBBIT_SHADOW if written_shadows > 0 else 0)
        hdr_core = struct.pack(
            STORE_HDR_CORE_FMT,
            TS_SSD_STORE_MAGIC_V2,
            TS_SSD_FORMAT_VER,
            align_bytes,
            n_layers,
            total_experts,
            TS_PACK_TS_LM9,
            TS_ROT_SIGNED_H2048_S404,
            256,
            store_flags,
            index_offset,
            index_bytes,
            data_offset,
            model_digest,
            align_bytes,
            crc_mode,
            0, 0, 0, 0,
            idx_crc,
        )
        hdr_crc = crc32c(hdr_core)
        hdr_full = hdr_core + struct.pack("<I", hdr_crc)
        assert len(hdr_full) == 128

        dst_fp.seek(0)
        dst_fp.write(hdr_full)
        dst_fp.seek(index_offset)
        dst_fp.write(entries_bytes)

    return {
        "out_path": str(out_p),
        "n_layers": n_layers,
        "total_experts": total_experts,
        "written_blocks": written_blocks,
        "written_shadows": written_shadows,
        "align_bytes": align_bytes,
        "total_bytes": out_p.stat().st_size,
        "hw_crc32c": _HW_CRC32C_FN is not None,
        "header_crc32c": f"0x{hdr_crc:08x}",
        "index_crc32c": f"0x{idx_crc:08x}",
    }


def verify_tses_v2(path: str | Path) -> dict[str, Any]:
    """Scrub header CRC32C, index CRC32C, EVERY primary block CRC32C, and EVERY HOBBIT shadow block CRC32C."""
    verified_shadows = 0
    with open(path, "rb") as fp:
        hdr_raw = fp.read(128)
        fields = struct.unpack(STORE_HDR_FULL_FMT, hdr_raw)
        magic, ver, hdr_bytes, n_layers, total_experts = fields[0:5]
        index_offset, index_bytes, data_offset = fields[9:12]
        align_bytes = fields[13]
        idx_crc, hdr_crc = fields[19], fields[20]
        if magic != TS_SSD_STORE_MAGIC_V2 or ver != TS_SSD_FORMAT_VER:
            raise ValueError(f"Bad .tses v2 header: magic=0x{magic:016x} ver={ver}")
        if crc32c(hdr_raw[:124]) != hdr_crc:
            raise ValueError("Store header CRC32C mismatch")

        fp.seek(index_offset)
        idx_raw = fp.read(index_bytes)
        if crc32c(idx_raw) != idx_crc:
            raise ValueError("Store index CRC32C mismatch")

        for i in range(total_experts):
            e = struct.unpack_from(INDEX_ENTRY_FMT, idx_raw, i * 64)
            li, ei, foff, bbytes, pbytes, ecrc = e[0:6]
            sh_bbytes, sh_foff = e[16], e[17]

            fp.seek(foff)
            blk = bytearray(fp.read(bbytes))
            bh = struct.unpack_from(BLOCK_HDR_FMT, blk, 0)
            if bh[0] != TS_SSD_BLOCK_MAGIC or bh[2] != li or bh[3] != ei:
                raise ValueError(f"Block header mismatch at L{li} E{ei}")
            saved_crc = bh[9]
            struct.pack_into("<I", blk, 36, 0)
            calc_crc = crc32c(memoryview(blk)[:pbytes])
            if calc_crc != saved_crc or calc_crc != ecrc:
                raise ValueError(f"Block CRC32C mismatch at L{li} E{ei}")

            # P0-8: Verify HOBBIT shadow block header & payload CRC32C!
            if sh_bbytes > 0:
                if sh_foff < data_offset or (sh_foff % align_bytes) != 0 or (sh_bbytes % align_bytes) != 0:
                    raise ValueError(f"Bad shadow alignment/offset at L{li} E{ei}")
                fp.seek(sh_foff)
                sblk = bytearray(fp.read(sh_bbytes))
                sbh = struct.unpack_from(BLOCK_HDR_FMT, sblk, 0)
                if sbh[0] != TS_SSD_BLOCK_MAGIC or sbh[2] != li or sbh[3] != ei or sbh[10] != TS_PACK_TQ1_0:
                    raise ValueError(f"Shadow block header mismatch at L{li} E{ei}")
                s_pbytes, s_saved_crc = sbh[7], sbh[9]
                struct.pack_into("<I", sblk, 36, 0)
                if crc32c(memoryview(sblk)[:s_pbytes]) != s_saved_crc:
                    raise ValueError(f"Shadow block CRC32C mismatch at L{li} E{ei}")
                verified_shadows += 1

    return {
        "verified_experts": total_experts,
        "verified_shadows": verified_shadows,
        "n_layers": n_layers,
        "align_bytes": align_bytes,
    }


def _write_mini_gguf(path: Path, tensors: list[tuple[str, list[int], int, bytes]], A: int = TS_SSD_ALIGN) -> None:
    kv_buf = bytearray()
    for k, v in [("general.alignment", A), ("qwen4exp.embedding_length", 256), ("qwen4exp.expert_feed_forward_length", 256)]:
        kb = k.encode("utf-8")
        kv_buf += struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, v)

    ti_buf = bytearray()
    rel = 0
    rels = []
    for name, dims, gtype, raw in tensors:
        nb = name.encode("utf-8")
        ti_buf += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims))
        for d in dims:
            ti_buf += struct.pack("<Q", d)
        ti_buf += struct.pack("<IQ", gtype, rel)
        rels.append(rel)
        rel = align_up(rel + len(raw), A)

    with open(path, "wb") as fp:
        fp.write(struct.pack("<IIQQ", GGUF_MAGIC, 3, len(tensors), 3))
        fp.write(kv_buf)
        fp.write(ti_buf)
        data_start = align_up(fp.tell(), A)
        fp.write(bytes(data_start - fp.tell()))
        for (_, _, _, raw), r_off in zip(tensors, rels):
            assert fp.tell() == data_start + r_off
            fp.write(raw)
            pad = align_up(fp.tell(), A) - fp.tell()
            if pad:
                fp.write(bytes(pad))


def run_self_test() -> int:
    """Test primary split_gear_fused remux + permuted HOBBIT shadow remux + shadow CRC verification."""
    assert crc32c(b"123456789") == 0xE3069283
    with tempfile.TemporaryDirectory(prefix="ts-pack-test-") as td:
        gguf_p = Path(td) / "mini_split_gear.gguf"
        sh_p = Path(td) / "mini_hobbit_shadow.gguf"
        tses_p = Path(td) / "mini_store.tses"

        gu_tq1 = bytes([(i * 13) & 0xFF for i in range(512 * 54)])
        dn_tq1 = bytes([(i * 17) & 0xFF for i in range(256 * 54)])
        gu_lm9 = bytes([(i * 19) & 0xFF for i in range(512 * 106)])
        dn_lm9 = bytes([(i * 23) & 0xFF for i in range(256 * 106)])
        exp_map = np.array([[0, (1 << 12) | 0], [0, (1 << 12) | 0]], dtype="<i2").tobytes()

        _write_mini_gguf(gguf_p, [
            ("blk.0.ffn_gate_up_exps.tq1_0", [256, 512, 1], 34, gu_tq1),
            ("blk.0.ffn_down_exps.tq1_0", [256, 256, 1], 34, dn_tq1),
            ("blk.0.ffn_gate_up_exps.lm9", [256, 512, 1], 200, gu_lm9),
            ("blk.0.ffn_down_exps.lm9", [256, 256, 1], 200, dn_lm9),
            ("blk.0.ffn_exp_map", [2, 2], 25, exp_map),
        ])

        # Permuted shadow GGUF: expert 1 is at local_i=0, expert 0 is at local_i=1!
        sh_gu_e1 = bytes([0xE1] * (512 * 54))
        sh_dn_e1 = bytes([0xD1] * (256 * 54))
        sh_gu_e0 = bytes([0xE0] * (512 * 54))
        sh_dn_e0 = bytes([0xD0] * (256 * 54))
        sh_map = np.array([[1, 0], [1, 0]], dtype="<i2").tobytes()  # e=0->loc=1, e=1->loc=0
        _write_mini_gguf(sh_p, [
            ("blk.0.ffn_gate_up_exps.tq1_0", [256, 512, 2], 34, sh_gu_e1 + sh_gu_e0),
            ("blk.0.ffn_down_exps.tq1_0", [256, 256, 2], 34, sh_dn_e1 + sh_dn_e0),
            ("blk.0.ffn_exp_map", [2, 2], 25, sh_map),
        ])

        info = remux_gguf_to_tses_v2(gguf_p, tses_p, hobbit_shadow_gguf=sh_p)
        ver = verify_tses_v2(tses_p)
        assert ver["verified_experts"] == 2 and ver["verified_shadows"] == 1 and ver["align_bytes"] == TS_SSD_ALIGN

        # Verify expert 1's HOBBIT shadow got local_i=0 (0xE1 / 0xD1), NOT raw index 1 (0xE0)!
        with open(tses_p, "rb") as fp:
            fp.seek(TS_SSD_ALIGN + 64)  # entry 1 (L0, E1)
            e1 = struct.unpack(INDEX_ENTRY_FMT, fp.read(64))
            sh_bbytes, sh_foff = e1[16], e1[17]
            fp.seek(sh_foff + 256)
            got_sh_gu = fp.read(len(sh_gu_e1))
            assert got_sh_gu == sh_gu_e1, "Permuted HOBBIT shadow ffn_exp_map mapping failed!"

        print(f"[PASS] tritspeed_pack_tses.py --self-test: remuxed & verified {info['written_blocks']} experts + "
              f"{ver['verified_shadows']} permuted HOBBIT shadow (hw_crc={info['hw_crc32c']}, hdr_crc={info['header_crc32c']})")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", "-i", help="Input split_gear_fused GGUF v3 file")
    ap.add_argument("--output", "-o", help="Output .tses v2 store path")
    ap.add_argument("--align", type=int, default=TS_SSD_ALIGN, help="Block alignment in bytes (default 16384)")
    ap.add_argument("--hobbit-shadow", default=None, help="Optional all-TQ1_0 GGUF shard for HOBBIT miss shadows")
    ap.add_argument("--verify", action="store_true", help="Verify all CRC32C checksums after remux (or verify --input directly)")
    ap.add_argument("--self-test", action="store_true", help="Run built-in remux & CRC32C verification test")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.verify and args.input and not args.output:
        res = verify_tses_v2(args.input)
        print(json.dumps(res, indent=2))
        return 0

    if not args.input or not args.output:
        ap.error("--input and --output are required (or pass --self-test)")

    info = remux_gguf_to_tses_v2(
        args.input,
        args.output,
        align_bytes=args.align,
        hobbit_shadow_gguf=args.hobbit_shadow,
    )
    if args.verify:
        info["verify"] = verify_tses_v2(args.output)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

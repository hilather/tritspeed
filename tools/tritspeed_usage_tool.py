#!/usr/bin/env python3
"""TritSpeed SSD Expert Offloading — GGUF alignment verifier & TSUSAGE1 sidecar tool.

Subcommands:
  check-gguf <shard1.gguf> [shard2.gguf ...] [--strict-16k] [--no-auto-shards]
      Verifies SSD offload §4.1 alignment (tensor_offset % 16384 == 0,
      slice_bytes % 4096 == 0 or % 16384 == 0 with --strict-16k), validates
      blk.<L>.ffn_exp_map entries, reports same_gu_dn and per-gear slice sizes.

  build-tsu <shard1.gguf> [shard2.gguf ...] --out <model>.expert-usage.tsu
            [--counts-json <counts.json>] [--with-crc] [--no-auto-shards]
      Computes SHA-256 over all MoE router tensors (blk.<L>.ffn_gate_inp.weight),
      optionally streams every expert gate_up/down slice to compute CRC32C,
      and writes a TSUSAGE1 v1 binary sidecar file.

  inspect <file.tsu> [--top N]
      Validates footer CRC32C and prints summary stats, digest, Gini coefficient,
      and top/bottom experts.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import struct
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Fast Castagnoli CRC32C (polynomial 0x82F63B78, matches ts_crc32c_hw/sw)
# ---------------------------------------------------------------------------

def _make_crc32c_tables() -> Tuple[List[int], List[List[int]]]:
    poly = 0x82F63B78
    t0 = [0] * 256
    for i in range(256):
        c = i
        for _ in range(8):
            c = ((c >> 1) ^ poly) if (c & 1) else (c >> 1)
        t0[i] = c
    tables = [t0]
    for _ in range(3):
        prev = tables[-1]
        nxt = [t0[v & 0xFF] ^ (v >> 8) for v in prev]
        tables.append(nxt)
    return t0, tables

_CRC32C_T0, _CRC32C_T4 = _make_crc32c_tables()

try:
    import crc32c as _native_crc32c  # type: ignore
except Exception:
    _native_crc32c = None

try:
    import google_crc32c as _google_crc32c  # type: ignore
except Exception:
    _google_crc32c = None


def crc32c_update(crc: int, data: bytes | memoryview) -> int:
    if _native_crc32c is not None:
        return int(_native_crc32c.crc32c(data, crc)) & 0xFFFFFFFF
    if _google_crc32c is not None:
        return int(_google_crc32c.value(bytes(data), crc)) & 0xFFFFFFFF
    mv = memoryview(data)
    n = len(mv)
    c = (~crc) & 0xFFFFFFFF
    t0, t1, t2, t3 = _CRC32C_T4
    i = 0
    n4 = n & ~3
    while i < n4:
        w = mv[i] | (mv[i + 1] << 8) | (mv[i + 2] << 16) | (mv[i + 3] << 24)
        c ^= w
        c = t3[c & 0xFF] ^ t2[(c >> 8) & 0xFF] ^ t1[(c >> 16) & 0xFF] ^ t0[(c >> 24) & 0xFF]
        i += 4
    while i < n:
        c = t0[(c ^ mv[i]) & 0xFF] ^ (c >> 8)
        i += 1
    return (~c) & 0xFFFFFFFF


def crc32c_bytes(data: bytes | memoryview) -> int:
    return crc32c_update(0, data)


# ---------------------------------------------------------------------------
# GGML / GGUF Type Table (stock llama.cpp b13085 + TritSpeed v2 private 200..205)
# Map: type_id -> (name, block_size_qk, type_size_bytes)
# ---------------------------------------------------------------------------

GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0:   ("F32",        1,   4),
    1:   ("F16",        1,   2),
    2:   ("Q4_0",      32,  18),
    3:   ("Q4_1",      32,  20),
    6:   ("Q5_0",      32,  22),
    7:   ("Q5_1",      32,  24),
    8:   ("Q8_0",      32,  34),
    9:   ("Q8_1",      32,  36),
    10:  ("Q2_K",     256,  84),
    11:  ("Q3_K",     256, 110),
    12:  ("Q4_K",     256, 144),
    13:  ("Q5_K",     256, 176),
    14:  ("Q6_K",     256, 210),
    15:  ("Q8_K",     256, 292),
    16:  ("IQ2_XXS",  256,  66),
    17:  ("IQ2_XS",   256,  74),
    18:  ("IQ3_XXS",  256,  98),
    19:  ("IQ1_S",    256,  50),
    20:  ("IQ4_NL",    32,  18),
    21:  ("IQ3_S",    256, 110),
    22:  ("IQ2_S",    256,  82),
    23:  ("IQ4_XS",   256, 136),
    24:  ("I8",         1,   1),
    25:  ("I16",        1,   2),
    26:  ("I32",        1,   4),
    27:  ("I64",        1,   8),
    28:  ("F64",        1,   8),
    29:  ("IQ1_M",    256,  56),
    30:  ("BF16",       1,   2),
    34:  ("TQ1_0",    256,  54),
    35:  ("TQ2_0",    256,  66),
    39:  ("MXFP4",     32,  17),
    40:  ("NVFP4",     64,  36),
    41:  ("Q1_0",     128,  18),
    42:  ("Q2_0",     128,  34),
    43:  ("F8_E4M3",    1,   1),
    # TritSpeed v2 private types (src/tritspeed/tritspeed_common.h)
    200: ("TS_LM9",   256, 106),
    201: ("TS_LM16",  256, 130),
    202: ("TS_TP2_0", 128,  68),
    203: ("TS_PTQ1_0",128,  28),
    204: ("TS_PTQ2_0",128,  56),
    205: ("TS_V5_PLE",128,   0),
}

GEAR_SLOT_NAMES = ("tq1_0", "lm9", "lm16")
GEAR_EXPECTED_TYPE_ID = (34, 200, 201)

# TSUSAGE1 v1 binary format constants (Spec §4.3 / Contract A)
TS_USAGE_MAGIC = b"TSUSAGE1"
TS_USAGE_VERSION = 1
TS_USAGE_FLAG_HAS_PROMPT_COUNTS = 1 << 0
TS_USAGE_FLAG_HAS_EXPERT_CRC = 1 << 1
TS_USAGE_HEADER_FMT = "<8sIIIIQ32s"  # 8 + 4 + 4 + 4 + 4 + 8 + 32 = 64 bytes
assert struct.calcsize(TS_USAGE_HEADER_FMT) == 64


@dataclass
class TensorInfo:
    name: str
    ne: Tuple[int, ...]
    type_id: int
    rel_offset: int
    abs_offset: int
    nbytes: int
    shard_path: str
    shard_idx: int

    @property
    def type_name(self) -> str:
        info = GGML_TYPES.get(self.type_id)
        return info[0] if info else f"TYPE_{self.type_id}"


@dataclass
class GGUFModel:
    shards: List[str]
    kv: Dict[str, object]
    alignments: Dict[str, int]
    data_offsets: Dict[str, int]
    tensors: Dict[str, TensorInfo]


def _align_up(val: int, align: int) -> int:
    if align <= 1:
        return val
    return ((val + align - 1) // align) * align


def _tensor_nbytes(ne: Sequence[int], type_id: int) -> int:
    if type_id not in GGML_TYPES:
        raise ValueError(f"Unknown GGML type id {type_id}")
    _, qk, ts = GGML_TYPES[type_id]
    if not ne:
        return 0
    ne0 = ne[0]
    if ne0 % qk != 0:
        raise ValueError(f"ne[0]={ne0} not divisible by block size qk={qk} for type {type_id}")
    rows = 1
    for d in ne[1:]:
        rows *= d
    return (ne0 // qk) * ts * rows


def _read_exact(f, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"Unexpected EOF (wanted {n} bytes, got {len(buf)})")
    return buf


def _read_gguf_str(f) -> str:
    (n,) = struct.unpack("<Q", _read_exact(f, 8))
    return _read_exact(f, n).decode("utf-8", errors="replace")


_GGUF_SCALAR_FMTS = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}


def _read_gguf_val(f, vtype: int, keep_large: bool = False):
    if vtype == 8:  # STRING
        return _read_gguf_str(f)
    if vtype in _GGUF_SCALAR_FMTS:
        fmt, sz = _GGUF_SCALAR_FMTS[vtype]
        return struct.unpack(fmt, _read_exact(f, sz))[0]
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if elem_type == 8:
            if not keep_large and count > 256:
                for _ in range(count):
                    (slen,) = struct.unpack("<Q", _read_exact(f, 8))
                    f.seek(slen, os.SEEK_CUR)
                return f"<string[{count}]>"
            return [_read_gguf_str(f) for _ in range(count)]
        if elem_type in _GGUF_SCALAR_FMTS:
            fmt, sz = _GGUF_SCALAR_FMTS[elem_type]
            if not keep_large and count > 256:
                f.seek(count * sz, os.SEEK_CUR)
                return f"<array(type={elem_type})[{count}]>"
            raw = _read_exact(f, count * sz)
            return list(struct.unpack("<" + fmt[1] * count, raw))
        # Nested array
        return [_read_gguf_val(f, elem_type, keep_large=keep_large) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF value type {vtype}")


def expand_shards(paths: Sequence[str], auto_shards: bool = True) -> List[str]:
    if not paths:
        raise ValueError("No GGUF shard path provided")
    if len(paths) == 1 and auto_shards:
        p = paths[0]
        m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", p)
        if m:
            prefix, _, total_s = m.groups()
            total = int(total_s)
            found = [f"{prefix}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
            if all(os.path.isfile(fp) for fp in found):
                return found
    return list(paths)


def parse_gguf_shards(paths: Sequence[str]) -> GGUFModel:
    kv: Dict[str, object] = {}
    alignments: Dict[str, int] = {}
    data_offsets: Dict[str, int] = {}
    tensors: Dict[str, TensorInfo] = {}

    for sidx, spath in enumerate(paths):
        with open(spath, "rb") as f:
            magic = _read_exact(f, 4)
            if magic != b"GGUF":
                raise ValueError(f"{spath}: invalid GGUF magic {magic!r}")
            version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(f, 20))
            if version not in (2, 3):
                raise ValueError(f"{spath}: unsupported GGUF version {version}")

            shard_kv: Dict[str, object] = {}
            for _ in range(n_kv):
                key = _read_gguf_str(f)
                (vtype,) = struct.unpack("<I", _read_exact(f, 4))
                keep = (
                    key.startswith("tritspeed.")
                    or key.startswith("general.")
                    or key.endswith("expert_count")
                    or key.endswith(".block_count")
                )
                val = _read_gguf_val(f, vtype, keep_large=keep)
                shard_kv[key] = val
                if key not in kv:
                    kv[key] = val

            align = int(shard_kv.get("general.alignment", 32))
            alignments[spath] = align

            raw_tensors = []
            for _ in range(n_tensors):
                tname = _read_gguf_str(f)
                (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
                ne = struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims))
                type_id, rel_offset = struct.unpack("<IQ", _read_exact(f, 12))
                raw_tensors.append((tname, ne, type_id, rel_offset))

            header_end = f.tell()
            data_off = _align_up(header_end, align)
            data_offsets[spath] = data_off
            file_size = os.path.getsize(spath)

            for tname, ne, type_id, rel_offset in raw_tensors:
                abs_off = data_off + rel_offset
                nb = _tensor_nbytes(ne, type_id)
                if abs_off + nb > file_size:
                    raise ValueError(
                        f"{spath}: tensor '{tname}' range [{abs_off}, {abs_off + nb}) exceeds file size {file_size}"
                    )
                if tname in tensors:
                    raise ValueError(f"Duplicate tensor '{tname}' across shards")
                tensors[tname] = TensorInfo(
                    name=tname,
                    ne=tuple(int(x) for x in ne),
                    type_id=type_id,
                    rel_offset=rel_offset,
                    abs_offset=abs_off,
                    nbytes=nb,
                    shard_path=spath,
                    shard_idx=sidx,
                )

    return GGUFModel(
        shards=list(paths),
        kv=kv,
        alignments=alignments,
        data_offsets=data_offsets,
        tensors=tensors,
    )


def parse_gear_id_to_slot(kv: Dict[str, object]) -> List[int]:
    gear_id_to_slot = [0, 1, 2, -1, -1, -1, -1, -1]
    raw = kv.get("tritspeed.exp_map_gear_ids")
    if isinstance(raw, str) and raw.strip():
        obj = json.loads(raw)
        gear_id_to_slot = [-1] * 8
        for k, v in obj.items():
            gid = int(v)
            if not (0 <= gid < 8):
                raise ValueError(f"tritspeed.exp_map_gear_ids: invalid gear id {gid}")
            if k in ("tq1_0", "t1p"):
                gear_id_to_slot[gid] = 0
            elif k in ("lm9", "ts_lm9"):
                gear_id_to_slot[gid] = 1
            elif k in ("lm16", "ts_lm16"):
                gear_id_to_slot[gid] = 2
            else:
                raise ValueError(f"tritspeed.exp_map_gear_ids: unknown gear '{k}'")
    return gear_id_to_slot


def get_trunk_block_count(kv: Dict[str, object]) -> Optional[int]:
    arch = kv.get("general.architecture")
    block_count: Optional[int] = None
    nextn = 0
    if isinstance(arch, str) and arch:
        val = kv.get(f"{arch}.block_count")
        if isinstance(val, int) and val > 0:
            block_count = val
        nv = kv.get(f"{arch}.nextn_predict_layers")
        if isinstance(nv, int) and nv > 0:
            nextn = nv
    if block_count is None:
        for k, v in kv.items():
            if k.endswith(".block_count") and isinstance(v, int) and v > 0:
                block_count = v
            elif k.endswith(".nextn_predict_layers") and isinstance(v, int) and v > 0:
                nextn = v
    if block_count is not None and arch == "qwen4exp" and nextn > 0 and block_count > nextn:
        # In qwen4exp GGUF, block_count includes nextn_predict_layers (e.g. 41 = 40 trunk + 1 MTP).
        return block_count - nextn
    return block_count


def find_split_gear_blocks(model: GGUFModel, include_mtp: bool = False) -> List[int]:
    block_count = None if include_mtp else get_trunk_block_count(model.kv)
    blocks = []
    pat = re.compile(r"^blk\.(\d+)\.ffn_exp_map$")
    for name in model.tensors:
        m = pat.match(name)
        if m:
            blk = int(m.group(1))
            if block_count is not None and blk >= block_count:
                continue
            blocks.append(blk)
    return sorted(blocks)


def read_exp_map(t: TensorInfo) -> Tuple[List[int], List[int]]:
    if t.type_id != 25 or len(t.ne) != 2 or t.ne[1] != 2:
        raise ValueError(f"{t.name}: expected I16 [n_expert, 2], got {t.type_name} {list(t.ne)}")
    n_exp = t.ne[0]
    with open(t.shard_path, "rb") as f:
        f.seek(t.abs_offset)
        raw = _read_exact(f, 2 * n_exp * 2)
    vals = struct.unpack(f"<{2 * n_exp}h", raw)
    return list(vals[:n_exp]), list(vals[n_exp:])


def compute_router_digest(model: GGUFModel, block_indices: Sequence[int]) -> bytes:
    """SHA-256 over all MoE router tensors (blk.<L>.ffn_gate_inp.weight) in ascending block order."""
    h = hashlib.sha256()
    open_files: Dict[str, object] = {}
    try:
        for blk in block_indices:
            rname = f"blk.{blk}.ffn_gate_inp.weight"
            if rname not in model.tensors:
                raise ValueError(f"Missing router tensor '{rname}' needed for model_tensor_digest")
            t = model.tensors[rname]
            f = open_files.get(t.shard_path)
            if f is None:
                f = open(t.shard_path, "rb")
                open_files[t.shard_path] = f
            f.seek(t.abs_offset)
            rem = t.nbytes
            while rem > 0:
                chunk = f.read(min(rem, 4 * 1024 * 1024))
                if not chunk:
                    raise EOFError(f"Unexpected EOF reading {rname}")
                h.update(chunk)
                rem -= len(chunk)
    finally:
        for f in open_files.values():
            f.close()
    return h.digest()


# ---------------------------------------------------------------------------
# Subcommand: check-gguf
# ---------------------------------------------------------------------------

def cmd_check_gguf(args: argparse.Namespace) -> int:
    shards = expand_shards(args.shards, auto_shards=not args.no_auto_shards)
    model = parse_gguf_shards(shards)
    gear_id_to_slot = parse_gear_id_to_slot(model.kv)
    blocks = find_split_gear_blocks(model, include_mtp=bool(getattr(args, "include_mtp", False)))

    slice_req_align = 16384 if args.strict_16k else 4096
    offset_req_align = 16384

    arch = str(model.kv.get("general.architecture", "unknown"))
    print(f"Model shards      : {len(shards)}")
    for s in shards:
        print(f"  - {os.path.basename(s)} (general.alignment={model.alignments[s]}, data_offset={model.data_offsets[s]})")
    print(f"Architecture      : {arch}")
    print(f"TritSpeed layout  : {model.kv.get('tritspeed.layout', 'n/a')} (format_version={model.kv.get('tritspeed.format_version', 'n/a')})")
    print(f"Split-gear layers : {len(blocks)} ({blocks[0]}..{blocks[-1]})" if blocks else "Split-gear layers : 0")

    errors: List[str] = []
    warnings: List[str] = []

    for s, al in model.alignments.items():
        if al < offset_req_align or (al % offset_req_align) != 0:
            errors.append(f"shard {os.path.basename(s)}: general.alignment={al} is not a multiple of {offset_req_align}")

    if not blocks:
        errors.append("No blk.<L>.ffn_exp_map tensors found (not a split_gear_fused GGUF)")

    n_expert_ref: Optional[int] = None
    all_same_gu_dn = True
    gear_gu_counts = [0, 0, 0]
    gear_dn_counts = [0, 0, 0]
    gear_gu_slice_sizes: List[set[int]] = [set(), set(), set()]
    gear_dn_slice_sizes: List[set[int]] = [set(), set(), set()]
    total_routed_bytes = 0
    non_16k_slices = 0

    for il in blocks:
        t_map = model.tensors[f"blk.{il}.ffn_exp_map"]
        row_gu, row_dn = read_exp_map(t_map)
        n_exp = len(row_gu)
        if n_expert_ref is None:
            n_expert_ref = n_exp
        elif n_exp != n_expert_ref:
            errors.append(f"blk.{il}.ffn_exp_map has n_expert={n_exp}, expected {n_expert_ref}")

        if row_gu != row_dn:
            all_same_gu_dn = False

        gu_tensors: List[Optional[TensorInfo]] = [None, None, None]
        dn_tensors: List[Optional[TensorInfo]] = [None, None, None]
        total_gu_ne = 0
        total_dn_ne = 0

        for g, suf in enumerate(GEAR_SLOT_NAMES):
            gu_name = f"blk.{il}.ffn_gate_up_exps.{suf}"
            dn_name = f"blk.{il}.ffn_down_exps.{suf}"
            for half_name, tname, dst_arr, count_arr, sz_set in (
                ("gate_up", gu_name, gu_tensors, gear_gu_counts, gear_gu_slice_sizes),
                ("down",    dn_name, dn_tensors, gear_dn_counts, gear_dn_slice_sizes),
            ):
                ti = model.tensors.get(tname)
                if ti is None:
                    continue
                dst_arr[g] = ti
                if len(ti.ne) != 3 or ti.ne[2] <= 0:
                    errors.append(f"{tname}: expected 3D tensor with ne[2] > 0, got {list(ti.ne)}")
                    continue
                if ti.type_id != GEAR_EXPECTED_TYPE_ID[g]:
                    errors.append(
                        f"{tname}: expected type {GGML_TYPES[GEAR_EXPECTED_TYPE_ID[g]][0]}, got {ti.type_name}"
                    )
                ne2 = ti.ne[2]
                if half_name == "gate_up":
                    total_gu_ne += ne2
                else:
                    total_dn_ne += ne2
                count_arr[g] += ne2
                total_routed_bytes += ti.nbytes

                if ti.nbytes % ne2 != 0:
                    errors.append(f"{tname}: nbytes={ti.nbytes} not divisible by ne[2]={ne2}")
                    continue
                slice_b = ti.nbytes // ne2
                sz_set[g].add(slice_b)

                if ti.abs_offset % offset_req_align != 0:
                    errors.append(
                        f"{tname}: abs_offset={ti.abs_offset} not {offset_req_align}-byte aligned "
                        f"(rem={ti.abs_offset % offset_req_align})"
                    )
                if slice_b % slice_req_align != 0:
                    errors.append(
                        f"{tname}: slice_bytes={slice_b} not {slice_req_align}-byte aligned "
                        f"(rem={slice_b % slice_req_align})"
                    )
                if slice_b % 16384 != 0:
                    non_16k_slices += 1

        if total_gu_ne != n_exp or total_dn_ne != n_exp:
            errors.append(f"blk.{il}: gear expert count mismatch gu={total_gu_ne}, dn={total_dn_ne}, expected={n_exp}")

        # Validate every ffn_exp_map entry
        for half_idx, (row, t_arr) in enumerate(((row_gu, gu_tensors), (row_dn, dn_tensors))):
            seen_locs = [set(), set(), set()]
            for e, code in enumerate(row):
                if code < 0:
                    errors.append(f"blk.{il}.ffn_exp_map[{half_idx},{e}] = {code} < 0")
                    continue
                gid = (code >> 12) & 0x7
                loc = code & 0xFFF
                slot = gear_id_to_slot[gid]
                if slot < 0 or slot >= 3 or t_arr[slot] is None:
                    errors.append(f"blk.{il}.ffn_exp_map[{half_idx},{e}] -> invalid gear (gid={gid}, slot={slot})")
                    continue
                if loc >= t_arr[slot].ne[2]:
                    errors.append(f"blk.{il}.ffn_exp_map[{half_idx},{e}] -> loc={loc} >= ne[2]={t_arr[slot].ne[2]}")
                    continue
                if loc in seen_locs[slot]:
                    errors.append(f"blk.{il}.ffn_exp_map[{half_idx},{e}] -> duplicate loc={loc} in gear {GEAR_SLOT_NAMES[slot]}")
                seen_locs[slot].add(loc)

    print(f"Experts / layer   : {n_expert_ref}")
    print(f"same_gu_dn        : {all_same_gu_dn}")
    print(f"Total routed bytes: {total_routed_bytes:,} B ({total_routed_bytes / (1024**3):.3f} GiB / {total_routed_bytes / 1e9:.3f} GB)")
    print("Per-gear breakdown:")
    for g, suf in enumerate(GEAR_SLOT_NAMES):
        gu_sz = sorted(gear_gu_slice_sizes[g])
        dn_sz = sorted(gear_dn_slice_sizes[g])
        gu_al = [f"{s} B (4K:{s%4096==0}, 8K:{s%8192==0}, 16K:{s%16384==0})" for s in gu_sz]
        dn_al = [f"{s} B (4K:{s%4096==0}, 8K:{s%8192==0}, 16K:{s%16384==0})" for s in dn_sz]
        print(f"  {suf:5s}: gu_exps={gear_gu_counts[g]:5d} dn_exps={gear_dn_counts[g]:5d}")
        if gu_al:
            print(f"         gate_up slice = {', '.join(gu_al)}")
        if dn_al:
            print(f"         down    slice = {', '.join(dn_al)}")

    if non_16k_slices > 0 and not args.strict_16k:
        warnings.append(
            f"{non_16k_slices} gear tensor(s) have slice_bytes that are 4 KiB/8 KiB aligned but not 16 KiB aligned "
            "(OK for Linux/Win O_DIRECT 4 KiB alignment; macOS F_NOCACHE uses 16 KiB bracket over-read)"
        )

    for w in warnings:
        print(f"WARN : {w}")
    for e in errors[:25]:
        print(f"ERROR: {e}")
    if len(errors) > 25:
        print(f"ERROR: ... and {len(errors) - 25} more error(s)")

    if errors:
        print(f"RESULT: FAIL ({len(errors)} error(s))")
        return 1
    mode = "strict-16K" if args.strict_16k else "native-O_DIRECT-4K"
    print(f"RESULT: PASS ({mode})")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: build-tsu
# ---------------------------------------------------------------------------

def _load_counts_json(
    path: str, block_indices: Sequence[int], n_experts: int
) -> Tuple[List[int], Optional[List[int]], int]:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    n_layers = len(block_indices)
    blk_to_idx = {b: i for i, b in enumerate(block_indices)}

    def parse_matrix(src) -> List[int]:
        flat = [0] * (n_layers * n_experts)
        if isinstance(src, list):
            if len(src) == n_layers * n_experts and (not src or not isinstance(src[0], list)):
                return [int(x) for x in src]
            if len(src) != n_layers:
                raise ValueError(f"Counts list length {len(src)} != n_layers {n_layers}")
            for li, row in enumerate(src):
                if len(row) != n_experts:
                    raise ValueError(f"Counts row {li} length {len(row)} != n_experts {n_experts}")
                for e, v in enumerate(row):
                    flat[li * n_experts + e] = int(v)
            return flat
        if isinstance(src, dict):
            for k, row in src.items():
                ks = str(k)
                if ks.startswith("blk."):
                    ks = ks[4:]
                blk = int(ks)
                if blk not in blk_to_idx:
                    continue
                li = blk_to_idx[blk]
                if len(row) != n_experts:
                    raise ValueError(f"Counts row for blk.{blk} length {len(row)} != n_experts {n_experts}")
                for e, v in enumerate(row):
                    flat[li * n_experts + e] = int(v)
            return flat
        raise ValueError("Unsupported counts JSON structure")

    n_tokens = 0
    counts_prompt: Optional[List[int]] = None
    if isinstance(obj, dict):
        n_tokens = int(obj.get("n_tokens", 0))
        gen_src = obj.get("counts_gen", obj.get("counts", obj.get("layers")))
        if gen_src is None:
            # Assume dict directly maps block_index -> [counts...]
            gen_src = obj
        counts_gen = parse_matrix(gen_src)
        if "counts_prompt" in obj and obj["counts_prompt"] is not None:
            counts_prompt = parse_matrix(obj["counts_prompt"])
    else:
        counts_gen = parse_matrix(obj)

    return counts_gen, counts_prompt, n_tokens


def _compute_expert_crcs(
    model: GGUFModel,
    block_indices: Sequence[int],
    n_experts: int,
    gear_id_to_slot: Sequence[int],
) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    open_files: Dict[str, object] = {}
    try:
        def get_file(p: str):
            f = open_files.get(p)
            if f is None:
                f = open(p, "rb")
                open_files[p] = f
            return f

        for idx_l, il in enumerate(block_indices):
            t_map = model.tensors[f"blk.{il}.ffn_exp_map"]
            row_gu, row_dn = read_exp_map(t_map)
            gu_t = [model.tensors.get(f"blk.{il}.ffn_gate_up_exps.{s}") for s in GEAR_SLOT_NAMES]
            dn_t = [model.tensors.get(f"blk.{il}.ffn_down_exps.{s}") for s in GEAR_SLOT_NAMES]

            for e in range(n_experts):
                c0 = row_gu[e]
                g0 = gear_id_to_slot[(c0 >> 12) & 0x7]
                l0 = c0 & 0xFFF
                t0 = gu_t[g0]
                assert t0 is not None
                sb0 = t0.nbytes // t0.ne[2]
                f0 = get_file(t0.shard_path)
                f0.seek(t0.abs_offset + l0 * sb0)
                crc_gu = crc32c_bytes(_read_exact(f0, sb0))

                c1 = row_dn[e]
                g1 = gear_id_to_slot[(c1 >> 12) & 0x7]
                l1 = c1 & 0xFFF
                t1 = dn_t[g1]
                assert t1 is not None
                sb1 = t1.nbytes // t1.ne[2]
                f1 = get_file(t1.shard_path)
                f1.seek(t1.abs_offset + l1 * sb1)
                crc_dn = crc32c_bytes(_read_exact(f1, sb1))

                out.append((crc_gu, crc_dn))

            if (idx_l + 1) % 8 == 0 or idx_l + 1 == len(block_indices):
                print(f"  computed CRC32C for {idx_l + 1}/{len(block_indices)} layers...", file=sys.stderr)
    finally:
        for f in open_files.values():
            f.close()
    return out


def cmd_build_tsu(args: argparse.Namespace) -> int:
    shards = expand_shards(args.shards, auto_shards=not args.no_auto_shards)
    model = parse_gguf_shards(shards)
    gear_id_to_slot = parse_gear_id_to_slot(model.kv)
    blocks = find_split_gear_blocks(model, include_mtp=bool(getattr(args, "include_mtp", False)))
    if not blocks:
        print("ERROR: no split-gear MoE layers found in GGUF", file=sys.stderr)
        return 1

    first_map = model.tensors[f"blk.{blocks[0]}.ffn_exp_map"]
    n_experts = first_map.ne[0]
    n_layers = len(blocks)

    digest = compute_router_digest(model, blocks)

    if args.counts_json:
        counts_gen, counts_prompt, n_tokens = _load_counts_json(args.counts_json, blocks, n_experts)
    else:
        fill_val = 0 if args.zero_counts else 1
        counts_gen = [fill_val] * (n_layers * n_experts)
        counts_prompt = None
        n_tokens = 0

    if args.n_tokens is not None:
        n_tokens = int(args.n_tokens)

    flags = 0
    if counts_prompt is not None:
        flags |= TS_USAGE_FLAG_HAS_PROMPT_COUNTS

    crcs: Optional[List[Tuple[int, int]]] = None
    if args.with_crc:
        flags |= TS_USAGE_FLAG_HAS_EXPERT_CRC
        crcs = _compute_expert_crcs(model, blocks, n_experts, gear_id_to_slot)

    payload = bytearray()
    payload += struct.pack(
        TS_USAGE_HEADER_FMT,
        TS_USAGE_MAGIC,
        TS_USAGE_VERSION,
        n_layers,
        n_experts,
        flags,
        n_tokens,
        digest,
    )
    payload += struct.pack(f"<{n_layers}I", *blocks)
    payload += struct.pack(f"<{len(counts_gen)}Q", *counts_gen)
    if counts_prompt is not None:
        payload += struct.pack(f"<{len(counts_prompt)}Q", *counts_prompt)
    if crcs is not None:
        flat_crc = []
        for g_c, d_c in crcs:
            flat_crc.append(g_c)
            flat_crc.append(d_c)
        payload += struct.pack(f"<{len(flat_crc)}I", *flat_crc)

    footer_crc = crc32c_bytes(payload)
    payload += struct.pack("<I", footer_crc)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(payload)

    print(f"Wrote {args.out} ({len(payload):,} bytes)")
    print(f"  n_layers={n_layers}, n_experts={n_experts}, n_tokens={n_tokens}, flags=0x{flags:x}")
    print(f"  model_tensor_digest={digest.hex()}")
    print(f"  footer_crc32c=0x{footer_crc:08x}")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: inspect
# ---------------------------------------------------------------------------

def _gini(values: Sequence[int]) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    s = sorted(values)
    total = sum(s)
    if total == 0:
        return 0.0
    cum = 0
    for i, v in enumerate(s, start=1):
        cum += i * v
    return (2.0 * cum) / (n * total) - (n + 1.0) / n


def cmd_inspect(args: argparse.Namespace) -> int:
    with open(args.path, "rb") as f:
        data = f.read()

    if len(data) < 68:
        print(f"ERROR: file too small ({len(data)} bytes < 68)", file=sys.stderr)
        return 1

    magic, version, n_layers, n_experts, flags, n_tokens, digest = struct.unpack_from(TS_USAGE_HEADER_FMT, data, 0)
    if magic != TS_USAGE_MAGIC:
        print(f"ERROR: bad magic {magic!r} (expected {TS_USAGE_MAGIC!r})", file=sys.stderr)
        return 1
    if version != TS_USAGE_VERSION:
        print(f"ERROR: unsupported version {version} (expected {TS_USAGE_VERSION})", file=sys.stderr)
        return 1

    has_prompt = (flags & TS_USAGE_FLAG_HAS_PROMPT_COUNTS) != 0
    has_crc = (flags & TS_USAGE_FLAG_HAS_EXPERT_CRC) != 0

    expected_size = 64 + 4 * n_layers + 8 * n_layers * n_experts
    if has_prompt:
        expected_size += 8 * n_layers * n_experts
    if has_crc:
        expected_size += 8 * n_layers * n_experts
    expected_size += 4

    if len(data) != expected_size:
        print(f"ERROR: file size {len(data)} != expected {expected_size}", file=sys.stderr)
        return 1

    (stored_crc,) = struct.unpack_from("<I", data, len(data) - 4)
    calc_crc = crc32c_bytes(memoryview(data)[:-4])
    if stored_crc != calc_crc:
        print(f"ERROR: footer CRC32C mismatch (stored=0x{stored_crc:08x}, calc=0x{calc_crc:08x})", file=sys.stderr)
        return 1

    off = 64
    blocks = list(struct.unpack_from(f"<{n_layers}I", data, off))
    off += 4 * n_layers

    n_total = n_layers * n_experts
    counts_gen = list(struct.unpack_from(f"<{n_total}Q", data, off))
    off += 8 * n_total

    counts_prompt = None
    if has_prompt:
        counts_prompt = list(struct.unpack_from(f"<{n_total}Q", data, off))
        off += 8 * n_total

    total_picks = sum(counts_gen)
    zero_exps = sum(1 for c in counts_gen if c == 0)
    gini_all = _gini(counts_gen)

    layer_ginis = []
    for li in range(n_layers):
        row = counts_gen[li * n_experts : (li + 1) * n_experts]
        layer_ginis.append(_gini(row))
    layer_ginis_sorted = sorted(layer_ginis)

    print(f"File               : {args.path} ({len(data):,} bytes)")
    print(f"Header             : magic=TSUSAGE1 version={version} flags=0x{flags:x} (prompt={has_prompt}, crc={has_crc})")
    print(f"Footer CRC32C      : 0x{stored_crc:08x} (OK)")
    print(f"Model digest SHA256: {digest.hex()}")
    print(f"Shape              : n_layers={n_layers}, n_experts={n_experts} ({n_total:,} total slots)")
    print(f"Block indices      : {blocks[0]}..{blocks[-1]} ({len(blocks)} layers)" if blocks else "Block indices      : []")
    print(f"Tokens profiled    : {n_tokens:,}")
    print(f"Gen total picks    : {total_picks:,} (zero-count experts: {zero_exps:,} / {n_total:,})")
    if counts_prompt is not None:
        print(f"Prompt total picks : {sum(counts_prompt):,}")
    print(
        f"Gini coefficient   : global={gini_all:.4f} "
        f"(per-layer min={layer_ginis_sorted[0]:.4f}, med={layer_ginis_sorted[len(layer_ginis_sorted)//2]:.4f}, max={layer_ginis_sorted[-1]:.4f})"
        if layer_ginis_sorted else f"Gini coefficient   : global={gini_all:.4f}"
    )

    ranked = sorted(
        ((counts_gen[li * n_experts + e], blocks[li], e) for li in range(n_layers) for e in range(n_experts)),
        key=lambda x: (-x[0], x[1], x[2]),
    )
    k = min(args.top, len(ranked))
    print(f"Top {k} experts:")
    for cnt, blk, eid in ranked[:k]:
        pct = (100.0 * cnt / total_picks) if total_picks else 0.0
        print(f"  blk.{blk:3d} exp.{eid:3d} : {cnt:12,d} ({pct:.4f}%)")
    print(f"Bottom {k} experts:")
    for cnt, blk, eid in ranked[-k:]:
        pct = (100.0 * cnt / total_picks) if total_picks else 0.0
        print(f"  blk.{blk:3d} exp.{eid:3d} : {cnt:12,d} ({pct:.4f}%)")

    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    # Self-check Castagnoli CRC32C test vector
    assert crc32c_bytes(b"123456789") == 0xE3069283, "CRC32C self-check failed"

    p = argparse.ArgumentParser(description="TritSpeed SSD offload GGUF alignment & TSUSAGE1 profile utility")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check-gguf", help="Verify §4.1 alignment & split-gear exp_map integrity")
    p_chk.add_argument("shards", nargs="+", help="Path(s) to split-gear GGUF shard(s)")
    p_chk.add_argument("--strict-16k", action="store_true", help="Require slice_bytes %% 16384 == 0 (default: 4096)")
    p_chk.add_argument("--include-mtp", action="store_true", help="Include MTP blocks >= <arch>.block_count")
    p_chk.add_argument("--no-auto-shards", action="store_true", help="Do not auto-discover sibling -NNNNN-of-MMMMM.gguf shards")
    p_chk.set_defaults(func=cmd_check_gguf)

    p_bld = sub.add_parser("build-tsu", help="Build a TSUSAGE1 v1 .expert-usage.tsu sidecar")
    p_bld.add_argument("shards", nargs="+", help="Path(s) to split-gear GGUF shard(s)")
    p_bld.add_argument("--out", required=True, help="Output .expert-usage.tsu path")
    p_bld.add_argument("--counts-json", default=None, help="Optional JSON file with expert pick counts")
    p_bld.add_argument("--n-tokens", type=int, default=None, help="Override n_tokens header field")
    p_bld.add_argument("--zero-counts", action="store_true", help="Fill counts with 0 instead of 1 when --counts-json omitted")
    p_bld.add_argument("--with-crc", action="store_true", help="Stream all expert slices and embed per-slice CRC32C table")
    p_bld.add_argument("--include-mtp", action="store_true", help="Include MTP blocks >= <arch>.block_count in digest & profile")
    p_bld.add_argument("--no-auto-shards", action="store_true", help="Do not auto-discover sibling shards")
    p_bld.set_defaults(func=cmd_build_tsu)

    p_ins = sub.add_parser("inspect", help="Validate and inspect a .expert-usage.tsu profile")
    p_ins.add_argument("path", help="Path to .expert-usage.tsu file")
    p_ins.add_argument("--top", type=int, default=10, help="Number of top/bottom experts to display")
    p_ins.set_defaults(func=cmd_inspect)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

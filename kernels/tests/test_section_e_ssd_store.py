"""Section E unit, parity, fault-injection, and O_DIRECT benchmark tests for `.tses` SSD Expert Store."""
from __future__ import annotations

import gc
import hashlib
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

# Ensure kernels/ is importable when run directly
_KERNELS_DIR = Path(__file__).resolve().parent.parent
if str(_KERNELS_DIR) not in sys.path:
    sys.path.insert(0, str(_KERNELS_DIR))

from tritspeed_kernels.common import (
    BLOCK_PTQ1_0_BYTES,
    Packing,
    QK_PTQ1_0,
    Rotation,
    SSD_ALIGN,
    crc32c,
    default_vectors_path,
)
from tritspeed_kernels.ssd_store import (
    ExpertBlock,
    ExpertStoreReader,
    ExpertStoreWriter,
    PinnedLRUCache,
    SSDChecksumError,
    SSDNotFoundError,
    SSDStoreError,
    crc32c_native,
)

BUILD_DIR = _KERNELS_DIR / "build"


def _assert_bit_exact_f16(a: torch.Tensor, b: torch.Tensor, label: str) -> None:
    assert a.dtype == torch.float16 and b.dtype == torch.float16, f"{label}: dtype mismatch {a.dtype} vs {b.dtype}"
    assert a.shape == b.shape, f"{label}: shape mismatch {a.shape} vs {b.shape}"
    au = a.contiguous().view(torch.uint16)
    bu = b.contiguous().view(torch.uint16)
    assert torch.equal(au, bu), f"{label}: fp16 bit pattern mismatch!"


def _assert_bit_exact_u8(a: torch.Tensor, b: torch.Tensor, label: str) -> None:
    assert a.dtype == torch.uint8 and b.dtype == torch.uint8, f"{label}: dtype mismatch {a.dtype} vs {b.dtype}"
    assert a.shape == b.shape, f"{label}: shape mismatch {a.shape} vs {b.shape}"
    assert torch.equal(a, b), f"{label}: uint8 byte mismatch!"


def test_crc32c_hardware_matches_python() -> int:
    """Verify native hardware CRC32C matches common.crc32c bit-for-bit across all alignments/sizes."""
    checks = 0
    # Standard Castagnoli test vector ("123456789" -> 0xE3069283)
    assert crc32c(b"123456789") == 0xE3069283
    assert crc32c_native(b"123456789") == 0xE3069283
    checks += 1

    # Empty buffer
    assert crc32c_native(b"") == crc32c(b"") == 0
    checks += 1

    rng = np.random.default_rng(20261210)
    # Every small length 1..135 and unaligned memoryview offsets 0..7
    base = rng.integers(0, 256, size=256, dtype=np.uint8).tobytes()
    mv = memoryview(base)
    for off in range(8):
        for ln in range(0, 136):
            sl = mv[off : off + ln]
            c_py = crc32c(sl)
            c_hw = crc32c_native(sl)
            assert c_hw == c_py, f"CRC mismatch at off={off}, len={ln}: hw=0x{c_hw:08x} py=0x{c_py:08x}"
            checks += 1

    # Buffers containing embedded NUL bytes & large random buffers
    for sz in (17, 64, 100, 228, 4096, 131072):
        arr = rng.integers(0, 256, size=sz, dtype=np.uint8)
        arr[0] = 0
        arr[sz // 2] = 0
        raw = arr.tobytes()
        assert crc32c_native(raw) == crc32c(raw)
        assert crc32c_native(arr) == crc32c(raw)
        # Incremental update parity
        split = sz // 3
        inc = crc32c_native(raw[:split], init=0)
        inc = crc32c_native(raw[split:], init=inc)
        assert inc == crc32c(raw), f"Incremental CRC mismatch for size={sz}"
        checks += 3

    print(f"[PASS] test_crc32c_hardware_matches_python: {checks} bit-exact CRC32C checks passed")
    return checks


def test_vector_c_store_and_o_direct() -> int:
    """Write all 8 Vector C two-plane experts to real disk, read via O_DIRECT, verify bit-exact."""
    vectors = load_file(str(default_vectors_path()))
    tmp_path = BUILD_DIR / "_tmp_test.tses"
    model_digest = hashlib.sha256(b"tritspeed-vector-c-test").digest()

    # Deliberately scrambled popularity ranks so popularity-sorted order != expert_id order
    pop_ranks = [5, 2, 7, 0, 4, 1, 6, 3]
    bit_exact_tensors = 0

    try:
        writer = ExpertStoreWriter(
            tmp_path,
            model_sha256=model_digest,
            default_packing=Packing.TWO_BIT,
            default_rotation=Rotation.SIGNED_R128,
            default_group_size=128,
        )
        for e in range(8):
            writer.add_expert(
                layer_id=0,
                expert_id=e,
                gate_planes=[vectors["C_gate_p1"][e], vectors["C_gate_p2"][e]],
                gate_scales=[vectors["C_gate_s1"][e], vectors["C_gate_s2"][e]],
                up_planes=[vectors["C_up_p1"][e], vectors["C_up_p2"][e]],
                up_scales=[vectors["C_up_s1"][e], vectors["C_up_s2"][e]],
                down_planes=[vectors["C_down_p1"][e], vectors["C_down_p2"][e]],
                down_scales=[vectors["C_down_s1"][e], vectors["C_down_s2"][e]],
                hidden_dim=256,
                expert_width=128,
                group_size=128,
                packing=Packing.TWO_BIT,
                rotation=Rotation.SIGNED_R128,
                folded_gain=(1.0, 1.0, 1.0),
                popularity_rank=pop_ranks[e],
            )
        writer.finalize(sort_by_popularity=True)

        # Verify SSD_ALIGN-aligned file size on disk
        file_size = tmp_path.stat().st_size
        assert file_size % SSD_ALIGN == 0, f"File size {file_size} not {SSD_ALIGN}-byte aligned"

        with ExpertStoreReader(
            tmp_path,
            use_o_direct=True,
            num_io_threads=4,
            pool_slots=32,
            verify_crc=True,
        ) as reader:
            assert reader.using_o_direct, "Expected O_DIRECT to be active on real disk under kernels/build/"
            assert reader.header.n_layers == 1
            assert reader.header.total_experts == 8
            assert reader.header.model_sha256 == model_digest
            assert reader.header.index_offset == SSD_ALIGN
            assert reader.header.data_offset % SSD_ALIGN == 0

            # Verify popularity-sorted on-disk order (ranks 0..7 -> experts [3, 5, 1, 7, 4, 0, 6, 2])
            expected_order = sorted(range(8), key=lambda e: pop_ranks[e])
            actual_order = [ent.expert_id for ent in reader.entries]
            assert actual_order == expected_order, f"Popularity order mismatch: {actual_order} vs {expected_order}"
            offsets = [ent.file_offset for ent in reader.entries]
            assert offsets == sorted(offsets) and all(o % SSD_ALIGN == 0 for o in offsets)

            # Single-expert reads + bit-exact check on all 8 experts (12 tensors/expert = 96 tensors)
            for e in range(8):
                blk = reader.read_expert(0, e)
                assert blk.data_ptr % SSD_ALIGN == 0
                assert blk.tensor.data_ptr() % SSD_ALIGN == 0
                assert blk.block_bytes % SSD_ALIGN == 0
                assert blk.layer_id == 0 and blk.expert_id == e
                assert blk.hidden_dim == 256 and blk.expert_width == 128 and blk.group_size == 128
                assert blk.packing == Packing.TWO_BIT and blk.rotation == Rotation.SIGNED_R128
                assert blk.proj_planes == (2, 2, 2)
                assert blk.folded_gain == (1.0, 1.0, 1.0)
                assert blk.folded_gain_applied is True

                _assert_bit_exact_u8(blk.gate_planes[0], vectors["C_gate_p1"][e], f"e{e}.gate_p1")
                _assert_bit_exact_u8(blk.gate_planes[1], vectors["C_gate_p2"][e], f"e{e}.gate_p2")
                _assert_bit_exact_f16(blk.gate_scales[0], vectors["C_gate_s1"][e], f"e{e}.gate_s1")
                _assert_bit_exact_f16(blk.gate_scales[1], vectors["C_gate_s2"][e], f"e{e}.gate_s2")
                _assert_bit_exact_u8(blk.up_planes[0], vectors["C_up_p1"][e], f"e{e}.up_p1")
                _assert_bit_exact_u8(blk.up_planes[1], vectors["C_up_p2"][e], f"e{e}.up_p2")
                _assert_bit_exact_f16(blk.up_scales[0], vectors["C_up_s1"][e], f"e{e}.up_s1")
                _assert_bit_exact_f16(blk.up_scales[1], vectors["C_up_s2"][e], f"e{e}.up_s2")
                _assert_bit_exact_u8(blk.down_planes[0], vectors["C_down_p1"][e], f"e{e}.down_p1")
                _assert_bit_exact_u8(blk.down_planes[1], vectors["C_down_p2"][e], f"e{e}.down_p2")
                _assert_bit_exact_f16(blk.down_scales[0], vectors["C_down_s1"][e], f"e{e}.down_s1")
                _assert_bit_exact_f16(blk.down_scales[1], vectors["C_down_s2"][e], f"e{e}.down_s2")
                bit_exact_tensors += 12

            # Zero-copy slice lifetime test after dropping ExpertBlock & closing reader
            blk_tmp = reader.read_expert(0, 3)
            gate_view = blk_tmp.gate_planes[0]
            scale_view = blk_tmp.down_scales[1]
            del blk_tmp
            gc.collect()
            _assert_bit_exact_u8(gate_view, vectors["C_gate_p1"][3], "lifetime.gate_view")
            _assert_bit_exact_f16(scale_view, vectors["C_down_s2"][3], "lifetime.scale_view")

            # Multi-threaded concurrent batch read
            batch_pairs = [(0, 7), (0, 0), (0, 5), (0, 2), (0, 6), (0, 1), (0, 4), (0, 3)]
            batch_blocks = reader.read_experts_batch(batch_pairs)
            assert len(batch_blocks) == len(batch_pairs)
            for (l, e), blk in zip(batch_pairs, batch_blocks):
                assert blk.layer_id == l and blk.expert_id == e
                _assert_bit_exact_u8(blk.gate_planes[0], vectors["C_gate_p1"][e], f"batch.e{e}.gate_p1")
                _assert_bit_exact_f16(blk.down_scales[1], vectors["C_down_s2"][e], f"batch.e{e}.down_s2")
                bit_exact_tensors += 2

            # Missing expert raises SSDNotFoundError
            try:
                reader.read_expert(0, 99)
                raise AssertionError("Expected SSDNotFoundError for missing expert")
            except SSDNotFoundError:
                pass

            # PinnedLRUCache test (2 pinned + 2 dynamic LRU slots = 4 * block_bytes)
            blk_sz = reader.lookup(0, 0).block_bytes
            cache = reader.pinned_lru_cache(
                max_bytes=4 * blk_sz,
                pinned_keys=[(0, 3), (0, 5)],
                preload_pinned=True,
            )
            assert cache.resident_bytes == 2 * blk_sz
            assert cache.pinned_bytes == 2 * blk_sz
            assert cache.lru_bytes == 0

            # Hit both pinned experts
            b3 = cache.get_or_read(0, 3)
            b5 = cache.get_or_read(0, 5)
            _assert_bit_exact_u8(b3.gate_planes[0], vectors["C_gate_p1"][3], "cache.pin3")
            _assert_bit_exact_u8(b5.up_planes[1], vectors["C_up_p2"][5], "cache.pin5")
            assert cache.pinned_hits == 2 and cache.misses == 0 and cache.cold_bytes_read == 0

            # Stream cold experts (0, 1, 2) through 2-slot LRU -> causes 1 eviction of (0, 0)
            _ = cache.get_or_read(0, 0)  # miss -> LRU [0]
            _ = cache.get_or_read(0, 1)  # miss -> LRU [0, 1]
            _ = cache.get_or_read(0, 0)  # LRU hit -> LRU [1, 0]
            _ = cache.get_or_read(0, 2)  # miss -> evicts 1 -> LRU [0, 2]
            assert cache.lru_hits == 1
            assert cache.misses == 3
            assert cache.evictions == 1
            assert cache.cold_bytes_read == 3 * blk_sz
            assert cache.resident_bytes == 4 * blk_sz

            # Pinned experts must STILL be hits (never evicted)
            _ = cache.get_or_read(0, 3)
            _ = cache.get_or_read(0, 5)
            assert cache.pinned_hits == 4

            # Batch cache lookup with mix of pinned hit, LRU hit, and 2 cold misses
            res_batch = cache.get_or_read_batch([(0, 3), (0, 2), (0, 6), (0, 7)])
            assert len(res_batch) == 4
            assert cache.pinned_hits == 5
            assert cache.lru_hits == 2
            assert cache.misses == 5
            assert cache.cold_bytes_read == 5 * blk_sz
            assert cache.resident_bytes <= 4 * blk_sz
            _assert_bit_exact_u8(res_batch[3].down_planes[0], vectors["C_down_p1"][7], "cache.batch7")

        # Verify bit-exact slice STILL valid even after reader.close()
        _assert_bit_exact_u8(gate_view, vectors["C_gate_p1"][3], "post_close.gate_view")
        _assert_bit_exact_f16(scale_view, vectors["C_down_s2"][3], "post_close.scale_view")

    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    print(
        f"[PASS] test_vector_c_store_and_o_direct: 8 Vector C experts, "
        f"{bit_exact_tensors} bit-exact tensor checks, O_DIRECT=True, popularity-sorted, "
        f"batch & PinnedLRUCache verified"
    )
    return bit_exact_tensors


def test_mixed_planes_pruned_layers_group64_and_ptq1_0() -> int:
    """Test variable per-layer expert counts, mixed 1/2/3 planes, group_size=64/128, rotations, and PTQ1_0."""
    vectors = load_file(str(default_vectors_path()))
    tmp_path = BUILD_DIR / "_tmp_mixed_test.tses"
    rng = np.random.default_rng(777)

    def rand_2bit(out_d: int, in_d: int, g: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Valid 2-bit codes in {0, 1, 2} per 2-bit lane
        trits = rng.integers(0, 3, size=(out_d, in_d // 4, 4), dtype=np.uint8)
        packed = trits[..., 0] | (trits[..., 1] << 2) | (trits[..., 2] << 4) | (trits[..., 3] << 6)
        scales = rng.uniform(0.01, 2.0, size=(out_d, in_d // g)).astype(np.float16)
        return torch.from_numpy(packed), torch.from_numpy(scales)

    # Prepare mixed experts
    # Layer 0, Expert 0: (1, 2, 3) planes, D=256, I=128, G=128, SIGNED_R128, non-unit folded_gain
    e00_g = [rand_2bit(128, 256, 128) for _ in range(1)]
    e00_u = [rand_2bit(128, 256, 128) for _ in range(2)]
    e00_d = [rand_2bit(256, 128, 128) for _ in range(3)]

    # Layer 0, Expert 1: neuron-split W=8 shape (I=64, G=64), (2, 2, 2) planes, PLAIN_H128
    e01_g = [rand_2bit(64, 256, 64) for _ in range(2)]
    e01_u = [rand_2bit(64, 256, 64) for _ in range(2)]
    e01_d = [rand_2bit(256, 64, 64) for _ in range(2)]

    # Layer 0, Expert 2: (3, 1, 2) planes, D=256, I=128, G=64, Rotation.NONE
    e02_g = [rand_2bit(128, 256, 64) for _ in range(3)]
    e02_u = [rand_2bit(128, 256, 64) for _ in range(1)]
    e02_d = [rand_2bit(256, 128, 64) for _ in range(2)]

    # Layer 2 (sparse layer, variable count=2!), Expert 0: PTQ1_0 using Vector B real blocks!
    # B_blocks_u8 is [3584] = 64 rows * (256/128) * 28 B.
    # For D=256, I=128: gate/up is 128 * 2 * 28 = 7168 B (2x B_blocks_u8); down is 256 * 1 * 28 = 7168 B!
    b_raw = vectors["B_blocks_u8"]
    ptq_gate_p1 = torch.cat([b_raw, b_raw], dim=0).reshape(128, (256 // QK_PTQ1_0) * BLOCK_PTQ1_0_BYTES)
    ptq_gate_p2 = torch.cat([b_raw.flip(0), b_raw], dim=0).reshape(128, (256 // QK_PTQ1_0) * BLOCK_PTQ1_0_BYTES)
    ptq_up_p1 = ptq_gate_p1.clone()
    ptq_down_p1 = torch.cat([b_raw, b_raw], dim=0).reshape(256, (128 // QK_PTQ1_0) * BLOCK_PTQ1_0_BYTES)
    ptq_down_p2 = torch.cat([b_raw, b_raw.flip(0)], dim=0).reshape(256, (128 // QK_PTQ1_0) * BLOCK_PTQ1_0_BYTES)
    ptq_down_p3 = torch.cat([b_raw.flip(0), b_raw.flip(0)], dim=0).reshape(256, (128 // QK_PTQ1_0) * BLOCK_PTQ1_0_BYTES)

    # Layer 2, Expert 1: TWO_BIT (1, 1, 1) planes
    e21_g = [rand_2bit(128, 256, 128)]
    e21_u = [rand_2bit(128, 256, 128)]
    e21_d = [rand_2bit(256, 128, 128)]

    checks = 0
    try:
        with ExpertStoreWriter(tmp_path) as w:
            w.add_expert(
                0, 0,
                [p for p, _ in e00_g], [s for _, s in e00_g],
                [p for p, _ in e00_u], [s for _, s in e00_u],
                [p for p, _ in e00_d], [s for _, s in e00_d],
                hidden_dim=256, expert_width=128, group_size=128,
                packing=Packing.TWO_BIT, rotation=Rotation.SIGNED_R128,
                folded_gain=(1.25, 0.875, 1.0625), popularity_rank=2,
            )
            w.add_expert(
                0, 1,
                [p for p, _ in e01_g], [s for _, s in e01_g],
                [p for p, _ in e01_u], [s for _, s in e01_u],
                [p for p, _ in e01_d], [s for _, s in e01_d],
                hidden_dim=256, expert_width=64, group_size=64,
                packing=Packing.TWO_BIT, rotation=Rotation.PLAIN_H128,
                folded_gain=(1.0, 1.0, 1.0), popularity_rank=0,
            )
            w.add_expert(
                0, 2,
                [p for p, _ in e02_g], [s for _, s in e02_g],
                [p for p, _ in e02_u], [s for _, s in e02_u],
                [p for p, _ in e02_d], [s for _, s in e02_d],
                hidden_dim=256, expert_width=128, group_size=64,
                packing=Packing.TWO_BIT, rotation=Rotation.NONE,
                popularity_rank=1,
            )
            w.add_expert(
                2, 0,
                [ptq_gate_p1, ptq_gate_p2], None,
                [ptq_up_p1], None,
                [ptq_down_p1, ptq_down_p2, ptq_down_p3], None,
                hidden_dim=256, expert_width=128, group_size=128,
                packing=Packing.PTQ1_0, rotation=Rotation.SIGNED_R128,
                popularity_rank=1,
            )
            w.add_expert(
                2, 1,
                [p for p, _ in e21_g], [s for _, s in e21_g],
                [p for p, _ in e21_u], [s for _, s in e21_u],
                [p for p, _ in e21_d], [s for _, s in e21_d],
                hidden_dim=256, expert_width=128, group_size=128,
                packing=Packing.TWO_BIT, rotation=Rotation.PLAIN_H128,
                popularity_rank=0,
            )

        with ExpertStoreReader(tmp_path, use_o_direct=True, num_io_threads=4) as r:
            assert r.n_layers == 3
            assert r.total_experts == 5
            assert r.list_experts(0) == [(0, 1), (0, 2), (0, 0)]  # popularity-sorted within layer 0
            assert r.list_experts(1) == []                         # pruned empty layer
            assert r.list_experts(2) == [(2, 1), (2, 0)]           # popularity-sorted within layer 2

            b00 = r.read_expert(0, 0)
            assert b00.proj_planes == (1, 2, 3)
            assert b00.folded_gain == (1.25, 0.875, 1.0625)
            assert b00.folded_gain_applied is False
            for i, (p, s) in enumerate(e00_g):
                _assert_bit_exact_u8(b00.gate_planes[i], p, f"b00.g{i}")
                _assert_bit_exact_f16(b00.gate_scales[i], s, f"b00.gs{i}")
                checks += 2
            for i, (p, s) in enumerate(e00_u):
                _assert_bit_exact_u8(b00.up_planes[i], p, f"b00.u{i}")
                _assert_bit_exact_f16(b00.up_scales[i], s, f"b00.us{i}")
                checks += 2
            for i, (p, s) in enumerate(e00_d):
                _assert_bit_exact_u8(b00.down_planes[i], p, f"b00.d{i}")
                _assert_bit_exact_f16(b00.down_scales[i], s, f"b00.ds{i}")
                checks += 2

            b01 = r.read_expert(0, 1)
            assert b01.expert_width == 64 and b01.group_size == 64
            assert b01.rotation == Rotation.PLAIN_H128
            assert b01.folded_gain_applied is True
            for i, (p, s) in enumerate(e01_d):
                _assert_bit_exact_u8(b01.down_planes[i], p, f"b01.d{i}")
                _assert_bit_exact_f16(b01.down_scales[i], s, f"b01.ds{i}")
                checks += 2

            b02 = r.read_expert(0, 2)
            assert b02.proj_planes == (3, 1, 2) and b02.group_size == 64 and b02.rotation == Rotation.NONE
            for i, (p, s) in enumerate(e02_g):
                _assert_bit_exact_u8(b02.gate_planes[i], p, f"b02.g{i}")
                _assert_bit_exact_f16(b02.gate_scales[i], s, f"b02.gs{i}")
                checks += 2

            # PTQ1_0 verification
            b20 = r.read_expert(2, 0)
            assert b20.packing == Packing.PTQ1_0
            assert b20.proj_planes == (2, 1, 3)
            assert b20.gate_scales is None and b20.up_scales is None and b20.down_scales is None
            assert b20.get_scales_plane("gate", 0) is None
            for pr in range(3):
                for pl in range(3):
                    assert b20.scale_offset[pr][pl] == 0 and b20.scale_bytes[pr][pl] == 0
            _assert_bit_exact_u8(b20.gate_planes[0], ptq_gate_p1, "ptq.g0")
            _assert_bit_exact_u8(b20.gate_planes[1], ptq_gate_p2, "ptq.g1")
            _assert_bit_exact_u8(b20.up_planes[0], ptq_up_p1, "ptq.u0")
            _assert_bit_exact_u8(b20.down_planes[0], ptq_down_p1, "ptq.d0")
            _assert_bit_exact_u8(b20.down_planes[1], ptq_down_p2, "ptq.d1")
            _assert_bit_exact_u8(b20.down_planes[2], ptq_down_p3, "ptq.d2")
            checks += 6

            b21 = r.read_expert(2, 1)
            assert b21.proj_planes == (1, 1, 1) and b21.rotation == Rotation.PLAIN_H128
            _assert_bit_exact_u8(b21.gate_planes[0], e21_g[0][0], "b21.g0")
            _assert_bit_exact_f16(b21.gate_scales[0], e21_g[0][1], "b21.gs0")
            checks += 2

    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    print(
        f"[PASS] test_mixed_planes_pruned_layers_group64_and_ptq1_0: "
        f"{checks} bit-exact tensor checks across 1/2/3 planes, G=64/128, NONE/R128/H128, pruned layers & PTQ1_0"
    )
    return checks


def test_checksum_hard_fail() -> None:
    """Flip 1 bit in payload, block header magic, index, and store header -> assert hard fail."""
    vectors = load_file(str(default_vectors_path()))
    tmp_path = BUILD_DIR / "_tmp_corrupt.tses"

    def write_clean() -> None:
        with ExpertStoreWriter(tmp_path) as w:
            for e in range(4):
                w.add_expert(
                    0, e,
                    [vectors["C_gate_p1"][e], vectors["C_gate_p2"][e]],
                    [vectors["C_gate_s1"][e], vectors["C_gate_s2"][e]],
                    [vectors["C_up_p1"][e], vectors["C_up_p2"][e]],
                    [vectors["C_up_s1"][e], vectors["C_up_s2"][e]],
                    [vectors["C_down_p1"][e], vectors["C_down_p2"][e]],
                    [vectors["C_down_s1"][e], vectors["C_down_s2"][e]],
                    hidden_dim=256, expert_width=128,
                )

    def flip_bit(file_offset: int, bit: int = 0) -> None:
        with open(tmp_path, "r+b") as f:
            f.seek(file_offset)
            b = f.read(1)
            assert len(b) == 1
            f.seek(file_offset)
            f.write(bytes([b[0] ^ (1 << bit)]))
            f.flush()
            os.fsync(f.fileno())

    try:
        # 1. Flip 1 bit inside expert (0, 2)'s packed payload
        write_clean()
        with ExpertStoreReader(tmp_path, use_o_direct=True) as r:
            ent = r.lookup(0, 2)
            # Flip 1 bit well inside packed payload (offset 512 inside block)
            flip_bit(ent.file_offset + 512, bit=3)

            # Single read MUST raise SSDChecksumError
            try:
                r.read_expert(0, 2)
                raise AssertionError("Expected SSDChecksumError after 1-bit payload flip!")
            except SSDChecksumError:
                pass

            # Batch read including corrupted expert MUST also raise SSDChecksumError
            try:
                r.read_experts_batch([(0, 0), (0, 1), (0, 2), (0, 3)])
                raise AssertionError("Expected SSDChecksumError in batch read!")
            except SSDChecksumError:
                pass

            # Unaffected experts still read cleanly
            ok_blk = r.read_expert(0, 0)
            _assert_bit_exact_u8(ok_blk.gate_planes[0], vectors["C_gate_p1"][0], "clean_neighbor")

        # 2. Flip 1 bit in block magic -> MUST fail even if verify_crc=False
        write_clean()
        with ExpertStoreReader(tmp_path, use_o_direct=True) as r:
            ent = r.lookup(0, 1)
            flip_bit(ent.file_offset + 0, bit=0)
            try:
                r.read_expert(0, 1, verify_crc=False)
                raise AssertionError("Expected SSDChecksumError on corrupted block magic!")
            except SSDChecksumError:
                pass

        # 3. Flip 1 bit in index table -> open() MUST hard fail
        write_clean()
        flip_bit(SSD_ALIGN + 10, bit=2)
        try:
            ExpertStoreReader(tmp_path, use_o_direct=True)
            raise AssertionError("Expected SSDStoreError on corrupted index CRC32C!")
        except SSDStoreError:
            pass

        # 4. Flip 1 bit in store header -> open() MUST hard fail
        write_clean()
        flip_bit(24, bit=1)
        try:
            ExpertStoreReader(tmp_path, use_o_direct=True)
            raise AssertionError("Expected SSDStoreError on corrupted store header CRC32C!")
        except SSDStoreError:
            pass

    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    print("[PASS] test_checksum_hard_fail: 1-bit flips in payload, block magic, index, and store header all hard-failed")


def benchmark_o_direct_reads() -> dict[str, float]:
    """Measure local O_DIRECT single-expert and multi-threaded batch read latency & bandwidth."""
    tmp_path = BUILD_DIR / "_tmp_bench.tses"
    # Realistic 2048 x 1024 two-plane expert (~3.35 MiB per expert, 16 experts = ~54 MiB)
    D, I, G = 2048, 1024, 128
    n_experts = 16
    rng = np.random.default_rng(42)
    g_p = torch.from_numpy(rng.integers(0, 256, size=(I, D // 4), dtype=np.uint8))
    g_s = torch.from_numpy(rng.uniform(0.1, 1.0, size=(I, D // G)).astype(np.float16))
    d_p = torch.from_numpy(rng.integers(0, 256, size=(D, I // 4), dtype=np.uint8))
    d_s = torch.from_numpy(rng.uniform(0.1, 1.0, size=(D, I // G)).astype(np.float16))

    try:
        with ExpertStoreWriter(tmp_path) as w:
            for e in range(n_experts):
                w.add_expert(
                    0, e,
                    [g_p, g_p], [g_s, g_s],
                    [g_p, g_p], [g_s, g_s],
                    [d_p, d_p], [d_s, d_s],
                    hidden_dim=D, expert_width=I, group_size=G,
                    popularity_rank=e,
                )

        with ExpertStoreReader(tmp_path, use_o_direct=True, num_io_threads=4, pool_slots=16) as r:
            assert r.using_o_direct, "Benchmark expected O_DIRECT=True"
            blk_bytes = r.lookup(0, 0).block_bytes
            blk_mib = blk_bytes / (1024.0 * 1024.0)

            # Warmup
            _ = r.read_expert(0, 0)

            # Single-expert O_DIRECT reads (verify_crc=True)
            lat_crc_ms = []
            for e in range(n_experts):
                t0 = time.perf_counter()
                blk = r.read_expert(0, e, verify_crc=True)
                dt = (time.perf_counter() - t0) * 1e3
                lat_crc_ms.append(dt)
                assert blk.block_bytes == blk_bytes

            # Single-expert O_DIRECT reads (verify_crc=False)
            lat_nocrc_ms = []
            for e in range(n_experts):
                t0 = time.perf_counter()
                _ = r.read_expert(0, e, verify_crc=False)
                lat_nocrc_ms.append((time.perf_counter() - t0) * 1e3)

            # Concurrent batch O_DIRECT reads (8 experts across 4 I/O threads, verify_crc=True)
            batch_pairs = [(0, i) for i in range(8)]
            batch_times_ms = []
            for rep in range(4):
                pairs = [(0, (rep * 4 + i) % n_experts) for i in range(8)]
                t0 = time.perf_counter()
                blks = r.read_experts_batch(pairs, verify_crc=True)
                batch_times_ms.append((time.perf_counter() - t0) * 1e3)
                assert len(blks) == 8

            med_single_crc_ms = statistics.median(lat_crc_ms)
            med_single_nocrc_ms = statistics.median(lat_nocrc_ms)
            single_bw_mbs = (blk_bytes / (med_single_crc_ms * 1e-3)) / 1e6

            med_batch_ms = statistics.median(batch_times_ms)
            batch_bytes = 8 * blk_bytes
            batch_bw_mbs = (batch_bytes / (med_batch_ms * 1e-3)) / 1e6

            print(
                f"[BENCH] O_DIRECT local NVMe ({blk_mib:.2f} MiB/expert, D={D}, I={I}, 2 planes):\n"
                f"        single read (CRC32C ON ): median={med_single_crc_ms:.3f} ms ({single_bw_mbs:.1f} MB/s)\n"
                f"        single read (CRC32C OFF): median={med_single_nocrc_ms:.3f} ms\n"
                f"        batch-8 QD4 (CRC32C ON ): median={med_batch_ms:.3f} ms ({batch_bw_mbs:.1f} MB/s)"
            )
            return {
                "block_mib": blk_mib,
                "single_crc_ms": med_single_crc_ms,
                "single_nocrc_ms": med_single_nocrc_ms,
                "single_bw_mbs": single_bw_mbs,
                "batch8_crc_ms": med_batch_ms,
                "batch8_bw_mbs": batch_bw_mbs,
            }
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def test_tmpfs_o_direct_fallback_and_native_pool() -> None:
    """Verify graceful O_DIRECT fallback on tmpfs (/dev/shm) and native C alignment/pool checks."""
    import ctypes
    from tritspeed_kernels.ssd_store import TS_SSD_ERR_ALIGNMENT, _load_native_lib

    vectors = load_file(str(default_vectors_path()))
    shm_dir = Path("/dev/shm")
    if not (shm_dir.is_dir() and os.access(shm_dir, os.W_OK)):
        print("[SKIP] test_tmpfs_o_direct_fallback: /dev/shm not writable")
        return

    tmp_shm = shm_dir / f"_ts_section_e_fallback_{os.getpid()}.tses"
    try:
        with ExpertStoreWriter(tmp_shm) as w:
            w.add_expert(
                0, 0,
                [vectors["C_gate_p1"][0], vectors["C_gate_p2"][0]],
                [vectors["C_gate_s1"][0], vectors["C_gate_s2"][0]],
                [vectors["C_up_p1"][0], vectors["C_up_p2"][0]],
                [vectors["C_up_s1"][0], vectors["C_up_s2"][0]],
                [vectors["C_down_p1"][0], vectors["C_down_p2"][0]],
                [vectors["C_down_s1"][0], vectors["C_down_s2"][0]],
                hidden_dim=256, expert_width=128,
            )

        with ExpertStoreReader(tmp_shm, use_o_direct=False, num_io_threads=2, pool_slots=4) as r_buf:
            assert r_buf.using_o_direct is False, "Expected buffered mode when use_o_direct=False"
            blk_b = r_buf.read_expert(0, 0)
            _assert_bit_exact_u8(blk_b.gate_planes[0], vectors["C_gate_p1"][0], "tmpfs.buf.gate_p1")

        with ExpertStoreReader(tmp_shm, use_o_direct=True, num_io_threads=2, pool_slots=4) as r:
            # Kernel >= 6.12 tmpfs may accept O_DIRECT directly; older kernels fall back cleanly.
            assert isinstance(r.using_o_direct, bool)
            blk = r.read_expert(0, 0)
            _assert_bit_exact_u8(blk.gate_planes[0], vectors["C_gate_p1"][0], "tmpfs.gate_p1")

            # Verify unaligned destination buffer is rejected with TS_SSD_ERR_ALIGNMENT
            lib = _load_native_lib()
            unaligned = (ctypes.c_uint8 * (blk.block_bytes + 64))()
            addr = ctypes.addressof(unaligned)
            if (addr % SSD_ALIGN) == 0:
                addr += 16
            out_n = ctypes.c_size_t(0)
            rc = lib.ts_ssd_reader_read_expert_into(
                r._handle, 0, 0, ctypes.c_void_p(addr), blk.block_bytes, ctypes.byref(out_n), 1
            )
            assert rc == TS_SSD_ERR_ALIGNMENT, f"Expected TS_SSD_ERR_ALIGNMENT (-8), got {rc}"
    finally:
        if tmp_shm.exists():
            tmp_shm.unlink()

    print(
        f"[PASS] test_tmpfs_o_direct_fallback_and_native_pool: "
        f"buffered mode, tmpfs O_DIRECT/fallback, and {SSD_ALIGN}-byte alignment enforcement verified"
    )


def test_section_a_decode_bridge() -> None:
    """End-to-end check: ExpertStoreWriter -> O_DIRECT read -> reader.decode() -> Vector C MoE parity."""
    try:
        from tritspeed_kernels import decode as _decode_mod  # noqa: F401
    except Exception as exc:
        print(f"[SKIP] test_section_a_decode_bridge: tritspeed_kernels.decode unavailable ({exc})")
        return

    vectors = load_file(str(default_vectors_path()))
    tmp_path = BUILD_DIR / "_tmp_decode_bridge.tses"
    try:
        with ExpertStoreWriter(tmp_path) as w:
            for e in range(8):
                w.add_expert(
                    0, e,
                    [vectors["C_gate_p1"][e], vectors["C_gate_p2"][e]],
                    [vectors["C_gate_s1"][e], vectors["C_gate_s2"][e]],
                    [vectors["C_up_p1"][e], vectors["C_up_p2"][e]],
                    [vectors["C_up_s1"][e], vectors["C_up_s2"][e]],
                    [vectors["C_down_p1"][e], vectors["C_down_p2"][e]],
                    [vectors["C_down_s1"][e], vectors["C_down_s2"][e]],
                    hidden_dim=256, expert_width=128, group_size=128,
                    packing=Packing.TWO_BIT, rotation=Rotation.SIGNED_R128,
                )

        with ExpertStoreReader(tmp_path, use_o_direct=True) as r:
            decoded_experts = [r.decode(r.read_expert(0, e), out_dtype=torch.float32, unrotate=True) for e in range(8)]

        # Run exact fp32 SwiGLU MoE forward using the decoded expert blocks and compare against Vector C_y
        x = vectors["C_x"]           # [16, 256]
        topk_idx = vectors["C_topk_idx"]  # [16, 2]
        topk_w = vectors["C_topk_w"]      # [16, 2]
        y_ref = vectors["C_y"]            # [16, 256]

        y = torch.zeros_like(y_ref)
        for n in range(x.shape[0]):
            xn = x[n]
            for j in range(topk_idx.shape[1]):
                e = int(topk_idx[n, j].item())
                wj = float(topk_w[n, j].item())
                tiles = decoded_experts[e]
                g = tiles["gate"] @ xn
                u = tiles["up"] @ xn
                mid = torch.nn.functional.silu(g) * u
                y[n] += wj * (tiles["down"] @ mid)

        max_abs_err = float((y - y_ref).abs().max().item())
        tol = 1e-4 * max(1.0, float(y_ref.abs().max().item()))
        assert max_abs_err <= tol, f"Vector C decode bridge parity failed: max_err={max_abs_err:.3e} > tol={tol:.3e}"
        print(
            f"[PASS] test_section_a_decode_bridge: O_DIRECT -> reader.decode() -> Vector C MoE "
            f"max|Δ|={max_abs_err:.3e} (tol={tol:.3e})"
        )
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def main() -> None:
    crc_checks = test_crc32c_hardware_matches_python()
    vc_checks = test_vector_c_store_and_o_direct()
    mixed_checks = test_mixed_planes_pruned_layers_group64_and_ptq1_0()
    test_checksum_hard_fail()
    test_tmpfs_o_direct_fallback_and_native_pool()
    test_section_a_decode_bridge()
    bench = benchmark_o_direct_reads()
    print(
        f"\nALL SECTION E TESTS PASSED "
        f"(CRC32C checks={crc_checks}, bit-exact tensor recoveries={vc_checks + mixed_checks}, "
        f"O_DIRECT batch-8 BW={bench['batch8_bw_mbs']:.1f} MB/s)"
    )


if __name__ == "__main__":
    main()

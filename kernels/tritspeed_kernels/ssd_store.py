"""Python API over libts_ssd_store.so for TritSpeed `.tses` SSD Expert Stores (Section E)."""
from __future__ import annotations

import ctypes
import os
import struct
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from .common import (
    BLOCK_PTQ1_0_BYTES,
    MAX_PLANES,
    Packing,
    QK_PTQ1_0,
    Rotation,
    SSD_ALIGN,
    SSD_BLOCK_MAGIC,
    SSD_FORMAT_VER,
    SSD_STORE_MAGIC,
    kernels_root,
    parse_rotation,
)

# ---------------------------------------------------------------------------
# Constants & status codes matching tritspeed_ssd_store.h
# ---------------------------------------------------------------------------
TS_SSD_OK = 0
TS_SSD_ERR_IO = -1
TS_SSD_ERR_INVALID_ARG = -2
TS_SSD_ERR_BAD_MAGIC = -3
TS_SSD_ERR_BAD_VERSION = -4
TS_SSD_ERR_CRC_MISMATCH = -5
TS_SSD_ERR_NOT_FOUND = -6
TS_SSD_ERR_BUF_TOO_SMALL = -7
TS_SSD_ERR_ALIGNMENT = -8
TS_SSD_ERR_CORRUPT = -9
TS_SSD_ERR_OOM = -10
TS_SSD_ERR_POOL_EMPTY = -11

SUBTENSOR_ALIGN = 64

_STORE_HEADER_STRUCT = struct.Struct("<Q8I3Q32s8I")
_INDEX_ENTRY_STRUCT = struct.Struct("<IIQIIIHHHBBBBBBIIQII")
_BLOCK_HEADER_STRUCT = struct.Struct("<10I5BBH3fI9I9I9I9IQI9I")

assert _STORE_HEADER_STRUCT.size == 128
assert _INDEX_ENTRY_STRUCT.size == 64
assert _BLOCK_HEADER_STRUCT.size == 256


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class SSDStoreError(RuntimeError):
    """Base error for SSD Expert Store (.tses) operations."""

    def __init__(self, message: str, code: int = TS_SSD_ERR_IO) -> None:
        super().__init__(message)
        self.code = int(code)


class SSDChecksumError(SSDStoreError):
    """Raised on CRC32C checksum, magic, or structural corruption failure."""


class SSDNotFoundError(SSDStoreError, KeyError):
    """Raised when a requested (layer_id, expert_id) is absent from the store."""


# ---------------------------------------------------------------------------
# ctypes ABI structs matching kernels/include/tritspeed_common.h
# ---------------------------------------------------------------------------
class StoreHeaderC(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint64),
        ("version", ctypes.c_uint32),
        ("header_bytes", ctypes.c_uint32),
        ("n_layers", ctypes.c_uint32),
        ("total_experts", ctypes.c_uint32),
        ("default_packing", ctypes.c_uint32),
        ("default_rotation", ctypes.c_uint32),
        ("default_group_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("index_offset", ctypes.c_uint64),
        ("index_bytes", ctypes.c_uint64),
        ("data_offset", ctypes.c_uint64),
        ("model_sha256", ctypes.c_uint8 * 32),
        ("align_bytes", ctypes.c_uint32),
        ("crc_mode", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 4),
        ("index_crc32c", ctypes.c_uint32),
        ("header_crc32c", ctypes.c_uint32),
    ]


class IndexEntryC(ctypes.Structure):
    _fields_ = [
        ("layer_id", ctypes.c_uint32),
        ("expert_id", ctypes.c_uint32),
        ("file_offset", ctypes.c_uint64),
        ("block_bytes", ctypes.c_uint32),
        ("payload_bytes", ctypes.c_uint32),
        ("checksum_crc32c", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint16),
        ("expert_width", ctypes.c_uint16),
        ("group_size", ctypes.c_uint16),
        ("packing", ctypes.c_uint8),
        ("rotation", ctypes.c_uint8),
        ("gate_planes", ctypes.c_uint8),
        ("up_planes", ctypes.c_uint8),
        ("down_planes", ctypes.c_uint8),
        ("flags", ctypes.c_uint8),
        ("popularity_rank", ctypes.c_uint32),
        ("shadow_block_bytes", ctypes.c_uint32),
        ("shadow_file_offset", ctypes.c_uint64),
        ("reserved", ctypes.c_uint32 * 2),
    ]


class ExpertBlockHeaderC(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("layer_id", ctypes.c_uint32),
        ("expert_id", ctypes.c_uint32),
        ("hidden_dim", ctypes.c_uint32),
        ("expert_width", ctypes.c_uint32),
        ("group_size", ctypes.c_uint32),
        ("payload_bytes", ctypes.c_uint32),
        ("block_bytes", ctypes.c_uint32),
        ("checksum_crc32c", ctypes.c_uint32),
        ("packing", ctypes.c_uint8),
        ("rotation", ctypes.c_uint8),
        ("proj_planes", ctypes.c_uint8 * 3),
        ("flags", ctypes.c_uint8),
        ("reserved0", ctypes.c_uint16),
        ("folded_gain", ctypes.c_float * 3),
        ("align_bytes", ctypes.c_uint32),
        ("packed_offset", (ctypes.c_uint32 * MAX_PLANES) * 3),
        ("packed_bytes", (ctypes.c_uint32 * MAX_PLANES) * 3),
        ("scale_offset", (ctypes.c_uint32 * MAX_PLANES) * 3),
        ("scale_bytes", (ctypes.c_uint32 * MAX_PLANES) * 3),
        ("shadow_file_offset", ctypes.c_uint64),
        ("shadow_block_bytes", ctypes.c_uint32),
        ("reserved1", ctypes.c_uint32 * 9),
    ]


assert ctypes.sizeof(StoreHeaderC) == 128
assert ctypes.sizeof(IndexEntryC) == 64
assert ctypes.sizeof(ExpertBlockHeaderC) == 256


# ---------------------------------------------------------------------------
# Native library loader
# ---------------------------------------------------------------------------
_LIB: ctypes.CDLL | None = None


def _load_native_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    lib_path = kernels_root() / "build" / "libts_ssd_store.so"
    if not lib_path.exists():
        raise FileNotFoundError(
            f"Native SSD store library not found at {lib_path}. "
            "Compile kernels/csrc/ssd_expert_store.cpp into kernels/build/libts_ssd_store.so."
        )

    lib = ctypes.CDLL(str(lib_path))

    lib.ts_ssd_reader_open.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    lib.ts_ssd_reader_open.restype = ctypes.c_void_p

    lib.ts_ssd_reader_close.argtypes = [ctypes.c_void_p]
    lib.ts_ssd_reader_close.restype = None

    lib.ts_ssd_reader_using_o_direct.argtypes = [ctypes.c_void_p]
    lib.ts_ssd_reader_using_o_direct.restype = ctypes.c_int

    lib.ts_ssd_reader_get_header.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(StoreHeaderC),
    ]
    lib.ts_ssd_reader_get_header.restype = ctypes.c_int

    lib.ts_ssd_reader_lookup.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(IndexEntryC),
    ]
    lib.ts_ssd_reader_lookup.restype = ctypes.c_int

    lib.ts_ssd_reader_num_entries.argtypes = [ctypes.c_void_p]
    lib.ts_ssd_reader_num_entries.restype = ctypes.c_size_t

    lib.ts_ssd_reader_get_entry_at.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(IndexEntryC),
    ]
    lib.ts_ssd_reader_get_entry_at.restype = ctypes.c_int

    lib.ts_ssd_reader_max_block_bytes.argtypes = [ctypes.c_void_p]
    lib.ts_ssd_reader_max_block_bytes.restype = ctypes.c_size_t

    lib.ts_ssd_reader_read_expert_into.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_int,
    ]
    lib.ts_ssd_reader_read_expert_into.restype = ctypes.c_int

    lib.ts_ssd_reader_read_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.ts_ssd_reader_read_batch.restype = ctypes.c_int

    lib.ts_ssd_alloc_aligned.argtypes = [ctypes.c_size_t]
    lib.ts_ssd_alloc_aligned.restype = ctypes.c_void_p

    lib.ts_ssd_free_aligned.argtypes = [ctypes.c_void_p]
    lib.ts_ssd_free_aligned.restype = None

    lib.ts_ssd_crc32c.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.ts_ssd_crc32c.restype = ctypes.c_uint32

    lib.ts_ssd_crc32c_update.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.ts_ssd_crc32c_update.restype = ctypes.c_uint32

    lib.ts_ssd_strerror.argtypes = [ctypes.c_int]
    lib.ts_ssd_strerror.restype = ctypes.c_char_p

    _LIB = lib
    return lib


def crc32c_native(data: bytes | bytearray | memoryview | np.ndarray, init: int = 0) -> int:
    """Hardware-accelerated CRC32C via libts_ssd_store.so (bit-exact with common.crc32c)."""
    lib = _load_native_lib()
    if isinstance(data, np.ndarray):
        arr = np.ascontiguousarray(data).view(np.uint8).reshape(-1)
        if arr.nbytes == 0:
            return init & 0xFFFFFFFF
        ptr = ctypes.c_void_p(arr.ctypes.data)
        return int(lib.ts_ssd_crc32c_update(ctypes.c_uint32(init), ptr, arr.nbytes))

    mv = memoryview(data)
    if not mv.c_contiguous:
        data = bytes(mv)
        mv = memoryview(data)
    nbytes = mv.nbytes
    if nbytes == 0:
        return init & 0xFFFFFFFF

    arr = np.frombuffer(mv, dtype=np.uint8)
    return int(lib.ts_ssd_crc32c_update(ctypes.c_uint32(init), ctypes.c_void_p(arr.ctypes.data), nbytes))


def _raise_for_status(rc: int, context: str) -> None:
    if rc == TS_SSD_OK:
        return
    lib = _load_native_lib()
    msg_b = lib.ts_ssd_strerror(rc)
    err_str = msg_b.decode("utf-8", errors="replace") if msg_b else f"code {rc}"
    full = f"{context}: {err_str} (code={rc})"
    if rc in (TS_SSD_ERR_CRC_MISMATCH, TS_SSD_ERR_BAD_MAGIC, TS_SSD_ERR_BAD_VERSION, TS_SSD_ERR_CORRUPT):
        raise SSDChecksumError(full, code=rc)
    if rc == TS_SSD_ERR_NOT_FOUND:
        raise SSDNotFoundError(full, code=rc)
    raise SSDStoreError(full, code=rc)


def _align_up(n: int, align: int) -> int:
    return (n + align - 1) & ~(align - 1)


# ---------------------------------------------------------------------------
# 4 KiB-aligned buffer with zero-copy NumPy / PyTorch lifetime safety
# ---------------------------------------------------------------------------
class AlignedBuffer:
    """Owns a 4 KiB-aligned native allocation with zero-copy NumPy/PyTorch/memoryview support."""

    __slots__ = ("_ptr", "_size", "_free_fn")

    def __init__(self, size: int) -> None:
        lib = _load_native_lib()
        alloc_size = max(SSD_ALIGN, _align_up(int(size), SSD_ALIGN))
        ptr = lib.ts_ssd_alloc_aligned(alloc_size)
        if not ptr:
            raise MemoryError(f"ts_ssd_alloc_aligned({alloc_size}) failed")
        if (ptr & (SSD_ALIGN - 1)) != 0:
            lib.ts_ssd_free_aligned(ptr)
            raise RuntimeError(f"Allocated pointer 0x{ptr:x} is not 4 KiB-aligned")
        self._ptr: int = int(ptr)
        self._size: int = alloc_size
        self._free_fn = lib.ts_ssd_free_aligned

    @property
    def ptr(self) -> int:
        return self._ptr

    @property
    def size(self) -> int:
        return self._size

    @property
    def __array_interface__(self) -> dict[str, Any]:
        if self._ptr == 0:
            raise ValueError("AlignedBuffer has been freed")
        return {
            "version": 3,
            "shape": (self._size,),
            "typestr": "|u1",
            "data": (self._ptr, False),
            "strides": None,
        }

    def as_numpy(self, length: int | None = None) -> np.ndarray:
        arr = np.asarray(self)
        return arr if length is None else arr[:length]

    def as_torch_uint8(self, length: int | None = None) -> torch.Tensor:
        return torch.from_numpy(self.as_numpy(length))

    def as_memoryview(self, length: int | None = None) -> memoryview:
        return memoryview(self.as_numpy(length))

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", 0)
        if ptr:
            self._ptr = 0
            try:
                self._free_fn(ptr)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Parsed metadata dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StoreHeader:
    magic: int
    version: int
    header_bytes: int
    n_layers: int
    total_experts: int
    default_packing: Packing
    default_rotation: Rotation
    default_group_size: int
    flags: int
    index_offset: int
    index_bytes: int
    data_offset: int
    model_sha256: bytes
    index_crc32c: int
    header_crc32c: int

    @classmethod
    def from_ctypes(cls, c: StoreHeaderC) -> StoreHeader:
        return cls(
            magic=int(c.magic),
            version=int(c.version),
            header_bytes=int(c.header_bytes),
            n_layers=int(c.n_layers),
            total_experts=int(c.total_experts),
            default_packing=Packing(int(c.default_packing)),
            default_rotation=Rotation(int(c.default_rotation)),
            default_group_size=int(c.default_group_size),
            flags=int(c.flags),
            index_offset=int(c.index_offset),
            index_bytes=int(c.index_bytes),
            data_offset=int(c.data_offset),
            model_sha256=bytes(c.model_sha256),
            index_crc32c=int(c.index_crc32c),
            header_crc32c=int(c.header_crc32c),
        )


@dataclass(frozen=True)
class IndexEntry:
    layer_id: int
    expert_id: int
    file_offset: int
    block_bytes: int
    payload_bytes: int
    checksum_crc32c: int
    hidden_dim: int
    expert_width: int
    group_size: int
    packing: Packing
    rotation: Rotation
    gate_planes: int
    up_planes: int
    down_planes: int
    flags: int
    popularity_rank: int

    @classmethod
    def from_ctypes(cls, c: IndexEntryC) -> IndexEntry:
        return cls(
            layer_id=int(c.layer_id),
            expert_id=int(c.expert_id),
            file_offset=int(c.file_offset),
            block_bytes=int(c.block_bytes),
            payload_bytes=int(c.payload_bytes),
            checksum_crc32c=int(c.checksum_crc32c),
            hidden_dim=int(c.hidden_dim),
            expert_width=int(c.expert_width),
            group_size=int(c.group_size),
            packing=Packing(int(c.packing)),
            rotation=Rotation(int(c.rotation)),
            gate_planes=int(c.gate_planes),
            up_planes=int(c.up_planes),
            down_planes=int(c.down_planes),
            flags=int(c.flags),
            popularity_rank=int(c.popularity_rank),
        )


_PROJ_NAME_TO_IDX = {"gate": 0, "up": 1, "down": 2}


def _normalize_proj(proj: int | str) -> int:
    if isinstance(proj, int):
        if proj not in (0, 1, 2):
            raise ValueError(f"Projection index must be 0, 1, or 2; got {proj}")
        return proj
    key = proj.lower().strip()
    if key not in _PROJ_NAME_TO_IDX:
        raise ValueError(f"Unknown projection {proj!r}; expected 'gate', 'up', or 'down'")
    return _PROJ_NAME_TO_IDX[key]


# ---------------------------------------------------------------------------
# ExpertBlock: 4 KiB-aligned container with zero-copy tensor views
# ---------------------------------------------------------------------------
class ExpertBlock:
    """In-memory 4 KiB-aligned expert block directly as read by O_DIRECT pread."""

    def __init__(self, aligned_buf: AlignedBuffer, block_bytes: int) -> None:
        if block_bytes < _BLOCK_HEADER_STRUCT.size or block_bytes > aligned_buf.size:
            raise ValueError(f"Invalid block_bytes={block_bytes} for buffer size={aligned_buf.size}")

        self._aligned_buf = aligned_buf
        self._tensor = aligned_buf.as_torch_uint8(block_bytes)
        self._buffer = aligned_buf.as_memoryview(block_bytes)

        hdr = ExpertBlockHeaderC.from_buffer_copy(self._buffer[: ctypes.sizeof(ExpertBlockHeaderC)])
        if int(hdr.magic) != SSD_BLOCK_MAGIC:
            raise SSDChecksumError(
                f"Bad block magic 0x{hdr.magic:08x} (expected 0x{SSD_BLOCK_MAGIC:08x})",
                code=TS_SSD_ERR_BAD_MAGIC,
            )
        if int(hdr.version) != SSD_FORMAT_VER:
            raise SSDChecksumError(
                f"Unsupported block version {hdr.version}",
                code=TS_SSD_ERR_BAD_VERSION,
            )

        self.magic: int = int(hdr.magic)
        self.version: int = int(hdr.version)
        self.layer_id: int = int(hdr.layer_id)
        self.expert_id: int = int(hdr.expert_id)
        self.hidden_dim: int = int(hdr.hidden_dim)
        self.expert_width: int = int(hdr.expert_width)
        self.group_size: int = int(hdr.group_size)
        self.payload_bytes: int = int(hdr.payload_bytes)
        self.block_bytes: int = int(hdr.block_bytes)
        self.checksum_crc32c: int = int(hdr.checksum_crc32c)
        self.packing: Packing = Packing(int(hdr.packing))
        self.rotation: Rotation = Rotation(int(hdr.rotation))
        self.proj_planes: tuple[int, int, int] = (
            int(hdr.proj_planes[0]),
            int(hdr.proj_planes[1]),
            int(hdr.proj_planes[2]),
        )
        self.flags: int = int(hdr.flags)
        self.folded_gain_applied: bool = bool(self.flags & 1)
        self.folded_gain: tuple[float, float, float] = (
            float(hdr.folded_gain[0]),
            float(hdr.folded_gain[1]),
            float(hdr.folded_gain[2]),
        )
        self.packed_offset: tuple[tuple[int, int, int], ...] = tuple(
            tuple(int(hdr.packed_offset[pr][pl]) for pl in range(MAX_PLANES))
            for pr in range(3)
        )
        self.packed_bytes: tuple[tuple[int, int, int], ...] = tuple(
            tuple(int(hdr.packed_bytes[pr][pl]) for pl in range(MAX_PLANES))
            for pr in range(3)
        )
        self.scale_offset: tuple[tuple[int, int, int], ...] = tuple(
            tuple(int(hdr.scale_offset[pr][pl]) for pl in range(MAX_PLANES))
            for pr in range(3)
        )
        self.scale_bytes: tuple[tuple[int, int, int], ...] = tuple(
            tuple(int(hdr.scale_bytes[pr][pl]) for pl in range(MAX_PLANES))
            for pr in range(3)
        )
        self._header_c = hdr

    @property
    def buffer(self) -> memoryview:
        """Zero-copy 4 KiB-aligned memoryview covering [0 .. block_bytes)."""
        return self._buffer

    @property
    def payload_view(self) -> memoryview:
        """Zero-copy memoryview covering [0 .. payload_bytes)."""
        return self._buffer[: self.payload_bytes]

    @property
    def raw_bytes(self) -> bytes:
        """Copy of the full block_bytes as Python bytes."""
        return self._buffer.tobytes()

    @property
    def tensor(self) -> torch.Tensor:
        """Zero-copy 4 KiB-aligned 1D torch.uint8 tensor of shape [block_bytes]."""
        return self._tensor

    @property
    def data_ptr(self) -> int:
        """Raw 4 KiB-aligned memory address of the block."""
        return self._aligned_buf.ptr

    def as_uint8_tensor(self) -> torch.Tensor:
        return self._tensor

    def as_cuda_zero_copy(self, device: torch.device | str | int | None = None) -> torch.Tensor:
        """Expose this 4 KiB-aligned buffer to CUDA with zero-copy on unified memory (e.g. GB10).

        On unified-memory CUDA platforms where host-mapped registration is supported, registers
        the 4 KiB-aligned buffer with `cudaHostRegisterMapped`; on discrete GPUs falls back to
        non-blocking pinned transfer.
        """
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available on this host")
        target = torch.device("cuda" if device is None else device)
        try:
            cudart = torch.cuda.cudart()
            if cudart is not None and hasattr(cudart, "cudaHostRegister"):
                # cudaHostRegisterMapped = 0x02
                rc = cudart.cudaHostRegister(self.data_ptr, self.block_bytes, 0x02)
                if rc == 0:
                    # On GB10/Tegra unified memory, host pointer is directly GPU-accessible
                    return self._tensor.to(device=target, non_blocking=True)
        except Exception:
            pass
        return self._tensor.pin_memory().to(device=target, non_blocking=True)

    def proj_dims(self, proj: int | str) -> tuple[int, int]:
        """Return (out_dim, in_dim) for projection 0='gate', 1='up', 2='down'."""
        p = _normalize_proj(proj)
        if p in (0, 1):
            return (self.expert_width, self.hidden_dim)
        return (self.hidden_dim, self.expert_width)

    def get_packed_plane(self, proj: int | str, plane: int) -> torch.Tensor:
        """Zero-copy torch.uint8 view of packed weights for (proj, plane)."""
        pr = _normalize_proj(proj)
        n_planes = self.proj_planes[pr]
        if not (0 <= plane < n_planes):
            raise IndexError(f"Plane {plane} out of range for proj {pr} (has {n_planes} planes)")
        off = self.packed_offset[pr][plane]
        nbytes = self.packed_bytes[pr][plane]
        raw = self._tensor[off : off + nbytes]
        out_dim, in_dim = self.proj_dims(pr)
        if self.packing == Packing.TWO_BIT:
            return raw.view(out_dim, in_dim // 4)
        if self.packing == Packing.PTQ1_0:
            return raw.view(out_dim, (in_dim // QK_PTQ1_0) * BLOCK_PTQ1_0_BYTES)
        return raw

    def get_scales_plane(self, proj: int | str, plane: int) -> torch.Tensor | None:
        """Zero-copy torch.float16 view of group scales for (proj, plane), or None for PTQ1_0."""
        pr = _normalize_proj(proj)
        n_planes = self.proj_planes[pr]
        if not (0 <= plane < n_planes):
            raise IndexError(f"Plane {plane} out of range for proj {pr} (has {n_planes} planes)")
        if self.packing == Packing.PTQ1_0:
            return None
        off = self.scale_offset[pr][plane]
        nbytes = self.scale_bytes[pr][plane]
        if nbytes == 0:
            return None
        out_dim, in_dim = self.proj_dims(pr)
        return self._tensor[off : off + nbytes].view(torch.float16).view(out_dim, in_dim // self.group_size)

    @property
    def gate_planes(self) -> list[torch.Tensor]:
        return [self.get_packed_plane(0, p) for p in range(self.proj_planes[0])]

    @property
    def gate_scales(self) -> list[torch.Tensor] | None:
        if self.packing == Packing.PTQ1_0:
            return None
        return [self.get_scales_plane(0, p) for p in range(self.proj_planes[0])]  # type: ignore[misc]

    @property
    def up_planes(self) -> list[torch.Tensor]:
        return [self.get_packed_plane(1, p) for p in range(self.proj_planes[1])]

    @property
    def up_scales(self) -> list[torch.Tensor] | None:
        if self.packing == Packing.PTQ1_0:
            return None
        return [self.get_scales_plane(1, p) for p in range(self.proj_planes[1])]  # type: ignore[misc]

    @property
    def down_planes(self) -> list[torch.Tensor]:
        return [self.get_packed_plane(2, p) for p in range(self.proj_planes[2])]

    @property
    def down_scales(self) -> list[torch.Tensor] | None:
        if self.packing == Packing.PTQ1_0:
            return None
        return [self.get_scales_plane(2, p) for p in range(self.proj_planes[2])]  # type: ignore[misc]

    def decode(self, *, out_dtype: torch.dtype = torch.float32, unrotate: bool = False) -> Any:
        """Convenience bridge to Section A's decode_expert_block (lazy import)."""
        return decode(self, out_dtype=out_dtype, unrotate=unrotate)

    def __repr__(self) -> str:
        return (
            f"ExpertBlock(layer={self.layer_id}, expert={self.expert_id}, "
            f"D={self.hidden_dim}, I={self.expert_width}, G={self.group_size}, "
            f"packing={self.packing.name}, rot={self.rotation.name}, "
            f"planes={self.proj_planes}, block_bytes={self.block_bytes})"
        )


def decode(
    block: ExpertBlock,
    *,
    out_dtype: torch.dtype = torch.float32,
    unrotate: bool = False,
) -> Any:
    """Bridge to Section A's `tritspeed_kernels.decode.decode_expert_block` (lazy import)."""
    from . import decode as _decode_mod  # lazy import avoids circular dependency on Section A

    return _decode_mod.decode_expert_block(block, out_dtype=out_dtype, unrotate=unrotate)


# ---------------------------------------------------------------------------
# ExpertStoreWriter
# ---------------------------------------------------------------------------
def _to_u8_bytes(x: torch.Tensor | np.ndarray | bytes | bytearray | memoryview, expected_bytes: int, label: str) -> bytes:
    if isinstance(x, torch.Tensor):
        raw = x.detach().contiguous().cpu().numpy().view(np.uint8).tobytes()
    elif isinstance(x, np.ndarray):
        raw = np.ascontiguousarray(x).view(np.uint8).tobytes()
    elif isinstance(x, (bytes, bytearray, memoryview)):
        raw = bytes(x)
    else:
        raise TypeError(f"Unsupported tensor buffer type for {label}: {type(x)!r}")
    if len(raw) != expected_bytes:
        raise ValueError(f"{label}: expected {expected_bytes} bytes, got {len(raw)}")
    return raw


def _to_f16_bytes(x: torch.Tensor | np.ndarray | bytes | bytearray | memoryview, expected_bytes: int, label: str) -> bytes:
    if isinstance(x, torch.Tensor):
        if x.dtype != torch.float16:
            raise TypeError(f"{label}: expected torch.float16 scales, got {x.dtype}")
        raw = x.detach().contiguous().cpu().numpy().astype("<f2", copy=False).tobytes()
    elif isinstance(x, np.ndarray):
        if x.dtype != np.float16:
            raise TypeError(f"{label}: expected np.float16 scales, got {x.dtype}")
        raw = np.ascontiguousarray(x).astype("<f2", copy=False).tobytes()
    elif isinstance(x, (bytes, bytearray, memoryview)):
        raw = bytes(x)
    else:
        raise TypeError(f"Unsupported scale buffer type for {label}: {type(x)!r}")
    if len(raw) != expected_bytes:
        raise ValueError(f"{label}: expected {expected_bytes} bytes, got {len(raw)}")
    return raw


@dataclass
class _PendingExpert:
    layer_id: int
    expert_id: int
    popularity_rank: int
    hidden_dim: int
    expert_width: int
    group_size: int
    packing: Packing
    rotation: Rotation
    proj_planes: tuple[int, int, int]
    flags: int
    payload_bytes: int
    block_bytes: int
    checksum_crc32c: int
    block_data: bytes


class ExpertStoreWriter:
    """Writes a byte-exact, 4 KiB-aligned `.tses` SSD Expert Store file."""

    def __init__(
        self,
        path: str | Path,
        *,
        model_sha256: bytes = b"\x00" * 32,
        default_packing: Packing | int = Packing.TWO_BIT,
        default_rotation: Rotation | str | int = Rotation.SIGNED_R128,
        default_group_size: int = 128,
        flags: int = 0,
    ) -> None:
        if len(model_sha256) != 32:
            raise ValueError(f"model_sha256 must be 32 bytes, got {len(model_sha256)}")
        self.path = Path(path)
        self.model_sha256 = bytes(model_sha256)
        self.default_packing = Packing(int(default_packing))
        self.default_rotation = parse_rotation(default_rotation)
        self.default_group_size = int(default_group_size)
        self.flags = int(flags)
        self._experts: list[_PendingExpert] = []
        self._seen_keys: set[tuple[int, int]] = set()
        self._finalized = False

    def add_expert(
        self,
        layer_id: int,
        expert_id: int,
        gate_planes: Sequence[torch.Tensor | np.ndarray | bytes],
        gate_scales: Sequence[torch.Tensor | np.ndarray | bytes] | None,
        up_planes: Sequence[torch.Tensor | np.ndarray | bytes],
        up_scales: Sequence[torch.Tensor | np.ndarray | bytes] | None,
        down_planes: Sequence[torch.Tensor | np.ndarray | bytes],
        down_scales: Sequence[torch.Tensor | np.ndarray | bytes] | None,
        *,
        hidden_dim: int,
        expert_width: int,
        group_size: int | None = None,
        packing: Packing | int | None = None,
        rotation: Rotation | str | int | None = None,
        folded_gain: tuple[float, float, float] = (1.0, 1.0, 1.0),
        folded_gain_applied: bool | None = None,
        popularity_rank: int = 0,
        flags: int = 0,
    ) -> None:
        if self._finalized:
            raise RuntimeError("ExpertStoreWriter has already been finalized")

        layer_id = int(layer_id)
        expert_id = int(expert_id)
        key = (layer_id, expert_id)
        if key in self._seen_keys:
            raise ValueError(f"Duplicate expert entry (layer={layer_id}, expert={expert_id})")
        if layer_id < 0 or expert_id < 0:
            raise ValueError("layer_id and expert_id must be non-negative")

        D = int(hidden_dim)
        I = int(expert_width)
        G = self.default_group_size if group_size is None else int(group_size)
        pack = self.default_packing if packing is None else Packing(int(packing))
        rot = self.default_rotation if rotation is None else parse_rotation(rotation)

        if len(folded_gain) != 3:
            raise ValueError(f"folded_gain must have length 3, got {len(folded_gain)}")
        fg = (float(folded_gain[0]), float(folded_gain[1]), float(folded_gain[2]))
        if folded_gain_applied is None:
            folded_gain_applied = all(abs(g - 1.0) == 0.0 for g in fg)
        blk_flags = (int(flags) | 1) if folded_gain_applied else (int(flags) & ~1)

        proj_specs = [
            ("gate", I, D, gate_planes, gate_scales),
            ("up", I, D, up_planes, up_scales),
            ("down", D, I, down_planes, down_scales),
        ]

        proj_planes_counts: list[int] = []
        packed_offset = [[0] * MAX_PLANES for _ in range(3)]
        packed_bytes = [[0] * MAX_PLANES for _ in range(3)]
        scale_offset = [[0] * MAX_PLANES for _ in range(3)]
        scale_bytes = [[0] * MAX_PLANES for _ in range(3)]

        cursor = _align_up(_BLOCK_HEADER_STRUCT.size, SUBTENSOR_ALIGN)  # 256
        chunks: list[tuple[int, bytes]] = []

        for pr_idx, (name, out_dim, in_dim, planes_seq, scales_seq) in enumerate(proj_specs):
            n_planes = len(planes_seq)
            if not (1 <= n_planes <= MAX_PLANES):
                raise ValueError(f"{name}: number of planes must be in 1..{MAX_PLANES}, got {n_planes}")
            proj_planes_counts.append(n_planes)

            if pack == Packing.TWO_BIT:
                if in_dim % 4 != 0:
                    raise ValueError(f"{name}: in_dim={in_dim} must be divisible by 4 for TWO_BIT")
                if in_dim % G != 0:
                    raise ValueError(f"{name}: in_dim={in_dim} must be divisible by group_size={G}")
                if scales_seq is None or len(scales_seq) != n_planes:
                    raise ValueError(f"{name}: TWO_BIT requires {n_planes} scale tensors")
                exp_packed = out_dim * (in_dim // 4)
                exp_scale = out_dim * (in_dim // G) * 2
            elif pack == Packing.PTQ1_0:
                if in_dim % QK_PTQ1_0 != 0:
                    raise ValueError(f"{name}: in_dim={in_dim} must be divisible by {QK_PTQ1_0} for PTQ1_0")
                if scales_seq is not None and len(scales_seq) > 0:
                    raise ValueError(f"{name}: PTQ1_0 embeds scales in 28-byte blocks; pass scales=None")
                exp_packed = out_dim * (in_dim // QK_PTQ1_0) * BLOCK_PTQ1_0_BYTES
                exp_scale = 0
            else:
                raise ValueError(f"Unsupported packing {pack!r}")

            for pl_idx in range(n_planes):
                cursor = _align_up(cursor, SUBTENSOR_ALIGN)
                p_raw = _to_u8_bytes(planes_seq[pl_idx], exp_packed, f"{name}.plane[{pl_idx}]")
                packed_offset[pr_idx][pl_idx] = cursor
                packed_bytes[pr_idx][pl_idx] = exp_packed
                chunks.append((cursor, p_raw))
                cursor += exp_packed

                if pack == Packing.TWO_BIT:
                    cursor = _align_up(cursor, SUBTENSOR_ALIGN)
                    s_raw = _to_f16_bytes(scales_seq[pl_idx], exp_scale, f"{name}.scale[{pl_idx}]")  # type: ignore[index]
                    scale_offset[pr_idx][pl_idx] = cursor
                    scale_bytes[pr_idx][pl_idx] = exp_scale
                    chunks.append((cursor, s_raw))
                    cursor += exp_scale

        payload_bytes = cursor
        block_bytes = _align_up(payload_bytes, SSD_ALIGN)

        buf = bytearray(block_bytes)
        for off, raw in chunks:
            buf[off : off + len(raw)] = raw

        def _pack_block_header(crc_val: int) -> bytes:
            flat_po = [packed_offset[pr][pl] for pr in range(3) for pl in range(MAX_PLANES)]
            flat_pb = [packed_bytes[pr][pl] for pr in range(3) for pl in range(MAX_PLANES)]
            flat_so = [scale_offset[pr][pl] for pr in range(3) for pl in range(MAX_PLANES)]
            flat_sb = [scale_bytes[pr][pl] for pr in range(3) for pl in range(MAX_PLANES)]
            return _BLOCK_HEADER_STRUCT.pack(
                SSD_BLOCK_MAGIC,
                SSD_FORMAT_VER,
                layer_id,
                expert_id,
                D,
                I,
                G,
                payload_bytes,
                block_bytes,
                crc_val,
                int(pack),
                int(rot),
                proj_planes_counts[0],
                proj_planes_counts[1],
                proj_planes_counts[2],
                blk_flags,
                0,  # reserved0
                fg[0],
                fg[1],
                fg[2],
                SSD_ALIGN,  # align_bytes
                *flat_po,
                *flat_pb,
                *flat_so,
                *flat_sb,
                0,  # shadow_file_offset
                0,  # shadow_block_bytes
                0, 0, 0, 0, 0, 0, 0, 0, 0,  # reserved1[9]
            )

        # Write header with checksum=0, compute CRC32C over [0 .. payload_bytes), then patch checksum
        buf[0 : _BLOCK_HEADER_STRUCT.size] = _pack_block_header(0)
        crc = crc32c_native(memoryview(buf)[:payload_bytes])
        buf[0 : _BLOCK_HEADER_STRUCT.size] = _pack_block_header(crc)

        self._seen_keys.add(key)
        self._experts.append(
            _PendingExpert(
                layer_id=layer_id,
                expert_id=expert_id,
                popularity_rank=int(popularity_rank),
                hidden_dim=D,
                expert_width=I,
                group_size=G,
                packing=pack,
                rotation=rot,
                proj_planes=(proj_planes_counts[0], proj_planes_counts[1], proj_planes_counts[2]),
                flags=blk_flags,
                payload_bytes=payload_bytes,
                block_bytes=block_bytes,
                checksum_crc32c=crc,
                block_data=bytes(buf),
            )
        )

    def finalize(self, sort_by_popularity: bool = True) -> Path:
        """Write the 4 KiB-aligned store header, index table, and contiguous expert blocks."""
        if self._finalized:
            raise RuntimeError("ExpertStoreWriter has already been finalized")

        if sort_by_popularity:
            ordered = sorted(
                self._experts,
                key=lambda e: (e.layer_id, e.popularity_rank, e.expert_id),
            )
        else:
            ordered = sorted(self._experts, key=lambda e: (e.layer_id, e.expert_id))

        total_experts = len(ordered)
        n_layers = (max(e.layer_id for e in ordered) + 1) if ordered else 0

        index_offset = SSD_ALIGN
        index_bytes = total_experts * _INDEX_ENTRY_STRUCT.size
        data_offset = _align_up(index_offset + index_bytes, SSD_ALIGN)

        cur_offset = data_offset
        index_buf = bytearray(index_bytes)
        for i, exp in enumerate(ordered):
            entry_bytes = _INDEX_ENTRY_STRUCT.pack(
                exp.layer_id,
                exp.expert_id,
                cur_offset,
                exp.block_bytes,
                exp.payload_bytes,
                exp.checksum_crc32c,
                exp.hidden_dim,
                exp.expert_width,
                exp.group_size,
                int(exp.packing),
                int(exp.rotation),
                exp.proj_planes[0],
                exp.proj_planes[1],
                exp.proj_planes[2],
                exp.flags,
                exp.popularity_rank,
                0,  # shadow_block_bytes
                0,  # shadow_file_offset
                0, 0,  # reserved[2]
            )
            off = i * _INDEX_ENTRY_STRUCT.size
            index_buf[off : off + _INDEX_ENTRY_STRUCT.size] = entry_bytes
            cur_offset += exp.block_bytes

        index_crc = crc32c_native(index_buf) if index_bytes > 0 else crc32c_native(b"")

        # Pack header fields [0 .. 124), compute header_crc32c, pack full 128 bytes
        hdr_without_crc = _STORE_HEADER_STRUCT.pack(
            SSD_STORE_MAGIC,
            SSD_FORMAT_VER,
            SSD_ALIGN,
            n_layers,
            total_experts,
            int(self.default_packing),
            int(self.default_rotation),
            self.default_group_size,
            self.flags,
            index_offset,
            index_bytes,
            data_offset,
            self.model_sha256,
            SSD_ALIGN,  # align_bytes
            0,          # crc_mode (TS_CRC_SCRUB_ON_LOAD)
            0, 0, 0, 0, # reserved[4]
            index_crc,
            0,
        )
        hdr_crc = crc32c_native(hdr_without_crc[:124])
        hdr_full = hdr_without_crc[:124] + struct.pack("<I", hdr_crc)

        hdr_page = bytearray(SSD_ALIGN)
        hdr_page[: len(hdr_full)] = hdr_full

        index_pad = (data_offset - index_offset) - index_bytes

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "wb") as f:
            f.write(hdr_page)
            if index_bytes > 0:
                f.write(index_buf)
            if index_pad > 0:
                f.write(b"\x00" * index_pad)
            for exp in ordered:
                f.write(exp.block_data)
            f.flush()
            os.fsync(f.fileno())

        self._finalized = True
        return self.path

    def __enter__(self) -> ExpertStoreWriter:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if exc_type is None and not self._finalized:
            self.finalize()


# ---------------------------------------------------------------------------
# PinnedLRUCache (Stage 1 fixed-budget pinned set + dynamic LRU pool)
# ---------------------------------------------------------------------------
class PinnedLRUCache:
    """Fixed-budget pinned-set + dynamic LRU expert cache over an ExpertStoreReader."""

    def __init__(
        self,
        reader: ExpertStoreReader,
        *,
        max_bytes: int,
        pinned_keys: Iterable[tuple[int, int]] = (),
        dynamic_bytes: int | None = None,
        preload_pinned: bool = False,
    ) -> None:
        if max_bytes < 0:
            raise ValueError("max_bytes must be non-negative")
        self._reader = reader
        self.max_bytes = int(max_bytes)
        self._pinned_set: set[tuple[int, int]] = {(int(l), int(e)) for l, e in pinned_keys}
        self._pinned: dict[tuple[int, int], ExpertBlock] = {}
        self._pinned_bytes: int = 0

        self._dynamic_budget_override: int | None = (
            None if dynamic_bytes is None else int(dynamic_bytes)
        )
        self._lru: OrderedDict[tuple[int, int], ExpertBlock] = OrderedDict()
        self._lru_bytes: int = 0

        self.pinned_hits: int = 0
        self.lru_hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0
        self.cold_bytes_read: int = 0

        if preload_pinned and self._pinned_set:
            keys = sorted(self._pinned_set)
            blocks = self._reader.read_experts_batch(keys)
            for k, blk in zip(keys, blocks):
                if self._pinned_bytes + blk.block_bytes > self.max_bytes:
                    raise MemoryError(
                        f"Pinned experts exceed max_bytes={self.max_bytes} "
                        f"at {k} (need {self._pinned_bytes + blk.block_bytes})"
                    )
                self._pinned[k] = blk
                self._pinned_bytes += blk.block_bytes

    @property
    def dynamic_budget(self) -> int:
        if self._dynamic_budget_override is not None:
            return max(0, min(self._dynamic_budget_override, self.max_bytes - self._pinned_bytes))
        return max(0, self.max_bytes - self._pinned_bytes)

    @property
    def hits(self) -> int:
        return self.pinned_hits + self.lru_hits

    @property
    def resident_bytes(self) -> int:
        return self._pinned_bytes + self._lru_bytes

    @property
    def pinned_bytes(self) -> int:
        return self._pinned_bytes

    @property
    def lru_bytes(self) -> int:
        return self._lru_bytes

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0

    def _evict_to_fit(self, incoming_bytes: int) -> bool:
        budget = self.dynamic_budget
        if incoming_bytes > budget:
            while self._lru:
                _, evicted = self._lru.popitem(last=False)
                self._lru_bytes -= evicted.block_bytes
                self.evictions += 1
            return False
        while self._lru and (self._lru_bytes + incoming_bytes > budget):
            _, evicted = self._lru.popitem(last=False)
            self._lru_bytes -= evicted.block_bytes
            self.evictions += 1
        return True

    def _insert_loaded(self, key: tuple[int, int], blk: ExpertBlock) -> None:
        if key in self._pinned_set:
            if key not in self._pinned:
                # Ensure total resident stays within max_bytes
                while self._lru and (self._pinned_bytes + blk.block_bytes + self._lru_bytes > self.max_bytes):
                    _, evicted = self._lru.popitem(last=False)
                    self._lru_bytes -= evicted.block_bytes
                    self.evictions += 1
                self._pinned[key] = blk
                self._pinned_bytes += blk.block_bytes
            return

        if key in self._lru:
            self._lru.move_to_end(key)
            return
        if self._evict_to_fit(blk.block_bytes):
            self._lru[key] = blk
            self._lru_bytes += blk.block_bytes

    def get_or_read(self, layer_id: int, expert_id: int) -> ExpertBlock:
        key = (int(layer_id), int(expert_id))
        blk = self._pinned.get(key)
        if blk is not None:
            self.pinned_hits += 1
            return blk

        blk = self._lru.get(key)
        if blk is not None:
            self._lru.move_to_end(key)
            self.lru_hits += 1
            return blk

        self.misses += 1
        blk = self._reader.read_expert(key[0], key[1])
        self.cold_bytes_read += blk.block_bytes
        self._insert_loaded(key, blk)
        return blk

    def get_or_read_batch(self, pairs: Sequence[tuple[int, int]]) -> list[ExpertBlock]:
        """Resolve a batch of (layer_id, expert_id), reading all misses concurrently."""
        results: list[ExpertBlock | None] = [None] * len(pairs)
        missing_unique: list[tuple[int, int]] = []
        missing_positions: dict[tuple[int, int], list[int]] = {}

        for idx, (l, e) in enumerate(pairs):
            key = (int(l), int(e))
            blk = self._pinned.get(key)
            if blk is not None:
                self.pinned_hits += 1
                results[idx] = blk
                continue
            blk = self._lru.get(key)
            if blk is not None:
                self._lru.move_to_end(key)
                self.lru_hits += 1
                results[idx] = blk
                continue
            if key not in missing_positions:
                missing_positions[key] = []
                missing_unique.append(key)
            missing_positions[key].append(idx)

        if missing_unique:
            loaded = self._reader.read_experts_batch(missing_unique)
            for key, blk in zip(missing_unique, loaded):
                self.misses += 1
                self.cold_bytes_read += blk.block_bytes
                self._insert_loaded(key, blk)
                positions = missing_positions[key]
                results[positions[0]] = blk
                for dup_pos in positions[1:]:
                    # Duplicate request within same batch served from just-loaded block
                    if key in self._pinned:
                        self.pinned_hits += 1
                    else:
                        self.lru_hits += 1
                    results[dup_pos] = blk

        return results  # type: ignore[return-value]

    def pin(self, layer_id: int, expert_id: int) -> ExpertBlock:
        key = (int(layer_id), int(expert_id))
        self._pinned_set.add(key)
        if key in self._lru:
            blk = self._lru.pop(key)
            self._lru_bytes -= blk.block_bytes
            self._pinned[key] = blk
            self._pinned_bytes += blk.block_bytes
            return blk
        return self.get_or_read(key[0], key[1])

    def clear_dynamic(self) -> None:
        self._lru.clear()
        self._lru_bytes = 0

    def reset_stats(self) -> None:
        self.pinned_hits = 0
        self.lru_hits = 0
        self.misses = 0
        self.evictions = 0
        self.cold_bytes_read = 0

    def stats(self) -> dict[str, int | float]:
        return {
            "hits": self.hits,
            "pinned_hits": self.pinned_hits,
            "lru_hits": self.lru_hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "hit_rate": self.hit_rate,
            "cold_bytes_read": self.cold_bytes_read,
            "resident_bytes": self.resident_bytes,
            "pinned_bytes": self._pinned_bytes,
            "lru_bytes": self._lru_bytes,
            "max_bytes": self.max_bytes,
        }


# ---------------------------------------------------------------------------
# ExpertStoreReader
# ---------------------------------------------------------------------------
class ExpertStoreReader:
    """Direct-I/O multi-threaded reader for `.tses` SSD Expert Store files."""

    def __init__(
        self,
        path: str | Path,
        *,
        use_o_direct: bool = True,
        num_io_threads: int = 4,
        pool_slots: int = 32,
        slot_bytes: int = 0,
        verify_crc: bool = True,
    ) -> None:
        self.path = Path(path)
        self.verify_crc = bool(verify_crc)
        self._lib = _load_native_lib()

        handle = self._lib.ts_ssd_reader_open(
            os.fsencode(self.path),
            1 if use_o_direct else 0,
            int(num_io_threads),
            int(pool_slots),
            int(slot_bytes),
        )
        if not handle:
            raise SSDStoreError(
                f"Failed to open or verify SSD expert store: {self.path}",
                code=TS_SSD_ERR_IO,
            )
        self._handle: int = int(handle)

        hdr_c = StoreHeaderC()
        _raise_for_status(
            self._lib.ts_ssd_reader_get_header(self._handle, ctypes.byref(hdr_c)),
            "ts_ssd_reader_get_header",
        )
        self.header: StoreHeader = StoreHeader.from_ctypes(hdr_c)

        # Cache index metadata in Python for fast lookups & sizing
        n_entries = int(self._lib.ts_ssd_reader_num_entries(self._handle))
        self._entries: list[IndexEntry] = []
        self._index_map: dict[tuple[int, int], IndexEntry] = {}
        entry_c = IndexEntryC()
        for i in range(n_entries):
            _raise_for_status(
                self._lib.ts_ssd_reader_get_entry_at(self._handle, i, ctypes.byref(entry_c)),
                "ts_ssd_reader_get_entry_at",
            )
            e = IndexEntry.from_ctypes(entry_c)
            self._entries.append(e)
            self._index_map[(e.layer_id, e.expert_id)] = e

    def _ensure_open(self) -> None:
        if not self._handle:
            raise RuntimeError("ExpertStoreReader is closed")

    @property
    def using_o_direct(self) -> bool:
        self._ensure_open()
        return bool(self._lib.ts_ssd_reader_using_o_direct(self._handle))

    @property
    def n_layers(self) -> int:
        return self.header.n_layers

    @property
    def total_experts(self) -> int:
        return self.header.total_experts

    @property
    def max_block_bytes(self) -> int:
        self._ensure_open()
        return int(self._lib.ts_ssd_reader_max_block_bytes(self._handle))

    @property
    def entries(self) -> list[IndexEntry]:
        return list(self._entries)

    def list_experts(self, layer_id: int | None = None) -> list[tuple[int, int]]:
        if layer_id is None:
            return [(e.layer_id, e.expert_id) for e in self._entries]
        lid = int(layer_id)
        return [(e.layer_id, e.expert_id) for e in self._entries if e.layer_id == lid]

    def lookup(self, layer_id: int, expert_id: int) -> IndexEntry:
        key = (int(layer_id), int(expert_id))
        entry = self._index_map.get(key)
        if entry is None:
            raise SSDNotFoundError(
                f"Expert (layer={layer_id}, expert={expert_id}) not found in {self.path}",
                code=TS_SSD_ERR_NOT_FOUND,
            )
        return entry

    def read_expert(
        self,
        layer_id: int,
        expert_id: int,
        *,
        verify_crc: bool | None = None,
    ) -> ExpertBlock:
        self._ensure_open()
        entry = self.lookup(layer_id, expert_id)
        buf = AlignedBuffer(entry.block_bytes)
        out_bytes = ctypes.c_size_t(0)
        do_crc = self.verify_crc if verify_crc is None else bool(verify_crc)

        rc = self._lib.ts_ssd_reader_read_expert_into(
            self._handle,
            ctypes.c_uint32(entry.layer_id),
            ctypes.c_uint32(entry.expert_id),
            ctypes.c_void_p(buf.ptr),
            ctypes.c_size_t(buf.size),
            ctypes.byref(out_bytes),
            1 if do_crc else 0,
        )
        _raise_for_status(rc, f"read_expert(layer={layer_id}, expert={expert_id})")
        return ExpertBlock(buf, int(out_bytes.value))

    def read_experts_batch(
        self,
        pairs: Sequence[tuple[int, int]],
        *,
        verify_crc: bool | None = None,
    ) -> list[ExpertBlock]:
        self._ensure_open()
        count = len(pairs)
        if count == 0:
            return []

        do_crc = self.verify_crc if verify_crc is None else bool(verify_crc)
        entries = [self.lookup(l, e) for l, e in pairs]
        bufs = [AlignedBuffer(ent.block_bytes) for ent in entries]

        c_layers = (ctypes.c_uint32 * count)(*(ent.layer_id for ent in entries))
        c_experts = (ctypes.c_uint32 * count)(*(ent.expert_id for ent in entries))
        c_ptrs = (ctypes.c_void_p * count)(*(b.ptr for b in bufs))
        c_caps = (ctypes.c_size_t * count)(*(b.size for b in bufs))

        rc = self._lib.ts_ssd_reader_read_batch(
            self._handle,
            c_layers,
            c_experts,
            c_ptrs,
            c_caps,
            ctypes.c_size_t(count),
            1 if do_crc else 0,
        )
        _raise_for_status(rc, f"read_experts_batch(count={count})")
        return [ExpertBlock(b, ent.block_bytes) for b, ent in zip(bufs, entries)]

    def pinned_lru_cache(
        self,
        *,
        max_bytes: int,
        pinned_keys: Iterable[tuple[int, int]] = (),
        dynamic_bytes: int | None = None,
        preload_pinned: bool = False,
    ) -> PinnedLRUCache:
        """Create a Stage-1 fixed-budget pinned-set + dynamic LRU cache bound to this reader."""
        return PinnedLRUCache(
            self,
            max_bytes=max_bytes,
            pinned_keys=pinned_keys,
            dynamic_bytes=dynamic_bytes,
            preload_pinned=preload_pinned,
        )

    @staticmethod
    def decode(
        block: ExpertBlock,
        *,
        out_dtype: torch.dtype = torch.float32,
        unrotate: bool = False,
    ) -> Any:
        """Convenience bridge calling Section A's `decode_expert_block` lazily."""
        return decode(block, out_dtype=out_dtype, unrotate=unrotate)

    def close(self) -> None:
        handle = getattr(self, "_handle", 0)
        if handle:
            self._handle = 0
            try:
                self._lib.ts_ssd_reader_close(handle)
            except Exception:
                pass

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> ExpertStoreReader:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


__all__ = [
    "AlignedBuffer",
    "ExpertBlock",
    "ExpertStoreReader",
    "ExpertStoreWriter",
    "IndexEntry",
    "PinnedLRUCache",
    "SSDChecksumError",
    "SSDNotFoundError",
    "SSDStoreError",
    "StoreHeader",
    "crc32c_native",
    "decode",
]

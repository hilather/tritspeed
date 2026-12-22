"""GGUF reader (supporting stock, TritSpeed v2, and Prism input types) and gguf-py writer bridge (MIT, tritspeed)."""
from __future__ import annotations

from dataclasses import dataclass
import mmap
import os
from pathlib import Path
import struct
import sys
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from .formats import EXTRA_QUANT_SIZES, EXTRA_TYPE_NAMES


def _ensure_gguf_py() -> Any:
    """Import patched gguf-py (checking PYTHONPATH and sibling llama.cpp-tritspeed/gguf-py)."""
    try:
        import gguf  # type: ignore
        if hasattr(gguf.GGMLQuantizationType, "TS_PTQ1_0"):
            return gguf
    except ImportError:
        pass

    here = Path(__file__).resolve()
    repo_root = here.parents[2]
    candidates = [
        os.environ.get("TRITSPEED_GGUF_PY", ""),
        str(repo_root / "llama.cpp-tritspeed" / "gguf-py"),
    ]
    for cand in candidates:
        if cand and Path(cand, "gguf", "constants.py").is_file():
            if cand not in sys.path:
                sys.path.insert(0, cand)
            # Reload if an unpatched gguf was imported earlier
            for mod_name in list(sys.modules):
                if mod_name == "gguf" or mod_name.startswith("gguf."):
                    del sys.modules[mod_name]
            import gguf  # type: ignore
            if hasattr(gguf.GGMLQuantizationType, "TS_PTQ1_0"):
                return gguf
    raise RuntimeError(
        "REFUSE: patched gguf-py with TritSpeed v2 types (TS_PTQ1_0=203, TS_PTQ2_0=204) not found. "
        "Apply patches/0052-*.patch to llama.cpp-tritspeed and set PYTHONPATH=<llama.cpp>/gguf-py "
        "or TRITSPEED_GGUF_PY."
    )


gguf = _ensure_gguf_py()
GGMLQuantizationType = gguf.GGMLQuantizationType
GGML_QUANT_SIZES = gguf.GGML_QUANT_SIZES
GGUFValueType = gguf.GGUFValueType
GGUFWriter = gguf.GGUFWriter


def type_name(tid: int) -> str:
    if tid in EXTRA_TYPE_NAMES:
        return EXTRA_TYPE_NAMES[tid]
    try:
        return GGMLQuantizationType(tid).name
    except ValueError:
        return f"TYPE_{tid}"


def type_block_and_bytes(tid: int) -> tuple[int, int]:
    if tid in EXTRA_QUANT_SIZES:
        return EXTRA_QUANT_SIZES[tid]
    qtype = GGMLQuantizationType(tid)
    return GGML_QUANT_SIZES[qtype]


def tensor_nbytes(tid: int, shape_c: Sequence[int]) -> int:
    """Compute byte size for C-order logical shape `shape_c` (innermost dim is shape_c[-1])."""
    qk, bsz = type_block_and_bytes(tid)
    if bsz == 0:
        return 0
    if shape_c[-1] % qk != 0:
        raise ValueError(f"tensor innermost dim {shape_c[-1]} not divisible by qk={qk} for {type_name(tid)}")
    n_elems = 1
    for d in shape_c:
        n_elems *= int(d)
    return (n_elems // qk) * bsz


def logical_to_byte_shape(tid: int, shape_c: Sequence[int]) -> tuple[int, ...]:
    """Convert C-order logical shape to C-order uint8 byte shape expected by GGUFWriter.add_tensor_info."""
    qk, bsz = type_block_and_bytes(tid)
    if bsz == 0:
        # Zero-size descriptor types (e.g. TS_V5_PLE = 205) keep their logical shape directly.
        return tuple(int(d) for d in shape_c)
    if shape_c[-1] % qk != 0:
        raise ValueError(f"tensor innermost dim {shape_c[-1]} not divisible by qk={qk} for {type_name(tid)}")
    return (*shape_c[:-1], (int(shape_c[-1]) // qk) * bsz)


# ---------------------------------------------------------------------------
# GGUF v2/v3 mmap reader (handles stock, TritSpeed v2, and Prism 142/143)
# ---------------------------------------------------------------------------

_SCALAR_STRUCT: dict[int, str] = {
    0: "<B",   # UINT8
    1: "<b",   # INT8
    2: "<H",   # UINT16
    3: "<h",   # INT16
    4: "<I",   # UINT32
    5: "<i",   # INT32
    6: "<f",   # FLOAT32
    7: "<?",   # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}


@dataclass
class GgufKV:
    key: str
    value: Any
    vtype: int
    sub_type: int | None = None


@dataclass
class GgufTensorEntry:
    name: str
    shape_c: tuple[int, ...]   # numpy/C order (outermost .. innermost=ne[0])
    ggml_type: int
    offset: int                # relative to data_offset
    nbytes: int


class GgufInput:
    """Read-only mmap GGUF v2/v3 reader that preserves exact KV types and supports Prism 142/143."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self._f = open(self.path, "rb")
        self._size = os.fstat(self._f.fileno()).st_size
        if self._size < 24:
            self._f.close()
            raise ValueError(f"REFUSE: {self.path} is too small to be a GGUF file")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        if bytes(self._mm[0:4]) != b"GGUF":
            self.close()
            raise ValueError(f"REFUSE: {self.path} is not a GGUF file (bad magic)")
        self.version, n_tensors, n_kv = struct.unpack_from("<IQQ", self._mm, 4)
        if self.version not in (2, 3):
            self.close()
            raise ValueError(f"REFUSE: unsupported GGUF version {self.version} (want 2 or 3)")

        pos = 24
        self.kvs: list[GgufKV] = []
        self.kv_map: dict[str, GgufKV] = {}
        for _ in range(n_kv):
            key, pos = self._read_str(pos)
            vtype, = struct.unpack_from("<I", self._mm, pos)
            pos += 4
            val, sub_type, pos = self._read_val(vtype, pos)
            kv = GgufKV(key=key, value=val, vtype=vtype, sub_type=sub_type)
            self.kvs.append(kv)
            self.kv_map[key] = kv

        self.alignment = int(self.kv_value("general.alignment") or 32)
        if self.alignment <= 0 or (self.alignment & (self.alignment - 1)) != 0:
            self.close()
            raise ValueError(f"REFUSE: invalid general.alignment={self.alignment}")

        self.tensors: list[GgufTensorEntry] = []
        self.tensor_map: dict[str, GgufTensorEntry] = {}
        for _ in range(n_tensors):
            name, pos = self._read_str(pos)
            nd, = struct.unpack_from("<I", self._mm, pos)
            pos += 4
            dims_gguf = struct.unpack_from(f"<{nd}Q", self._mm, pos)
            pos += 8 * nd
            tid, off = struct.unpack_from("<IQ", self._mm, pos)
            pos += 12
            shape_c = tuple(int(d) for d in reversed(dims_gguf))
            nb = tensor_nbytes(tid, shape_c)
            entry = GgufTensorEntry(name=name, shape_c=shape_c, ggml_type=int(tid), offset=int(off), nbytes=nb)
            self.tensors.append(entry)
            self.tensor_map[name] = entry

        self.data_offset = (pos + self.alignment - 1) // self.alignment * self.alignment
        for entry in self.tensors:
            if self.data_offset + entry.offset + entry.nbytes > self._size:
                self.close()
                raise ValueError(
                    f"REFUSE: {self.path} truncated in tensor {entry.name!r} "
                    f"(end {self.data_offset + entry.offset + entry.nbytes} > file size {self._size})"
                )

    def _read_str(self, pos: int) -> tuple[str, int]:
        n, = struct.unpack_from("<Q", self._mm, pos)
        pos += 8
        s = bytes(self._mm[pos:pos + n]).decode("utf-8")
        return s, pos + n

    def _read_val(self, vtype: int, pos: int) -> tuple[Any, int | None, int]:
        if vtype == 8:  # STRING
            s, pos = self._read_str(pos)
            return s, None, pos
        if vtype in _SCALAR_STRUCT:
            fmt = _SCALAR_STRUCT[vtype]
            val, = struct.unpack_from(fmt, self._mm, pos)
            return val, None, pos + struct.calcsize(fmt)
        if vtype == 9:  # ARRAY
            sub_type, n = struct.unpack_from("<IQ", self._mm, pos)
            pos += 12
            if sub_type == 8:
                arr = []
                for _ in range(n):
                    s, pos = self._read_str(pos)
                    arr.append(s)
                return arr, sub_type, pos
            if sub_type in _SCALAR_STRUCT:
                fmt = _SCALAR_STRUCT[sub_type]
                sz = struct.calcsize(fmt)
                if n == 0:
                    return [], sub_type, pos
                arr = list(struct.unpack_from("<" + fmt[1:] * n, self._mm, pos))
                return arr, sub_type, pos + sz * n
            if sub_type == 9:
                arr = []
                for _ in range(n):
                    el, _, pos = self._read_val(9, pos)
                    arr.append(el)
                return arr, sub_type, pos
            raise ValueError(f"REFUSE: unknown GGUF array element type {sub_type}")
        raise ValueError(f"REFUSE: unknown GGUF KV value type {vtype}")

    def kv_value(self, key: str, default: Any = None) -> Any:
        kv = self.kv_map.get(key)
        return default if kv is None else kv.value

    def tensor_u8_view(self, name: str) -> np.ndarray:
        """Zero-copy uint8 1D numpy view of raw tensor bytes in the mmap."""
        t = self.tensor_map[name]
        start = self.data_offset + t.offset
        return np.frombuffer(memoryview(self._mm)[start:start + t.nbytes], dtype=np.uint8)

    def tensor_bytes(self, name: str) -> bytes:
        t = self.tensor_map[name]
        start = self.data_offset + t.offset
        return bytes(self._mm[start:start + t.nbytes])

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            try:
                self._mm.close()
            except BufferError:
                pass
            self._mm = None
        if getattr(self, "_f", None) is not None:
            self._f.close()
            self._f = None

    def __enter__(self) -> GgufInput:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Streaming writer strictly via stock gguf-py GGUFWriter (raw_dtype)
# ---------------------------------------------------------------------------

@dataclass
class OutputTensorSpec:
    name: str
    shape_c: tuple[int, ...]         # logical C-order shape
    ggml_type: int                   # GGMLQuantizationType int value
    nbytes: int
    data_fn: Callable[[], np.ndarray]  # returns contiguous uint8 array of length `nbytes`


def write_gguf_via_gguf_py(
    out_path: str | os.PathLike[str],
    arch: str,
    kvs: Sequence[GgufKV],
    tensors: Sequence[OutputTensorSpec],
    alignment: int = 16384,
    *,
    atomic: bool = True,
) -> None:
    """Stream a complete GGUF file using stock gguf-py GGUFWriter (atomic tmp + os.replace by default)."""
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"REFUSE: alignment must be a power of 2, got {alignment}")
    out_path = Path(out_path)
    write_path = Path(str(out_path) + ".tmp") if atomic else out_path

    writer = GGUFWriter(write_path, arch=arch, use_temp_file=False)
    # GGUFWriter.__init__ already adds general.architecture; set alignment before adding KVs
    writer.add_custom_alignment(alignment)

    for kv in kvs:
        if kv.key in ("general.architecture", "general.alignment"):
            continue
        vtype = GGUFValueType(kv.vtype)
        sub_type = GGUFValueType(kv.sub_type) if kv.sub_type is not None else None
        if vtype == GGUFValueType.ARRAY and sub_type is not None:
            writer.add_key_value(kv.key, kv.value, vtype, sub_type=sub_type)
        else:
            writer.add_key_value(kv.key, kv.value, vtype)

    for spec in tensors:
        qtype = GGMLQuantizationType(spec.ggml_type)
        bshape = logical_to_byte_shape(spec.ggml_type, spec.shape_c)
        expected_nb = tensor_nbytes(spec.ggml_type, spec.shape_c)
        if spec.nbytes != expected_nb:
            raise ValueError(
                f"REFUSE: tensor {spec.name!r} announced {spec.nbytes} bytes, expected {expected_nb}"
            )
        writer.add_tensor_info(
            spec.name,
            bshape,
            np.dtype(np.uint8),
            spec.nbytes,
            raw_dtype=qtype,
        )

    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for spec in tensors:
            arr = np.ascontiguousarray(spec.data_fn(), dtype=np.uint8)
            if arr.nbytes != spec.nbytes:
                raise ValueError(
                    f"REFUSE: tensor {spec.name!r} emitted {arr.nbytes} bytes, announced {spec.nbytes}"
                )
            if spec.nbytes > 0:
                writer.write_tensor_data(arr)
        writer.close()
        if atomic:
            os.replace(write_path, out_path)
    except BaseException:
        try:
            writer.close()
        except Exception:
            pass
        if write_path.exists():
            try:
                write_path.unlink()
            except OSError:
                pass
        raise

"""Plane file (*.tsplanes.safetensors) reader and writer (spec §3.4, MIT, tritspeed).

Pure-numpy safetensors I/O (zero external dependencies beyond numpy, 100% wire-compatible
with HuggingFace safetensors). Designed cleanly so Part B (tritspeed-convert) writes plane
files and Part C extensions (keep lists, replacement routers, per-expert corrections) slot in
without reworking Part A.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import mmap
import os
from pathlib import Path
import struct
from typing import Any

import numpy as np

from .formats import QK, dequant_from_planes, pack_trits_2bit, unpack_trits_2bit

PLANE_FILE_METADATA_KEY = "tritspeed.planes"
PLANE_FILE_VERSION = 1

_ST_DTYPE_TO_NP: dict[str, np.dtype] = {
    "BOOL": np.dtype("?"),
    "U8": np.dtype("<u1"),
    "I8": np.dtype("<i1"),
    "U16": np.dtype("<u2"),
    "I16": np.dtype("<i2"),
    "U32": np.dtype("<u4"),
    "I32": np.dtype("<i4"),
    "U64": np.dtype("<u8"),
    "I64": np.dtype("<i8"),
    "F16": np.dtype("<f2"),
    "F32": np.dtype("<f4"),
    "F64": np.dtype("<f8"),
    "BF16": np.dtype("<u2"),
}

_NP_DTYPE_TO_ST: dict[np.dtype, str] = {
    np.dtype("bool"): "BOOL",
    np.dtype("uint8"): "U8",
    np.dtype("int8"): "I8",
    np.dtype("uint16"): "U16",
    np.dtype("int16"): "I16",
    np.dtype("uint32"): "U32",
    np.dtype("int32"): "I32",
    np.dtype("uint64"): "U64",
    np.dtype("int64"): "I64",
    np.dtype("float16"): "F16",
    np.dtype("float32"): "F32",
    np.dtype("float64"): "F64",
}


# ---------------------------------------------------------------------------
# Pure-numpy safetensors reader / writer (wire-compatible with HF safetensors)
# ---------------------------------------------------------------------------

class SafetensorsReader:
    """Memory-mapped read-only safetensors reader."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self._f = open(self.path, "rb")
        self._size = os.fstat(self._f.fileno()).st_size
        if self._size < 8:
            self._f.close()
            raise ValueError(f"REFUSE: {self.path} is too small to be a safetensors file")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        header_len = struct.unpack_from("<Q", self._mm, 0)[0]
        if header_len == 0 or 8 + header_len > self._size:
            self.close()
            raise ValueError(f"REFUSE: {self.path} has invalid safetensors header length {header_len}")
        header = json.loads(bytes(self._mm[8:8 + header_len]).decode("utf-8"))
        self.metadata: dict[str, str] = header.pop("__metadata__", {}) or {}
        self.data_offset = 8 + header_len
        self.tensors: dict[str, tuple[str, tuple[int, ...], int, int]] = {}
        for name, info in header.items():
            dtype_str = info["dtype"]
            shape = tuple(int(d) for d in info["shape"])
            start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            if start < 0 or end < start or self.data_offset + end > self._size:
                self.close()
                raise ValueError(f"REFUSE: {self.path} tensor {name!r} data_offsets [{start}, {end}] out of range")
            self.tensors[name] = (dtype_str, shape, start, end)

    def keys(self) -> list[str]:
        return list(self.tensors.keys())

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def get_tensor(self, name: str) -> np.ndarray:
        dtype_str, shape, start, end = self.tensors[name]
        if dtype_str not in _ST_DTYPE_TO_NP:
            raise ValueError(f"REFUSE: unsupported safetensors dtype {dtype_str!r} for {name!r}")
        dt = _ST_DTYPE_TO_NP[dtype_str]
        raw = memoryview(self._mm)[self.data_offset + start:self.data_offset + end]
        return np.frombuffer(raw, dtype=dt).reshape(shape)

    def get_tensor_info(self, name: str) -> tuple[str, tuple[int, ...]]:
        dtype_str, shape, _, _ = self.tensors[name]
        return dtype_str, shape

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

    def __enter__(self) -> SafetensorsReader:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def write_safetensors(
    path: str | os.PathLike[str],
    tensors: dict[str, np.ndarray],
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a safetensors file atomically (tmp + os.replace)."""
    path = Path(path)
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    ordered_blobs: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        dt = arr.dtype.newbyteorder("<") if arr.dtype.byteorder not in ("<", "|", "=") else arr.dtype
        if arr.dtype != dt:
            arr = arr.astype(dt)
        base_dt = np.dtype(arr.dtype.name)
        if base_dt not in _NP_DTYPE_TO_ST:
            raise ValueError(f"Unsupported numpy dtype for safetensors: {arr.dtype} ({name})")
        raw = arr.tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": _NP_DTYPE_TO_ST[base_dt],
            "shape": [int(d) for d in arr.shape],
            "data_offsets": [offset, end],
        }
        ordered_blobs.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header with spaces to 8-byte alignment (standard safetensors convention)
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for blob in ordered_blobs:
            f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Plane file data structures (spec §3.4 + clean Part C extension slots)
# ---------------------------------------------------------------------------

@dataclass
class RotationSpec:
    mode: str = "none"                # "none" or "hadamard"
    block_in: int = 0
    block_mid: int = 0
    signs: str | dict[str, str] = "identity"  # "identity", tensor name, or {"in": name, "mid": name}
    gdn_v_grouped: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> RotationSpec:
        if not d:
            return cls()
        mode = str(d.get("mode", "none"))
        if mode not in ("none", "hadamard"):
            raise ValueError(f"REFUSE: unknown plane-file rotation mode {mode!r}")
        block_in = int(d.get("block_in", 0))
        block_mid = int(d.get("block_mid", block_in))
        signs = d.get("signs", "identity")
        gdn_v_grouped = bool(d.get("gdn_v_grouped", False))
        if mode == "hadamard":
            for lbl, bsz in (("block_in", block_in), ("block_mid", block_mid)):
                if bsz <= 0 or (bsz & (bsz - 1)) != 0:
                    raise ValueError(f"REFUSE: invalid rotation {lbl}={bsz} (must be positive power of 2)")
        return cls(mode=mode, block_in=block_in, block_mid=block_mid, signs=signs, gdn_v_grouped=gdn_v_grouped)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": self.mode,
            "block_in": self.block_in,
            "block_mid": self.block_mid,
            "signs": self.signs,
        }
        if self.gdn_v_grouped:
            out["gdn_v_grouped"] = True
        return out


@dataclass
class PlaneWeightEntry:
    name: str                    # GGUF tensor name (e.g. blk.0.ffn_gate_exps.weight)
    has_p2: bool
    has_planes_map: bool         # True when {name}.planes uint8[n_expert] is present
    logical_shape: tuple[int, ...]


@dataclass
class PlaneFileHeader:
    version: int = PLANE_FILE_VERSION
    source_model_id: str = ""
    source_revision: str = ""
    rotation: RotationSpec = field(default_factory=RotationSpec)
    recipe: dict[str, Any] = field(default_factory=dict)
    # Part C optional metadata blocks
    peel: dict[str, Any] = field(default_factory=dict)          # {"rotated": bool, "1p_only": bool}
    router_basis: str = "unrotated"                             # "unrotated" (required) or "rotated" (refused)
    corr: dict[str, Any] = field(default_factory=dict)          # {"scale": float|dict, "basis": "unrotated"|"rotated", "binary": bool}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PlaneFileHeader:
        ver = int(d.get("version", 0))
        if ver != PLANE_FILE_VERSION:
            raise ValueError(f"REFUSE: unsupported plane-file version {ver} (want {PLANE_FILE_VERSION})")
        return cls(
            version=ver,
            source_model_id=str(d.get("source_model_id", "")),
            source_revision=str(d.get("source_revision", "")),
            rotation=RotationSpec.from_dict(d.get("rotation")),
            recipe=dict(d.get("recipe", {})),
            peel=dict(d.get("peel", {})),
            router_basis=str(d.get("router_basis", "unrotated")),
            corr=dict(d.get("corr", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "version": self.version,
            "source_model_id": self.source_model_id,
            "source_revision": self.source_revision,
            "rotation": self.rotation.to_dict(),
            "recipe": self.recipe,
        }
        if self.peel:
            out["peel"] = self.peel
        if self.router_basis != "unrotated":
            out["router_basis"] = self.router_basis
        if self.corr:
            out["corr"] = self.corr
        return out


class PlaneFile:
    """High-level reader for `*.tsplanes.safetensors` (§3.4)."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self._reader = SafetensorsReader(self.path)
        meta_raw = self._reader.metadata.get(PLANE_FILE_METADATA_KEY)
        if meta_raw is None:
            self._reader.close()
            raise ValueError(
                f"REFUSE: {self.path} is missing __metadata__[{PLANE_FILE_METADATA_KEY!r}]"
            )
        try:
            self.header = PlaneFileHeader.from_dict(json.loads(meta_raw))
        except Exception:
            self._reader.close()
            raise

        self.weights: dict[str, PlaneWeightEntry] = {}
        # Reserved extension tables (Part C: keep lists, replacement tensors, PR 54 peel sidecars,
        # and extra arbitrary-subset / binary Q1_0 corrections not covered by peel)
        self.keep_masks: dict[int, str] = {}        # layer_idx -> "blk.N.keep"
        self.replacements: dict[str, str] = {}      # gguf_name -> "{gguf_name}.replace"
        self.peel_tensors: list[str] = []           # PR 54: blk.N.ffn_{gate,up,down}_exps_lr_a / _lr_b
        self.extra_corr_tensors: list[str] = []     # arbitrary-subset / Q1_0 only: *.corr_a, *.corr_b, *.ffn_exp_corr_map
        self.sign_tensors: set[str] = set()

        signs = self.header.rotation.signs
        if isinstance(signs, str) and signs != "identity":
            self.sign_tensors.add(signs)
        elif isinstance(signs, dict):
            for v in signs.values():
                if isinstance(v, str) and v != "identity":
                    self.sign_tensors.add(v)

        p1_bases: set[str] = set()
        for key in self._reader.keys():
            if key in self.sign_tensors:
                continue
            if key.endswith(".p1"):
                p1_bases.add(key[:-3])
            elif key.endswith(".s1") or key.endswith(".p2") or key.endswith(".s2") or key.endswith(".planes"):
                continue
            elif key.startswith("blk.") and key.endswith(".keep"):
                parts = key.split(".")
                if len(parts) == 3 and parts[1].isdigit():
                    self.keep_masks[int(parts[1])] = key
            elif key.endswith(".replace"):
                self.replacements[key[:-len(".replace")]] = key
            elif key.endswith("_exps_lr_a") or key.endswith("_exps_lr_b"):
                self.peel_tensors.append(key)
            elif key.endswith(".corr_a") or key.endswith(".corr_b") or key.endswith(".ffn_exp_corr_map"):
                self.extra_corr_tensors.append(key)

        for base in sorted(p1_bases):
            if f"{base}.s1" not in self._reader:
                self._reader.close()
                raise ValueError(f"REFUSE: plane file missing {base}.s1 for {base}.p1")
            p1_dt, p1_shape = self._reader.get_tensor_info(f"{base}.p1")
            s1_dt, s1_shape = self._reader.get_tensor_info(f"{base}.s1")
            if p1_dt != "U8":
                self._reader.close()
                raise ValueError(f"REFUSE: {base}.p1 must be U8, got {p1_dt}")
            if s1_dt != "F16":
                self._reader.close()
                raise ValueError(f"REFUSE: {base}.s1 must be F16, got {s1_dt}")
            cols = p1_shape[-1] * 4
            if cols % QK != 0:
                self._reader.close()
                raise ValueError(f"REFUSE: {base} width {cols} is not a multiple of 128")
            logical_shape = (*p1_shape[:-1], cols)
            expected_s_shape = (*p1_shape[:-1], cols // QK)
            if s1_shape != expected_s_shape:
                self._reader.close()
                raise ValueError(f"REFUSE: {base}.s1 shape {s1_shape} != expected {expected_s_shape}")

            has_p2 = f"{base}.p2" in self._reader
            has_s2 = f"{base}.s2" in self._reader
            if has_p2 != has_s2:
                self._reader.close()
                raise ValueError(f"REFUSE: {base} has only one of .p2/.s2")
            if has_p2:
                p2_dt, p2_shape = self._reader.get_tensor_info(f"{base}.p2")
                s2_dt, s2_shape = self._reader.get_tensor_info(f"{base}.s2")
                if p2_dt != "U8" or p2_shape != p1_shape or s2_dt != "F16" or s2_shape != s1_shape:
                    self._reader.close()
                    raise ValueError(f"REFUSE: {base}.p2/.s2 dtype or shape does not match .p1/.s1")

            has_planes = f"{base}.planes" in self._reader
            if has_planes:
                pl_dt, pl_shape = self._reader.get_tensor_info(f"{base}.planes")
                if pl_dt != "U8" or len(logical_shape) != 3 or pl_shape != (logical_shape[0],):
                    self._reader.close()
                    raise ValueError(
                        f"REFUSE: {base}.planes must be U8[{logical_shape[0]}], got {pl_dt}{pl_shape}"
                    )

            self.weights[base] = PlaneWeightEntry(
                name=base,
                has_p2=has_p2,
                has_planes_map=has_planes,
                logical_shape=logical_shape,
            )

        # Verify declared sign tensors exist and are I8 with +/-1 values
        for st in sorted(self.sign_tensors):
            if st not in self._reader:
                self._reader.close()
                raise ValueError(f"REFUSE: declared rotation sign tensor {st!r} missing from plane file")
            dt, shp = self._reader.get_tensor_info(st)
            if dt != "I8" or len(shp) != 1:
                self._reader.close()
                raise ValueError(f"REFUSE: rotation sign tensor {st!r} must be 1D I8, got {dt}{shp}")
            vals = self._reader.get_tensor(st)
            if not np.all((vals == 1) | (vals == -1)):
                self._reader.close()
                raise ValueError(f"REFUSE: rotation sign tensor {st!r} contains values outside {{-1, +1}}")

    def get_sign_tensor(self, name: str) -> np.ndarray:
        return np.array(self._reader.get_tensor(name), dtype=np.int8, copy=True)

    def get_raw_tensor(self, name: str) -> np.ndarray:
        return self._reader.get_tensor(name)

    def get_tensor_info(self, name: str) -> tuple[str, tuple[int, ...]]:
        return self._reader.get_tensor_info(name)

    def load_keep_mask(self, layer_idx: int) -> np.ndarray:
        """Load and validate blk.<layer_idx>.keep (uint8 [n_expert] in {0, 1})."""
        key = self.keep_masks[layer_idx]
        dt, shp = self._reader.get_tensor_info(key)
        if dt != "U8" or len(shp) != 1:
            raise ValueError(f"REFUSE: {key} must be 1D U8, got {dt}{shp}")
        arr = np.array(self._reader.get_tensor(key), dtype=np.uint8, copy=True)
        if not np.all((arr == 0) | (arr == 1)):
            raise ValueError(f"REFUSE: {key} contains values outside {{0, 1}}")
        return arr

    def load_replacement_tensor(self, gguf_name: str) -> tuple[str, np.ndarray]:
        """Load `{gguf_name}.replace` (F32 or F16) and validate finiteness."""
        key = self.replacements[gguf_name]
        dt, _ = self._reader.get_tensor_info(key)
        if dt not in ("F32", "F16"):
            raise ValueError(f"REFUSE: replacement tensor {key!r} must be F32 or F16, got {dt}")
        arr = np.array(self._reader.get_tensor(key), copy=True)
        if not np.all(np.isfinite(arr.astype(np.float32))):
            raise ValueError(f"REFUSE: replacement tensor {key!r} contains NaN or Inf")
        return dt, arr

    def load_weight(self, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Return (t1_i8, s1_f16, t2_i8_or_None, s2_f16_or_None, planes_u8_or_None)."""
        entry = self.weights[name]
        t1 = unpack_trits_2bit(self._reader.get_tensor(f"{name}.p1"))
        s1 = np.array(self._reader.get_tensor(f"{name}.s1"), dtype="<f2", copy=True)
        if not np.all(np.isfinite(s1.astype(np.float32))):
            raise ValueError(f"REFUSE: {name}.s1 contains non-finite values")
        t2 = s2 = None
        if entry.has_p2:
            t2 = unpack_trits_2bit(self._reader.get_tensor(f"{name}.p2"))
            s2 = np.array(self._reader.get_tensor(f"{name}.s2"), dtype="<f2", copy=True)
            if not np.all(np.isfinite(s2.astype(np.float32))):
                raise ValueError(f"REFUSE: {name}.s2 contains non-finite values")
        planes_arr = None
        if entry.has_planes_map:
            planes_arr = np.array(self._reader.get_tensor(f"{name}.planes"), dtype=np.uint8, copy=True)
            if not np.all((planes_arr == 1) | (planes_arr == 2)):
                raise ValueError(f"REFUSE: {name}.planes contains values outside {{1, 2}}")
            if np.any(planes_arr == 2) and not entry.has_p2:
                raise ValueError(f"REFUSE: {name}.planes requests 2 planes, but .p2/.s2 are absent")
        return t1, s1, t2, s2, planes_arr

    def dequant_weight(self, name: str) -> np.ndarray:
        """Reference float32 dequantization of a plane-file weight (respecting per-expert .planes)."""
        t1, s1, t2, s2, planes_arr = self.load_weight(name)
        if t2 is None or s2 is None:
            return dequant_from_planes([t1], [s1])
        if planes_arr is None:
            return dequant_from_planes([t1, t2], [s1, s2])
        # Mixed 1p/2p 3D expert tensor: 1p experts use plane 1 only
        out = dequant_from_planes([t1], [s1])
        mask2 = planes_arr == 2
        if np.any(mask2):
            out[mask2] = out[mask2] + dequant_from_planes([t2[mask2]], [s2[mask2]])
        return out

    def close(self) -> None:
        self._reader.close()

    def __enter__(self) -> PlaneFile:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def write_plane_file(
    path: str | os.PathLike[str],
    header: PlaneFileHeader,
    weights: dict[str, dict[str, np.ndarray]],
    extra_tensors: dict[str, np.ndarray] | None = None,
) -> None:
    """Write a `*.tsplanes.safetensors` plane file.

    `weights` maps GGUF tensor name -> dict with keys:
      - "t1" (int8 trits in {-1, 0, 1}) OR "p1" (uint8 packed 2-bit)
      - "s1" (fp16 scales)
      - optional "t2"/"p2", "s2"
      - optional "planes" (uint8 [n_expert] in {1, 2})
    """
    tensors: dict[str, np.ndarray] = {}
    for name, w in weights.items():
        if "p1" in w:
            tensors[f"{name}.p1"] = np.ascontiguousarray(w["p1"], dtype=np.uint8)
        else:
            tensors[f"{name}.p1"] = pack_trits_2bit(w["t1"])
        tensors[f"{name}.s1"] = np.ascontiguousarray(w["s1"], dtype="<f2")
        if "p2" in w or "t2" in w:
            tensors[f"{name}.p2"] = (
                np.ascontiguousarray(w["p2"], dtype=np.uint8)
                if "p2" in w
                else pack_trits_2bit(w["t2"])
            )
            tensors[f"{name}.s2"] = np.ascontiguousarray(w["s2"], dtype="<f2")
        if "planes" in w and w["planes"] is not None:
            tensors[f"{name}.planes"] = np.ascontiguousarray(w["planes"], dtype=np.uint8)
    if extra_tensors:
        for k, v in extra_tensors.items():
            tensors[k] = np.ascontiguousarray(v)
    metadata = {PLANE_FILE_METADATA_KEY: json.dumps(header.to_dict(), separators=(",", ":"))}
    write_safetensors(path, tensors, metadata=metadata)

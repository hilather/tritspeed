"""Part C packer-only extensions: pruned experts, replacement routers, peel/correction tensors (spec §5, MIT)."""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import re
from typing import Any, Callable, Sequence

import numpy as np

from .formats import (
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_I16,
    GGML_TYPE_I32,
    QK,
    apply_hadamard_last_axis,
    bf16_to_f32,
    f32_to_bf16_u8,
)
from .gguf_io import GGUFValueType, GgufInput, GgufKV, OutputTensorSpec, tensor_nbytes, type_name
from .planes import PlaneFile
from .report import TensorReportEntry

GGML_TYPE_Q1_0 = 41
GGML_TYPE_Q8_0 = 8

# Architectures whose llama.cpp runtime unconditionally normalizes top-k weights (norm_w=true)
# even when <arch>.expert_weights_norm is omitted from the GGUF.
_ARCH_IMPLICIT_EXPERT_NORM: dict[str, bool] = {
    "qwen4exp": True,
    "qwen3moe": True,
    "qwen35moe": True,
}

ROUTER_TENSOR_RE = re.compile(r"^blk\.(\d+)\.(ffn_gate_inp\.weight|ffn_gate_inp\.bias|exp_probs_b\.bias)$")
PEEL_TENSOR_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps_lr_(a|b)$")
CORR_AB_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate_up|gate|up|down)_exps\.corr_(a|b)$")
CORR_MAP_RE = re.compile(r"^blk\.(\d+)\.ffn_exp_corr_map$")


# ---------------------------------------------------------------------------
# Stock Q1_0 binary factor encoder / decoder (18 B / 128 weights, bit 1=+d, 0=-d)
# ---------------------------------------------------------------------------

def is_binary_factor_f32(arr: np.ndarray, rtol: float = 1e-4) -> tuple[bool, np.ndarray | None, np.ndarray | None]:
    """Detect if each 128-weight group in `arr` takes values in {-d, +d} with an fp16 scale d."""
    if arr.shape[-1] % QK != 0:
        return False, None, None
    f = arr.astype(np.float32, copy=False)
    g = f.reshape(*arr.shape[:-1], arr.shape[-1] // QK, QK)
    scales = np.max(np.abs(g), axis=-1)
    scales_f16 = scales.astype("<f2")
    if not np.all(np.isfinite(scales_f16.astype(np.float32))):
        return False, None, None
    s_f32 = scales_f16.astype(np.float32)[..., None]
    signs = np.where(g >= 0.0, np.int8(1), np.int8(-1))
    recon = signs.astype(np.float32) * s_f32
    diff = np.abs(g - recon)
    denom = np.maximum(np.abs(s_f32), 1e-8)
    if float(np.max(diff / denom)) > rtol:
        return False, None, None
    return True, signs.reshape(arr.shape), scales_f16


def encode_q1_0(signs_i8: np.ndarray, scales_f16: np.ndarray) -> bytes:
    """Encode signs in {-1, +1} and fp16 scales (1 per 128) into stock ggml Q1_0 bytes."""
    s = np.ascontiguousarray(scales_f16, dtype="<f2").reshape(-1)
    bits = (signs_i8.reshape(-1, QK) > 0).astype(np.uint8)
    nb = bits.shape[0]
    b8 = bits.reshape(nb, 16, 8)
    qs = np.zeros((nb, 16), dtype=np.uint8)
    for bit_i in range(8):
        qs |= (b8[..., bit_i] << bit_i)
    out = np.empty((nb, 18), dtype=np.uint8)
    out[:, 0:2] = s.view(np.uint8).reshape(nb, 2)
    out[:, 2:18] = qs
    return out.tobytes()


def dequant_q1_0(raw: bytes, shape_c: tuple[int, ...]) -> np.ndarray:
    """Reference float32 dequantizer for stock ggml Q1_0 (matches dequantize_row_q1_0)."""
    nb = int(math.prod(shape_c)) // QK
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 18)
    d = np.ascontiguousarray(buf[:, 0:2]).view("<f2").astype(np.float32)  # [nb, 1]
    qs = buf[:, 2:18]  # [nb, 16]
    bits = np.empty((nb, 16, 8), dtype=np.uint8)
    for bit_i in range(8):
        bits[..., bit_i] = (qs >> bit_i) & 1
    signs = np.where(bits.reshape(nb, QK) != 0, 1.0, -1.0).astype(np.float32)
    return (signs * d).reshape(shape_c)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Engine-Pending Requirement Gate (PR #61 review item 1)
# ---------------------------------------------------------------------------

def check_engine_pending_requirements(
    pf: PlaneFile,
    allow_engine_pending: bool,
    *,
    supported_features: set[str] | None = None,
) -> list[str]:
    """Return required runtime feature tags (`peel-pr54`, `corr-c2`) and refuse unsupported ones by default."""
    supported = supported_features or set()
    needed: list[str] = []
    missing_msgs: list[str] = []
    if pf.peel_tensors:
        needed.append("peel-pr54")
        if "peel-pr54" not in supported:
            missing_msgs.append(
                "peel tensors (blk.N.ffn_{gate,up,down}_exps_lr_{a,b}) require PR #54 ('peel-pr54') engine runtime"
            )
    if pf.extra_corr_tensors:
        needed.append("corr-c2")
        if "corr-c2" not in supported:
            missing_msgs.append(
                "non-peel corr_* tensors (*.corr_a/*.corr_b/ffn_exp_corr_map) require Part C-2 ('corr-c2') engine runtime"
            )
    if missing_msgs and not allow_engine_pending:
        raise SystemExit(
            "REFUSE: output requires engine runtime features not present on this stack: "
            + "; ".join(missing_msgs)
            + ". Pass --allow-engine-pending to pack anyway (writes tritspeed.requires metadata)."
        )
    return needed


# ---------------------------------------------------------------------------
# §5.2 Pruned Experts (Uniform Packer-Only & Varying Per-Layer Engine Keep Lists)
# ---------------------------------------------------------------------------

@dataclass
class PrunePlan:
    arch: str
    n_expert_orig: int
    n_kept: int | None                     # uniform kept count across all layers, or None when varying
    varying: bool                          # True -> emit blk.N.ffn_exp_keep (Part C-2 engine path)
    keep_by_layer: dict[int, np.ndarray]   # layer_idx -> sorted int32 kept expert ids [E_kept(li)]
    renormalizes: bool
    reweighted: bool

    def to_report_dict(self) -> dict[str, Any]:
        min_kept = min(int(idx.size) for idx in self.keep_by_layer.values())
        return {
            "n_expert_orig": self.n_expert_orig,
            "n_kept": self.n_kept,
            "varying": self.varying,
            "kept_by_layer": {str(li): int(idx.size) for li, idx in sorted(self.keep_by_layer.items())},
            "n_pruned_layers": len(self.keep_by_layer),
            "renormalizes": self.renormalizes,
            "reweighted": self.reweighted,
            "topk_norm_k_max_safe": min_kept,
            "invalidates_tsusage1": True,
        }


def _arch_renormalizes_topk(body: GgufInput, arch: str) -> bool:
    """Read `<arch>.expert_weights_norm` from the GGUF first; fall back only to verified arch constants."""
    val = body.kv_value(f"{arch}.expert_weights_norm")
    if val is not None:
        return bool(val)
    return bool(_ARCH_IMPLICIT_EXPERT_NORM.get(arch, False))


def analyze_pruning(
    body: GgufInput,
    pf: PlaneFile,
    allow_reweight: bool,
    usage_profile_path: str | None = None,
) -> PrunePlan | None:
    """Validate §5.2 `blk.N.keep` masks and return a PrunePlan if uniform-count pruning is requested."""
    if not pf.keep_masks:
        return None

    # Pruning renumbers expert IDs, invalidating TSUSAGE1 usage/hot-set profiles keyed by original IDs
    if usage_profile_path:
        raise SystemExit(
            f"REFUSE: pruning renumbers expert IDs, invalidating TSUSAGE1 usage/hot-set profile "
            f"{usage_profile_path!r} keyed by original expert IDs; regenerate usage profile against the pruned GGUF"
        )
    usage_kvs = [kv.key for kv in body.kvs if kv.key.startswith(("tritspeed.usage", "tritspeed.hot_set"))]
    if usage_kvs:
        raise SystemExit(
            f"REFUSE: pruning renumbers expert IDs, invalidating body TSUSAGE1/hot-set metadata {usage_kvs}"
        )

    arch = str(body.kv_value("general.architecture") or "")
    n_expert_kv = body.kv_value(f"{arch}.expert_count")
    n_used_kv = body.kv_value(f"{arch}.expert_used_count")
    block_count_kv = body.kv_value(f"{arch}.block_count")
    if n_expert_kv is None:
        raise SystemExit(f"REFUSE: body GGUF missing {arch}.expert_count for expert pruning")
    n_expert_orig = int(n_expert_kv)
    n_used = int(n_used_kv) if n_used_kv is not None else 1
    n_main_layers = int(block_count_kv) if block_count_kv is not None else None

    # Discover all MoE layers in body (those with ffn_gate_inp.weight) and check for nextn/MTP layers
    moe_layers: list[int] = []
    nextn_moe_layers: list[int] = []
    for t in body.tensors:
        m = ROUTER_TENSOR_RE.match(t.name)
        if m and m.group(2) == "ffn_gate_inp.weight":
            li = int(m.group(1))
            moe_layers.append(li)
            is_nextn = (n_main_layers is not None and li >= n_main_layers) or any(
                nm.startswith(f"blk.{li}.nextn.") for nm in body.tensor_map
            )
            if is_nextn:
                nextn_moe_layers.append(li)
    moe_layers = sorted(set(moe_layers))
    nextn_moe_layers = sorted(set(nextn_moe_layers))
    if not moe_layers:
        raise SystemExit("REFUSE: plane file provides blk.N.keep masks, but body GGUF has no MoE router tensors")
    if nextn_moe_layers:
        raise SystemExit(
            f"REFUSE: body GGUF contains nextn/MTP MoE layer(s) {nextn_moe_layers}; pruning renumbers experts "
            f"and nextn/MTP pruning is not supported yet (drop nextn layers or wait for nextn pruning test coverage)"
        )

    extra_keep = sorted(set(pf.keep_masks.keys()) - set(moe_layers))
    if extra_keep:
        raise SystemExit(f"REFUSE: plane file has keep masks for non-MoE layers: {extra_keep}")

    keep_by_layer: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    for li in moe_layers:
        if li in pf.keep_masks:
            mask = pf.load_keep_mask(li)
            if mask.shape != (n_expert_orig,):
                raise SystemExit(
                    f"REFUSE: blk.{li}.keep has shape {mask.shape}, expected ({n_expert_orig},)"
                )
            keep_idx = np.flatnonzero(mask == 1).astype(np.int32)
        else:
            keep_idx = np.arange(n_expert_orig, dtype=np.int32)
        n_k = int(keep_idx.size)
        if n_k == 0:
            raise SystemExit(f"REFUSE: blk.{li}.keep drops all {n_expert_orig} experts")
        if n_k < n_used:
            raise SystemExit(
                f"REFUSE: blk.{li}.keep keeps only {n_k} experts, fewer than {arch}.expert_used_count={n_used}"
            )
        keep_by_layer[li] = keep_idx
        counts[li] = n_k

    unique_counts = sorted(set(counts.values()))
    varying = len(unique_counts) != 1
    n_kept = None if varying else unique_counts[0]

    # PR #55 TRITSPEED_TOPK_NORM_K matches masking only when K <= min kept experts across layers
    min_kept = min(counts.values())
    env_topk_norm = os.environ.get("TRITSPEED_TOPK_NORM_K")
    if env_topk_norm is not None and env_topk_norm.strip():
        try:
            k_override = int(env_topk_norm.strip())
        except ValueError as exc:
            raise SystemExit(f"REFUSE: invalid TRITSPEED_TOPK_NORM_K={env_topk_norm!r}") from exc
        if k_override > min_kept:
            raise SystemExit(
                f"REFUSE: TRITSPEED_TOPK_NORM_K={k_override} exceeds kept expert count {min_kept} "
                f"(PR #55 top-k norm matches masking only when K <= kept experts)"
            )

    renormalizes = _arch_renormalizes_topk(body, arch)
    if not renormalizes and not allow_reweight:
        raise SystemExit(
            f"REFUSE: pruning experts on non-renormalizing arch {arch!r} "
            f"({arch}.expert_weights_norm=false) changes router weights; "
            f"pass --allow-reweight to permit"
        )

    return PrunePlan(
        arch=arch,
        n_expert_orig=n_expert_orig,
        n_kept=n_kept,
        varying=varying,
        keep_by_layer=keep_by_layer,
        renormalizes=renormalizes,
        reweighted=not renormalizes,
    )


def _dequant_q8_0(raw: bytes, shape_c: tuple[int, ...]) -> np.ndarray:
    """Reference float32 dequantizer for stock ggml Q8_0 (34 B / 32 weights: fp16 d + 32 int8)."""
    nb = int(math.prod(shape_c)) // 32
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 34)
    d = np.ascontiguousarray(buf[:, 0:2]).view("<f2").astype(np.float32)  # [nb, 1]
    qs = buf[:, 2:34].view(np.int8).astype(np.float32)                   # [nb, 32]
    return (d * qs).reshape(shape_c)


def slice_body_tensor_axis0(
    body: GgufInput, name: str, keep_idx: np.ndarray
) -> tuple[tuple[int, ...], int, bytes, np.ndarray]:
    """Slice a body tensor (F32/F16/BF16 or block-aligned Q8_0) along axis 0 by `keep_idx`."""
    t = body.tensor_map[name]
    raw = body.tensor_u8_view(name)
    new_shape = (int(keep_idx.size), *t.shape_c[1:])
    if t.ggml_type == GGML_TYPE_F32:
        arr = np.ascontiguousarray(raw.view("<f4").reshape(t.shape_c)[keep_idx], dtype="<f4")
        return new_shape, t.ggml_type, arr.tobytes(), arr
    if t.ggml_type == GGML_TYPE_F16:
        arr = np.ascontiguousarray(raw.view("<f2").reshape(t.shape_c)[keep_idx], dtype="<f2")
        return new_shape, t.ggml_type, arr.tobytes(), arr.astype(np.float32)
    if t.ggml_type == GGML_TYPE_BF16:
        arr_f32 = np.ascontiguousarray(bf16_to_f32(raw, t.shape_c)[keep_idx], dtype="<f4")
        raw_u8 = f32_to_bf16_u8(arr_f32)
        return new_shape, t.ggml_type, raw_u8.tobytes(), bf16_to_f32(raw_u8, new_shape)
    if t.ggml_type == GGML_TYPE_Q8_0:
        inner_elems = int(math.prod(t.shape_c[1:])) if len(t.shape_c) > 1 else 1
        if len(t.shape_c) < 2 or t.shape_c[-1] % 32 != 0 or inner_elems % 32 != 0:
            raise SystemExit(
                f"REFUSE: cannot slice Q8_0 tensor {name!r} of shape {t.shape_c} along axis 0 "
                f"(inner dim must be a multiple of Q8_0 block size 32)"
            )
        row_bytes = (inner_elems // 32) * 34
        rows_u8 = raw.reshape(t.shape_c[0], row_bytes)
        sliced_u8 = np.ascontiguousarray(rows_u8[keep_idx], dtype=np.uint8)
        sl_bytes = sliced_u8.tobytes()
        return new_shape, t.ggml_type, sl_bytes, _dequant_q8_0(sl_bytes, new_shape)
    raise SystemExit(
        f"REFUSE: cannot prune body tensor {name!r} of unsupported type {type_name(t.ggml_type)} "
        f"(ggml_type={t.ggml_type}) along expert axis 0; supported types are F32, F16, BF16, and block-aligned Q8_0"
    )


def build_expert_keep_kvs(prune_plan: PrunePlan) -> list[GgufKV]:
    """Build `tritspeed.expert_keep.<N>` I32 array KVs for traceability (§5.2).

    Stored as GGUF INT32 array metadata rather than an extra tensor so uniform-count
    pruned GGUFs remain 100% packer-only (stock llama_model_loader::done_getting_tensors
    rejects unknown tensors with 'wrong number of tensors').
    """
    out: list[GgufKV] = []
    for li, keep_idx in sorted(prune_plan.keep_by_layer.items()):
        out.append(
            GgufKV(
                f"tritspeed.expert_keep.{li}",
                [int(x) for x in keep_idx.tolist()],
                int(GGUFValueType.ARRAY),
                int(GGUFValueType.INT32),
            )
        )
    return out


def build_varying_keep_specs(
    prune_plan: PrunePlan,
    sha_fn: Callable[[np.ndarray], str],
) -> list[tuple[OutputTensorSpec, TensorReportEntry, str]]:
    """Build per-layer `blk.<N>.ffn_exp_keep` I32 tensors for varying-count pruning (§5.2, V2-45)."""
    out: list[tuple[OutputTensorSpec, TensorReportEntry, str]] = []
    for li, keep_idx in sorted(prune_plan.keep_by_layer.items()):
        if int(keep_idx.size) == prune_plan.n_expert_orig and np.array_equal(
            keep_idx, np.arange(prune_plan.n_expert_orig, dtype=np.int32)
        ):
            continue
        arr = np.ascontiguousarray(keep_idx, dtype="<i4")
        b = arr.tobytes()
        nm = f"blk.{li}.ffn_exp_keep"
        spec = OutputTensorSpec(
            name=nm, shape_c=(arr.size,), ggml_type=GGML_TYPE_I32, nbytes=len(b),
            data_fn=lambda bb=b: np.frombuffer(bb, dtype=np.uint8),
        )
        rep = TensorReportEntry(
            name=nm, shape=[int(arr.size)], type_in="planes(keep)", type_out="I32",
            status="added", n_elems=int(arr.size), bytes_out=len(b), bpw=32.0,
        )
        out.append((spec, rep, sha_fn(arr.astype(np.float32))))
    return out


# ---------------------------------------------------------------------------
# §5.4 Replacement Router
# ---------------------------------------------------------------------------

def resolve_replacement_tensor(
    pf: PlaneFile,
    gguf_name: str,
    expected_shape: tuple[int, ...],
    keep_idx: np.ndarray | None,
    orig_n_expert: int | None,
    sha_fn: Callable[[np.ndarray], str],
) -> tuple[int, bytes, str, np.ndarray]:
    """Load, validate, optionally prune-slice, and encode `{gguf_name}.replace` (F32 or F16)."""
    # Refuse routers trained on rotated input (§5.4)
    r_basis = str(pf.header.router_basis or pf.header.recipe.get("router_basis", "unrotated")).lower()
    if r_basis != "unrotated":
        raise SystemExit(
            f"REFUSE: replacement router {gguf_name!r} has router_basis={r_basis!r}; "
            f"routers read un-rotated input in both layouts"
        )
    dt, arr = pf.load_replacement_tensor(gguf_name)
    if keep_idx is not None and orig_n_expert is not None and arr.shape[0] == orig_n_expert and arr.shape[0] != expected_shape[0]:
        arr = np.ascontiguousarray(arr[keep_idx])
    if arr.shape != expected_shape:
        raise SystemExit(
            f"REFUSE: replacement tensor {gguf_name}.replace has shape {arr.shape}, expected {expected_shape}"
        )
    if dt == "F32":
        a = np.ascontiguousarray(arr, dtype="<f4")
        return GGML_TYPE_F32, a.tobytes(), sha_fn(a), a
    a16 = np.ascontiguousarray(arr, dtype="<f2")
    return GGML_TYPE_F16, a16.tobytes(), sha_fn(a16.astype(np.float32)), a16.astype(np.float32)


# ---------------------------------------------------------------------------
# §5.3 Per-Expert Corrections (PR #54 Peel Names First + Extra corr_* Support)
# ---------------------------------------------------------------------------

def build_peel_specs_and_kvs(
    body: GgufInput,
    pf: PlaneFile,
    prune_plan: PrunePlan | None,
    planes_by_layer: dict[int, np.ndarray],
    sha_fn: Callable[[np.ndarray], str],
    *,
    orig_planes_by_layer: dict[int, np.ndarray] | None = None,
) -> tuple[list[tuple[OutputTensorSpec, TensorReportEntry, Callable[[], str]]], list[GgufKV]]:
    """Build PR #54 (`blk.N.ffn_{gate,up,down}_exps_lr_{a,b}` F16) tensors and `tritspeed.peel.*` KVs."""
    if not pf.peel_tensors:
        return [], []

    arch = str(body.kv_value("general.architecture") or "")
    n_layer = int(body.kv_value(f"{arch}.block_count") or 0)
    n_expert_orig = int(body.kv_value(f"{arch}.expert_count") or 0)
    if n_layer <= 0:
        raise SystemExit(f"REFUSE: missing {arch}.block_count for PR #54 peel metadata")

    # Group peel tensors by layer
    by_layer: dict[int, dict[tuple[str, str], str]] = {}
    for key in sorted(pf.peel_tensors):
        m = PEEL_TENSOR_RE.match(key)
        if not m:
            raise SystemExit(f"REFUSE: unrecognized peel tensor name {key!r}")
        li, proj, ab = int(m.group(1)), m.group(2), m.group(3)
        by_layer.setdefault(li, {})[(proj, ab)] = key

    peel_meta = pf.header.peel or {}
    peel_rotated = bool(peel_meta.get("rotated", True))
    peel_1p_only_opt = peel_meta.get("1p_only", None)

    ranks = [0] * n_layer
    inferred_1p_only: bool | None = None
    specs_out: list[tuple[OutputTensorSpec, TensorReportEntry, Callable[[], str]]] = []

    for li, pmap in sorted(by_layer.items()):
        if li < 0 or li >= n_layer:
            raise SystemExit(f"REFUSE: peel tensor layer {li} out of range [0, {n_layer})")
        has_gu = any((p, ab) in pmap for p in ("gate", "up") for ab in ("a", "b"))
        has_dn = any(("down", ab) in pmap for ab in ("a", "b"))
        if has_gu and not all((p, ab) in pmap for p in ("gate", "up") for ab in ("a", "b")):
            raise SystemExit(f"REFUSE: layer {li} peel gate/up requires all 4 tensors (gate/up lr_a and lr_b)")
        if has_dn and not all(("down", ab) in pmap for ab in ("a", "b")):
            raise SystemExit(f"REFUSE: layer {li} peel down requires both down lr_a and lr_b")

        keep_idx = prune_plan.keep_by_layer.get(li) if prune_plan is not None else None
        n_expert_eff = int(keep_idx.size) if keep_idx is not None else n_expert_orig
        pl_l = planes_by_layer.get(li)
        pl_orig = orig_planes_by_layer.get(li) if orig_planes_by_layer is not None else None
        n_1p = int(np.sum(pl_l == 1)) if pl_l is not None else None
        n_1p_orig = int(np.sum(pl_orig == 1)) if pl_orig is not None else None

        layer_rank: int | None = None
        for (proj, ab), key in sorted(pmap.items()):
            dt, shp = pf.get_tensor_info(key)
            if dt not in ("F16", "F32") or len(shp) != 3:
                raise SystemExit(f"REFUSE: peel tensor {key!r} must be 3D F16/F32, got {dt}{shp}")
            e_lr = shp[0]
            r_cur = shp[1] if ab == "a" else shp[2]
            if layer_rank is None:
                layer_rank = r_cur
            elif r_cur != layer_rank:
                raise SystemExit(f"REFUSE: layer {li} peel rank mismatch on {key!r}: {r_cur} != {layer_rank}")

            # Check expert dimension: full-E (pre- or post-prune) or 1p-only packed (remapping pre-prune 1p local IDs!)
            slice_idx: np.ndarray | None = None
            if keep_idx is not None and e_lr == n_expert_orig and e_lr != n_expert_eff:
                slice_idx = keep_idx
                out_e = n_expert_eff
                is_1p = False
            elif e_lr == n_expert_eff and peel_1p_only_opt is not True:
                out_e = n_expert_eff
                is_1p = False
            elif (
                keep_idx is not None
                and pl_orig is not None
                and n_1p_orig is not None
                and n_1p is not None
                and e_lr == n_1p_orig
                and (e_lr != n_1p or peel_1p_only_opt is True)
            ):
                # Remap pre-prune 1p_only local IDs to the surviving kept 1p experts in compact order
                orig_1p = np.flatnonzero(pl_orig == 1)
                kept_set = set(int(x) for x in keep_idx.tolist())
                sub_idx = np.array([j for j, orig_e in enumerate(orig_1p.tolist()) if orig_e in kept_set], dtype=np.int32)
                if sub_idx.size != n_1p:
                    raise SystemExit(
                        f"REFUSE: cannot remap 1p_only peel tensor {key!r} across pruning "
                        f"(remapped {sub_idx.size} != post-prune 1p count {n_1p})"
                    )
                slice_idx = sub_idx
                out_e = n_1p
                is_1p = True
            elif n_1p is not None and e_lr == n_1p:
                out_e = n_1p
                is_1p = True
            else:
                raise SystemExit(
                    f"REFUSE: peel tensor {key!r} has E_lr={e_lr}, expected {n_expert_eff} "
                    f"(or 1p count {n_1p}, or pre-prune 1p count {n_1p_orig})"
                )
            if inferred_1p_only is None:
                inferred_1p_only = is_1p
            elif inferred_1p_only != is_1p:
                raise SystemExit(f"REFUSE: inconsistent peel 1p_only mode on {key!r}")

            out_shape = (out_e, shp[1], shp[2])
            out_nbytes = tensor_nbytes(GGML_TYPE_F16, out_shape)
            n_el = int(math.prod(out_shape))
            sha_box: list[str] = [""]

            def _make_peel_fn(k: str, sidx: np.ndarray | None, sbox: list[str]) -> Callable[[], np.ndarray]:
                def _load() -> np.ndarray:
                    arr = np.array(pf.get_raw_tensor(k), copy=True)
                    if not np.all(np.isfinite(arr.astype(np.float32))):
                        raise SystemExit(f"REFUSE: peel tensor {k!r} contains NaN or Inf")
                    if sidx is not None:
                        arr = arr[sidx]
                    a16 = np.ascontiguousarray(arr, dtype="<f2")
                    sbox[0] = sha_fn(a16.astype(np.float32))
                    return a16.view(np.uint8).ravel()
                return _load

            spec = OutputTensorSpec(
                name=key, shape_c=out_shape, ggml_type=GGML_TYPE_F16, nbytes=out_nbytes,
                data_fn=_make_peel_fn(key, slice_idx, sha_box),
            )
            rep = TensorReportEntry(
                name=key, shape=list(out_shape), type_in=f"planes({dt})", type_out="F16",
                status="added", n_elems=n_el, bytes_out=out_nbytes, bpw=16.0,
            )
            specs_out.append((spec, rep, lambda sb=sha_box: sb[0]))

        assert layer_rank is not None
        ranks[li] = int(layer_rank)

    final_1p_only = bool(peel_1p_only_opt) if peel_1p_only_opt is not None else bool(inferred_1p_only)
    peel_kvs = [
        GgufKV("tritspeed.peel.rank", ranks, int(GGUFValueType.ARRAY), int(GGUFValueType.INT32)),
        GgufKV("tritspeed.peel.rotated", peel_rotated, int(GGUFValueType.BOOL)),
        GgufKV("tritspeed.peel.1p_only", final_1p_only, int(GGUFValueType.BOOL)),
    ]
    return specs_out, peel_kvs


def build_extra_corr_specs_and_kvs(
    pf: PlaneFile,
    s_in: np.ndarray | None,
    s_mid: np.ndarray | None,
    sha_fn: Callable[[np.ndarray], str],
    *,
    prune_plan: PrunePlan | None = None,
    layout: str = "uniform",
) -> tuple[list[tuple[OutputTensorSpec, TensorReportEntry, Callable[[], str]]], list[GgufKV]]:
    """Build non-peel §5.3 correction tensors (`*.corr_a`, `*.corr_b`, `*.ffn_exp_corr_map`) with float64 basis fold.

    For `split_gear_fused` with Hadamard rotation, folds H into `corr_a` (exact, H orthogonal) and writes
    `tritspeed.corr_basis="rotated"` so the fused `swiglu_r256` kernel stays active (unless `corr.keep_unrotated=true`
    is explicitly requested for A/B benchmarking). For `uniform`, always folds to `tritspeed.corr_basis="unrotated"`
    because `prism.hadamard` is applied inside `build_lora_mm_id`.
    """
    if not pf.extra_corr_tensors:
        return [], []

    corr_meta = pf.header.corr or {}
    raw_basis = str(corr_meta.get("basis", "unrotated")).lower()
    if raw_basis not in ("unrotated", "rotated"):
        raise SystemExit(f"REFUSE: invalid corr.basis={raw_basis!r} (want 'unrotated' or 'rotated')")
    force_unrotated = bool(corr_meta.get("keep_unrotated", False))
    want_binary = bool(corr_meta.get("binary", False))
    raw_scale = corr_meta.get("scale", 1.0)
    rot = pf.header.rotation
    target_basis = (
        "rotated"
        if (layout == "split_gear_fused" and rot.mode == "hadamard" and not force_unrotated)
        else "unrotated"
    )

    # Validate / remap ffn_exp_corr_map when pruning renumbers experts
    remapped_slots: dict[tuple[int, int], np.ndarray] = {}  # (layer, row 0=gu/1=dn) -> old slot indices kept
    specs_out: list[tuple[OutputTensorSpec, TensorReportEntry, Callable[[], str]]] = []
    for key in sorted(pf.extra_corr_tensors):
        cm = CORR_MAP_RE.match(key)
        if not cm:
            continue
        li = int(cm.group(1))
        dt, shp = pf.get_tensor_info(key)
        if dt != "I16" or len(shp) != 2 or shp[0] != 2:
            raise SystemExit(f"REFUSE: {key!r} must be I16 [2, n_expert], got {dt}{shp}")
        arr_m = np.array(pf.get_raw_tensor(key), dtype="<i2", copy=True)
        if prune_plan is not None and li in prune_plan.keep_by_layer:
            kidx = prune_plan.keep_by_layer[li]
            if shp[1] == prune_plan.n_expert_orig and shp[1] != kidx.size:
                # Remap expert axis from E_orig -> E_kept and compact correction slot indices
                arr_sliced = arr_m[:, kidx].copy()
                for row in (0, 1):
                    used = sorted({int(x) for x in arr_sliced[row].tolist() if int(x) >= 0})
                    remap = {old_s: new_s for new_s, old_s in enumerate(used)}
                    for j in range(arr_sliced.shape[1]):
                        v = int(arr_sliced[row, j])
                        arr_sliced[row, j] = remap[v] if v >= 0 else -1
                    remapped_slots[(li, row)] = np.array(used, dtype=np.int32)
                arr_m = arr_sliced
                shp = tuple(arr_m.shape)
            elif shp[1] != kidx.size:
                raise SystemExit(
                    f"REFUSE: {key!r} has width {shp[1]}, expected pruned {kidx.size} or original {prune_plan.n_expert_orig}"
                )
        b = np.ascontiguousarray(arr_m, dtype="<i2").tobytes()
        sha_m = sha_fn(arr_m.astype(np.float32))
        spec = OutputTensorSpec(
            name=key, shape_c=shp, ggml_type=GGML_TYPE_I16, nbytes=len(b),
            data_fn=lambda bb=b: np.frombuffer(bb, dtype=np.uint8),
        )
        rep = TensorReportEntry(
            name=key, shape=list(shp), type_in="planes(I16)", type_out="I16",
            status="added", n_elems=int(arr_m.size), bytes_out=len(b), bpw=16.0,
        )
        specs_out.append((spec, rep, lambda s=sha_m: s))

    for key in sorted(pf.extra_corr_tensors):
        if CORR_MAP_RE.match(key):
            continue
        m = CORR_AB_RE.match(key)
        if not m:
            raise SystemExit(f"REFUSE: unrecognized extra correction tensor {key!r}")
        li, proj, ab = int(m.group(1)), m.group(2), m.group(3)
        dt, shp = pf.get_tensor_info(key)
        if dt not in ("F16", "F32") or len(shp) != 3:
            raise SystemExit(f"REFUSE: {key!r} must be 3D F16/F32, got {dt}{shp}")

        arr_f64 = np.array(pf.get_raw_tensor(key), copy=True).astype(np.float64)
        row_idx = 1 if proj == "down" else 0
        if (li, row_idx) in remapped_slots:
            keep_slots = remapped_slots[(li, row_idx)]
            if keep_slots.size == 0:
                continue
            arr_f64 = arr_f64[keep_slots]
            shp = tuple(arr_f64.shape)
        if not np.all(np.isfinite(arr_f64)):
            raise SystemExit(f"REFUSE: correction tensor {key!r} contains NaN or Inf")

        # Fold rotation into corr_a in float64 to match target_basis:
        #   - rotated -> unrotated (uniform):   A_unrot = H(A_rot) * s
        #   - unrotated -> rotated (split-gear): A_rot  = H(A_unrot * s)
        # Both are exact since H and diag(s) are symmetric orthogonal (H^2 = I, S^2 = I).
        if ab == "a" and raw_basis != target_basis and rot.mode == "hadamard":
            is_down = proj == "down"
            bsz = rot.block_mid if is_down else rot.block_in
            sv = s_mid if is_down else s_in
            w_in = arr_f64.shape[-1]
            if raw_basis == "rotated" and target_basis == "unrotated":
                arr_f64 = apply_hadamard_last_axis(arr_f64, bsz)
                if sv is not None:
                    arr_f64 = arr_f64 * np.tile(sv.astype(np.float64), w_in // bsz)
            elif raw_basis == "unrotated" and target_basis == "rotated":
                if sv is not None:
                    arr_f64 = arr_f64 * np.tile(sv.astype(np.float64), w_in // bsz)
                arr_f64 = apply_hadamard_last_axis(arr_f64, bsz)

        arr_f32 = arr_f64.astype(np.float32)
        use_q1 = False
        if want_binary and shp[-1] % QK == 0:
            ok_bin, signs_i8, scales_f16 = is_binary_factor_f32(arr_f32)
            if ok_bin and signs_i8 is not None and scales_f16 is not None:
                use_q1 = True
                raw_bytes = encode_q1_0(signs_i8, scales_f16)
                out_tid = GGML_TYPE_Q1_0
                out_sha = sha_fn(dequant_q1_0(raw_bytes, shp))

        if not use_q1:
            a16 = np.ascontiguousarray(arr_f32, dtype="<f2")
            raw_bytes = a16.tobytes()
            out_tid = GGML_TYPE_F16
            out_sha = sha_fn(a16.astype(np.float32))

        n_el = int(math.prod(shp))
        spec = OutputTensorSpec(
            name=key, shape_c=shp, ggml_type=out_tid, nbytes=len(raw_bytes),
            data_fn=lambda bb=raw_bytes: np.frombuffer(bb, dtype=np.uint8),
        )
        rep = TensorReportEntry(
            name=key, shape=list(shp), type_in=f"planes({dt})", type_out=type_name(out_tid),
            status="added", n_elems=n_el, bytes_out=len(raw_bytes),
            bpw=8.0 * len(raw_bytes) / n_el if n_el else 0.0,
        )
        specs_out.append((spec, rep, lambda s=out_sha: s))

    if isinstance(raw_scale, dict):
        import json as _json
        scale_kv = GgufKV(
            "tritspeed.corr_scale",
            _json.dumps({str(k): float(v) for k, v in raw_scale.items()}, separators=(",", ":")),
            int(GGUFValueType.STRING),
        )
    else:
        scale_kv = GgufKV("tritspeed.corr_scale", float(raw_scale), int(GGUFValueType.FLOAT32))
    corr_kvs = [
        scale_kv,
        GgufKV("tritspeed.corr_basis", target_basis, int(GGUFValueType.STRING)),
    ]
    return specs_out, corr_kvs

"""Section C: Gathered small experts, strict fp32 top-k routing, and zero-host-sync MoE.

Implements:
  - `fp32_router`: strict fp32 router (refuses bf16/fp16 weights & bias), sigmoid/softmax,
    bias-for-choice-only, top-k up to 128+, deterministic lower-index-first stable tie rule.
  - `group_tokens_by_expert`: zero-host-sync token grouping via stable argsort + bincount + cumsum.
  - `ExpertWeights`: runtime-parameterized multi-plane (1/2/3, scalar or per-expert [E] tensor)
    2-bit packed expert container supporting arbitrary E, D, I, group_size (128, 64, ...),
    signed R128 / plain H128 / none rotations (and graceful I < 128 down_rotation), and
    separate or fused gate_up layouts.
  - `SharedExpertWeights` & `shared_expert_forward`: dense or packed-plane shared expert with
    optional Qwen4-style per-token fp32 sigmoid gate.
  - `gathered_moe_forward`: single-rotation-per-layer, zero-host-sync gathered MoE forward
    with fused Triton CUDA kernel (register-level 1/2/3-plane unpack + fp32 accumulation),
    optional `torch._grouped_mm` prefill path, and vectorized zero-sync CPU fp32 path.

Exactness contract (TRITSPEED-KERNEL-SPECS.md §5):
  - Default `approx_mode=0` accumulates strictly in fp32 and matches Vector C within
    `max |Δ| <= 1e-4 * max(1, max |y|)`.
  - Approximate modes (`approx_mode=1`) are strictly opt-in behind an explicit flag.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (
    MAX_PLANES,
    R128_SIGNS_I8,
    Rotation,
    parse_rotation,
    rotate_h128,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# ---------------------------------------------------------------------------
# 2-bit Trit Packing / Unpacking Helpers (Spec §1.2(a))
# code = trit + 1 in {0, 1, 2}; 4 trits per uint8 byte in bits 0-1, 2-3, 4-5, 6-7
# ---------------------------------------------------------------------------
_LUT2B_FP32_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_lut2b_fp32(device: torch.device) -> torch.Tensor:
    lut = _LUT2B_FP32_CACHE.get(device)
    if lut is None:
        vals = torch.arange(256, dtype=torch.int32)
        t0 = ((vals >> 0) & 3) - 1
        t1 = ((vals >> 2) & 3) - 1
        t2 = ((vals >> 4) & 3) - 1
        t3 = ((vals >> 6) & 3) - 1
        lut = (
            torch.stack((t0, t1, t2, t3), dim=-1)
            .clamp(-1, 1)
            .to(device=device, dtype=torch.float32)
            .contiguous()
        )
        _LUT2B_FP32_CACHE[device] = lut
    return lut


def pack_trits_2bit(trits: torch.Tensor) -> torch.Tensor:
    """Pack integer trits in {-1, 0, +1} of shape [..., K] (K % 4 == 0) into uint8 [..., K // 4]."""
    if trits.shape[-1] % 4 != 0:
        raise ValueError(f"Last dim {trits.shape[-1]} must be divisible by 4 for 2-bit packing")
    u = (trits.to(torch.int16) + 1).clamp(0, 2).to(torch.uint8)
    u = u.reshape(*trits.shape[:-1], trits.shape[-1] // 4, 4)
    return (u[..., 0] | (u[..., 1] << 2) | (u[..., 2] << 4) | (u[..., 3] << 6)).contiguous()


def unpack_trits_2bit(packed: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Unpack 2-bit uint8 [..., K // 4] into {-1, 0, +1} tensor of shape [..., K]."""
    lut = _get_lut2b_fp32(packed.device)
    out = lut[packed.to(torch.int32)].reshape(*packed.shape[:-1], packed.shape[-1] * 4)
    return out if dtype == torch.float32 else out.to(dtype)


def _dequant_plane_2bit_fp32(
    packed: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Exact fp32 dequantization of one 2-bit plane [..., Out, In // 4] with [..., Out, In // group_size] scales."""
    trits = unpack_trits_2bit(packed, dtype=torch.float32)
    shape = trits.shape
    in_dim = shape[-1]
    n_groups = in_dim // group_size
    s = scales.to(device=trits.device, dtype=torch.float32)
    return (trits.view(*shape[:-1], n_groups, group_size) * s.unsqueeze(-1)).reshape(shape)


# ---------------------------------------------------------------------------
# Rotation Helpers (H128 signed/plain + optional H64 for I=64 sub-experts)
# ---------------------------------------------------------------------------
_SMALL_HAD_CACHE: dict[tuple[str, int, torch.device, bool], torch.Tensor] = {}


def _parse_down_rotation(
    down_rotation: Rotation | str | int | None,
    base_rotation: Rotation,
    expert_width: int,
) -> Rotation | str:
    """Resolve rotation mode for down_proj's input axis (dim = expert_width).

    When `down_rotation is None`:
      - If `base_rotation == Rotation.NONE`: returns `Rotation.NONE`.
      - If `expert_width % 128 == 0`: uses `base_rotation` (`SIGNED_R128` or `PLAIN_H128`).
      - Otherwise (e.g. W=8 neuron split with I=64 < 128): gracefully uses `Rotation.NONE`.

    Explicit small Hadamard modes `"plain_h64"` / `"h64"` and `"signed_r64"` / `"r64"` are
    also supported when `expert_width % 64 == 0`.
    """
    if down_rotation is None:
        if base_rotation == Rotation.NONE:
            return Rotation.NONE
        if expert_width % 128 == 0:
            return base_rotation
        return Rotation.NONE

    if isinstance(down_rotation, str):
        s = down_rotation.lower().strip()
        if s in ("plain_h64", "h64"):
            if expert_width % 64 != 0:
                raise ValueError(f"down_rotation={down_rotation!r} requires expert_width % 64 == 0, got {expert_width}")
            return "plain_h64"
        if s in ("signed_r64", "r64"):
            if expert_width % 64 != 0:
                raise ValueError(f"down_rotation={down_rotation!r} requires expert_width % 64 == 0, got {expert_width}")
            return "signed_r64"

    rot = parse_rotation(down_rotation)
    if rot != Rotation.NONE and expert_width % 128 != 0:
        raise ValueError(
            f"down_rotation={rot.name} requires expert_width divisible by 128, got {expert_width}. "
            f"Pass down_rotation=Rotation.NONE (or None) or 'plain_h64'/'signed_r64' for I=64."
        )
    return rot


def _get_h64_matrix(
    mode: str,
    device: torch.device,
    transpose: bool = False,
    signs: np.ndarray | torch.Tensor | None = None,
) -> torch.Tensor:
    if signs is None:
        key = (mode, 64, device, transpose)
        cached = _SMALL_HAD_CACHE.get(key)
        if cached is not None:
            return cached

    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):  # 2^6 = 64
        h = np.block([[h, h], [h, -h]])
    h = h / math.sqrt(64.0)

    if mode == "signed_r64":
        if signs is None:
            s = R128_SIGNS_I8[:64].astype(np.float64)
        elif isinstance(signs, torch.Tensor):
            s = signs.detach().cpu().numpy()[:64].astype(np.float64)
        else:
            s = np.asarray(signs, dtype=np.float64)[:64]
        r = s[:, None] * h
    else:
        r = h

    if transpose:
        r = r.T
    mat = torch.from_numpy(np.ascontiguousarray(r)).to(device=device, dtype=torch.float32).contiguous()
    if signs is None:
        _SMALL_HAD_CACHE[(mode, 64, device, transpose)] = mat
    return mat


def rotate_activation(
    x: torch.Tensor,
    rotation: Rotation | str | int,
    *,
    inverse: bool = False,
    signs: np.ndarray | torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply blockwise rotation along last dim in fp32 (supports R128, H128, H64, R64, NONE)."""
    xf = x if x.dtype == torch.float32 else x.to(torch.float32)
    if isinstance(rotation, str) and rotation in ("plain_h64", "signed_r64"):
        orig_shape = xf.shape
        mat = _get_h64_matrix(rotation, xf.device, transpose=inverse, signs=signs)
        return torch.matmul(xf.reshape(-1, 64), mat).reshape(orig_shape)
    rot = parse_rotation(rotation)
    if rot == Rotation.NONE:
        return xf
    return rotate_h128(xf, rot, inverse=inverse, signs=signs)


# ---------------------------------------------------------------------------
# (a) Strict FP32 Router
# ---------------------------------------------------------------------------
def fp32_router(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    top_k: int = 16,
    activation: str = "sigmoid",
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
    tie_rule: str = "stable",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strict fp32 MoE router with bias-for-selection-only and deterministic tie-breaking.

    Args:
        x: Input activations of shape `[N, D]` (or `[..., D]`). Cast to fp32 internally.
        router_weight: Strictly fp32 weight of shape `[E, D]`. Non-fp32 raises ValueError.
        bias: Optional strictly fp32 `e_score_correction_bias` of shape `[E]`. Used ONLY for
            top-k selection; output weights are gathered from the unbiased activation scores.
            Non-fp32 raises ValueError.
        top_k: Number of experts per token (`1 <= top_k <= E`, supports up to 128+).
        activation: `"sigmoid"` or `"softmax"`.
        norm_topk_prob: If True, normalize gathered top-k scores to sum to 1 (clamped >= 1e-20).
        routed_scaling_factor: Post-normalization scalar multiplier.
        tie_rule: `"stable"` (exact deterministic lower-index-first stable sort, zero host sync)
            or `"topk"` (`torch.topk`).

    Returns:
        `(topk_idx, topk_w)` with shapes `[..., top_k]`, dtypes `(int32, float32)`.
    """
    if not isinstance(router_weight, torch.Tensor) or router_weight.dtype != torch.float32:
        got = getattr(router_weight, "dtype", type(router_weight))
        raise ValueError(
            f"fp32_router requires float32 router_weight (spec §1.6 refuses bf16/fp16 routers), got {got}"
        )
    if router_weight.ndim != 2:
        raise ValueError(f"router_weight must be 2D [E, D], got shape {tuple(router_weight.shape)}")
    num_experts, hidden_dim = router_weight.shape

    if bias is not None:
        if not isinstance(bias, torch.Tensor) or bias.dtype != torch.float32:
            got = getattr(bias, "dtype", type(bias))
            raise ValueError(
                f"fp32_router requires float32 bias / e_score_correction_bias (spec §1.6), got {got}"
            )
        if bias.ndim != 1 or bias.shape[0] != num_experts:
            raise ValueError(f"bias must be 1D [{num_experts}], got shape {tuple(bias.shape)}")

    if x.shape[-1] != hidden_dim:
        raise ValueError(f"Input hidden dim {x.shape[-1]} != router_weight dim {hidden_dim}")
    if not (1 <= top_k <= num_experts):
        raise ValueError(f"top_k={top_k} must satisfy 1 <= top_k <= E={num_experts}")
    if activation not in ("sigmoid", "softmax"):
        raise ValueError(f"Unsupported router activation {activation!r}; expected 'sigmoid' or 'softmax'")
    if tie_rule not in ("stable", "topk"):
        raise ValueError(f"Unsupported tie_rule {tie_rule!r}; expected 'stable' or 'topk'")

    orig_prefix = x.shape[:-1]
    dev_type = x.device.type if x.device.type in ("cuda", "cpu", "mps") else "cpu"
    with torch.autocast(device_type=dev_type, enabled=False):
        xf = x.reshape(-1, hidden_dim).to(torch.float32)
        logits = torch.matmul(xf, router_weight.t())  # [N, E] fp32

        if activation == "sigmoid":
            scores = torch.sigmoid(logits)
        else:
            scores = torch.softmax(logits, dim=-1, dtype=torch.float32)

        choice = scores + bias.unsqueeze(0) if bias is not None else scores

        if tie_rule == "stable":
            # Stable descending argsort guarantees lower expert index wins exact ties,
            # with zero host syncs on both CPU and CUDA.
            topk_idx64 = torch.argsort(choice, dim=-1, descending=True, stable=True)[:, :top_k]
        else:
            topk_idx64 = torch.topk(choice, k=top_k, dim=-1, sorted=True).indices

        # Gather routing weights from UNBIASED scores!
        topk_w = scores.gather(1, topk_idx64)
        if norm_topk_prob:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        if routed_scaling_factor != 1.0:
            topk_w = topk_w * float(routed_scaling_factor)

        topk_idx = topk_idx64.to(torch.int32).reshape(*orig_prefix, top_k)
        topk_w = topk_w.to(torch.float32).reshape(*orig_prefix, top_k)
        return topk_idx, topk_w


# ---------------------------------------------------------------------------
# (b) Zero-Host-Sync Token Grouping by Expert
# ---------------------------------------------------------------------------
class GroupedTokens(NamedTuple):
    perm: torch.Tensor            # [N*k] int64: flat token-slot indices sorted by expert
    token_ids: torch.Tensor       # [N*k] int64: original token index (perm // k)
    slot_ids: torch.Tensor        # [N*k] int64: routing slot index (perm % k)
    expert_counts: torch.Tensor   # [E]   int32: number of routed slots per expert
    expert_offsets: torch.Tensor  # [E]   int32: cumulative end offsets (for _grouped_mm / Triton)


def group_tokens_by_expert(
    topk_idx: torch.Tensor,
    num_experts: int,
) -> GroupedTokens:
    """Group token-slot assignments by expert with ZERO host syncs.

    Uses stable `torch.argsort` + `torch.bincount` + `torch.cumsum` exclusively on device.
    Never calls `.nonzero()`, `.item()`, `.tolist()`, or `.cpu()`.
    """
    if topk_idx.ndim < 2:
        raise ValueError(f"topk_idx must have shape [..., top_k], got {tuple(topk_idx.shape)}")
    if num_experts <= 0:
        raise ValueError(f"num_experts must be positive, got {num_experts}")
    k = topk_idx.shape[-1]
    flat_idx = topk_idx.reshape(-1).to(torch.int64)
    perm = torch.argsort(flat_idx, stable=True)
    token_ids = torch.div(perm, k, rounding_mode="floor")
    slot_ids = torch.remainder(perm, k)
    # Avoid torch.bincount on CUDA: PyTorch's CUDA bincount performs a hidden
    # cudaStreamSynchronize to query max(input). scatter_add_ into a fixed-size
    # [num_experts] buffer is strictly zero-host-sync on CUDA!
    expert_counts = torch.zeros(num_experts, device=flat_idx.device, dtype=torch.int32)
    if flat_idx.numel() > 0:
        expert_counts.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.int32))
    expert_offsets = torch.cumsum(expert_counts, dim=0, dtype=torch.int32)
    return GroupedTokens(
        perm=perm,
        token_ids=token_ids,
        slot_ids=slot_ids,
        expert_counts=expert_counts,
        expert_offsets=expert_offsets,
    )


# ---------------------------------------------------------------------------
# (c) Runtime-Parameterized ExpertWeights Container
# ---------------------------------------------------------------------------
@dataclass
class ExpertWeights:
    """Runtime-parameterized packed 2-bit ternary MoE expert weights.

    Supports:
      - Arbitrary expert count `E` (including pruned per-layer counts like 13, 7, 160, 1280)
      - Arbitrary hidden dim `D` and expert width `I` (512, 256, 128, 64, or any multiple of 4)
      - Parameterized `group_size` (128, 64, ...) and optional `down_group_size`
      - 1, 2, or 3 planes per expert — either uniform scalar `int` or per-expert 1D tensor `[E]`
      - `Rotation.SIGNED_R128`, `Rotation.PLAIN_H128`, or `Rotation.NONE` plus explicit
        `down_rotation` (gracefully handles `I < 128`, e.g. `I=64` for W=8 split)
      - Separate (`gate_p/s`, `up_p/s`) OR fused (`gate_up_p/s`) gate+up storage
    """

    down_p: Sequence[torch.Tensor]
    down_s: Sequence[torch.Tensor]
    gate_p: Sequence[torch.Tensor] | None = None
    gate_s: Sequence[torch.Tensor] | None = None
    up_p: Sequence[torch.Tensor] | None = None
    up_s: Sequence[torch.Tensor] | None = None
    gate_up_p: Sequence[torch.Tensor] | None = None
    gate_up_s: Sequence[torch.Tensor] | None = None
    group_size: int = 128
    down_group_size: int | None = None
    planes_per_expert: int | torch.Tensor | Sequence[int] | None = None
    rotation: Rotation | str | int = Rotation.SIGNED_R128
    down_rotation: Rotation | str | int | None = None
    signs: np.ndarray | torch.Tensor | None = None

    def __post_init__(self) -> None:
        self.down_p = tuple(self.down_p)
        self.down_s = tuple(self.down_s)
        if not (1 <= len(self.down_p) <= MAX_PLANES):
            raise ValueError(f"Number of planes must be in 1..{MAX_PLANES}, got {len(self.down_p)}")
        if len(self.down_s) != len(self.down_p):
            raise ValueError(f"down_s length {len(self.down_s)} != down_p length {len(self.down_p)}")

        n_planes = len(self.down_p)
        e_dim, d_dim, i_bytes = self.down_p[0].shape
        i_dim = i_bytes * 4
        if d_dim % 4 != 0 or i_dim % 4 != 0:
            raise ValueError(f"D={d_dim} and I={i_dim} must be divisible by 4")

        self.E: int = int(e_dim)
        self.D: int = int(d_dim)
        self.I: int = int(i_dim)
        self.max_planes: int = n_planes
        self._device: torch.device = self.down_p[0].device

        # Resolve separate vs fused gate_up representation
        if self.gate_up_p is not None or self.gate_up_s is not None:
            if self.gate_up_p is None or self.gate_up_s is None:
                raise ValueError("Both gate_up_p and gate_up_s must be provided together")
            self.gate_up_p = tuple(self.gate_up_p)
            self.gate_up_s = tuple(self.gate_up_s)
            if len(self.gate_up_p) != n_planes or len(self.gate_up_s) != n_planes:
                raise ValueError("gate_up plane count must match down plane count")
            for p_idx in range(n_planes):
                if tuple(self.gate_up_p[p_idx].shape) != (self.E, 2 * self.I, self.D // 4):
                    raise ValueError(
                        f"gate_up_p[{p_idx}] shape {tuple(self.gate_up_p[p_idx].shape)} "
                        f"!= expected {(self.E, 2 * self.I, self.D // 4)}"
                    )
            if self.gate_p is None:
                self.gate_p = tuple(t[:, : self.I, :] for t in self.gate_up_p)
                self.up_p = tuple(t[:, self.I :, :] for t in self.gate_up_p)
                self.gate_s = tuple(t[:, : self.I, :] for t in self.gate_up_s)
                self.up_s = tuple(t[:, self.I :, :] for t in self.gate_up_s)
            self.has_fused_gate_up: bool = True
        else:
            if self.gate_p is None or self.gate_s is None or self.up_p is None or self.up_s is None:
                raise ValueError("Must provide either (gate_p, gate_s, up_p, up_s) or (gate_up_p, gate_up_s)")
            self.gate_p = tuple(self.gate_p)
            self.gate_s = tuple(self.gate_s)
            self.up_p = tuple(self.up_p)
            self.up_s = tuple(self.up_s)
            if not (len(self.gate_p) == len(self.gate_s) == len(self.up_p) == len(self.up_s) == n_planes):
                raise ValueError("All projections must provide the same number of plane tensors")
            self.has_fused_gate_up = False

        # Validate packed shapes & dtypes
        for p_idx in range(n_planes):
            for name, t, exp_shape in (
                ("gate_p", self.gate_p[p_idx], (self.E, self.I, self.D // 4)),
                ("up_p", self.up_p[p_idx], (self.E, self.I, self.D // 4)),
                ("down_p", self.down_p[p_idx], (self.E, self.D, self.I // 4)),
            ):
                if t.dtype != torch.uint8:
                    raise ValueError(f"{name}[{p_idx}] must be uint8, got {t.dtype}")
                if tuple(t.shape) != exp_shape:
                    raise ValueError(f"{name}[{p_idx}] shape {tuple(t.shape)} != expected {exp_shape}")

        # Validate group_size and down_group_size
        if self.group_size <= 0 or self.group_size % 4 != 0:
            raise ValueError(f"group_size must be a positive multiple of 4, got {self.group_size}")
        if self.D % self.group_size != 0:
            raise ValueError(f"Hidden dim D={self.D} must be divisible by group_size={self.group_size}")
        exp_gate_g = self.D // self.group_size

        down_g_actual = self.down_s[0].shape[2]
        if self.down_group_size is None:
            if self.I % self.group_size == 0 and down_g_actual == self.I // self.group_size:
                self.down_group_size = self.group_size
            elif down_g_actual > 0 and self.I % down_g_actual == 0 and (self.I // down_g_actual) % 4 == 0:
                self.down_group_size = self.I // down_g_actual
            else:
                raise ValueError(
                    f"Cannot resolve down_group_size for I={self.I}, group_size={self.group_size}, "
                    f"down_s groups={down_g_actual}"
                )
        if self.down_group_size <= 0 or self.down_group_size % 4 != 0 or self.I % self.down_group_size != 0:
            raise ValueError(f"Invalid down_group_size={self.down_group_size} for expert width I={self.I}")
        exp_down_g = self.I // self.down_group_size

        for p_idx in range(n_planes):
            if tuple(self.gate_s[p_idx].shape) != (self.E, self.I, exp_gate_g):
                raise ValueError(
                    f"gate_s[{p_idx}] shape {tuple(self.gate_s[p_idx].shape)} != {(self.E, self.I, exp_gate_g)}"
                )
            if tuple(self.up_s[p_idx].shape) != (self.E, self.I, exp_gate_g):
                raise ValueError(
                    f"up_s[{p_idx}] shape {tuple(self.up_s[p_idx].shape)} != {(self.E, self.I, exp_gate_g)}"
                )
            if tuple(self.down_s[p_idx].shape) != (self.E, self.D, exp_down_g):
                raise ValueError(
                    f"down_s[{p_idx}] shape {tuple(self.down_s[p_idx].shape)} != {(self.E, self.D, exp_down_g)}"
                )

        # Normalize rotation & down_rotation
        self.rotation = parse_rotation(self.rotation)
        if self.rotation != Rotation.NONE and self.D % 128 != 0:
            raise ValueError(f"Rotation {self.rotation.name} requires D % 128 == 0, got D={self.D}")
        self.effective_down_rotation: Rotation | str = _parse_down_rotation(
            self.down_rotation, self.rotation, self.I
        )

        # Normalize planes_per_expert (scalar int or per-expert 1D [E] int32 tensor)
        if self.planes_per_expert is None:
            self._planes_scalar: int | None = n_planes
            self._planes_tensor: torch.Tensor = torch.full(
                (self.E,), n_planes, device=self._device, dtype=torch.int32
            )
        elif isinstance(self.planes_per_expert, int):
            if not (1 <= self.planes_per_expert <= n_planes):
                raise ValueError(
                    f"planes_per_expert={self.planes_per_expert} out of range 1..{n_planes}"
                )
            self._planes_scalar = int(self.planes_per_expert)
            self._planes_tensor = torch.full(
                (self.E,), self._planes_scalar, device=self._device, dtype=torch.int32
            )
        elif isinstance(self.planes_per_expert, torch.Tensor):
            if self.planes_per_expert.ndim != 1 or self.planes_per_expert.shape[0] != self.E:
                raise ValueError(
                    f"planes_per_expert tensor must have shape [{self.E}], got {tuple(self.planes_per_expert.shape)}"
                )
            self._planes_scalar = None
            self._planes_tensor = self.planes_per_expert.to(device=self._device, dtype=torch.int32).contiguous()
        else:
            vals = [int(v) for v in self.planes_per_expert]
            if len(vals) != self.E:
                raise ValueError(f"planes_per_expert sequence length {len(vals)} != E={self.E}")
            if any(v < 1 or v > n_planes for v in vals):
                raise ValueError(f"All planes_per_expert entries must be in 1..{n_planes}, got {vals}")
            self._planes_scalar = None
            self._planes_tensor = torch.tensor(vals, device=self._device, dtype=torch.int32)

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def planes_tensor(self) -> torch.Tensor:
        """Device-resident `[E]` int32 tensor specifying active planes (1, 2, or 3) per expert."""
        return self._planes_tensor

    def to(self, device: torch.device | str) -> "ExpertWeights":
        """Return a new ExpertWeights moved to `device` while preserving uint8/fp16/int32 dtypes."""
        dev = torch.device(device)
        if self.has_fused_gate_up:
            assert self.gate_up_p is not None and self.gate_up_s is not None
            return ExpertWeights(
                gate_up_p=[t.to(dev) for t in self.gate_up_p],
                gate_up_s=[t.to(dev) for t in self.gate_up_s],
                down_p=[t.to(dev) for t in self.down_p],
                down_s=[t.to(dev) for t in self.down_s],
                group_size=self.group_size,
                down_group_size=self.down_group_size,
                planes_per_expert=(
                    self._planes_scalar
                    if self._planes_scalar is not None
                    else self._planes_tensor.to(dev)
                ),
                rotation=self.rotation,
                down_rotation=self.down_rotation,
                signs=self.signs,
            )
        assert self.gate_p is not None and self.gate_s is not None
        assert self.up_p is not None and self.up_s is not None
        return ExpertWeights(
            gate_p=[t.to(dev) for t in self.gate_p],
            gate_s=[t.to(dev) for t in self.gate_s],
            up_p=[t.to(dev) for t in self.up_p],
            up_s=[t.to(dev) for t in self.up_s],
            down_p=[t.to(dev) for t in self.down_p],
            down_s=[t.to(dev) for t in self.down_s],
            group_size=self.group_size,
            down_group_size=self.down_group_size,
            planes_per_expert=(
                self._planes_scalar
                if self._planes_scalar is not None
                else self._planes_tensor.to(dev)
            ),
            rotation=self.rotation,
            down_rotation=self.down_rotation,
            signs=self.signs,
        )


# ---------------------------------------------------------------------------
# (d) Shared Expert (Dense or Packed-Plane + Optional Qwen4 Sigmoid Gate)
# ---------------------------------------------------------------------------
@dataclass
class SharedExpertWeights:
    """Shared expert container supporting either dense weights or packed 1/2/3-plane ternary weights."""

    # Dense weights (optional)
    gate_weight: torch.Tensor | None = None       # [I_s, D]
    up_weight: torch.Tensor | None = None         # [I_s, D]
    down_weight: torch.Tensor | None = None       # [D, I_s]
    gate_up_weight: torch.Tensor | None = None    # [2*I_s, D]
    gate_bias: torch.Tensor | None = None
    up_bias: torch.Tensor | None = None
    down_bias: torch.Tensor | None = None

    # Packed-plane weights (optional): lists of 1..3 tensors [Out, In//4] u8 and [Out, In//G] fp16
    gate_p: Sequence[torch.Tensor] | None = None
    gate_s: Sequence[torch.Tensor] | None = None
    up_p: Sequence[torch.Tensor] | None = None
    up_s: Sequence[torch.Tensor] | None = None
    down_p: Sequence[torch.Tensor] | None = None
    down_s: Sequence[torch.Tensor] | None = None
    group_size: int = 128
    down_group_size: int | None = None
    rotation: Rotation | str | int = Rotation.NONE
    down_rotation: Rotation | str | int | None = None
    signs: np.ndarray | torch.Tensor | None = None

    @property
    def is_packed(self) -> bool:
        return self.down_p is not None


def _dequant_single_matrix_fp32(
    packed_list: Sequence[torch.Tensor],
    scale_list: Sequence[torch.Tensor],
    group_size: int,
) -> torch.Tensor:
    """Dequantize 1..3 packed planes of shape [Out, In//4] (or [1, Out, In//4]) into [Out, In] fp32."""
    p0 = packed_list[0].squeeze(0) if packed_list[0].ndim == 3 else packed_list[0]
    s0 = scale_list[0].squeeze(0) if scale_list[0].ndim == 3 else scale_list[0]
    w = _dequant_plane_2bit_fp32(p0, s0, group_size)
    for p_idx in range(1, len(packed_list)):
        pp = packed_list[p_idx].squeeze(0) if packed_list[p_idx].ndim == 3 else packed_list[p_idx]
        ss = scale_list[p_idx].squeeze(0) if scale_list[p_idx].ndim == 3 else scale_list[p_idx]
        w = w + _dequant_plane_2bit_fp32(pp, ss, group_size)
    return w


def shared_expert_forward(
    x: torch.Tensor,
    shared_weights: SharedExpertWeights | ExpertWeights | nn.Module | dict[str, Any],
    *,
    sigmoid_gate_weight: torch.Tensor | nn.Module | None = None,
    x_rot: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute shared SwiGLU expert output in fp32 with optional Qwen4 per-token sigmoid gate.

    Supports:
      - `SharedExpertWeights` (dense or 1/2/3-plane packed ternary)
      - 1-expert `ExpertWeights`
      - `nn.Module` (with `gate_proj`/`up_proj`/`down_proj` or generic callable)
      - `dict` with dense (`gate_weight`/`up_weight`/`down_weight`) or packed (`gate_p`, `gate_s`, ...) keys

    If `sigmoid_gate_weight` is provided (e.g. Qwen4 `ffn_gate_inp_shexp` of shape `[D]` fp32,
    or `[1, D]` fp32, or `nn.Linear(D, 1)`), multiplies output by:
        `torch.sigmoid(x.float() @ sigmoid_gate_weight.float()).unsqueeze(-1)`
    """
    orig_shape = x.shape
    hidden_dim = orig_shape[-1]
    dev_type = x.device.type if x.device.type in ("cuda", "cpu", "mps") else "cpu"

    with torch.autocast(device_type=dev_type, enabled=False):
        xf = x.reshape(-1, hidden_dim).to(torch.float32)

        if isinstance(shared_weights, ExpertWeights):
            if shared_weights.E != 1:
                raise ValueError(f"Shared ExpertWeights must have E=1, got E={shared_weights.E}")
            n_active = shared_weights._planes_scalar if shared_weights._planes_scalar is not None else shared_weights.max_planes
            assert shared_weights.gate_p is not None and shared_weights.gate_s is not None
            assert shared_weights.up_p is not None and shared_weights.up_s is not None
            xin = (
                x_rot.reshape(-1, hidden_dim).to(torch.float32)
                if x_rot is not None
                else rotate_activation(xf, shared_weights.rotation, signs=shared_weights.signs)
            )
            wg = _dequant_single_matrix_fp32(shared_weights.gate_p[:n_active], shared_weights.gate_s[:n_active], shared_weights.group_size)
            wu = _dequant_single_matrix_fp32(shared_weights.up_p[:n_active], shared_weights.up_s[:n_active], shared_weights.group_size)
            assert shared_weights.down_group_size is not None
            wd = _dequant_single_matrix_fp32(shared_weights.down_p[:n_active], shared_weights.down_s[:n_active], shared_weights.down_group_size)
            mid = F.silu(F.linear(xin, wg)) * F.linear(xin, wu)
            mid_rot = rotate_activation(mid, shared_weights.effective_down_rotation, signs=shared_weights.signs)
            out = F.linear(mid_rot, wd)

        elif isinstance(shared_weights, SharedExpertWeights):
            if shared_weights.is_packed:
                assert (
                    shared_weights.gate_p is not None
                    and shared_weights.gate_s is not None
                    and shared_weights.up_p is not None
                    and shared_weights.up_s is not None
                    and shared_weights.down_p is not None
                    and shared_weights.down_s is not None
                )
                rot = parse_rotation(shared_weights.rotation)
                xin = (
                    x_rot.reshape(-1, hidden_dim).to(torch.float32)
                    if x_rot is not None
                    else rotate_activation(xf, rot, signs=shared_weights.signs)
                )
                wg = _dequant_single_matrix_fp32(shared_weights.gate_p, shared_weights.gate_s, shared_weights.group_size)
                wu = _dequant_single_matrix_fp32(shared_weights.up_p, shared_weights.up_s, shared_weights.group_size)
                inter_dim = wg.shape[0]
                d_gs = shared_weights.down_group_size
                if d_gs is None:
                    d_g_cnt = shared_weights.down_s[0].shape[-1]
                    d_gs = inter_dim // d_g_cnt
                wd = _dequant_single_matrix_fp32(shared_weights.down_p, shared_weights.down_s, d_gs)
                mid = F.silu(F.linear(xin, wg)) * F.linear(xin, wu)
                d_rot = _parse_down_rotation(shared_weights.down_rotation, rot, inter_dim)
                mid_rot = rotate_activation(mid, d_rot, signs=shared_weights.signs)
                out = F.linear(mid_rot, wd)
            else:
                if shared_weights.gate_up_weight is not None:
                    gu = F.linear(xf, shared_weights.gate_up_weight.to(torch.float32))
                    g, u = gu.chunk(2, dim=-1)
                else:
                    assert shared_weights.gate_weight is not None and shared_weights.up_weight is not None
                    gb = shared_weights.gate_bias.to(torch.float32) if shared_weights.gate_bias is not None else None
                    ub = shared_weights.up_bias.to(torch.float32) if shared_weights.up_bias is not None else None
                    g = F.linear(xf, shared_weights.gate_weight.to(torch.float32), gb)
                    u = F.linear(xf, shared_weights.up_weight.to(torch.float32), ub)
                assert shared_weights.down_weight is not None
                db = shared_weights.down_bias.to(torch.float32) if shared_weights.down_bias is not None else None
                out = F.linear(F.silu(g) * u, shared_weights.down_weight.to(torch.float32), db)

        elif isinstance(shared_weights, nn.Module):
            if (
                hasattr(shared_weights, "gate_proj")
                and hasattr(shared_weights, "up_proj")
                and hasattr(shared_weights, "down_proj")
            ):
                gp = shared_weights.gate_proj
                up = shared_weights.up_proj
                dp = shared_weights.down_proj
                g = F.linear(xf, gp.weight.to(torch.float32), gp.bias.to(torch.float32) if gp.bias is not None else None)
                u = F.linear(xf, up.weight.to(torch.float32), up.bias.to(torch.float32) if up.bias is not None else None)
                out = F.linear(F.silu(g) * u, dp.weight.to(torch.float32), dp.bias.to(torch.float32) if dp.bias is not None else None)
            else:
                out = shared_weights(xf).to(torch.float32)

        elif isinstance(shared_weights, dict):
            if "down_p" in shared_weights:
                sw = SharedExpertWeights(
                    gate_p=shared_weights["gate_p"],
                    gate_s=shared_weights["gate_s"],
                    up_p=shared_weights["up_p"],
                    up_s=shared_weights["up_s"],
                    down_p=shared_weights["down_p"],
                    down_s=shared_weights["down_s"],
                    group_size=int(shared_weights.get("group_size", 128)),
                    down_group_size=shared_weights.get("down_group_size", None),
                    rotation=shared_weights.get("rotation", Rotation.NONE),
                    down_rotation=shared_weights.get("down_rotation", None),
                    signs=shared_weights.get("signs", None),
                )
            else:
                sw = SharedExpertWeights(
                    gate_weight=shared_weights.get("gate_weight", shared_weights.get("gate")),
                    up_weight=shared_weights.get("up_weight", shared_weights.get("up")),
                    down_weight=shared_weights.get("down_weight", shared_weights.get("down")),
                    gate_up_weight=shared_weights.get("gate_up_weight"),
                    gate_bias=shared_weights.get("gate_bias"),
                    up_bias=shared_weights.get("up_bias"),
                    down_bias=shared_weights.get("down_bias"),
                )
            return shared_expert_forward(
                x, sw, sigmoid_gate_weight=sigmoid_gate_weight, x_rot=x_rot
            )
        else:
            raise TypeError(f"Unsupported shared_weights type: {type(shared_weights)}")

        if sigmoid_gate_weight is not None:
            if isinstance(sigmoid_gate_weight, nn.Module):
                if hasattr(sigmoid_gate_weight, "weight"):
                    gb = (
                        sigmoid_gate_weight.bias.to(torch.float32)
                        if getattr(sigmoid_gate_weight, "bias", None) is not None
                        else None
                    )
                    gate_logits = F.linear(xf, sigmoid_gate_weight.weight.to(torch.float32), gb)
                    gate_scale = torch.sigmoid(gate_logits)
                else:
                    gate_scale = torch.sigmoid(sigmoid_gate_weight(xf).to(torch.float32))
            elif isinstance(sigmoid_gate_weight, torch.Tensor):
                gw = sigmoid_gate_weight.to(device=xf.device, dtype=torch.float32)
                if gw.ndim == 1:
                    gate_scale = torch.sigmoid(torch.matmul(xf, gw)).unsqueeze(-1)
                elif gw.ndim == 2 and gw.shape[0] == 1:
                    gate_scale = torch.sigmoid(torch.matmul(xf, gw.t()))
                elif gw.ndim == 2 and gw.shape[1] == 1:
                    gate_scale = torch.sigmoid(torch.matmul(xf, gw))
                else:
                    raise ValueError(
                        f"sigmoid_gate_weight must have shape [D], [1, D], or [D, 1], got {tuple(gw.shape)}"
                    )
            else:
                raise TypeError(f"Unsupported sigmoid_gate_weight type: {type(sigmoid_gate_weight)}")
            out = out * gate_scale

        return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# (e) CUDA Fused Triton Gathered Packed-Plane MoE Kernels (Zero Host Sync!)
# ---------------------------------------------------------------------------
if _HAS_TRITON:

    @triton.jit
    def _k_gathered_ternary_mm(
        x_ptr,
        expert_ids_ptr,
        planes_ptr,
        p1_ptr,
        s1_ptr,
        p2_ptr,
        s2_ptr,
        p3_ptr,
        s3_ptr,
        out_ptr,
        M,
        Out,
        K_BYTES,
        stride_xm,
        stride_xk,
        stride_pe,
        stride_pn,
        stride_pk,
        stride_se,
        stride_sn,
        stride_sk,
        stride_om,
        stride_on,
        GROUP_SIZE: tl.constexpr,
        HAS_P2: tl.constexpr,
        HAS_P3: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K_BYTES: tl.constexpr,
        SINGLE_GROUP_PER_TILE: tl.constexpr,
    ):
        """Fused gathered 1/2/3-plane 2-bit ternary matmul with fp32 accumulation.

        Grid: (M, cdiv(Out, BLOCK_N))
        Reads `expert_ids[pid_m]` and `planes[e]` directly on GPU (ZERO host syncs),
        unpacks 2-bit trits on the fly in registers, multiplies by fp16 scales in fp32,
        and skips unused plane loads for 1-plane / 2-plane experts.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        e = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
        n_planes = tl.load(planes_ptr + e)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < Out
        n_offs_i64 = n_offs.to(tl.int64)

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        kb_range = tl.arange(0, BLOCK_K_BYTES)
        x_row_base = pid_m.to(tl.int64) * stride_xm

        for kb_start in range(0, K_BYTES, BLOCK_K_BYTES):
            kb = kb_start + kb_range
            kb_mask = kb < K_BYTES
            k0 = (kb * 4).to(tl.int64)

            x0 = tl.load(x_ptr + x_row_base + (k0 + 0) * stride_xk, mask=kb_mask, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + x_row_base + (k0 + 1) * stride_xk, mask=kb_mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + x_row_base + (k0 + 2) * stride_xk, mask=kb_mask, other=0.0).to(tl.float32)
            x3 = tl.load(x_ptr + x_row_base + (k0 + 3) * stride_xk, mask=kb_mask, other=0.0).to(tl.float32)

            p_offs = (
                e * stride_pe
                + n_offs_i64[:, None] * stride_pn
                + kb.to(tl.int64)[None, :] * stride_pk
            )
            p_mask = n_mask[:, None] & kb_mask[None, :]

            if SINGLE_GROUP_PER_TILE:
                g_idx = (kb_start * 4) // GROUP_SIZE
                s_offs = e * stride_se + n_offs_i64 * stride_sn + g_idx * stride_sk
                s_mask = n_mask
            else:
                g_idx = (kb * 4) // GROUP_SIZE
                s_offs = (
                    e * stride_se
                    + n_offs_i64[:, None] * stride_sn
                    + g_idx.to(tl.int64)[None, :] * stride_sk
                )
                s_mask = p_mask

            # Plane 1 (always active; 0x55 = 4 zero-trits as safe masked pad)
            b1 = tl.load(p1_ptr + p_offs, mask=p_mask, other=85).to(tl.int32)
            t0 = ((b1 & 3) - 1).to(tl.float32)
            t1 = (((b1 >> 2) & 3) - 1).to(tl.float32)
            t2 = (((b1 >> 4) & 3) - 1).to(tl.float32)
            t3 = (((b1 >> 6) & 3) - 1).to(tl.float32)
            dot1 = t0 * x0[None, :] + t1 * x1[None, :] + t2 * x2[None, :] + t3 * x3[None, :]
            s1 = tl.load(s1_ptr + s_offs, mask=s_mask, other=0.0).to(tl.float32)
            if SINGLE_GROUP_PER_TILE:
                acc += s1 * tl.sum(dot1, axis=1)
            else:
                acc += tl.sum(dot1 * s1, axis=1)

            if HAS_P2:
                if n_planes >= 2:
                    b2 = tl.load(p2_ptr + p_offs, mask=p_mask, other=85).to(tl.int32)
                    t0 = ((b2 & 3) - 1).to(tl.float32)
                    t1 = (((b2 >> 2) & 3) - 1).to(tl.float32)
                    t2 = (((b2 >> 4) & 3) - 1).to(tl.float32)
                    t3 = (((b2 >> 6) & 3) - 1).to(tl.float32)
                    dot2 = t0 * x0[None, :] + t1 * x1[None, :] + t2 * x2[None, :] + t3 * x3[None, :]
                    s2 = tl.load(s2_ptr + s_offs, mask=s_mask, other=0.0).to(tl.float32)
                    if SINGLE_GROUP_PER_TILE:
                        acc += s2 * tl.sum(dot2, axis=1)
                    else:
                        acc += tl.sum(dot2 * s2, axis=1)

            if HAS_P3:
                if n_planes >= 3:
                    b3 = tl.load(p3_ptr + p_offs, mask=p_mask, other=85).to(tl.int32)
                    t0 = ((b3 & 3) - 1).to(tl.float32)
                    t1 = (((b3 >> 2) & 3) - 1).to(tl.float32)
                    t2 = (((b3 >> 4) & 3) - 1).to(tl.float32)
                    t3 = (((b3 >> 6) & 3) - 1).to(tl.float32)
                    dot3 = t0 * x0[None, :] + t1 * x1[None, :] + t2 * x2[None, :] + t3 * x3[None, :]
                    s3 = tl.load(s3_ptr + s_offs, mask=s_mask, other=0.0).to(tl.float32)
                    if SINGLE_GROUP_PER_TILE:
                        acc += s3 * tl.sum(dot3, axis=1)
                    else:
                        acc += tl.sum(dot3 * s3, axis=1)

        out_offs = pid_m.to(tl.int64) * stride_om + n_offs_i64 * stride_on
        tl.store(out_ptr + out_offs, acc, mask=n_mask)

    @triton.jit
    def _k_dequant_multiplane_bf16(
        planes_ptr,
        p1_ptr,
        s1_ptr,
        p2_ptr,
        s2_ptr,
        p3_ptr,
        s3_ptr,
        out_ptr,
        E,
        Out,
        N_GROUPS,
        stride_pe,
        stride_pn,
        stride_pk,
        stride_se,
        stride_sn,
        stride_sk,
        stride_oe,
        stride_on,
        stride_ok,
        GROUP_BYTES: tl.constexpr,
        GROUP_BYTES_POW2: tl.constexpr,
        HAS_P2: tl.constexpr,
        HAS_P3: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        """Zero-sync multi-plane (1/2/3 per expert) dequantization directly to bf16 for _grouped_mm."""
        pid = tl.program_id(0)
        total_groups = E * Out * N_GROUPS
        g_flat = pid * BLOCK_G + tl.arange(0, BLOCK_G)
        g_mask = g_flat < total_groups

        g_in_row = g_flat % N_GROUPS
        row_flat = g_flat // N_GROUPS
        n_idx = row_flat % Out
        e_idx = row_flat // Out

        n_planes = tl.load(planes_ptr + e_idx, mask=g_mask, other=1)
        b_local = tl.arange(0, GROUP_BYTES_POW2)[None, :]
        b_mask = b_local < GROUP_BYTES
        gb_mask = g_mask[:, None] & b_mask
        kb_idx = g_in_row[:, None] * GROUP_BYTES + b_local

        p_offs = (
            e_idx.to(tl.int64)[:, None] * stride_pe
            + n_idx.to(tl.int64)[:, None] * stride_pn
            + kb_idx.to(tl.int64) * stride_pk
        )
        s_offs = (
            e_idx.to(tl.int64) * stride_se
            + n_idx.to(tl.int64) * stride_sn
            + g_in_row.to(tl.int64) * stride_sk
        )

        s1 = tl.load(s1_ptr + s_offs, mask=g_mask, other=0.0).to(tl.float32)[:, None]
        b1 = tl.load(p1_ptr + p_offs, mask=gb_mask, other=85).to(tl.int32)
        v0 = ((b1 & 3) - 1).to(tl.float32) * s1
        v1 = (((b1 >> 2) & 3) - 1).to(tl.float32) * s1
        v2 = (((b1 >> 4) & 3) - 1).to(tl.float32) * s1
        v3 = (((b1 >> 6) & 3) - 1).to(tl.float32) * s1

        if HAS_P2:
            m2 = (n_planes >= 2)[:, None] & gb_mask
            s2 = tl.load(s2_ptr + s_offs, mask=(n_planes >= 2) & g_mask, other=0.0).to(tl.float32)[:, None]
            b2 = tl.load(p2_ptr + p_offs, mask=m2, other=85).to(tl.int32)
            v0 += ((b2 & 3) - 1).to(tl.float32) * s2
            v1 += (((b2 >> 2) & 3) - 1).to(tl.float32) * s2
            v2 += (((b2 >> 4) & 3) - 1).to(tl.float32) * s2
            v3 += (((b2 >> 6) & 3) - 1).to(tl.float32) * s2

        if HAS_P3:
            m3 = (n_planes >= 3)[:, None] & gb_mask
            s3 = tl.load(s3_ptr + s_offs, mask=(n_planes >= 3) & g_mask, other=0.0).to(tl.float32)[:, None]
            b3 = tl.load(p3_ptr + p_offs, mask=m3, other=85).to(tl.int32)
            v0 += ((b3 & 3) - 1).to(tl.float32) * s3
            v1 += (((b3 >> 2) & 3) - 1).to(tl.float32) * s3
            v2 += (((b3 >> 4) & 3) - 1).to(tl.float32) * s3
            v3 += (((b3 >> 6) & 3) - 1).to(tl.float32) * s3

        k_base = kb_idx.to(tl.int64) * 4
        o_base = (
            e_idx.to(tl.int64)[:, None] * stride_oe
            + n_idx.to(tl.int64)[:, None] * stride_on
        )
        tl.store(out_ptr + o_base + (k_base + 0) * stride_ok, v0.to(tl.bfloat16), mask=gb_mask)
        tl.store(out_ptr + o_base + (k_base + 1) * stride_ok, v1.to(tl.bfloat16), mask=gb_mask)
        tl.store(out_ptr + o_base + (k_base + 2) * stride_ok, v2.to(tl.bfloat16), mask=gb_mask)
        tl.store(out_ptr + o_base + (k_base + 3) * stride_ok, v3.to(tl.bfloat16), mask=gb_mask)


def _align_plane_strides(
    packed_list: Sequence[torch.Tensor],
    scale_list: Sequence[torch.Tensor],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Ensure all plane tensors share identical strides (zero-copy when already matching)."""
    p0_s = packed_list[0].stride()
    s0_s = scale_list[0].stride()
    if all(p.stride() == p0_s for p in packed_list) and all(s.stride() == s0_s for s in scale_list):
        return list(packed_list), list(scale_list)
    return [p.contiguous() for p in packed_list], [s.contiguous() for s in scale_list]


def _triton_gathered_ternary_mm(
    x_sorted: torch.Tensor,
    expert_ids_i32: torch.Tensor,
    packed_list: Sequence[torch.Tensor],
    scale_list: Sequence[torch.Tensor],
    group_size: int,
    planes_tensor: torch.Tensor,
) -> torch.Tensor:
    """Launch fused Triton gathered packed-plane matmul on CUDA with ZERO host syncs."""
    if not _HAS_TRITON or not x_sorted.is_cuda:
        raise RuntimeError("_triton_gathered_ternary_mm requires CUDA + Triton")

    m_rows, _ = x_sorted.shape
    _, out_dim, k_bytes = packed_list[0].shape
    out = torch.empty((m_rows, out_dim), device=x_sorted.device, dtype=torch.float32)
    if m_rows == 0:
        return out

    p_list, s_list = _align_plane_strides(packed_list, scale_list)
    n_planes = len(p_list)
    p1, s1 = p_list[0], s_list[0]
    p2, s2 = (p_list[1], s_list[1]) if n_planes >= 2 else (p1, s1)
    p3, s3 = (p_list[2], s_list[2]) if n_planes >= 3 else (p1, s1)

    block_n = 64 if out_dim >= 64 else 32
    block_k_bytes = 16  # 64 weights per tile -> divides group_size 64 & 128 cleanly
    single_group = (group_size >= block_k_bytes * 4) and (group_size % (block_k_bytes * 4) == 0)

    grid = (m_rows, triton.cdiv(out_dim, block_n))
    _k_gathered_ternary_mm[grid](
        x_sorted,
        expert_ids_i32,
        planes_tensor,
        p1,
        s1,
        p2,
        s2,
        p3,
        s3,
        out,
        m_rows,
        out_dim,
        k_bytes,
        x_sorted.stride(0),
        x_sorted.stride(1),
        p1.stride(0),
        p1.stride(1),
        p1.stride(2),
        s1.stride(0),
        s1.stride(1),
        s1.stride(2),
        out.stride(0),
        out.stride(1),
        GROUP_SIZE=group_size,
        HAS_P2=(n_planes >= 2),
        HAS_P3=(n_planes >= 3),
        BLOCK_N=block_n,
        BLOCK_K_BYTES=block_k_bytes,
        SINGLE_GROUP_PER_TILE=single_group,
        num_warps=4,
    )
    return out


def _triton_dequant_multiplane_bf16(
    packed_list: Sequence[torch.Tensor],
    scale_list: Sequence[torch.Tensor],
    group_size: int,
    planes_tensor: torch.Tensor,
) -> torch.Tensor:
    """Dequantize all E experts (1/2/3 planes per expert) directly into [E, Out, In] bf16."""
    p_list, s_list = _align_plane_strides(packed_list, scale_list)
    e_dim, out_dim, k_bytes = p_list[0].shape
    in_dim = k_bytes * 4
    n_groups = in_dim // group_size
    group_bytes = group_size // 4
    n_planes = len(p_list)

    out = torch.empty((e_dim, out_dim, in_dim), device=p_list[0].device, dtype=torch.bfloat16)
    p1, s1 = p_list[0], s_list[0]
    p2, s2 = (p_list[1], s_list[1]) if n_planes >= 2 else (p1, s1)
    p3, s3 = (p_list[2], s_list[2]) if n_planes >= 3 else (p1, s1)

    total_groups = e_dim * out_dim * n_groups
    block_g = 8
    grid = (triton.cdiv(total_groups, block_g),)
    _k_dequant_multiplane_bf16[grid](
        planes_tensor,
        p1,
        s1,
        p2,
        s2,
        p3,
        s3,
        out,
        e_dim,
        out_dim,
        n_groups,
        p1.stride(0),
        p1.stride(1),
        p1.stride(2),
        s1.stride(0),
        s1.stride(1),
        s1.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        GROUP_BYTES=group_bytes,
        GROUP_BYTES_POW2=triton.next_power_of_2(group_bytes),
        HAS_P2=(n_planes >= 2),
        HAS_P3=(n_planes >= 3),
        BLOCK_G=block_g,
        num_warps=4,
    )
    return out


def _try_cuda_grouped_mm_forward(
    x_sorted: torch.Tensor,
    expert_offsets: torch.Tensor,
    experts: ExpertWeights,
) -> torch.Tensor | None:
    """Optional CUDA `torch._grouped_mm` prefill path (bf16, zero host syncs)."""
    grouped_mm_fn = getattr(torch, "_grouped_mm", None) or getattr(F, "grouped_mm", None)
    if grouped_mm_fn is None or not _HAS_TRITON or not x_sorted.is_cuda:
        return None
    try:
        x_bf16 = x_sorted.to(torch.bfloat16).contiguous()
        assert experts.down_group_size is not None
        if experts.has_fused_gate_up and experts.gate_up_p is not None and experts.gate_up_s is not None:
            w_gu = _triton_dequant_multiplane_bf16(
                experts.gate_up_p, experts.gate_up_s, experts.group_size, experts.planes_tensor
            )
            gu = grouped_mm_fn(x_bf16, w_gu.transpose(1, 2), offs=expert_offsets)
            g, u = gu.chunk(2, dim=-1)
        else:
            assert experts.gate_p is not None and experts.gate_s is not None
            assert experts.up_p is not None and experts.up_s is not None
            w_g = _triton_dequant_multiplane_bf16(
                experts.gate_p, experts.gate_s, experts.group_size, experts.planes_tensor
            )
            w_u = _triton_dequant_multiplane_bf16(
                experts.up_p, experts.up_s, experts.group_size, experts.planes_tensor
            )
            g = grouped_mm_fn(x_bf16, w_g.transpose(1, 2), offs=expert_offsets)
            u = grouped_mm_fn(x_bf16, w_u.transpose(1, 2), offs=expert_offsets)

        mid = F.silu(g.to(torch.float32)) * u.to(torch.float32)
        mid_rot = rotate_activation(mid, experts.effective_down_rotation, signs=experts.signs).to(torch.bfloat16)
        w_d = _triton_dequant_multiplane_bf16(
            experts.down_p, experts.down_s, experts.down_group_size, experts.planes_tensor
        )
        out = grouped_mm_fn(mid_rot, w_d.transpose(1, 2), offs=expert_offsets)
        return out.to(torch.float32)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Vectorized Zero-Host-Sync PyTorch / CPU Gathered Multi-Plane Projection
# ---------------------------------------------------------------------------
def _dequant_indexed_planes_fp32(
    packed_list: Sequence[torch.Tensor],
    scale_list: Sequence[torch.Tensor],
    e_indices: torch.Tensor,
    group_size: int,
    planes_scalar: int | None,
    planes_tensor: torch.Tensor,
) -> torch.Tensor:
    """Dequantize 1..3 planes for indexed experts `e_indices` ([B_e]) into `[B_e, Out, In]` fp32.

    Zero host syncs: per-expert plane counts are applied via pure tensor masks.
    """
    n_planes = planes_scalar if planes_scalar is not None else len(packed_list)
    w = _dequant_plane_2bit_fp32(
        packed_list[0].index_select(0, e_indices),
        scale_list[0].index_select(0, e_indices),
        group_size,
    )
    if n_planes == 1:
        return w

    p_cnt = None if planes_scalar is not None else planes_tensor.index_select(0, e_indices)
    for p_idx in range(1, n_planes):
        wp = _dequant_plane_2bit_fp32(
            packed_list[p_idx].index_select(0, e_indices),
            scale_list[p_idx].index_select(0, e_indices),
            group_size,
        )
        if p_cnt is not None:
            mask = (p_cnt >= (p_idx + 1)).to(torch.float32).view(-1, 1, 1)
            w = w + wp * mask
        else:
            w = w + wp
    return w


def _dequant_all_experts_fp32(
    packed_list: Sequence[torch.Tensor],
    scale_list: Sequence[torch.Tensor],
    group_size: int,
    planes_scalar: int | None,
    planes_tensor: torch.Tensor,
) -> torch.Tensor:
    """Dequantize all E experts into `[E, Out, In]` fp32 with zero host syncs."""
    n_planes = planes_scalar if planes_scalar is not None else len(packed_list)
    w = _dequant_plane_2bit_fp32(packed_list[0], scale_list[0], group_size)
    if n_planes == 1:
        return w
    for p_idx in range(1, n_planes):
        wp = _dequant_plane_2bit_fp32(packed_list[p_idx], scale_list[p_idx], group_size)
        if planes_scalar is None:
            mask = (planes_tensor >= (p_idx + 1)).to(torch.float32).view(-1, 1, 1)
            w = w + wp * mask
        else:
            w = w + wp
    return w


def _grouped_ternary_mm_pytorch(
    x_sorted: torch.Tensor,
    sorted_e64: torch.Tensor,
    packed_list: Sequence[torch.Tensor],
    scale_list: Sequence[torch.Tensor],
    group_size: int,
    planes_scalar: int | None,
    planes_tensor: torch.Tensor,
    *,
    max_chunk_floats: int = 16_000_000,
) -> torch.Tensor:
    """Vectorized, zero-host-sync gathered ternary matmul in fp32 (CPU & non-Triton fallback).

    Never calls `.nonzero()`, `.item()`, `.tolist()`, `.cpu()`, or `torch.unique`.
    Branches only on static tensor shapes (`M`, `E`, `Out`, `In`).
    """
    m_rows = x_sorted.shape[0]
    e_dim, out_dim, k_bytes = packed_list[0].shape
    in_dim = k_bytes * 4
    if m_rows == 0:
        return torch.empty((0, out_dim), device=x_sorted.device, dtype=torch.float32)

    elems_per_expert = out_dim * in_dim
    chunk_rows = max(1, min(m_rows, max_chunk_floats // max(1, elems_per_expert)))

    # When M > E and all E dequantized experts fit comfortably in memory, unpack E once
    # instead of unpacking M times — still zero host syncs!
    if m_rows > e_dim and (e_dim * elems_per_expert) <= max_chunk_floats * 2:
        w_all = _dequant_all_experts_fp32(
            packed_list, scale_list, group_size, planes_scalar, planes_tensor
        )
        if chunk_rows >= m_rows:
            w_sel = w_all.index_select(0, sorted_e64)
            return torch.bmm(x_sorted.unsqueeze(1), w_sel.transpose(1, 2)).squeeze(1)
        out = torch.empty((m_rows, out_dim), device=x_sorted.device, dtype=torch.float32)
        for start in range(0, m_rows, chunk_rows):
            end = min(m_rows, start + chunk_rows)
            w_sel = w_all.index_select(0, sorted_e64[start:end])
            out[start:end] = torch.bmm(
                x_sorted[start:end].unsqueeze(1), w_sel.transpose(1, 2)
            ).squeeze(1)
        return out

    # Otherwise only unpack the selected expert slices per chunk (ideal when E >> M, e.g. E=1280).
    out = torch.empty((m_rows, out_dim), device=x_sorted.device, dtype=torch.float32)
    for start in range(0, m_rows, chunk_rows):
        end = min(m_rows, start + chunk_rows)
        w_chunk = _dequant_indexed_planes_fp32(
            packed_list,
            scale_list,
            sorted_e64[start:end],
            group_size,
            planes_scalar,
            planes_tensor,
        )
        out[start:end] = torch.bmm(
            x_sorted[start:end].unsqueeze(1), w_chunk.transpose(1, 2)
        ).squeeze(1)
    return out


def _quantize_dequantize_int8_per_row(x: torch.Tensor) -> torch.Tensor:
    """Opt-in (`approx_mode=1`) symmetric per-token int8 activation quantization."""
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    q = torch.round(x / scale).clamp(-127.0, 127.0)
    return q * scale


# ---------------------------------------------------------------------------
# (e) Unified Gathered MoE Forward (Zero Host Sync!)
# ---------------------------------------------------------------------------
def gathered_moe_forward(
    x: torch.Tensor,
    experts: ExpertWeights,
    topk_idx: torch.Tensor,
    topk_w: torch.Tensor,
    *,
    shared_expert: SharedExpertWeights | ExpertWeights | nn.Module | dict[str, Any] | None = None,
    shared_gate_weight: torch.Tensor | nn.Module | None = None,
    approx_mode: int = 0,
    use_grouped_mm: bool = False,
) -> torch.Tensor:
    """Execute gathered multi-plane ternary MoE forward with ZERO per-expert host syncs.

    Steps:
      1. Rotate `x` ONCE per layer in fp32 (`x_rot = rotate_activation(x, experts.rotation)`).
      2. Group tokens by expert via `group_tokens_by_expert` (zero host syncs).
      3. Run gathered gate & up projections (fused Triton on CUDA; vectorized fp32 on CPU).
      4. Apply SwiGLU (`F.silu(gate) * up`) and rotate mid activation (`effective_down_rotation`).
      5. Run gathered down projection and weighted `index_add_` scatter into `[N, D]` fp32.
      6. Optionally add `shared_expert_forward` (reusing `x_rot` when rotations match).

    Args:
        x: Unrotated activations of shape `[N, D]` or `[B, T, D]`.
        experts: `ExpertWeights` container.
        topk_idx: Expert indices `[N, k]` or `[B, T, k]` (int32/int64).
        topk_w: Routing weights `[N, k]` or `[B, T, k]` (float32).
        shared_expert: Optional shared expert weights/module.
        shared_gate_weight: Optional Qwen4-style per-token sigmoid gate weight.
        approx_mode: `0` (DEFAULT, exact fp32 accumulation, matches Vector C <= 1e-4) or
            `1` (opt-in fast approximate mode: bf16 grouped_mm on CUDA / int8 activations).
        use_grouped_mm: Opt-in flag to prefer `torch._grouped_mm` on CUDA for large prefill
            batches (`N >= 64`) when `approx_mode == 1`.

    Returns:
        Output tensor of shape matching `x.shape` in `float32`.
    """
    if approx_mode not in (0, 1):
        raise ValueError(f"Unsupported approx_mode={approx_mode}; expected 0 (exact) or 1 (approx)")

    orig_shape = x.shape
    hidden_dim = orig_shape[-1]
    if hidden_dim != experts.D:
        raise ValueError(f"Input hidden dim {hidden_dim} != experts.D {experts.D}")

    x_flat = x.reshape(-1, hidden_dim).to(torch.float32)
    n_tokens = x_flat.shape[0]
    k_top = topk_idx.shape[-1]
    topk_idx_flat = topk_idx.reshape(n_tokens, k_top)
    topk_w_flat = topk_w.reshape(n_tokens, k_top).to(torch.float32)

    dev_type = x.device.type if x.device.type in ("cuda", "cpu", "mps") else "cpu"
    with torch.autocast(device_type=dev_type, enabled=False):
        # 1. Rotate input ONCE per layer in fp32
        x_rot = rotate_activation(x_flat, experts.rotation, signs=experts.signs)

        # 2. Group tokens by expert (ZERO host syncs)
        grouped = group_tokens_by_expert(topk_idx_flat, experts.E)
        flat_e64 = topk_idx_flat.reshape(-1).to(torch.int64)
        sorted_e64 = flat_e64.index_select(0, grouped.perm)
        x_sorted = x_rot.index_select(0, grouped.token_ids)
        w_sorted = topk_w_flat.reshape(-1).index_select(0, grouped.perm)

        # 3-5. Gathered expert SwiGLU + rotated down projection
        down_sorted: torch.Tensor | None = None
        if x_sorted.is_cuda and _HAS_TRITON:
            if approx_mode == 1 and (use_grouped_mm or n_tokens >= 64):
                down_sorted = _try_cuda_grouped_mm_forward(
                    x_sorted, grouped.expert_offsets, experts
                )
            if down_sorted is None:
                sorted_e32 = sorted_e64.to(torch.int32)
                x_in = x_sorted.to(torch.bfloat16) if approx_mode == 1 else x_sorted
                if experts.has_fused_gate_up and experts.gate_up_p is not None and experts.gate_up_s is not None:
                    gu = _triton_gathered_ternary_mm(
                        x_in,
                        sorted_e32,
                        experts.gate_up_p,
                        experts.gate_up_s,
                        experts.group_size,
                        experts.planes_tensor,
                    )
                    gate_out, up_out = gu.chunk(2, dim=-1)
                else:
                    assert experts.gate_p is not None and experts.gate_s is not None
                    assert experts.up_p is not None and experts.up_s is not None
                    gate_out = _triton_gathered_ternary_mm(
                        x_in,
                        sorted_e32,
                        experts.gate_p,
                        experts.gate_s,
                        experts.group_size,
                        experts.planes_tensor,
                    )
                    up_out = _triton_gathered_ternary_mm(
                        x_in,
                        sorted_e32,
                        experts.up_p,
                        experts.up_s,
                        experts.group_size,
                        experts.planes_tensor,
                    )
                mid = F.silu(gate_out) * up_out
                mid_rot = rotate_activation(mid, experts.effective_down_rotation, signs=experts.signs)
                mid_in = mid_rot.to(torch.bfloat16) if approx_mode == 1 else mid_rot
                assert experts.down_group_size is not None
                down_sorted = _triton_gathered_ternary_mm(
                    mid_in,
                    sorted_e32,
                    experts.down_p,
                    experts.down_s,
                    experts.down_group_size,
                    experts.planes_tensor,
                )
        else:
            x_in = _quantize_dequantize_int8_per_row(x_sorted) if approx_mode == 1 else x_sorted
            if experts.has_fused_gate_up and experts.gate_up_p is not None and experts.gate_up_s is not None:
                gu = _grouped_ternary_mm_pytorch(
                    x_in,
                    sorted_e64,
                    experts.gate_up_p,
                    experts.gate_up_s,
                    experts.group_size,
                    experts._planes_scalar,
                    experts.planes_tensor,
                )
                gate_out, up_out = gu.chunk(2, dim=-1)
            else:
                assert experts.gate_p is not None and experts.gate_s is not None
                assert experts.up_p is not None and experts.up_s is not None
                gate_out = _grouped_ternary_mm_pytorch(
                    x_in,
                    sorted_e64,
                    experts.gate_p,
                    experts.gate_s,
                    experts.group_size,
                    experts._planes_scalar,
                    experts.planes_tensor,
                )
                up_out = _grouped_ternary_mm_pytorch(
                    x_in,
                    sorted_e64,
                    experts.up_p,
                    experts.up_s,
                    experts.group_size,
                    experts._planes_scalar,
                    experts.planes_tensor,
                )
            mid = F.silu(gate_out) * up_out
            mid_rot = rotate_activation(mid, experts.effective_down_rotation, signs=experts.signs)
            mid_in = _quantize_dequantize_int8_per_row(mid_rot) if approx_mode == 1 else mid_rot
            assert experts.down_group_size is not None
            down_sorted = _grouped_ternary_mm_pytorch(
                mid_in,
                sorted_e64,
                experts.down_p,
                experts.down_s,
                experts.down_group_size,
                experts._planes_scalar,
                experts.planes_tensor,
            )

        # Weighted scatter back to [N, D] in fp32 (zero host sync!)
        y_flat = torch.zeros((n_tokens, hidden_dim), device=x.device, dtype=torch.float32)
        y_flat.index_add_(0, grouped.token_ids, down_sorted * w_sorted.unsqueeze(1))

        # 6. Optional shared expert (reusing x_rot if rotations match)
        if shared_expert is not None:
            reuse_x_rot: torch.Tensor | None = None
            if isinstance(shared_expert, ExpertWeights) and shared_expert.rotation == experts.rotation:
                reuse_x_rot = x_rot
            elif (
                isinstance(shared_expert, SharedExpertWeights)
                and shared_expert.is_packed
                and parse_rotation(shared_expert.rotation) == experts.rotation
            ):
                reuse_x_rot = x_rot
            y_flat = y_flat + shared_expert_forward(
                x_flat,
                shared_expert,
                sigmoid_gate_weight=shared_gate_weight,
                x_rot=reuse_x_rot,
            )

        return y_flat.reshape(orig_shape)


__all__ = [
    "ExpertWeights",
    "GroupedTokens",
    "SharedExpertWeights",
    "fp32_router",
    "gathered_moe_forward",
    "group_tokens_by_expert",
    "pack_trits_2bit",
    "rotate_activation",
    "shared_expert_forward",
    "unpack_trits_2bit",
]

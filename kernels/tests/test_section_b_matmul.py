#!/usr/bin/env python3
"""Section B parity, unit, and timing test suite for two-plane / N-plane ternary matmul."""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

# Ensure kernels package is importable directly
KERNELS_DIR = Path(__file__).resolve().parent.parent
if str(KERNELS_DIR) not in sys.path:
    sys.path.insert(0, str(KERNELS_DIR))

from tritspeed_kernels.common import (
    BLOCK_PTQ1_0_BYTES,
    Packing,
    Rotation,
    default_vectors_path,
    get_rotation_matrix,
)
from tritspeed_kernels.matmul import (
    TernaryLinear,
    cpu_isa_info,
    rotate_activation,
    ternary_matmul,
)


def pack_trits_2bit_ref(trits_i8: torch.Tensor) -> torch.Tensor:
    """Reference 2-bit packer: code = trit + 1 in {0,1,2}, 4 trits/byte."""
    M, K = trits_i8.shape
    c = (trits_i8.to(torch.int32) + 1).reshape(M, K // 4, 4)
    packed = c[:, :, 0] | (c[:, :, 1] << 2) | (c[:, :, 2] << 4) | (c[:, :, 3] << 6)
    return packed.to(torch.uint8).contiguous()


def encode_ptq1_0_ref(trits_i8: np.ndarray, scales_f16: np.ndarray) -> torch.Tensor:
    """Bit-exact PTQ1_0 encoder (matches Vector B)."""
    M, K = trits_i8.shape
    n_blk = K // 128
    out = np.zeros((M, n_blk, BLOCK_PTQ1_0_BYTES), dtype=np.uint8)
    s_u16 = scales_f16.astype(np.float16).view(np.uint16)
    t = trits_i8.reshape(M, n_blk, 128).astype(np.int32) + 1

    # bytes 0..15: 16 lanes x 5 digits
    v16 = np.zeros((M, n_blk, 16), dtype=np.int32)
    for i in range(5):
        v16 = v16 * 3 + t[:, :, i * 16 : (i + 1) * 16]
    out[:, :, 0:16] = ((v16 * 256 + 242) // 243).astype(np.uint8)

    # bytes 16..23: 8 lanes x 5 digits
    v8 = np.zeros((M, n_blk, 8), dtype=np.int32)
    for i in range(5):
        v8 = v8 * 3 + t[:, :, 80 + i * 8 : 80 + (i + 1) * 8]
    out[:, :, 16:24] = ((v8 * 256 + 242) // 243).astype(np.uint8)

    # bytes 24..25: 2 lanes x 4 digits
    v2 = np.zeros((M, n_blk, 2), dtype=np.int32)
    for i in range(4):
        v2 = v2 * 3 + t[:, :, 120 + i * 2 : 120 + (i + 1) * 2]
    out[:, :, 24:26] = ((v2 * 256 + 80) // 81).astype(np.uint8)

    out[:, :, 26] = (s_u16 & 0xFF).astype(np.uint8)
    out[:, :, 27] = ((s_u16 >> 8) & 0xFF).astype(np.uint8)
    return torch.from_numpy(out.reshape(M, n_blk * BLOCK_PTQ1_0_BYTES)).contiguous()


def fp64_reference_matmul(
    x: torch.Tensor,
    trits_list: list[torch.Tensor],
    scales_list: list[torch.Tensor],
    group_size: int,
    rotation: Rotation,
) -> torch.Tensor:
    B, K = x.shape
    M = trits_list[0].shape[0]
    w_rot = torch.zeros((M, K), dtype=torch.float64)
    for t, s in zip(trits_list, scales_list):
        sf = s.to(torch.float64).repeat_interleave(group_size, dim=-1)
        w_rot += t.to(torch.float64) * sf
    if rotation == Rotation.NONE:
        x_rot = x.to(torch.float64)
    else:
        R = get_rotation_matrix(rotation, dtype=torch.float64)
        x_rot = (x.to(torch.float64).reshape(-1, 128) @ R).reshape(B, K)
    return (x_rot @ w_rot.t()).to(torch.float32)


def check_tol(y: torch.Tensor, y_ref: torch.Tensor, label: str) -> float:
    max_abs = float((y - y_ref).abs().max().item())
    scale = max(1.0, float(y_ref.abs().max().item()))
    tol = 1e-4 * scale
    assert max_abs <= tol, f"FAIL {label}: max |Δ|={max_abs:.6e} > tol={tol:.6e}"
    return max_abs


def test_vector_a(V: dict[str, torch.Tensor]) -> None:
    print("\n=== 1. Vector A (256x512, 2-plane 2-bit, signed R128) ===")
    p1, p2 = V["A_p1_packed"], V["A_p2_packed"]
    s1, s2 = V["A_s1_f16"], V["A_s2_f16"]

    for b in (1, 8):
        x = V[f"A_x_b{b}"]
        y_ref = V[f"A_y_b{b}"]
        for backend in ("cpu_native", "torch"):
            y = ternary_matmul(
                x, [p1, p2], [s1, s2],
                group_size=128,
                packing=Packing.TWO_BIT,
                rotation=Rotation.SIGNED_R128,
                x_already_rotated=False,
                approx_mode=0,
                backend=backend,
            )
            err = check_tol(y, y_ref, f"VectorA b={b} {backend}")
            print(f"  [PASS] b={b} backend={backend:10s} exact  max|Δ| = {err:.3e} (max|y|={y_ref.abs().max().item():.3f})")

        # Rotate once per layer (x_already_rotated=True)
        x_rot_fwht = rotate_activation(x, Rotation.SIGNED_R128, use_fwht=True)
        y_rot_native = ternary_matmul(
            x_rot_fwht, [p1, p2], [s1, s2],
            group_size=128,
            packing=Packing.TWO_BIT,
            rotation=Rotation.SIGNED_R128,
            x_already_rotated=True,
            approx_mode=0,
            backend="cpu_native",
        )
        y_auto = ternary_matmul(
            x, [p1, p2], [s1, s2],
            group_size=128,
            packing=Packing.TWO_BIT,
            rotation=Rotation.SIGNED_R128,
            x_already_rotated=False,
            approx_mode=0,
            backend="cpu_native",
        )
        assert torch.equal(y_rot_native, y_auto), "x_already_rotated=True must be bit-identical to internal FWHT!"
        print(f"  [PASS] b={b} x_already_rotated=True bit-identical to internal rotate_activation")

        # TernaryLinear wrapper
        lin = TernaryLinear.from_packed([p1, p2], [s1, s2], group_size=128, rotation=Rotation.SIGNED_R128)
        y_lin = lin(x_rot_fwht, x_already_rotated=True)
        assert torch.equal(y_lin, y_rot_native)

        # Opt-in approx_mode=1 (int8 dynamic per-group activation quantization)
        for backend in ("cpu_native", "torch"):
            y_approx = ternary_matmul(
                x, [p1, p2], [s1, s2],
                group_size=128,
                packing=Packing.TWO_BIT,
                rotation=Rotation.SIGNED_R128,
                x_already_rotated=False,
                approx_mode=1,
                backend=backend,
            )
            err_approx = float((y_approx - y_ref).abs().max().item())
            rel_approx = err_approx / max(1.0, float(y_ref.abs().max().item()))
            print(f"  [INFO] b={b} backend={backend:10s} approx_mode=1 max|Δ| = {err_approx:.3e} (rel={rel_approx:.3e})")
            assert rel_approx < 5e-2, f"approx_mode=1 error unexpectedly high: {rel_approx}"


def test_rotation_modes() -> None:
    print("\n=== 2. Rotation modes (FWHT native vs matmul vs fp64) ===")
    g = torch.Generator().manual_seed(42)
    x = torch.randn(13, 512, generator=g, dtype=torch.float32)
    for rot in (Rotation.NONE, Rotation.SIGNED_R128, Rotation.PLAIN_H128):
        y_fwht = rotate_activation(x, rot, use_fwht=True)
        y_mat = rotate_activation(x, rot, use_fwht=False)
        R = get_rotation_matrix(rot, dtype=torch.float64)
        y_ref = (x.to(torch.float64).reshape(-1, 128) @ R).reshape_as(x).to(torch.float32)
        e_fwht = float((y_fwht - y_ref).abs().max().item())
        e_mat = float((y_mat - y_ref).abs().max().item())
        assert e_fwht < 1e-5 and e_mat < 1e-5
        print(f"  [PASS] rot={rot.name:12s} fwht_err={e_fwht:.3e} mat_err={e_mat:.3e}")


def test_nplanes_groups_rotations() -> None:
    print("\n=== 3. Parameter sweep: n_planes in {1,2,3}, group_size in {64,128}, rotations, batches ===")
    g = torch.Generator().manual_seed(777)
    passed = 0
    worst_err = 0.0
    for n_planes in (1, 2, 3):
        for group_size in (64, 128):
            for rot in (Rotation.NONE, Rotation.SIGNED_R128, Rotation.PLAIN_H128):
                M, K = 96, 256
                trits_list = [torch.randint(-1, 2, (M, K), generator=g, dtype=torch.int8) for _ in range(n_planes)]
                scales_list = [
                    ((torch.rand((M, K // group_size), generator=g) * 0.02 + 0.005) / (p + 1)).to(torch.float16)
                    for p in range(n_planes)
                ]
                packed_list = [pack_trits_2bit_ref(t) for t in trits_list]
                for B in (1, 8, 19):
                    x = torch.randn(B, K, generator=g, dtype=torch.float32)
                    y_ref = fp64_reference_matmul(x, trits_list, scales_list, group_size, rot)
                    p_arg = packed_list[0] if n_planes == 1 else packed_list
                    s_arg = scales_list[0] if n_planes == 1 else scales_list
                    for backend in ("cpu_native", "torch"):
                        y = ternary_matmul(
                            x, p_arg, s_arg,
                            group_size=group_size,
                            packing=Packing.TWO_BIT,
                            rotation=rot,
                            x_already_rotated=False,
                            approx_mode=0,
                            backend=backend,
                        )
                        err = check_tol(y, y_ref, f"p={n_planes} g={group_size} rot={rot.name} B={B} {backend}")
                        worst_err = max(worst_err, err)
                        passed += 1
                    # Also verify x_already_rotated=True
                    x_rot = rotate_activation(x, rot, use_fwht=True)
                    y_pre = ternary_matmul(
                        x_rot, p_arg, s_arg,
                        group_size=group_size,
                        packing=Packing.TWO_BIT,
                        rotation=rot,
                        x_already_rotated=True,
                        approx_mode=0,
                        backend="cpu_native",
                    )
                    err_pre = check_tol(y_pre, y_ref, f"pre-rot p={n_planes} g={group_size} rot={rot.name} B={B}")
                    worst_err = max(worst_err, err_pre)
                    passed += 1
    print(f"  [PASS] {passed}/{passed} matrix combinations passed; worst max|Δ| = {worst_err:.3e}")


def test_ptq1_0_matmul(V: dict[str, torch.Tensor]) -> None:
    print("\n=== 4. PTQ1_0 5-trit matmul parity (Vector B 1-plane + 2-plane & 3-plane) ===")
    # 1-plane directly on Vector B blocks (64 x 256)
    blk_b = V["B_blocks_u8"].reshape(64, 2 * BLOCK_PTQ1_0_BYTES)
    trits_b = V["B_trits_i8"]
    scales_b = V["B_scales_f16"]
    # Verify our reference PTQ1_0 encoder is bit-exact against Vector B
    re_enc = encode_ptq1_0_ref(trits_b.numpy(), scales_b.numpy())
    assert torch.equal(re_enc, blk_b), "PTQ1_0 re-encode is not bit-exact against Vector B!"
    print("  [PASS] Vector B PTQ1_0 re-encode is 100% bit-exact (3584/3584 bytes)")

    g = torch.Generator().manual_seed(2026)
    for rot in (Rotation.NONE, Rotation.SIGNED_R128, Rotation.PLAIN_H128):
        for B in (1, 8):
            x = torch.randn(B, 256, generator=g, dtype=torch.float32)
            y_ref = fp64_reference_matmul(x, [trits_b], [scales_b], 128, rot)
            for backend in ("cpu_native", "torch"):
                y = ternary_matmul(
                    x, blk_b, None,
                    packing=Packing.PTQ1_0,
                    rotation=rot,
                    approx_mode=0,
                    backend=backend,
                )
                err = check_tol(y, y_ref, f"PTQ1_0 VecB rot={rot.name} B={B} {backend}")
                if B == 8 and backend == "cpu_native":
                    print(f"  [PASS] PTQ1_0 1-plane (Vector B) rot={rot.name:12s} B=8 cpu_native max|Δ|={err:.3e}")

            # Opt-in approx_mode=1 on PTQ1_0
            y_apx = ternary_matmul(
                x, blk_b, None,
                packing=Packing.PTQ1_0,
                rotation=rot,
                approx_mode=1,
                backend="cpu_native",
            )
            e_apx = float((y_apx - y_ref).abs().max().item())
            if B == 8 and rot == Rotation.SIGNED_R128:
                print(f"  [INFO] PTQ1_0 1-plane approx_mode=1 B=8 max|Δ|={e_apx:.3e}")

    # 2-plane and 3-plane PTQ1_0
    for n_planes in (2, 3):
        M, K = 64, 256
        t_list = [torch.randint(-1, 2, (M, K), generator=g, dtype=torch.int8) for _ in range(n_planes)]
        s_list = [
            ((torch.rand((M, K // 128), generator=g) * 0.02 + 0.005) / (p + 1)).to(torch.float16)
            for p in range(n_planes)
        ]
        b_list = [encode_ptq1_0_ref(t.numpy(), s.numpy()) for t, s in zip(t_list, s_list)]
        x = torch.randn(8, K, generator=g, dtype=torch.float32)
        y_ref = fp64_reference_matmul(x, t_list, s_list, 128, Rotation.SIGNED_R128)
        for backend in ("cpu_native", "torch"):
            y = ternary_matmul(
                x, b_list, None,
                packing=Packing.PTQ1_0,
                rotation=Rotation.SIGNED_R128,
                approx_mode=0,
                backend=backend,
            )
            err = check_tol(y, y_ref, f"PTQ1_0 {n_planes}-plane {backend}")
            print(f"  [PASS] PTQ1_0 {n_planes}-plane B=8 backend={backend:10s} max|Δ|={err:.3e}")


def bench_cpu() -> None:
    print("\n=== 5. CPU Native Microbenchmarks (x_already_rotated=True) ===")
    print("  CPU ISA flags:", cpu_isa_info())
    g = torch.Generator().manual_seed(99)
    for name, M, K in [("0.5B q/o (896x896)", 896, 896), ("0.5B gate (4864x896)", 4864, 896), ("MiniCPM5 (2048x2048)", 2048, 2048)]:
        p1 = pack_trits_2bit_ref(torch.randint(-1, 2, (M, K), generator=g, dtype=torch.int8))
        p2 = pack_trits_2bit_ref(torch.randint(-1, 2, (M, K), generator=g, dtype=torch.int8))
        s1 = (torch.rand((M, K // 128), generator=g) * 0.02 + 0.01).to(torch.float16)
        s2 = (torch.rand((M, K // 128), generator=g) * 0.005 + 0.002).to(torch.float16)
        for B in (1, 8):
            x = torch.randn(B, K, generator=g, dtype=torch.float32)
            for approx in (0, 1):
                # Warmup
                for _ in range(3):
                    ternary_matmul(x, [p1, p2], [s1, s2], x_already_rotated=True, approx_mode=approx, backend="cpu_native")
                iters = 30 if M <= 2048 else 15
                t0 = time.perf_counter()
                for _ in range(iters):
                    ternary_matmul(x, [p1, p2], [s1, s2], x_already_rotated=True, approx_mode=approx, backend="cpu_native")
                dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
                bytes_w = 2 * (p1.numel() + s1.numel() * 2)
                bw_gb = (bytes_w / (dt_ms * 1e-3)) / 1e9
                mode = "exact-f32" if approx == 0 else "approx-i8"
                print(f"  {name:22s} B={B} {mode:9s}: {dt_ms:6.3f} ms  ({bw_gb:5.1f} GB/s weight eff)")


def main() -> None:
    vec_path = default_vectors_path()
    print(f"Loading vectors from {vec_path}")
    V = load_file(str(vec_path))
    test_vector_a(V)
    test_rotation_modes()
    test_nplanes_groups_rotations()
    test_ptq1_0_matmul(V)
    bench_cpu()
    print("\nALL SECTION B MATMUL TESTS PASSED!")


if __name__ == "__main__":
    main()

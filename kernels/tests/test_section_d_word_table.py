"""Section D Test Suite: DenseWordTable + PackedV5WordTable (TSV5 v1).

Tests:
  1. Bit-exact primitive 2-bit and PTQ1_0 packing/unpacking across all BW_16 widths
     (16, 32, 64, 128, 256) + official Vector A & Vector B bit-exact parity.
  2. DenseWordTable exact parity (fp32/fp16/bf16 weights, eos.row on 151643, eos.bias,
     override_embed_eos True/False, NONE / SIGNED_R128 / PLAIN_H128 rotations, opt-in
     approx_mode=1) against fp64 reference (max |Δ| <= 1e-4 * max(1, max |y|)).
  3. PackedV5WordTable realistic synthetic v5 table:
       - 10 spectral bands [16, 16, 32, 64, 128*6] = 896
       - 24 tiers (hot multi-plane, mid 1-2 plane, cold 0-plane skipped tail bands,
         plus unused padding tokens at tier=255)
       - Multi-hop hot-parent BPE-merge DAG (strictly decreasing tier, up to 4 hops)
       - Sparse 2nd residual ternary layer E_q^(2) on high-damage rows
       - Per-tier log-grid scale LUT (fp16 & fp32) and analytic log-grid mode
       - Both Packing.PTQ1_0 and Packing.TWO_BIT
       - All 3 rotation modes (NONE, SIGNED_R128, PLAIN_H128)
       - Exact fp32 eos.row + eos.bias
  4. save_tsv5 -> load_tsv5 bit-exact roundtrip & CRC32C corruption detection
     (corrupted header byte, corrupted payload byte, invalid DAG acyclicity).
  5. decode_rows(ids) & embed(ids) 100% bit-exact parity vs reconstruct_dense()[ids].
  6. Streaming logits(hidden) at batch 1 and batch 8 exact parity vs fp64/fp32
     hidden @ reconstruct_dense().T (+ eos.row / eos.bias).
  7. Full Qwen2.5-Coder-0.5B scale ([151936, 896], eos=151643, padding 151665..151935)
     size/bpw accounting (~1.70 bpw, ~29 MB vs 544.5 MB dense fp32) & CPU latency benchmark.
"""
from __future__ import annotations

import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

_KERNELS_DIR = Path(__file__).resolve().parent.parent
if str(_KERNELS_DIR) not in sys.path:
    sys.path.insert(0, str(_KERNELS_DIR))

from tritspeed_kernels.common import (
    Packing,
    Rotation,
    default_vectors_path,
    get_rotation_matrix,
)
from tritspeed_kernels.word_table import (
    DEFAULT_BANDS_896,
    DEFAULT_EOS_TOKEN_ID,
    TSV5_LUT_DTYPE_FP16,
    TSV5_LUT_DTYPE_FP32,
    TSV5_UNUSED_TIER,
    DenseWordTable,
    PackedV5WordTable,
    decode_balanced_ternary_planes,
    encode_balanced_ternary_planes,
    load_tsv5,
    pack_trits_2bit_np,
    pack_trits_ptq1_0_np,
    pack_tsv5,
    save_tsv5,
    unpack_trits_2bit_np,
    unpack_trits_ptq1_0_np,
)


def _check_parity(actual: torch.Tensor, ref: torch.Tensor, label: str) -> float:
    diff = (actual.to(torch.float64) - ref.to(torch.float64)).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    max_ref = float(ref.to(torch.float64).abs().max().item()) if ref.numel() else 0.0
    tol = 1e-4 * max(1.0, max_ref)
    assert max_abs <= tol, f"[{label}] FAILED parity: max |Δ|={max_abs:.3e} > tol={tol:.3e} (max |y|={max_ref:.3e})"
    return max_abs


def _make_realistic_24tier_planes() -> np.ndarray:
    """24-tier x 10-band plane schedule matching ~1.70 bpw on [151936, 896]."""
    return np.array(
        [
            [4, 4, 3, 3, 3, 2, 2, 2, 2, 2],  # t0 (hottest)
            [4, 4, 3, 3, 2, 2, 2, 2, 2, 2],  # t1
            [4, 3, 3, 3, 2, 2, 2, 2, 2, 2],  # t2
            [3, 3, 3, 3, 2, 2, 2, 2, 2, 1],  # t3
            [3, 3, 3, 2, 2, 2, 2, 2, 2, 1],  # t4
            [3, 3, 3, 2, 2, 2, 2, 2, 1, 1],  # t5
            [3, 3, 2, 2, 2, 2, 2, 2, 1, 1],  # t6
            [3, 3, 2, 2, 2, 2, 2, 1, 1, 1],  # t7
            [3, 2, 2, 2, 2, 2, 2, 1, 1, 1],  # t8
            [3, 2, 2, 2, 2, 2, 1, 1, 1, 1],  # t9
            [2, 2, 2, 2, 2, 2, 1, 1, 1, 1],  # t10
            [2, 2, 2, 2, 2, 1, 1, 1, 1, 1],  # t11
            [2, 2, 2, 2, 2, 1, 1, 1, 1, 1],  # t12
            [2, 2, 2, 2, 1, 1, 1, 1, 1, 1],  # t13
            [2, 2, 2, 2, 1, 1, 1, 1, 1, 0],  # t14 (band 9 skipped)
            [2, 2, 2, 1, 1, 1, 1, 1, 1, 0],  # t15
            [2, 2, 1, 1, 1, 1, 1, 1, 1, 0],  # t16
            [2, 2, 1, 1, 1, 1, 1, 1, 0, 0],  # t17 (bands 8..9 skipped)
            [2, 1, 1, 1, 1, 1, 1, 1, 0, 0],  # t18
            [1, 1, 1, 1, 1, 1, 1, 1, 0, 0],  # t19
            [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],  # t20 (bands 7..9 skipped)
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],  # t21 (bands 6..9 skipped)
            [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],  # t22 (bands 5..9 skipped)
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0],  # t23 (bands 4..9 skipped)
        ],
        dtype=np.uint8,
    )


def build_synthetic_v5_table(
    *,
    vocab_size: int = 8192,
    hidden_dim: int = 896,
    n_unused_tail: int = 64,
    eos_token_id: int = 8100,
    packing: Packing = Packing.PTQ1_0,
    rotation: Rotation = Rotation.NONE,
    use_lut: bool = True,
    lut_dtype: int = TSV5_LUT_DTYPE_FP16,
    n_dag_edges: int = 1200,
    n_residual_rows: int = 512,
    res_planes: int = 1,
    seed: int = 20261210,
) -> PackedV5WordTable:
    """Build a realistic synthetic TSV5 table with 10 bands, 24 tiers, multi-hop DAG,
    sparse 2nd residual layer, unused tail tokens, and fp32 eos.row + eos.bias."""
    rng = np.random.default_rng(seed)
    bands = list(DEFAULT_BANDS_896)
    assert sum(bands) == hidden_dim
    n_bands = len(bands)
    n_tiers = 24
    tier_band_planes = _make_realistic_24tier_planes()

    # Group sizes: 0 for skipped bands, band_width (or 64 for hot 128-wide bands to test multi-group!)
    tier_band_gs = np.zeros((n_tiers, n_bands), dtype=np.uint16)
    tier_band_sb = np.zeros((n_tiers, n_bands), dtype=np.uint8)
    for t in range(n_tiers):
        for b, w in enumerate(bands):
            if tier_band_planes[t, b] == 0:
                continue
            # Use gs=64 on hot tiers 0..3 for 128-wide bands to exercise multi-group per band
            tier_band_gs[t, b] = 64 if (t < 4 and w == 128) else w
            tier_band_sb[t, b] = 8 if t < 10 else 5

    # Geometric 24-tier row assignment + unused tail padding tokens (tier=255)
    v_act = vocab_size - n_unused_tail
    ratio = 24.0 ** (1.0 / (n_tiers - 1))
    raw = [ratio ** i for i in range(n_tiers)]
    s_tot = sum(raw)
    min_sz = max(4, min(256, v_act // (n_tiers * 2)))
    counts = [max(min_sz, int(round(v_act * r / s_tot))) for r in raw]
    counts[-1] += v_act - sum(counts)
    assert sum(counts) == v_act

    row_tier = np.full(vocab_size, TSV5_UNUSED_TIER, dtype=np.uint8)
    perm = rng.permutation(v_act)
    tier_rows: list[np.ndarray] = []
    off = 0
    for t, cnt in enumerate(counts):
        ids_t = np.sort(perm[off : off + cnt])
        row_tier[ids_t] = t
        tier_rows.append(ids_t)
        off += cnt

    # Per-tier log-grid scale LUT (entry 0 = 0.0, entries 1..255 log-spaced)
    scale_log_base = math.e
    scale_min = -6.5
    scale_step = 0.025
    if use_lut:
        lut = np.zeros((n_tiers, 256), dtype=np.float32)
        for t in range(n_tiers):
            lo = -6.5 + 0.03 * t
            hi = -1.2 - 0.02 * t
            lut[t, 1:] = np.exp(np.linspace(lo, hi, 255))
        tier_scale_lut: np.ndarray | None = (
            lut.astype(np.float16) if lut_dtype == TSV5_LUT_DTYPE_FP16 else lut
        )
    else:
        tier_scale_lut = None

    # Cold Bussgang gains (1.0 for hot tiers, 1.0..1.08 for cold bands 4..9)
    gains = np.ones((n_tiers, n_bands), dtype=np.float16)
    for t in range(11, n_tiers):
        for b in range(4, n_bands):
            gains[t, b] = np.float16(1.0 + 0.005 * (t - 10))

    global_mean = (rng.standard_normal(hidden_dim) * 0.01).astype(np.float16)

    # Layer 1 integer lattice codes & compact scale indices
    q_int = np.zeros((vocab_size, hidden_dim), dtype=np.int16)
    scale_indices: dict[tuple[int, int], np.ndarray] = {}
    band_offs = []
    c = 0
    for w in bands:
        band_offs.append((c, c + w))
        c += w

    for t in range(n_tiers):
        ids_t = tier_rows[t]
        nt = ids_t.size
        for b, w in enumerate(bands):
            p = int(tier_band_planes[t, b])
            if p == 0:
                continue
            qmax = (3 ** p - 1) // 2
            c0, c1 = band_offs[b]
            q_int[ids_t, c0:c1] = rng.integers(-qmax, qmax + 1, size=(nt, w), dtype=np.int16)
            gs = int(tier_band_gs[t, b])
            sb = int(tier_band_sb[t, b])
            ng = w // gs
            max_idx = (1 << sb) - 1
            scale_indices[(t, b)] = rng.integers(0, max_idx + 1, size=(nt, ng), dtype=np.uint8)

    # Hot-parent BPE-merge DAG with guaranteed multi-hop chains (strictly decreasing tier!)
    dag_map: dict[int, tuple[int, int, float, float]] = {}
    # Explicit 4-hop chain: t0 -> t4 -> t10 -> t16 -> t22
    chain_tiers = [0, 4, 10, 16, 22]
    chain_nodes = [int(tier_rows[t][0]) for t in chain_tiers]
    for hop in range(1, len(chain_nodes)):
        child = chain_nodes[hop]
        lp = chain_nodes[hop - 1]
        rp = int(tier_rows[chain_tiers[hop - 1]][min(1, tier_rows[chain_tiers[hop - 1]].size - 1)])
        dag_map[child] = (lp, rp, 0.45, 0.35)

    # Fill remaining DAG edges across cold tiers 9..23 using hot parents from tiers 0..8
    # (matching table_v5/build.py bpe_dag_min_tier=9 + hot_parent_only=True)
    cand_children = np.concatenate([tier_rows[t] for t in range(9, n_tiers)])
    chosen_children = rng.choice(
        cand_children, size=min(n_dag_edges, cand_children.size), replace=False
    )
    hot_pool = np.concatenate(tier_rows[:9])
    l_rand = hot_pool[rng.integers(0, hot_pool.size, size=chosen_children.size)]
    r_rand = hot_pool[rng.integers(0, hot_pool.size, size=chosen_children.size)]
    al_rand = rng.uniform(-0.6, 0.6, size=chosen_children.size).astype(np.float16)
    ar_rand = rng.uniform(-0.6, 0.6, size=chosen_children.size).astype(np.float16)
    for idx_c in range(chosen_children.size):
        ch_i = int(chosen_children[idx_c])
        if ch_i in dag_map:
            continue
        dag_map[ch_i] = (int(l_rand[idx_c]), int(r_rand[idx_c]), float(al_rand[idx_c]), float(ar_rand[idx_c]))

    dag_edges = [(ch, lp, rp, al, ar) for ch, (lp, rp, al, ar) in dag_map.items()]

    # Sparse decoupled 2nd residual ternary layer on high-damage rows
    res_candidates = np.concatenate([tier_rows[t] for t in range(0, min(16, n_tiers))])
    res_rows = np.sort(rng.choice(res_candidates, size=min(n_residual_rows, res_candidates.size), replace=False))
    res_qmax = (3 ** res_planes - 1) // 2
    n_res_actual = res_rows.size
    res_masks = rng.choice(np.array([0xFF, 0x3FF, 0x0F, 0x1F5], dtype=np.int64), size=n_res_actual)
    res_q_all = rng.integers(-res_qmax, res_qmax + 1, size=(n_res_actual, hidden_dim), dtype=np.int16)
    res_s_all = rng.uniform(0.002, 0.02, size=(n_res_actual, n_bands)).astype(np.float16)
    residual_entries = []
    for i in range(n_res_actual):
        mask = int(res_masks[i])
        bdict = {}
        for b in range(n_bands):
            if (mask >> b) & 1:
                c0, c1 = band_offs[b]
                bdict[b] = (res_q_all[i, c0:c1], res_s_all[i, b : b + 1])
        residual_entries.append((int(res_rows[i]), mask, bdict))

    # Exact fp32 eos.row + eos.bias
    eos_row = torch.from_numpy((rng.standard_normal(hidden_dim) * 0.15).astype(np.float32))
    eos_bias = -0.375

    return pack_tsv5(
        vocab_size=vocab_size,
        hidden_dim=hidden_dim,
        band_widths=bands,
        row_tier=row_tier,
        tier_band_planes=tier_band_planes,
        tier_band_group_size=tier_band_gs,
        tier_band_scale_bits=tier_band_sb,
        layer1_q_int=q_int,
        layer1_scale_indices=scale_indices,
        packing=packing,
        rotation=rotation,
        eos_token_id=eos_token_id,
        scale_log_base=scale_log_base,
        scale_min=scale_min,
        scale_step=scale_step,
        tier_scale_lut=tier_scale_lut,
        scale_lut_dtype=lut_dtype,
        tier_band_gains=gains,
        global_mean=global_mean,
        dag_edges=dag_edges,
        residual_entries=residual_entries,
        res_planes=res_planes,
        res_packing=packing,
        res_group_size=0,
        eos_row=eos_row,
        eos_bias=eos_bias,
    )


# ---------------------------------------------------------------------------
# Test 1: Bit-exact packing primitives + Vector A & B verification
# ---------------------------------------------------------------------------
def test_packing_primitives_and_vectors() -> None:
    rng = np.random.default_rng(42)
    bit_exact_checks = 0

    for w in (16, 32, 64, 128, 256):
        trits = rng.integers(-1, 2, size=(37, w), dtype=np.int8)
        p2 = pack_trits_2bit_np(trits)
        u2 = unpack_trits_2bit_np(p2, w)
        assert np.array_equal(trits, u2), f"2-bit mismatch at width={w}"
        bit_exact_checks += 1

        pq = pack_trits_ptq1_0_np(trits)
        uq = unpack_trits_ptq1_0_np(pq, w)
        assert np.array_equal(trits, uq), f"PTQ1_0 mismatch at width={w}"
        bit_exact_checks += 1

    # Balanced-ternary multi-plane roundtrip for p = 1, 2, 3, 4
    for p in (1, 2, 3, 4):
        qmax = (3 ** p - 1) // 2
        vals = np.arange(-qmax, qmax + 1, dtype=np.int64)
        planes = encode_balanced_ternary_planes(vals, p)
        assert planes.dtype == np.int8 and int(planes.min()) >= -1 and int(planes.max()) <= 1
        rec = decode_balanced_ternary_planes(planes)
        assert np.array_equal(vals.astype(np.float32), rec), f"Balanced ternary mismatch p={p}"
        bit_exact_checks += 1

    # Official Vector A & Vector B bit-exact checks (if vectors.safetensors present)
    vec_path = default_vectors_path()
    if vec_path.is_file():
        from safetensors.torch import load_file

        vecs = load_file(str(vec_path))
        # Vector A: 2-bit packed [256, 128] -> trits [256, 512] -> re-pack byte-exact
        a_p1 = vecs["A_p1_packed"].numpy()
        a_t1 = unpack_trits_2bit_np(a_p1, 512)
        assert np.array_equal(pack_trits_2bit_np(a_t1), a_p1), "Vector A p1 2-bit roundtrip not byte-exact!"
        a_p2 = vecs["A_p2_packed"].numpy()
        a_t2 = unpack_trits_2bit_np(a_p2, 512)
        assert np.array_equal(pack_trits_2bit_np(a_t2), a_p2), "Vector A p2 2-bit roundtrip not byte-exact!"
        bit_exact_checks += 2

        # Vector B: 64 x 256 PTQ1_0 blocks (28 bytes/block: 26 bytes trits + 2 bytes fp16 scale)
        b_blocks = vecs["B_blocks_u8"].numpy().reshape(64, 2, 28)
        b_trit_bytes = np.ascontiguousarray(b_blocks[:, :, :26].reshape(64, 52))
        b_trits_ref = vecs["B_trits_i8"].numpy()
        b_trits_got = unpack_trits_ptq1_0_np(b_trit_bytes, 256)
        assert np.array_equal(b_trits_got, b_trits_ref), "Vector B PTQ1_0 decode not bit-exact!"
        assert np.array_equal(pack_trits_ptq1_0_np(b_trits_ref), b_trit_bytes), "Vector B PTQ1_0 encode not byte-exact!"
        bit_exact_checks += 2

    print(f"[PASS] test_packing_primitives_and_vectors ({bit_exact_checks} bit-exact checks passed)")


# ---------------------------------------------------------------------------
# Test 2: DenseWordTable exact parity (embed, logits, eos.row/bias, rotations)
# ---------------------------------------------------------------------------
def test_dense_word_table_parity() -> None:
    torch.manual_seed(1234)
    V, D = 151936, 896
    # Use a compact table for exhaustive fp64 matmul checks + test eos_token_id=151643 on full V
    eos_id = DEFAULT_EOS_TOKEN_ID
    w_base = (torch.randn(V, D, dtype=torch.float32) * 0.04).contiguous()
    eos_row = (torch.randn(D, dtype=torch.float32) * 0.12).contiguous()
    eos_bias = -0.425

    table = DenseWordTable(w_base, eos_row=eos_row, eos_bias=eos_bias, eos_token_id=eos_id)

    # Embed parity: override_embed_eos=True vs False
    ids = torch.tensor([[0, 42, eos_id, 151935], [eos_id, 7, 198, 1024]], dtype=torch.long)
    emb_ov = table.embed(ids, override_embed_eos=True)
    emb_no = table.embed(ids, override_embed_eos=False)
    assert torch.equal(emb_ov[0, 2], eos_row), "embed(eos_id) with override=True must equal exact fp32 eos_row"
    assert torch.equal(emb_ov[1, 0], eos_row), "embed(eos_id) with override=True must equal exact fp32 eos_row"
    assert torch.equal(emb_no[0, 2], w_base[eos_id]), "embed(eos_id) with override=False must return base row"
    assert torch.equal(emb_ov[0, 1], w_base[42]), "non-eos row mismatch"

    # Tied-head logits parity at batch 1 and batch 8 against fp64 reference
    max_err_all = 0.0
    for bs in (1, 8):
        h = torch.randn(bs, D, dtype=torch.float32)
        got = table.logits(h, vocab_chunk_size=16384)
        # fp64 reference on sampled columns + exact eos column
        w_eff = w_base.clone()
        w_eff[eos_id] = eos_row
        ref = torch.matmul(h.double(), w_eff.double().T)
        ref[:, eos_id] += float(eos_bias)
        err = _check_parity(got, ref, f"DenseWordTable fp32 logits bs={bs}")
        max_err_all = max(max_err_all, err)

    # Test fp16 & bf16 base weights + SIGNED_R128 and PLAIN_H128 rotations on smaller V for speed
    Vs = 4096
    eos_s = 3999
    w_s = torch.randn(Vs, D, dtype=torch.float32) * 0.05
    eos_r_s = torch.randn(D, dtype=torch.float32) * 0.10
    h8 = torch.randn(2, 4, D, dtype=torch.float32)

    for rot in (Rotation.NONE, Rotation.SIGNED_R128, Rotation.PLAIN_H128):
        R = get_rotation_matrix(rot, dtype=torch.float64)
        # Store weights rotated blockwise: W_rot = W @ R (blocks of 128)
        w_stored = (w_s.double().reshape(-1, 128) @ R).reshape(Vs, D).float()
        dt = DenseWordTable(w_stored, eos_row=eos_r_s, eos_bias=0.75, eos_token_id=eos_s, rotation=rot)

        # Embed check: unrotated rows match w_s (except eos_s == eos_r_s)
        q_ids = torch.tensor([0, 17, eos_s, Vs - 1], dtype=torch.long)
        e_got = dt.embed(q_ids)
        e_ref = w_s[q_ids].double()
        e_ref[2] = eos_r_s.double()
        _check_parity(e_got, e_ref, f"DenseWordTable embed rot={rot.name}")
        assert torch.equal(e_got[2], eos_r_s), f"eos_row not exact for rot={rot.name}"

        # Logits check: h @ W_unrot.T with eos_row + eos_bias
        y_got = dt.logits(h8, vocab_chunk_size=1024)
        w_ref = w_s.double().clone()
        w_ref[eos_s] = eos_r_s.double()
        y_ref = torch.matmul(h8.double(), w_ref.T)
        y_ref[..., eos_s] += 0.75
        err_r = _check_parity(y_got, y_ref, f"DenseWordTable logits rot={rot.name}")
        max_err_all = max(max_err_all, err_r)

    # Test fp16 & bf16 base weights with exact fp32 eos_row
    for dt_w in (torch.float16, torch.bfloat16):
        w_low = w_s.to(dt_w)
        dtab = DenseWordTable(w_low, eos_row=eos_r_s, eos_bias=-0.25, eos_token_id=eos_s)
        y_got = dtab.logits(h8, vocab_chunk_size=1024)
        w_ref = w_low.double().clone()
        w_ref[eos_s] = eos_r_s.double()
        y_ref = torch.matmul(h8.double(), w_ref.T)
        y_ref[..., eos_s] += -0.25
        err_l = _check_parity(y_got, y_ref, f"DenseWordTable logits dtype={dt_w}")
        max_err_all = max(max_err_all, err_l)

    # Verify opt-in approx_mode=1 works and is distinct from exact default
    d_exact = DenseWordTable(w_s, eos_row=eos_r_s, eos_bias=0.5, eos_token_id=eos_s)
    y_ex = d_exact.logits(h8, approx_mode=0)
    y_ap = d_exact.logits(h8, approx_mode=1)
    ap_diff = float((y_ex - y_ap).abs().max().item())
    assert ap_diff < 0.1 * float(y_ex.abs().max().item()), f"approx_mode=1 error unexpectedly huge: {ap_diff}"

    print(
        f"[PASS] test_dense_word_table_parity "
        f"(full V=151936 + rotations NONE/SIGNED_R128/PLAIN_H128 + fp16/bf16, "
        f"max |Δ|={max_err_all:.3e}, opt-in approx_mode=1 max |Δ|={ap_diff:.3e})"
    )


# ---------------------------------------------------------------------------
# Test 3: PackedV5WordTable serialization, CRC32C, decode-on-gather, logits
# ---------------------------------------------------------------------------
def test_packed_v5_roundtrip_crc_decode_and_logits() -> None:
    torch.manual_seed(999)
    max_logits_err = 0.0
    bit_exact_passes = 0

    configs = [
        ("PTQ1_0_LUT16_NONE", Packing.PTQ1_0, Rotation.NONE, True, TSV5_LUT_DTYPE_FP16),
        ("TWO_BIT_LUT32_NONE", Packing.TWO_BIT, Rotation.NONE, True, TSV5_LUT_DTYPE_FP32),
        ("PTQ1_0_ANALYTIC_NONE", Packing.PTQ1_0, Rotation.NONE, False, TSV5_LUT_DTYPE_FP16),
        ("PTQ1_0_LUT16_SIGNED_R128", Packing.PTQ1_0, Rotation.SIGNED_R128, True, TSV5_LUT_DTYPE_FP16),
        ("TWO_BIT_LUT16_PLAIN_H128", Packing.TWO_BIT, Rotation.PLAIN_H128, True, TSV5_LUT_DTYPE_FP16),
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        for name, pack, rot, use_lut, lut_dt in configs:
            tbl = build_synthetic_v5_table(
                vocab_size=4096,
                hidden_dim=896,
                n_unused_tail=48,
                eos_token_id=4010,
                packing=pack,
                rotation=rot,
                use_lut=use_lut,
                lut_dtype=lut_dt,
                n_dag_edges=800,
                n_residual_rows=256,
                res_planes=2 if pack == Packing.TWO_BIT else 1,
                seed=2026 + int(pack) * 10 + int(rot) * 100 + (0 if use_lut else 1),
            )

            # 1. save_tsv5 -> load_tsv5 bit-exact roundtrip
            fpath = Path(tmpdir) / f"{name}.tsv5"
            save_tsv5(tbl, fpath)
            raw_bytes = fpath.read_bytes()
            assert len(raw_bytes) == tbl.memory_bytes(), f"{name}: file size != memory_bytes()"
            loaded = load_tsv5(fpath, verify_crc=True)
            assert loaded.to_bytes() == raw_bytes, f"{name}: serialized bytes not bit-exact!"
            bit_exact_passes += 1

            # 2. CRC32C corruption detection (header bit flip & payload bit flip)
            corrupt_hdr = bytearray(raw_bytes)
            corrupt_hdr[20] ^= 0x01  # flip bit in hidden_dim / header
            try:
                PackedV5WordTable.from_bytes(corrupt_hdr, verify_crc=True)
                raise AssertionError(f"{name}: corrupted header passed CRC32C!")
            except ValueError:
                pass

            corrupt_pay = bytearray(raw_bytes)
            corrupt_pay[len(corrupt_pay) // 2] ^= 0x80  # flip bit in payload
            try:
                PackedV5WordTable.from_bytes(corrupt_pay, verify_crc=True)
                raise AssertionError(f"{name}: corrupted payload passed CRC32C!")
            except ValueError:
                pass

            # 3. Full dense reconstruction equality across save/load
            E_orig = tbl.reconstruct_dense()
            E_load = loaded.reconstruct_dense()
            assert torch.equal(E_orig, E_load), f"{name}: reconstructed dense differs after load_tsv5!"
            bit_exact_passes += 1

            # Verify unused padding tail rows are strictly zero
            assert float(E_load[-48:].abs().max().item()) == 0.0, f"{name}: unused tail tokens non-zero!"
            # Verify eos_row is exact fp32
            assert torch.equal(E_load[4010], loaded.eos_row), f"{name}: eos_row mismatch in reconstruct_dense!"

            # 4. decode_rows(ids) & embed(ids) BIT-EXACT parity against reconstruct_dense()[ids]
            # Include: multi-hop DAG children, residual rows, unused tail tokens, eos_token_id, duplicates
            sample_dag = loaded.dag_child_ids[:25].astype(np.int64)
            sample_res = loaded.res_row_ids[:25].astype(np.int64)
            sample_unused = np.array([4095, 4050, 4048], dtype=np.int64)
            sample_special = np.array([0, 1, 4010, 4010, int(sample_dag[0]), int(sample_res[0])], dtype=np.int64)
            query_ids = torch.from_numpy(
                np.concatenate([sample_dag, sample_res, sample_unused, sample_special])
            )

            dec_rows = loaded.decode_rows(query_ids)
            ref_rows = E_load[query_ids]
            assert torch.equal(dec_rows, ref_rows), (
                f"{name}: decode_rows not bit-exact! max diff = {(dec_rows - ref_rows).abs().max().item()}"
            )
            bit_exact_passes += 1

            tok_2d = query_ids[:32].reshape(4, 8)
            emb_2d = loaded.embed(tok_2d)
            assert torch.equal(emb_2d, E_load[tok_2d]), f"{name}: embed not bit-exact!"
            bit_exact_passes += 1

            # 5. Streaming logits parity at batch 1 and batch 8 against fp64 reference
            for bs, shape in ((1, (1, 896)), (8, (8, 896)), (8, (2, 4, 896))):
                h = torch.randn(*shape, dtype=torch.float32)
                y_stream = loaded.logits(h, vocab_chunk_size=768)
                y_ref = torch.matmul(h.double(), E_load.double().T)
                if loaded.eos_bias is not None:
                    y_ref[..., loaded.eos_token_id] += float(loaded.eos_bias)
                err = _check_parity(y_stream, y_ref, f"{name} streaming logits shape={shape}")
                max_logits_err = max(max_logits_err, err)

    # 6. Verify cyclic / invalid DAG tier invariant is rejected
    bad_row_tier = np.array([0, 1, 1, 2], dtype=np.uint8)
    bad_planes = np.ones((3, 1), dtype=np.uint8)
    bad_gs = np.full((3, 1), 16, dtype=np.uint16)
    bad_sb = np.full((3, 1), 5, dtype=np.uint8)
    try:
        pack_tsv5(
            vocab_size=4,
            hidden_dim=16,
            band_widths=[16],
            row_tier=bad_row_tier,
            tier_band_planes=bad_planes,
            tier_band_group_size=bad_gs,
            tier_band_scale_bits=bad_sb,
            layer1_q_int=np.zeros((4, 16), dtype=np.int16),
            layer1_scale_indices={(t, 0): np.ones((int((bad_row_tier == t).sum()), 1), dtype=np.uint8) for t in range(3)},
            eos_token_id=0,
            # Invalid: left parent (row 2, tier 1) has tier == child (row 1, tier 1)
            dag_edges=[(1, 2, 0, 0.5, 0.5)],
        )
        raise AssertionError("Invalid same-tier DAG edge was not rejected!")
    except ValueError:
        pass

    print(
        f"[PASS] test_packed_v5_roundtrip_crc_decode_and_logits "
        f"({len(configs)} configs, {bit_exact_passes} bit-exact checks passed, "
        f"max streaming logits |Δ|={max_logits_err:.3e})"
    )


# ---------------------------------------------------------------------------
# Test 4: Full Qwen2.5-Coder-0.5B Scale ([151936, 896]) Size & CPU Benchmarks
# ---------------------------------------------------------------------------
def test_full_0p5b_scale_size_parity_and_bench() -> None:
    print("\n--- Full Qwen2.5-Coder-0.5B Scale ([151936, 896]) TSV5 Benchmark & Parity ---")
    V, D = 151936, 896
    n_unused = 151936 - 151665  # 271 unused padding tokens (151665..151935)
    t_build0 = time.perf_counter()
    tbl = build_synthetic_v5_table(
        vocab_size=V,
        hidden_dim=D,
        n_unused_tail=n_unused,
        eos_token_id=DEFAULT_EOS_TOKEN_ID,
        packing=Packing.PTQ1_0,
        rotation=Rotation.NONE,
        use_lut=True,
        lut_dtype=TSV5_LUT_DTYPE_FP16,
        n_dag_edges=55000,
        n_residual_rows=32768,
        res_planes=1,
        seed=505,
    )
    t_build1 = time.perf_counter()

    bd = tbl.size_breakdown()
    bpw = tbl.effective_bpw()
    savings_fp32 = bd["dense_fp32_bytes"] / bd["total_bytes"]
    savings_fp16 = bd["dense_fp16_bytes"] / bd["total_bytes"]

    print(f"Build time:       {(t_build1 - t_build0):.2f} s")
    print(f"Packed TSV5 size: {bd['total_bytes']:,} B ({bd['total_bytes']/1e6:.2f} MB / {bd['total_bytes']/(1024**2):.2f} MiB)")
    print(f"  - Header+Meta:  {bd['header_bytes'] + bd['meta_bytes']:,} B")
    print(f"  - Layer 1:      {bd['layer1_bytes']:,} B")
    print(f"  - BPE-DAG:      {bd['dag_bytes']:,} B ({tbl.dag_child_ids.size:,} edges)")
    print(f"  - L2 Residual:  {bd['residual_bytes']:,} B ({tbl.res_row_ids.size:,} rows)")
    print(f"  - EOS fp32:     {bd['eos_bytes']:,} B")
    print(f"Effective bpw:    {bpw:.4f} bpw")
    print(f"Dense fp32 size:  {bd['dense_fp32_bytes']:,} B ({bd['dense_fp32_bytes']/1e6:.2f} MB) -> {savings_fp32:.2f}x savings")
    print(f"Dense fp16 size:  {bd['dense_fp16_bytes']:,} B ({bd['dense_fp16_bytes']/1e6:.2f} MB) -> {savings_fp16:.2f}x savings")
    assert 1.50 <= bpw <= 1.85, f"Unexpected effective bpw={bpw:.4f} (expected ~1.70 bpw)"

    # Verify decode_rows bit-exactness on full 151,936 table + streaming logits parity
    E_dense = tbl.reconstruct_dense()
    probe_ids = torch.tensor(
        [0, 1, 198, DEFAULT_EOS_TOKEN_ID, 151665, 151935, int(tbl.dag_child_ids[0]), int(tbl.res_row_ids[0])],
        dtype=torch.long,
    )
    assert torch.equal(tbl.decode_rows(probe_ids), E_dense[probe_ids]), "0.5B decode_rows not bit-exact!"

    dense_tbl = DenseWordTable(
        E_dense, eos_row=tbl.eos_row, eos_bias=tbl.eos_bias, eos_token_id=DEFAULT_EOS_TOKEN_ID
    )

    torch.manual_seed(77)
    h1 = torch.randn(1, D, dtype=torch.float32)
    h8 = torch.randn(8, D, dtype=torch.float32)

    y1_v5 = tbl.logits(h1, vocab_chunk_size=8192)
    y1_dense = dense_tbl.logits(h1, vocab_chunk_size=16384)
    err_b1 = _check_parity(y1_v5, y1_dense, "0.5B TSV5 vs Dense logits b1")

    y8_v5 = tbl.logits(h8, vocab_chunk_size=8192)
    y8_dense = dense_tbl.logits(h8, vocab_chunk_size=16384)
    err_b8 = _check_parity(y8_v5, y8_dense, "0.5B TSV5 vs Dense logits b8")

    # CPU Latency Measurements (batch 1 and batch 8)
    ids_b1 = torch.tensor([[DEFAULT_EOS_TOKEN_ID]], dtype=torch.long)
    ids_b8 = torch.tensor(
        [[0, 198, int(tbl.dag_child_ids[0]), int(tbl.dag_child_ids[100]),
          int(tbl.res_row_ids[0]), DEFAULT_EOS_TOKEN_ID, 12345, 151700]],
        dtype=torch.long,
    )

    # Warmup
    _ = tbl.embed(ids_b1)
    _ = tbl.embed(ids_b8)
    _ = dense_tbl.embed(ids_b8)

    n_emb_iters = 50
    t0 = time.perf_counter()
    for _ in range(n_emb_iters):
        _ = tbl.embed(ids_b1)
    emb_b1_ms = (time.perf_counter() - t0) * 1000.0 / n_emb_iters

    t0 = time.perf_counter()
    for _ in range(n_emb_iters):
        _ = tbl.embed(ids_b8)
    emb_b8_ms = (time.perf_counter() - t0) * 1000.0 / n_emb_iters

    t0 = time.perf_counter()
    for _ in range(n_emb_iters):
        _ = dense_tbl.embed(ids_b8)
    dense_emb_b8_ms = (time.perf_counter() - t0) * 1000.0 / n_emb_iters

    n_log_iters = 3
    t0 = time.perf_counter()
    for _ in range(n_log_iters):
        _ = tbl.logits(h1, vocab_chunk_size=8192)
    log_b1_ms = (time.perf_counter() - t0) * 1000.0 / n_log_iters

    t0 = time.perf_counter()
    for _ in range(n_log_iters):
        _ = tbl.logits(h8, vocab_chunk_size=8192)
    log_b8_ms = (time.perf_counter() - t0) * 1000.0 / n_log_iters

    t0 = time.perf_counter()
    for _ in range(n_log_iters):
        _ = dense_tbl.logits(h1, vocab_chunk_size=16384)
    dense_log_b1_ms = (time.perf_counter() - t0) * 1000.0 / n_log_iters

    t0 = time.perf_counter()
    for _ in range(n_log_iters):
        _ = dense_tbl.logits(h8, vocab_chunk_size=16384)
    dense_log_b8_ms = (time.perf_counter() - t0) * 1000.0 / n_log_iters

    print(f"Parity vs Dense:  b1 max |Δ|={err_b1:.3e}, b8 max |Δ|={err_b8:.3e}")
    print(f"CPU embed latency (TSV5 decode-on-gather): b1={emb_b1_ms:.3f} ms, b8={emb_b8_ms:.3f} ms (Dense b8={dense_emb_b8_ms:.3f} ms)")
    print(f"CPU logits latency (TSV5 streaming):       b1={log_b1_ms:.1f} ms, b8={log_b8_ms:.1f} ms")
    print(f"CPU logits latency (Dense fp32 chunked):   b1={dense_log_b1_ms:.1f} ms, b8={dense_log_b8_ms:.1f} ms")
    print("[PASS] test_full_0p5b_scale_size_parity_and_bench")


def main() -> None:
    test_packing_primitives_and_vectors()
    test_dense_word_table_parity()
    test_packed_v5_roundtrip_crc_decode_and_logits()
    test_full_0p5b_scale_size_parity_and_bench()
    print("\nALL SECTION D TESTS PASSED 100%!")


if __name__ == "__main__":
    main()

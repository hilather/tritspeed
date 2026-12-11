# TritSpeed Table v5 Binary Format Specification (`TSV5`, Version 1)

**Status:** Proposed v1 binary format (Section D — Word-Table Lookup & Tied-Head Logits)  
**Target:** Pure-ternary tied embedding / LM-head tables (e.g. Qwen2.5-Coder-0.5B `[151936, 896]` at ~1.70 bpw)  
**Endianness:** Strictly **little-endian** for all multi-byte integers and IEEE-754 floats (`fp16`, `fp32`).  
**Alignment:** Header is 128 bytes; every major section starts on an **8-byte aligned** file offset (zero-padded between sections). All spectral band widths and scale group sizes are aligned to **16 elements** (Barnes–Wall `BW_16` alignment).

---

## 1. Design Goals

1. **Zero full-table materialization on gather (`embed`) and streaming tied-head `logits`:**  
   Every active row's Layer 1 byte offset is derived in $O(1)$ from a compact `uint8[vocab_size]` tier map without storing a 1.2 MB offset table on disk. `decode_rows(ids)` unpacks only the requested rows and their bounded-depth hot BPE-DAG ancestors.
2. **Bit-exactness & verifiability:**  
   - Decode of trits, scales, BPE-DAG predictions, and Layer 2 residuals is deterministic and **bit-exact** between `decode_rows(ids)` and `reconstruct_dense()[ids]`.
   - Dual CRC32C checksums (Castagnoli polynomial `0x82F63B78`, matching `ts_crc32c_sw` in `kernels/include/tritspeed_common.h`) protect both the payload and the 128-byte header.
3. **Runtime parameterization (zero hard-coded model constants):**  
   `vocab_size`, `hidden_dim`, `n_bands`, `band_widths`, `n_tiers`, `tier_band_planes` (`0, 1, 2, 3, ...`), `tier_band_group_size`, `packing` (`TS_PACK_2BIT` or `TS_PACK_PTQ1_0`), and `rotation` (`NONE`, `SIGNED_R128`, `PLAIN_H128`) are all runtime header/metadata fields.
4. **Acyclic BPE-Merge DAG by construction:**  
   Every hot-parent edge `(child, left, right)` strictly enforces `tier[left] < tier[child]` and `tier[right] < tier[child]`, guaranteeing a DAG of depth $\le \text{n\_tiers} - 1$.
5. **Exact FP32 EOS overlay:**  
   Optional exact `fp32` `eos.row [hidden_dim]` and `fp32` scalar `eos.bias` match `t05/eos_row.py` semantics for `eos_token_id` (default `151643`).

---

## 2. File Layout Overview

```text
+-----------------------------------------------------------------------+
| Offset 0:        Section 0 — TSV5 File Header (128 bytes, fixed)      |
+-----------------------------------------------------------------------+
| meta_offset:     Section 1 — Tier & Band Metadata + Row Tier Map      |
+-----------------------------------------------------------------------+
| layer1_offset:   Section 2 — Layer 1 Pure-Ternary Payload (BW_16)     |
+-----------------------------------------------------------------------+
| dag_offset:      Section 3 — Hot-Parent BPE-Merge DAG Table (opt.)    |
+-----------------------------------------------------------------------+
| residual_offset: Section 4 — Decoupled 2nd Residual Layer (opt.)      |
+-----------------------------------------------------------------------+
| eos_offset:      Section 5 — Exact FP32 eos.row & eos.bias (opt.)     |
+-----------------------------------------------------------------------+
```

All section offsets (`meta_offset`, `layer1_offset`, `dag_offset`, `residual_offset`, `eos_offset`) are **8-byte aligned**; an absent optional section sets its offset to `0`.

---

## 3. Section 0 — File Header (`128` bytes, `<8sIIIIHHIBBBBBBBBHHfffQQQQQQIIIIQ`)

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0` | 8 | `char[8]` | `magic` | Exact ASCII bytes `"TSV50001"` |
| `8` | 4 | `uint32` | `version` | Format version (`1`) |
| `12` | 4 | `uint32` | `header_bytes` | Header size in bytes (`128`) |
| `16` | 4 | `uint32` | `vocab_size` | Vocabulary size $V$ (e.g. `151936`) |
| `20` | 4 | `uint32` | `hidden_dim` | Embedding dimension $D$ (e.g. `896`, must satisfy $D = \sum_b \text{band\_widths}[b]$) |
| `24` | 2 | `uint16` | `n_bands` | Number of spectral bands $B$ (default `10`, max `32`) |
| `26` | 2 | `uint16` | `n_tiers` | Number of active importance tiers $T$ (default `24`, max `255`; tier `255` = unused/zeroed sentinel) |
| `28` | 4 | `uint32` | `eos_token_id` | EOS token ID (default `151643`, or `0xFFFFFFFF` if disabled) |
| `32` | 1 | `uint8` | `has_eos_row` | `1` if FP32 `eos.row [D]` is present in Section 5, else `0` |
| `33` | 1 | `uint8` | `has_eos_bias` | `1` if FP32 scalar `eos.bias` is present in Section 5, else `0` |
| `34` | 1 | `uint8` | `has_dag` | `1` if Section 3 (BPE-merge DAG) is present, else `0` |
| `35` | 1 | `uint8` | `has_residual_layer` | `1` if Section 4 (2nd residual ternary layer) is present, else `0` |
| `36` | 1 | `uint8` | `packing` | Layer 1 packing (`ts_packing_t`): `0` = `TS_PACK_2BIT`, `1` = `TS_PACK_PTQ1_0` |
| `37` | 1 | `uint8` | `rotation` | Basis rotation (`ts_rotation_t`): `0` = `NONE`, `1` = `SIGNED_R128`, `2` = `PLAIN_H128` |
| `38` | 1 | `uint8` | `scale_lut_dtype` | LUT element dtype when bit 0 of `flags` is set: `0` = `fp32`, `1` = `fp16` |
| `39` | 1 | `uint8` | `flags` | Bitmask (see below) |
| `40` | 2 | `uint16` | `scale_lut_entries` | Entries per tier in `tier_scale_lut` (e.g. `256` for 8-bit, `32` for 5-bit; `0` if analytic log grid only) |
| `42` | 2 | `uint16` | `max_planes` | Maximum balanced-ternary planes across all `(tier, band)` cells |
| `44` | 4 | `float32` | `scale_log_base` | Analytic log-grid base $b$ (e.g. $e \approx 2.7182818$ or $2.0$) |
| `48` | 4 | `float32` | `scale_min` | Analytic log-grid minimum exponent $\ell_{\min}$ |
| `52` | 4 | `float32` | `scale_step` | Analytic log-grid step $\Delta\ell$ |
| `56` | 8 | `uint64` | `meta_offset` | 8-byte aligned offset to Section 1 (`128`) |
| `64` | 8 | `uint64` | `layer1_offset` | 8-byte aligned offset to Section 2 |
| `72` | 8 | `uint64` | `dag_offset` | 8-byte aligned offset to Section 3 (`0` if `has_dag == 0`) |
| `80` | 8 | `uint64` | `residual_offset` | 8-byte aligned offset to Section 4 (`0` if `has_residual_layer == 0`) |
| `88` | 8 | `uint64` | `eos_offset` | 8-byte aligned offset to Section 5 (`0` if `has_eos_row == 0 && has_eos_bias == 0`) |
| `96` | 8 | `uint64` | `total_file_bytes` | Exact total file size in bytes |
| `104` | 4 | `uint32` | `n_dag_edges` | Number of entries in Section 3 (`0` if `has_dag == 0`) |
| `108` | 4 | `uint32` | `n_residual_rows` | Number of rows in Section 4 (`0` if `has_residual_layer == 0`) |
| `112` | 4 | `uint32` | `payload_crc32c` | CRC32C of bytes `[header_bytes .. total_file_bytes)` |
| `116` | 4 | `uint32` | `crc32c` | CRC32C of header bytes `[0 .. 116)` (transitively covers `payload_crc32c` and entire file) |
| `120` | 8 | `uint64` | `reserved` | Must be `0` in version 1 |

### `flags` Bitmask (Byte 39)

| Bit | Mask | Name | Meaning |
|---:|---|---|---|
| 0 | `0x01` | `HAS_TIER_SCALE_LUT` | Explicit per-tier `tier_scale_lut [n_tiers, scale_lut_entries]` is stored in Section 1. If `0`, scales are evaluated analytically: $s(0) = 0$, $s(i) = \text{scale\_log\_base}^{\,\text{scale\_min} + (i - 1)\cdot\text{scale\_step}}$ for $i \ge 1$. |
| 1 | `0x02` | `HAS_TIER_BAND_GAINS` | Per-tier-per-band `float16[n_tiers, n_bands]` cold Bussgang gains stored in Section 1. If `0`, gains default to `1.0`. |
| 2 | `0x04` | `HAS_GLOBAL_MEAN` | Shared `float16[hidden_dim]` mean vector stored in Section 1 and added to active rows (`row_tier < n_tiers`). |
| 3 | `0x08` | `HAS_CUSTOM_ROT_SIGNS` | Custom `int8[128]` sign vector stored in Section 1 (when `rotation == SIGNED_R128`). If `0` and `rotation == SIGNED_R128`, stock `TS_R128_SIGNS_I8` (`sha256` prefix `9131a05cc39c8ea0`) is used. |

---

## 4. Section 1 — Tier & Band Metadata (`meta_offset`)

Stored sequentially with no internal padding:

1. `band_widths`: `uint16[n_bands]`  
   Default 10-band split for $D = 896$: `[16, 16, 32, 64, 128, 128, 128, 128, 128, 128]`.  
   **Invariant:** Every `band_widths[b] > 0`, `band_widths[b] % 16 == 0` (`BW_16` alignment), and $\sum_{b=0}^{B-1} \text{band\_widths}[b] = D$.
2. `tier_band_planes`: `uint8[n_tiers, n_bands]`  
   Number of balanced-ternary planes $p \in \{0, 1, 2, \dots, \text{max\_planes}\}$ for `(tier, band)`.
   - $p = 0$ marks a **skipped zero band** (0 bytes stored in Layer 1 — e.g. cold tiers dropping high spectral bands).
   - $p \ge 1$ encodes integer balanced-ternary coordinates $q \in [-(3^p - 1)/2,\, +(3^p - 1)/2]$ via $q = \sum_{k=0}^{p-1} 3^k \, t_k$ with $t_k \in \{-1, 0, +1\}$.
3. `tier_band_group_size`: `uint16[n_tiers, n_bands]`  
   Scale group size $g_{t,b}$ for `(tier, band)`.
   - When `tier_band_planes[t, b] == 0`, `g_{t,b}` must be `0`.
   - When `tier_band_planes[t, b] > 0`, `g_{t,b} > 0`, `g_{t,b} % 16 == 0`, and `band_widths[b] % g_{t,b} == 0`.
   - Number of scale groups in cell `(t, b)`: $G_{t,b} = \text{band\_widths}[b] / g_{t,b}$.
4. `tier_band_scale_bits`: `uint8[n_tiers, n_bands]`  
   Quantization bit-width $s_{t,b} \in \{0, 1, \dots, 8\}$ of the log-grid scale index (e.g. `8` for hot tiers `0..9`, `5` or `6` for cold tiers `10..23`, `0` when skipped). Every stored `uint8` scale index in `(t, b)` satisfies $0 \le \text{idx} < 2^{s_{t,b}}$.
5. `tier_scale_lut` *(only if `flags & 0x01`)*:  
   `float32[n_tiers, scale_lut_entries]` (`scale_lut_dtype == 0`) or `float16[n_tiers, scale_lut_entries]` (`scale_lut_dtype == 1`).  
   By convention `tier_scale_lut[t, 0] == 0.0` (exact zero group scale).
6. `tier_band_gains` *(only if `flags & 0x02`)*:  
   `float16[n_tiers, n_bands]` — per-tier-per-band cold Bussgang gain (e.g. `1.0` for hot tiers, `[1.0, 1.10]` for shrunk cold bands).
7. `global_mean` *(only if `flags & 0x04`)*:  
   `float16[hidden_dim]` — shared row mean vector added to active rows (`row_tier[r] < n_tiers`).
8. `rot_signs` *(only if `flags & 0x08`)*:  
   `int8[128]` — sign vector with entries in `{-1, +1}`.
9. `row_tier`: `uint8[vocab_size]`  
   Tier assignment for each vocabulary row $r \in \{0, \dots, V - 1\}$:
   - `0 .. n_tiers - 1`: active row in that tier (tier `0` = hottest, tier `n_tiers - 1` = coldest).
   - `255` (`0xFF`): zeroed / unused padding token (e.g. Qwen2.5-Coder-0.5B unused slots `151665..151935`), occupying **0 bytes** in Layer 1.

---

## 5. Section 2 — Layer 1 Pure-Ternary Payload (`layer1_offset`)

### 5.1 Packing Formats (Conforming to `tritspeed_common.h`)

Let $W$ be a `BW_16`-aligned band width ($W \bmod 16 = 0$) and $t[0..W-1] \in \{-1, 0, +1\}$ be one ternary plane:

- **`TS_PACK_2BIT` (`packing = 0`):**  
  Exactly $W / 4$ bytes per plane (`2.000` bits/trit).  
  `code = trit + 1` $\in \{0, 1, 2\}$ (code `3` never occurs). Byte $j$ packs trits `4j, 4j+1, 4j+2, 4j+3` in bits `0–1, 2–3, 4–5, 6–7`.

- **`TS_PACK_PTQ1_0` (`packing = 1`):**  
  - When $W \bmod 128 = 0$: $(W / 128) \times 26$ bytes per plane (`1.625` bits/trit). Each 128-trit block uses the exact `PTQ1_0` stage layout from `pilot-0.5b/pack_5trit.py` and `ts_block_ptq1_0_t.qs`:
    - bytes `0..15`: trits `0..79` as 16 lanes $\times$ 5 base-3 digits (stride 16)
    - bytes `16..23`: trits `80..119` as 8 lanes $\times$ 5 base-3 digits (stride 8)
    - bytes `24..25`: trits `120..127` as 2 lanes $\times$ 4 base-3 digits (stride 2)
  - When $W \bmod 128 \ne 0$ (e.g. $W \in \{16, 32, 64\}$): $\lceil W / 5 \rceil$ bytes (`16 -> 4 B`, `32 -> 7 B`, `64 -> 13 B`), packing $\lfloor W / 5 \rfloor$ contiguous 5-trit bytes followed by 1 byte for the remaining $d = W \bmod 5$ trits.
  - Every lane byte encodes its base-3 integer $v = \sum_{i=0}^{d-1} (t_i + 1) \cdot 3^{d - 1 - i}$ as:
    $$\text{code} = \left\lfloor \frac{v \cdot 256 \cdot 3^{5 - d} + 242}{243} \right\rfloor \in [0, 255]$$
    so decoding digit $i \in \{0, \dots, d-1\}$ is **multiply-shift only** (bit-exact for all $d \in \{1, 2, 3, 4, 5\}$):
    $$t_i = \left(\left((\text{code} \cdot 3^i) \mathbin{\&} 255\right) \cdot 3 \gg 8\right) - 1$$

Let $\text{packed\_bytes}(W, \text{packing})$ denote this byte count per plane.

### 5.2 Deterministic Row Offsets & Per-Row Byte Layout

For each tier $t \in \{0, \dots, T-1\}$ and band $b \in \{0, \dots, B-1\}$:

$$\text{cell\_bytes}(t, b) = \begin{cases} 0 & \text{if } p_{t,b} = 0 \\ G_{t,b} + p_{t,b} \cdot \text{packed\_bytes}(W_b, \text{packing}) & \text{if } p_{t,b} > 0 \end{cases}$$

$$\text{tier\_row\_bytes}[t] = \sum_{b=0}^{B-1} \text{cell\_bytes}(t, b), \qquad \text{tier\_row\_bytes}[255] = 0$$

Rows are stored contiguously in vocabulary order $r = 0, 1, \dots, V - 1$. At load time, the reader computes `row_offsets[0] = 0` and `row_offsets[r + 1] = row_offsets[r] + tier_row_bytes[row_tier[r]]` in one vectorized prefix sum, yielding $O(1)$ random access for `decode_rows` and contiguous slices for streaming `logits`.

Inside row $r$ (of active tier $t = \text{row\_tier}[r]$), active bands ($p_{t,b} > 0$) appear in ascending band order $b = 0, \dots, B-1$:

```text
Band b (if p_{t,b} > 0):
  scale_idx[0 .. G_{t,b}-1]         : uint8[G_{t,b}]
  plane_0_packed                    : uint8[packed_bytes(W_b, packing)]
  plane_1_packed                    : uint8[packed_bytes(W_b, packing)]  (if p >= 2)
  ...
  plane_{p-1}_packed                : uint8[packed_bytes(W_b, packing)]
```

### 5.3 Layer 1 Dequantization Equation (FP32)

For element $j \in [0, W_b)$ in group $g = \lfloor j / g_{t,b} \rfloor$ of active band $b$:

$$q_{r,b}[j] = \sum_{k=0}^{p_{t,b}-1} 3^k \, t_{r,b,k}[j]$$

$$E^{(1)}_{\text{base}}[r, c_b + j] = q_{r,b}[j] \cdot \text{fp32}\!\left(s(t, \text{scale\_idx}[g])\right) \cdot \text{fp32}\!\left(\text{gain}[t, b]\right) + \text{fp32}\!\left(\text{global\_mean}[c_b + j]\right)$$

For unused padding rows (`row_tier[r] == 255`), $E^{(1)}_{\text{base}}[r, :] = \mathbf{0}$.

---

## 6. Section 3 — Hot-Parent BPE-Merge DAG Table (`dag_offset`, optional)

Present iff `has_dag == 1`. Contains `n_dag_edges` fixed-width **16-byte** records (`<IIIHH`), **strictly sorted in ascending order of `child_id`** (no duplicate `child_id`):

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0` | 4 | `uint32` | `child_id` | Child token ID ($< V$) |
| `4` | 4 | `uint32` | `left_parent_id` | Left BPE parent token ID ($< V$) |
| `8` | 4 | `uint32` | `right_parent_id` | Right BPE parent token ID ($< V$) |
| `12` | 2 | `float16` | `alpha_left_f16` | Left parent weight $\alpha_L$ (IEEE-754 fp16) |
| `14` | 2 | `float16` | `alpha_right_f16` | Right parent weight $\alpha_R$ (IEEE-754 fp16) |

### Acyclicity Invariant (Enforced on Save & Load)

For every record:
- $\text{row\_tier}[\text{child\_id}] < T$ (not unused)
- $\text{row\_tier}[\text{left\_parent\_id}] < \text{row\_tier}[\text{child\_id}]$
- $\text{row\_tier}[\text{right\_parent\_id}] < \text{row\_tier}[\text{child\_id}]$

Because tier strictly decreases along every parent edge, the graph is **strictly acyclic** with maximum chain depth $\le T - 1$.

### Closed-Loop Reconstruction Semantics (FP32)

Evaluated in strictly ascending order of `row_tier[child_id]`:

$$E^{(1)}[\text{child}] = E^{(1)}_{\text{base}}[\text{child}] + \Big(\text{fp32}(\alpha_L) \cdot E^{(1)}[\text{left}] + \text{fp32}(\alpha_R) \cdot E^{(1)}[\text{right}]\Big)$$

For any row without a DAG entry, $E^{(1)}[r] = E^{(1)}_{\text{base}}[r]$. Because `decode_rows(ids)` resolves the transitive ancestor closure of `ids` in the exact same ascending-tier order and fp32 parenthesization, `decode_rows(ids)` is **bit-exact** with `reconstruct_dense()[ids]`.

---

## 7. Section 4 — Decoupled 2nd Residual Ternary Layer (`residual_offset`, optional)

Present iff `has_residual_layer == 1`. Stores $E^{(2)}_q$ on the $K = \text{n\_residual\_rows}$ highest-damage rows in a sparse CSR / sorted-index layout:

### 7.1 Residual Sub-Header (`16` bytes, `<IBBHQ`)

| Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0` | 4 | `uint32` | `n_rows` | Number of residual rows $K$ (matches header `n_residual_rows`) |
| `4` | 1 | `uint8` | `residual_planes` | Planes per active residual band ($p^{(2)} \ge 1$, default `1`) |
| `5` | 1 | `uint8` | `residual_packing` | Packing (`ts_packing_t`: `0` = 2-bit, `1` = `PTQ1_0`) |
| `6` | 2 | `uint16` | `residual_group_size` | Group size (`0` = one fp16 scale per band; else `gs` clamped to $\min(\text{gs}, W_b)$ with `gs % 16 == 0` and $W_b \bmod \text{gs}_{\text{eff}} = 0$) |
| `8` | 8 | `uint64` | `payload_bytes` | Exact length in bytes of the residual payload blob |

### 7.2 Sorted Sparse Index & Payload

1. `row_ids`: `uint32[K]` — strictly ascending vocabulary row IDs ($< V$).
2. `band_masks`: `uint32[K]` — bit $b$ is `1` iff band $b$ carries a residual for `row_ids[i]`.
3. `row_data_offsets`: `uint32[K + 1]` — byte offsets into the residual payload blob (`row_data_offsets[0] == 0`, `row_data_offsets[K] == payload_bytes`).
4. `payload`: `uint8[payload_bytes]` — for each entry $i \in [0, K)$ and each band $b$ in ascending order with `(band_masks[i] >> b) & 1`:
   - `scales_f16`: `float16[G^{(2)}_b]`
   - `packed_trits`: `uint8[residual_planes * packed_bytes(W_b, residual_packing)]`

### 7.3 Additive Decoupled Reconstruction

$$E_q[r] = E^{(1)}[r] + E^{(2)}_q[r]$$

$E^{(2)}_q$ is decoupled from the BPE-DAG (it does **not** propagate into DAG children). If `rotation != NONE`, the full reconstructed row in unrotated space is $E_{\text{unrot}}[r] = E_q[r] \cdot R^\top$, where $R = \text{diag}(s) H_{128} / \sqrt{128}$ (`SIGNED_R128`) or $R = H_{128} / \sqrt{128}$ (`PLAIN_H128`).

---

## 8. Section 5 — Optional Exact FP32 EOS Row & Bias (`eos_offset`, optional)

Present iff `has_eos_row == 1` or `has_eos_bias == 1`:

1. `eos_row` *(if `has_eos_row == 1`)*: `float32[hidden_dim]` — exact unrotated fp32 vector for `eos_token_id` (default `151643`).
2. `eos_bias` *(if `has_eos_bias == 1`)*: `float32` scalar (4 bytes).

### Exact Runtime Semantics (Matching `t05/eos_row.py` & `t05/common.py`)

- **Embedding lookup (`embed`):**  
  When `override_embed_eos=True` (default for tied tables), token `eos_token_id` returns exact `eos_row`. `eos_bias` is **never** applied to embeddings.
- **Tied-head logits (`logits`):**  
  1. Compute base logits for all tokens in fp32 (when `rotation != NONE`, rotate `hidden` once: $h_{\text{rot}} = h R$, then compute $h_{\text{rot}} E_q^\top$ directly in rotated space).
  2. If `has_eos_row == 1`, overwrite column `eos_token_id` with exact unrotated fp32 dot product:
     $$\text{logits}[\dots, \text{eos\_token\_id}] = \langle h_{\text{fp32}},\, \text{eos\_row}_{\text{fp32}} \rangle$$
  3. If `has_eos_bias == 1`, add `eos_bias` in fp32:
     $$\text{logits}[\dots, \text{eos\_token\_id}] \mathrel{+}= \text{eos\_bias}_{\text{fp32}}$$

---

## 9. Exact Size & Bits-Per-Weight (`bpw`) Accounting

For a vocabulary of size $V$ and hidden dimension $D$ ($P = V \cdot D$ total parameters):

$$\text{TotalBytes} = 128 + B_{\text{meta}} + B_{\text{L1,trits}} + B_{\text{L1,scales}} + B_{\text{DAG}} + B_{\text{L2}} + B_{\text{EOS}} + B_{\text{align}}$$

$$\text{Effective bpw} = \frac{8 \cdot \text{TotalBytes}}{V \cdot D}$$

Where (with $N_t$ rows in tier $t$, $V_{\text{unused}}$ zeroed rows in tier `255`, $E$ DAG edges, and $K$ residual rows):
- $B_{\text{meta}} = 2B + 4TB + L_{\text{lut}} + 2TB_{\text{gain}} + 2D_{\text{mean}} + V$
- $B_{\text{L1,trits}} = \sum_{t=0}^{T-1} N_t \sum_{b: p_{t,b} > 0} p_{t,b} \cdot \text{packed\_bytes}(W_b, \text{packing})$
- $B_{\text{L1,scales}} = \sum_{t=0}^{T-1} N_t \sum_{b: p_{t,b} > 0} G_{t,b}$
- $B_{\text{DAG}} = 16 \cdot E$
- $B_{\text{L2}} = 16 + 12K + 4 + \sum_{i=0}^{K-1} \sum_{b \in \text{mask}_i} \left(2 G^{(2)}_b + p^{(2)} \cdot \text{packed\_bytes}(W_b, \text{packing}^{(2)})\right)$
- $B_{\text{EOS}} = 4D \cdot \mathbb{I}[\text{has\_eos\_row}] + 4 \cdot \mathbb{I}[\text{has\_eos\_bias}]$

### Worked Reference Budget: Qwen2.5-Coder-0.5B (`[151936, 896]`, `PTQ1_0`)

Parameters: $V = 151{,}936$ ($V_{\text{unused}} = 271$ padding tokens `151665..151935`), $D = 896$, $P = 136{,}134{,}656$ weights, 10 bands `[16, 16, 32, 64, 128×6]`, 24 geometric importance tiers (hot tiers 4–2 planes, mid tiers 2–1 planes, cold tail bands skipped), `fp16` 256-entry per-tier scale LUT, $E = 55{,}000$ hot-parent BPE-DAG edges, $K = 32{,}768$ Layer 2 residual rows (1-plane `PTQ1_0` on Bands `0..7`), and exact fp32 `eos.row` + `eos.bias`:

| Component | Exact Bytes | Share (MB) | Effective bpw |
|---|---:|---:|---:|
| Header (`128 B`) + Tier/Band Metadata + `row_tier` | `167,604` | `0.17 MB` | `0.0098 bpw` |
| Layer 1 Packed Ternary Trits (`PTQ1_0`, `BW_16`) | `21,420,442` | `21.42 MB` | `1.2588 bpw` |
| Layer 1 Log-Grid Scale Indices (`uint8`) | `1,122,714` | `1.12 MB` | `0.0660 bpw` |
| Hot-Parent BPE-Merge DAG (`55,000 × 16 B`) | `880,000` | `0.88 MB` | `0.0517 bpw` |
| Decoupled Layer 2 Residual (`32,768` rows) | `5,242,900` | `5.24 MB` | `0.3081 bpw` |
| Exact FP32 `eos.row [896]` + `eos.bias` | `3,588` | `0.004 MB` | `0.0002 bpw` |
| **Total `TSV5` Packed Table** | **`28,837,248`** | **`28.84 MB` (`27.50 MiB`)** | **`1.6946 bpw`** |
| Dense FP16 Reconstruction (`[151936, 896]`) | `272,269,312` | `272.27 MB` (`259.66 MiB`) | `16.0000 bpw` (`9.44×` larger) |
| Dense FP32 Reconstruction (`[151936, 896]`) | `544,538,624` | `544.54 MB` (`519.31 MiB`) | `32.0000 bpw` (**`18.88×` savings**) |

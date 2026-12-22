# Reading Bridge — Stage 1 Measurement Harness & Cross-Engine State Converter

**Measurement first (zero training).** Stage 2 bridge training (`hilather/ternary-recovery` `tools/qwen4-twinplane-lora/reading_bridge.py`) is **strictly gated** on Stage 1 results: only train a bridge if plain copy `(ii)`, tail re-read `(iii)`, and KV-only / DroidSpeak selective recomputation `(iv)`/`(vi)` all fall short of native reading `(i)`.

## 1. Exact Engine Layout Differences Handled by `state_io.py`

Before copying any saved reading between Dell/Mac (`tritspeed` / `llama.cpp`) and phone (`tritspeed-android` PR #27 `TFSTATE1`), `state_io.py` performs an exact, round-trip-verified format conversion:

| Component | `tritspeed` (`llama.cpp` `llama_memory_hybrid_idx`) | `tritspeed-android` (`TFSTATE1` PR #27) | Exact Conversion |
|---|---|---|---|
| Container & integrity | `GGSN` v11 (`arch_str`) or `GGSQ` v4 | 88-byte `StateHeader` + IEEE CRC32 | Parse/verify CRC32; preserve PR #27 exact wire layout |
| **GDN Recurrent State (`S`)** | FP32, **`[H_v=32, S_v=128, S_k=128]`** (`k_idx` innermost), llama.cpp tiled V-heads | FP32, `(2 if has_mtp else 1)` banks × **`[H_v=32, S_k=128, S_v=128]`** (`v_idx` innermost), HF grouped V-heads | **128×128 per-head transpose** + tiled ↔ grouped V-head permutation (bit-exact FP32 round-trip!) |
| **GDN Conv1d (`r_l` / `b_conv`)** | FP32, **`[CH=8192, 3]`** (`tap` innermost), tiled V-heads | BF16 (`u16`), `(5 if has_mtp else 1)` banks × **`[3, CH=8192]`** (`CH` innermost), HF grouped V-heads | Transpose `[CH, 3] <-> [3, CH]` + V-head permutation + FP32 ↔ BF16 (RNE) |
| **Full-Attn KV (layers 3, 7, ..., 39)** | F16 / BF16 / F32 / Q8_0 (optional `v_trans=1`) | BF16 (`u16`), `[pos, NKV=2, HD=256]` | Dequantize/untranspose + FP32 ↔ BF16 |
| **QSA Indexer (`mem_idx`)** | Optional `llama_kv_cache` suffix (`state_read` marks stale & rebuilds pool) | Not serialized separately | Preserved on `llama <-> llama`; cleanly omitted on `TFSTATE1 -> llama` |
| **PLE / MTP / Hidden (`p_l`, `b_h`, `b_ple_tail`)** | Optional FP32 `p_l` per recurrent layer | BF16 `b_h`, `b_ple_tail`, optional MTP `b_kc`/`b_vc`/`b_saved_h`, `b_undo` | Preserved on `TFSTATE1` round-trip; zero-initialized when originating from `llama.cpp` |

> **PR #27 compatibility guarantee:** `serialize_tfstate1` emits strictly PR #27-compliant 88-byte headers + exact buffer ordering + IEEE CRC32 so `vk_engine.zig::loadState` accepts converted states verbatim (with caller-supplied target `sig`/`shape`).

## 2. Stage 1 Conditions & Metrics

Both directions are evaluated:
- `twinplane -> one-plane` (Dell/Mac reads, phone continues)
- `one-plane -> twinplane` (phone reads, Dell/Mac continues)

Conditions per question (thinking `off` and `high`):

| Condition | ID | Description | Expected / Purpose |
|---|---|---|---|
| **Condition 0 (Preflight)** | **`cond_0_identity_roundtrip`** | **Identity Round-Trip (`llama.cpp -> TFSTATE1 -> llama.cpp` on the same build A)**: parse build A's native `llama.cpp` state, serialize/parse through `tritspeed-android` `TFSTATE1` (CRC32 + layout conversion), convert straight back to `llama.cpp`, reload into the **same build A**, and compare against native A (`cond_i`). | **`KL ≈ 0` (fail-closed gate `< 1e-3`), `answer_agreement == 1.0`, `max_gdn_f32_diff == 0.0`, BF16 KV/conv within tolerance.** Isolates format, 128×128 transpose, V-head permutation, endianness, or CRC bugs from real cross-build expert drift before trusting Conditions `(i)-(vi)`. |
| **(i)** | `i_native_b` | Build B reads the passage natively. | Reference (`KL = 0.0`, `agreement = 1.0`). |
| **(ii)** | `ii_copy_as_is` | Build A reads → state copied (and format-converted if cross-engine) into B as-is. | Tests zero-training plain state transfer. |
| **(iii)** | `iii_copy_reread_tail` | Copy A→B, then B re-reads the last `64` tokens (`--reread-tail`). | Tests cheap tail re-read adaptation. |
| **(iv)** | `iv_copy_kv_only` | Copy ONLY full-attention KV caches (10 layers) from A; B recomputes GDN recurrent states (30 layers). | Directly isolates whether mismatch lives in GDN or full attention. |
| **(v)** | `v_no_passage_floor` | Build B answers with no passage. | Floor baseline (confirms question actually depends on passage state). |
| **(vi)** *(diagnostic)* | `vi_droidspeak_selective` | DroidSpeak selective recomputation of the top-K drifting layers ranked by per-layer KV/GDN cosine & relative L2 drift. | Measures whether recomputing only the highest-drift layers closes the gap. |

> **Fail-closed Condition 0 gate:** The Stage 1 harness runs **Condition 0 (`cond_0_identity_roundtrip`)** automatically as a built-in preflight sanity check. If `KL >= 1e-3`, `answer_agreement < 1.0`, `max_gdn_f32_diff != 0.0`, or BF16 KV/conv round-trip tolerance fails on the same build, `identity_roundtrip_ok` is set to `false`, a warning is emitted, and `stage2_gate` blocks fail-closed (`BLOCKED_IDENTITY_ROUNDTRIP_FAILED`, `should_train_stage2: false`) so converter bugs can never be misread as cross-build expert drift.

Measured outputs:
1. Condition 0 identity round-trip preflight (`identity_roundtrip_ok`, `mean_kl_nats`, `mean_answer_agreement`, `max_gdn_f32_diff`, BF16 KV/conv tolerance).
2. Answer agreement vs condition `(i)` (exact normalized match + token F1 + optional gold accuracy).
3. Forward next-token `KL(native_B || condition)` in nats over the first 256 answer tokens + top-1 agreement.
4. Per-layer KV & GDN cosine/L2 drift profile (and worst-head drift).
5. TTFT after switch (ms) + exact `state_bytes_moved`.
6. Transfer-time vs phone NPU/GPU re-read breakeven table (Spec Risk #3).
7. Automated `stage2_gate` recommendation (`BLOCKED_IDENTITY_ROUNDTRIP_FAILED`, `SHIP_COPY_AS_IS`, `SHIP_TAIL_REREAD`, `SHIP_KV_ONLY_OR_DROIDSPEAK`, or `PROCEED_TO_STAGE2_BRIDGE`).

## 3. Runbook

### 0. Condition 0 — Identity Round-Trip Preflight (`llama.cpp -> TFSTATE1 -> llama.cpp`, Same Build)

**Always run Condition 0 first** before trusting any cross-build Conditions `(i)-(vi)`. Because both native reading and round-tripped reading run on the **same build A** (zero weight/expert difference), any non-trivial KL (`>= 1e-3`) or GDN FP32 diff (`!= 0.0`) immediately pinpoints a format, 128×128 transpose, V-head permutation, endianness, or precision bug rather than real cross-build expert drift:

```bash
# Quick mock sanity check (no weights needed; exits 0 iff identity_roundtrip_ok == true)
python3 -B tools/reading_bridge/reading_bridge_harness.py identity-roundtrip \
  --backend mock \
  --out /tmp/reading_bridge_cond0_mock.json

# Live build A verification (`llama-server` with `--slot-save-path /tmp/rb_slots`)
mkdir -p /tmp/rb_slots
python3 -B tools/reading_bridge/reading_bridge_harness.py identity-roundtrip \
  --backend llama-server \
  --url http://127.0.0.1:8081 \
  --build-name twinplane \
  --slot-save-dir /tmp/rb_slots \
  --items-jsonl /path/to/local_eval_items.jsonl \
  --kl-tokens 256 \
  --max-kl 1e-3 \
  --out /tmp/reading_bridge_cond0_dell.json
```

Expected Condition 0 output: `identity_roundtrip_ok: true`, `mean_kl_nats ≈ 0.0 (< 1e-3)`, `mean_answer_agreement: 1.0`, `max_gdn_f32_diff: 0.0`, `kv_within_bf16_tol: true`, `conv_within_bf16_tol: true`.

### A. Quick Dry-Run / Smoke Verification (Mock Backend, No Weights Needed)

Runs Condition 0 preflight + bidirectional Conditions `(i)-(vi)`:

```bash
python3 -B tools/reading_bridge/reading_bridge_harness.py run \
  --backend mock \
  --out /tmp/reading_bridge_stage1_mock.json
```

### B. Dell / Mac Measurement (`tritspeed` `llama-server`)

Start two `llama-server` instances with `--slot-save-path /tmp/rb_slots` — one serving `twinplane` (e.g. port `8081`) and one serving the `one-plane` build (e.g. port `8082`). `run` executes Condition 0 preflight automatically before evaluating Conditions `(i)-(vi)`:

```bash
mkdir -p /tmp/rb_slots
python3 -B tools/reading_bridge/reading_bridge_harness.py run \
  --backend llama-server \
  --twinplane-url http://127.0.0.1:8081 \
  --oneplane-url  http://127.0.0.1:8082 \
  --slot-save-dir /tmp/rb_slots \
  --items-jsonl /path/to/local_eval_items.jsonl \
  --reread-tail 64 \
  --kl-tokens 256 \
  --out /tmp/reading_bridge_stage1_dell.json
```

> Never commit private eval JSONL files to git or copy raw eval prompt text into shared folders.

### C. Cross-Device Phone Measurement (`tritspeed` ↔ `tritspeed-android` PR #27)

1. Save a reading on Dell/Mac (`llama-server` slot save → `state_dell.ggsn`), then convert to PR #27 `TFSTATE1` for the phone's target `sig`/`shape`:
   ```bash
   python3 -B tools/reading_bridge/reading_bridge_harness.py convert \
     --direction llama-to-tfstate1 \
     --src state_dell.ggsn \
     --dst state_phone.tfstate1 \
     --target-sig 0x<PHONE_SIG> \
     --target-shape 0x<PHONE_SHAPE>
   ```
2. Push to the phone and load via PR #27's CLI hook (`TF_VK_STATE_LOAD=/data/local/tmp/state_phone.tfstate1`), timing `adb push` + load + first token.
3. For the reverse direction (`one-plane -> twinplane`), save on phone with `TF_VK_STATE_SAVE=/data/local/tmp/from_phone.tfstate1`, pull, convert via `--direction tfstate1-to-llama`, and inspect per-layer drift:
   ```bash
   python3 -B tools/reading_bridge/reading_bridge_harness.py profile-drift \
     --state-a from_phone.tfstate1 --format-a tfstate1 \
     --state-b state_dell.ggsn     --format-b llama \
     --out /tmp/drift_profile.json
   ```

## 4. Transfer Time vs Phone NPU Re-Read Breakeven (Spec Risk #3)

For a 4,800-token document on Qwen4-35B-A3B (`~243 MB` saved state):
- **Phone NPU re-read** (~75 tok/s): **~64.0 s**
- **Phone GPU re-read** (~35 tok/s): **~137.1 s**
- **State transfer + load (243 MiB):**
  - At 50 MB/s (slow Wi-Fi): `~4.9 s` transfer (**~13× faster** than NPU re-read)
  - At 100 MB/s (Wi-Fi 6 / USB 2.0-3.0): `~2.4 s` transfer (**~26× faster** than NPU re-read)
  - At 300 MB/s (USB 3.x / Wi-Fi 6E): `~0.8 s` transfer (**~79× faster** than NPU re-read)
- **Short prompts (< 500 tokens):** GDN state alone is fixed at `30 × 32 × 128 × 128 × 4 B = 60 MiB` (or `120 MiB` with 2 MTP banks) regardless of prompt length! At 50 MB/s over Wi-Fi, transferring 120 MiB takes `~2.4 s` vs `~6.7 s` NPU re-read at 500 tokens, and loses below `~180` tokens. Always check `transfer_vs_reread_breakeven` in the JSON report for your prompt length and link bandwidth.

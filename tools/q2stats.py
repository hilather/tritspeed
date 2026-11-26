#!/usr/bin/env python3
"""Count Q2_0 facts in a GGUF (spec §2 M0 checks): code 11 (+2) occurrences, how often the two 64-blocks of a
128-group carry the same fp16 scale bits, zero scales, and row/width divisibility for R=4/8 repack.
Q2_0 block = 18 bytes: fp16 d, then 16 bytes of 2-bit codes (ggml-common.h block_q2_0). Usage:
  q2stats.py MODEL.gguf [--json out.json]   (needs numpy + gguf-py from the pinned llama.cpp on PYTHONPATH)"""
import argparse, json, sys
import numpy as np
from gguf import GGUFReader

Q2_0 = 42  # GGML_TYPE_Q2_0 at the pin (spec §2: 402 tensors of type 42)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("gguf"); ap.add_argument("--json")
    a = ap.parse_args()
    r = GGUFReader(a.gguf, "r")
    tot = dict(tensors=0, weights=0, code0=0, code1=0, code2=0, code3=0, blocks=0, zero_scale_blocks=0,
               pairs=0, pairs_equal=0, rows_mod4=0, rows_mod8=0, width_mod64=0, width_mod128=0)
    per = []
    for t in r.tensors:
        if int(t.tensor_type) != Q2_0: continue
        ne0, ne1 = int(t.shape[0]), int(np.prod(t.shape[1:]))  # gguf shape is ggml order (ne0 = row width)
        raw = np.asarray(t.data).reshape(-1).view(np.uint8)
        nb = ne0 // 64
        blk = raw.reshape(ne1, nb, 18)
        d = blk[:, :, 0:2].copy().view(np.uint16).reshape(ne1, nb)
        qs = blk[:, :, 2:18]
        codes = np.stack([(qs >> s) & 3 for s in (0, 2, 4, 6)], axis=-1)
        cnt = np.bincount(codes.reshape(-1), minlength=4)
        pe = (d[:, 0:nb - nb % 2:2] == d[:, 1:nb - nb % 2:2])
        zero = int(np.count_nonzero((d & 0x7fff) == 0))
        row = dict(name=t.name, ne0=ne0, ne1=ne1, code3=int(cnt[3]), pairs=int(pe.size), pairs_equal=int(pe.sum()),
                   zero_scale_blocks=zero)
        per.append(row)
        tot["tensors"] += 1; tot["weights"] += ne0 * ne1; tot["blocks"] += ne1 * nb
        for c in range(4): tot[f"code{c}"] += int(cnt[c])
        tot["pairs"] += int(pe.size); tot["pairs_equal"] += int(pe.sum()); tot["zero_scale_blocks"] += zero
        tot["rows_mod4"] += int(ne1 % 4 == 0); tot["rows_mod8"] += int(ne1 % 8 == 0)
        tot["width_mod64"] += int(ne0 % 64 == 0); tot["width_mod128"] += int(ne0 % 128 == 0)
    tot["pairs_equal_frac"] = tot["pairs_equal"] / max(tot["pairs"], 1)
    tot["tensors_with_code3"] = sum(1 for p in per if p["code3"])
    print(json.dumps(tot, indent=1))
    for p in per:
        if p["code3"] or p["pairs_equal"] != p["pairs"]:
            print(f'  {p["name"]} {p["ne0"]}x{p["ne1"]} code3={p["code3"]} pairs_equal={p["pairs_equal"]}/{p["pairs"]}', file=sys.stderr)
    if a.json:
        json.dump(dict(total=tot, tensors=per), open(a.json, "w"), indent=1)

if __name__ == "__main__":
    main()

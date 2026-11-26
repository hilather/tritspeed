#!/usr/bin/env python3
"""§5.3 greedy check: divergence.py REF.jsonl TEST.jsonl. For each prompt, the first position where greedy tokens
differ; accepted only if the reference's top1-top2 logit gap there is < 1e-3 (a near-tie). Exit 1 on any failure."""
import json, sys
ref = [json.loads(l) for l in open(sys.argv[1])]; tst = [json.loads(l) for l in open(sys.argv[2])]
assert len(ref) == len(tst), "prompt count differs"
bad = 0; same = 0
for r, t in zip(ref, tst):
    k = next((i for i, (a, b) in enumerate(zip(r["tokens"], t["tokens"])) if a != b), None)
    if k is None and len(r["tokens"]) == len(t["tokens"]): same += 1; continue
    gap = r["gap"][k] if k is not None else float("nan")
    ok = k is not None and gap < 1e-3
    bad += not ok
    print(f"prompt {r['i']}: first diff at step {k}, ref gap {gap:.3g} -> {'near-tie (listed)' if ok else 'FAIL'}")
print(f"identical {same}/{len(ref)}, failures {bad}")
sys.exit(1 if bad else 0)

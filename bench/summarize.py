#!/usr/bin/env python3
"""Summarize bench/run.sh output: median and spread (min-max of per-run medians) per config, T, test."""
import glob, json, os, statistics, sys
out = sys.argv[1]; env = json.load(open(os.path.join(out, "env.json")))
rows = {}
for p in sorted(glob.glob(os.path.join(out, "raw", "*.json"))):
    c, t, kind = os.path.basename(p)[:-5].split("-")
    try: data = json.load(open(p))
    except Exception: continue
    for r in data:
        test = f"pp{r['n_prompt']}" if r["n_gen"] == 0 else f"tg{r['n_gen']}"
        rows.setdefault((c, t, test), []).extend(r.get("samples_ts") or [r["avg_ts"]])
print(f"# {env['label']} benchmark, {env['host']}, {env['date']}\n")
print(f"stock {env['stock'][:8]}, fork {env['fork'][:8]}, model {env['model_rev'][:8]}, {env['compiler']}, threads {env['threads']}\n")
print("| config | T | test | median t/s | min | max | n |\n|---|---|---|---|---|---|---|")
for (c, t, test), v in sorted(rows.items()):
    print(f"| {c} | {t[1:]} | {test} | {statistics.median(v):.2f} | {min(v):.2f} | {max(v):.2f} | {len(v)} |")

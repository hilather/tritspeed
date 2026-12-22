#!/usr/bin/env python3
"""qwen4exp split_gear_fused with true-ternary TS_PTQ1_0 / TS_PTQ2_0 expert gears named by their own names.

The qwen4exp loader looks gear tensors up by slot name (tq1_0 / lm9 / lm16) and parses those names in
`tritspeed.exp_map_gear_ids`; MUL_MAT_ID runs whatever type a slot's tensor has. This PR lets a slot also carry the
true-ternary names: `ptq1_0` (slot 0) and `ptq2_0` (slot 1), so an exporter that writes TS_PTQ1_0 / TS_PTQ2_0 experts
(two ternary planes with an fp16 scale each per 128, one plane for the least important experts) needs no relabel.

The test builds the mini-Qwen4 fixture of e2e_qwen4_synth.py (PR 6 exporter, I=512, rot_mid 256), then rewrites its
routed experts as random true-ternary planes:
  P: tensors `blk.N.ffn_{gate_up,down}_exps.ptq1_0|ptq2_0`, gear ids {"ptq1_0":3,"ptq2_0":4}
  R: the same bytes relabelled to the slot names `tq1_0` / `lm9` with ids {"tq1_0":3,"lm9":4}
and checks, on the given build:
  - P and R load cleanly and give bit-identical results (test-tritspeed-v2 --gguf: forward on token ids, top-1,
    logit, L2 and a determinism rerun). The fixture's vocabulary does not tokenize text, so no CLI text check;
  - one projection of a slot present under both names in one layer is refused, while gate_up and down of a slot may
    each use a different name of it (X);
  - with --old-bin-dir (a build without this PR): R gives the same results there, and P is refused.
usage: python3 -B tests/e2e_qwen4_ptq_gears.py --pr6-dir <tools/brew3bit/qwen4> --bin-dir <build/bin> [--old-bin-dir <bin>]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
QK, T_PTQ1, T_PTQ2, T_I16 = 128, 203, 204, 25
GEAR_RE = re.compile(r"^(blk\.\d+\.ffn_(?:gate_up|down)_exps)\.([a-z0-9_]+)$")


# ------------------------------------------------------------------ TS_PTQ1_0 encoder (ggml_ts_dequant_ptq1_0_block)
def _pack_digits(t):
    """t: [..., k] in {-1,0,1}, k = 5 or 4 -> bytes, first digit most significant, then ceil(q * 256 / 243)."""
    q = np.zeros(t.shape[:-1], np.int32)
    for n in range(t.shape[-1]):
        q = q * 3 + (t[..., n].astype(np.int32) + 1)
    if t.shape[-1] == 4:
        q = q * 3
    return ((q * 256 + 242) // 243).astype(np.uint8)


def encode_ptq1_0(trits, d):
    """trits [nb, 128] int8, d [nb] fp16 -> [nb, 28] uint8."""
    nb = trits.shape[0]
    out = np.zeros((nb, 28), np.uint8)
    out[:, 0:16] = _pack_digits(np.stack([trits[:, 16 * n:16 * n + 16] for n in range(5)], -1))
    out[:, 16:24] = _pack_digits(np.stack([trits[:, 80 + 8 * n:80 + 8 * n + 8] for n in range(5)], -1))
    out[:, 24:26] = _pack_digits(np.stack([trits[:, 120 + 2 * n:120 + 2 * n + 2] for n in range(4)], -1))
    out[:, 26:28] = np.asarray(d, np.float16).view(np.uint8).reshape(nb, 2)
    return out


def random_gear_bytes(rng, n_exp, rows, cols, planes, scale):
    nb = n_exp * rows * cols // QK
    blocks = []
    for p in range(planes):
        t = rng.integers(-1, 2, (nb, QK)).astype(np.int8)
        d = np.full(nb, scale / (3 ** p), np.float16)
        blocks.append(encode_ptq1_0(t, d))
    return (np.concatenate(blocks, 1) if planes == 2 else blocks[0]).tobytes()


# ------------------------------------------------------------------ minimal GGUF v3 read / rewrite
class Gguf:
    def __init__(self, path):
        f = self.f = open(path, "rb")
        assert f.read(4) == b"GGUF"
        ver, n_t, n_kv = struct.unpack("<IQQ", f.read(20))
        assert ver == 3
        self.kv = []
        for _ in range(n_kv):
            k = self._str()
            s = f.tell()
            t, = struct.unpack("<I", f.read(4))
            self._skip(t)
            e = f.tell()
            f.seek(s)
            self.kv.append((k, f.read(e - s)))
        self.tensors = []
        for _ in range(n_t):
            nm = self._str()
            nd, = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            t, off = struct.unpack("<IQ", f.read(12))
            self.tensors.append((nm, dims, t, off))
        self.align = 32
        for k, raw in self.kv:
            if k == "general.alignment":
                self.align = struct.unpack("<I", raw[4:8])[0]
        self.data_off = (f.tell() + self.align - 1) // self.align * self.align
        size = os.fstat(f.fileno()).st_size - self.data_off
        offs = sorted(o for *_, o in self.tensors) + [size]
        nxt = {o: offs[i + 1] for i, o in enumerate(offs[:-1])}
        self.span = {nm: nxt[o] - o for nm, _, _, o in self.tensors}

    def _str(self):
        n, = struct.unpack("<Q", self.f.read(8))
        return self.f.read(n).decode()

    def _skip(self, t):
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in sz:
            self.f.read(sz[t])
        elif t == 8:
            self._str()
        elif t == 9:
            at, n = struct.unpack("<IQ", self.f.read(12))
            for _ in range(n):
                self._skip(at)
        else:
            raise ValueError(f"gguf kv type {t}")

    def read(self, name, n=None):
        for nm, _, _, o in self.tensors:
            if nm == name:
                self.f.seek(self.data_off + o)
                return self.f.read(self.span[nm] if n is None else n)
        raise KeyError(name)

    def str_kv(self, key):
        raw = dict(self.kv)[key]
        return raw[12:].decode()


def kv_str(v):
    b = v.encode()
    return struct.pack("<IQ", 8, len(b)) + b


def write(src: Gguf, out, kv_over: dict, drop: set, new: list):
    """src's KVs (string overrides in kv_over) and tensors minus `drop`, plus new [(name, dims, type, bytes)]."""
    al = src.align
    keep = [t for t in src.tensors if t[0] not in drop]
    kvs = []
    for k, raw in src.kv:
        if k in kv_over:
            raw = kv_str(kv_over[k])
        elif k == "split.tensors.count":            # other shards' tensors stay; this shard's count changes
            t, = struct.unpack("<I", raw[:4])
            fmt = {4: "<I", 5: "<i", 2: "<H", 3: "<h"}[t]
            old, = struct.unpack(fmt, raw[4:])
            raw = raw[:4] + struct.pack(fmt, old - len(src.tensors) + len(keep) + len(new))
        kvs.append((k, raw))
    infos, blobs, off = [], [], 0
    for nm, dims, t, _ in keep:
        b = src.read(nm)
        infos.append((nm, dims, t, off))
        blobs.append(b + b"\0" * ((-len(b)) % al))
        off += len(blobs[-1])
    for nm, dims, t, b in new:
        infos.append((nm, dims, t, off))
        blobs.append(b + b"\0" * ((-len(b)) % al))
        off += len(blobs[-1])
    h = bytearray(b"GGUF") + struct.pack("<IQQ", 3, len(infos), len(kvs))
    for k, raw in kvs:
        kb = k.encode()
        h += struct.pack("<Q", len(kb)) + kb + raw
    for nm, dims, t, o in infos:
        nb = nm.encode()
        h += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        h += struct.pack("<IQ", t, o)
    h += b"\0" * ((-len(h)) % al)
    with open(out, "wb") as f:
        f.write(h)
        for b in blobs:
            f.write(b)


def make_ptq_variants(shard1: Path, root: Path, shard2: Path | None = None, seed=7):
    """P (ptq names), R (slot names), D (one gear under both names: must be refused). Returns shard-1 paths.
    Each variant gets its own folder holding the rewritten shard 1 under the original file name, plus a copy of the
    untouched shard 2 (the PLE tensor) when there is one, so llama.cpp's split loader finds it."""
    g = Gguf(shard1)
    gid = json.loads(g.str_kv("tritspeed.exp_map_gear_ids"))
    slot_of_id = {v: k for k, v in gid.items()}
    rng = np.random.default_rng(seed)
    layers = sorted({int(m.group(1).split(".")[1]) for nm, *_ in g.tensors if (m := GEAR_RE.match(nm))})
    drop, newP, newR, newD, newX, maps = set(), [], [], [], [], {}
    for li in layers:
        mp_name = f"blk.{li}.ffn_exp_map"
        (dims_m,) = [d for nm, d, *_ in g.tensors if nm == mp_name]
        n_exp, n_rows = dims_m
        if n_rows != 2:
            raise SystemExit(f"fixture has W_gu = {n_rows - 1}; this test writes one gate_up slice")
        raw = np.frombuffer(g.read(mp_name, 2 * n_exp * n_rows), np.int16).reshape(n_rows, n_exp)
        gu_dims = {nm.split(".")[-1]: d for nm, d, *_ in g.tensors if nm.startswith(f"blk.{li}.ffn_gate_up_exps.")}
        dn_dims = {nm.split(".")[-1]: d for nm, d, *_ in g.tensors if nm.startswith(f"blk.{li}.ffn_down_exps.")}
        D_, two_I = next(iter(gu_dims.values()))[:2]
        I_ = next(iter(dn_dims.values()))[0]
        # experts that sat in the tq1_0 slot become one-plane, the rest two-plane
        one = [e for e in range(n_exp) if slot_of_id[(int(raw[0, e]) >> 12) & 7] in ("tq1_0", "t1p")]
        two = [e for e in range(n_exp) if e not in one]
        if not one or not two:
            one, two = [0], list(range(1, n_exp))
        emap = np.zeros((2, n_exp), np.int16)
        for gname, gidn, mem, planes in (("ptq1_0", 3, one, 1), ("ptq2_0", 4, two, 2)):
            for slot, e in enumerate(mem):
                emap[0, e] = emap[1, e] = (gidn << 12) | slot
            gu = random_gear_bytes(rng, len(mem), two_I, D_, planes, 0.02)
            dn = random_gear_bytes(rng, len(mem), D_, I_, planes, 0.02)
            t = T_PTQ1 if planes == 1 else T_PTQ2
            rname = "tq1_0" if planes == 1 else "lm9"
            for lst, nm_gu, nm_dn in ((newP, gname, gname), (newR, rname, rname), (newD, gname, gname),
                                      (newX, gname, rname)):     # X: gate_up by the ptq name, down by the slot name
                lst.append((f"blk.{li}.ffn_gate_up_exps.{nm_gu}", (D_, two_I, len(mem)), t, gu))
                lst.append((f"blk.{li}.ffn_down_exps.{nm_dn}", (I_, D_, len(mem)), t, dn))
        if li == layers[0]:                     # D: the one-plane gear also present under its slot name
            newD.append((f"blk.{li}.ffn_gate_up_exps.tq1_0", (D_, two_I, len(one)), T_PTQ1,
                         random_gear_bytes(rng, len(one), two_I, D_, 1, 0.02)))
        for lst in (newP, newR, newD, newX):
            lst.append((mp_name, (n_exp, 2), T_I16, emap.tobytes()))
        drop |= {nm for nm, *_ in g.tensors if nm.startswith(f"blk.{li}.ffn_gate_up_exps.")
                 or nm.startswith(f"blk.{li}.ffn_down_exps.")} | {mp_name}
    out = {}
    for key, new, ids in (("P", newP, {"ptq1_0": 3, "ptq2_0": 4}), ("R", newR, {"tq1_0": 3, "lm9": 4}),
                          ("D", newD, {"ptq1_0": 3, "ptq2_0": 4}), ("X", newX, {"ptq1_0": 3, "lm9": 4})):
        vd = root / f"ptq_{key}"
        vd.mkdir()
        p = vd / shard1.name
        if shard2 is not None:
            (vd / shard2.name).write_bytes(shard2.read_bytes())
        write(g, p, {"tritspeed.exp_map_gear_ids": json.dumps(ids, separators=(",", ":"))}, drop, new)
        out[key] = p
    return out


def run(cmd):
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, check=False)
    return p.returncode, p.stdout, p.stderr


def summary(test_bin, gguf):
    rc, out, err = run([test_bin, "--gguf", gguf])
    m = re.search(r"top1=(\d+), logit=([\-0-9.eE+]+), L2=([\-0-9.eE+]+), det_diff=([\-0-9.eE+]+)", out)
    return rc, (m.groups() if m else None), out + err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pr6-dir", required=True)
    ap.add_argument("--bin-dir", required=True)
    ap.add_argument("--old-bin-dir", default="")
    ap.add_argument("--keep-dir", default="", help="write the fixture and variants here (kept) instead of a temp dir")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(Path(a.pr6_dir).resolve()))
    import e2e_qwen4_synth as SYN
    import export_qwen4_tritspeed_gguf as EXP
    import tritspeed_v2_pack as PACK
    b = Path(a.bin_dir).resolve()
    with tempfile.TemporaryDirectory(prefix="ts-ptq-gears-") as td:
        root = Path(a.keep_dir) if a.keep_dir else Path(td)
        root.mkdir(parents=True, exist_ok=True)
        parent_dir, bundle, sens = SYN.build_mini_qwen4_fixture(root, PACK)
        man = EXP.export_qwen4_tritspeed_v2(bundle_path=bundle, parent_dir=parent_dir, out_dir=root / "out",
                                            sens_json_path=sens, name_prefix="MiniQwen4-ptq", mtp_mode="ts_lm9",
                                            ple_format="iq4_nl", ple_rot_mode="none")
        s2 = root / "out" / man["shard2"]["file"] if man.get("shard2") else None
        v = make_ptq_variants(root / "out" / man["shard1"]["file"], root, s2)
        rcP, sP, logP = summary(b / "test-tritspeed-v2", v["P"])
        rcR, sR, logR = summary(b / "test-tritspeed-v2", v["R"])
        if rcP or rcR or sP is None or sP != sR:
            print(logP[-3000:], logR[-3000:], sep="\n----\n", file=sys.stderr)
            raise SystemExit(f"FAIL: ptq names {sP} vs slot names {sR}")
        print(f"PASS ptq gear names load and match the slot names bit for bit: top1/logit/L2/det = {sP}")
        rcX, sX, logX = summary(b / "test-tritspeed-v2", v["X"])
        if rcX or sX != sP:
            print(logX[-3000:], file=sys.stderr)
            raise SystemExit(f"FAIL: gate_up and down of one slot under different names: {sX} vs {sP}")
        print("PASS a slot's gate_up and down may use different names of that slot (and the ids mix names)")
        rcD, _, logD = summary(b / "test-tritspeed-v2", v["D"])
        if rcD == 0 or "present under two names" not in logD:  # the gate_up of one slot under both names
            raise SystemExit("FAIL: a gear slot under two names was not refused")
        print("PASS a gear slot present under two names is refused")
        if a.old_bin_dir:
            o = Path(a.old_bin_dir).resolve()
            rcO, sO, logO = summary(o / "test-tritspeed-v2", v["R"])
            if rcO or sO != sR:
                raise SystemExit(f"FAIL: the build without this PR gives {sO} on the slot names, this one {sR}")
            rcOP, _, logOP = summary(o / "test-tritspeed-v2", v["P"])
            if rcOP == 0:
                raise SystemExit("FAIL: the build without this PR loaded the ptq names (test is not exercising it)")
            print("PASS the build without this PR: slot names identical, ptq names refused")
    print("ALL QWEN4 PTQ GEAR NAME TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

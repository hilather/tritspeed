#!/usr/bin/env python3
"""tritspeed-convert: float MoE GGUF -> twinplane plane file -> TritSpeed v2 GGUF (spec §4, MIT)."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

import numpy as np
import torch

_TOOLS_DIR = str(Path(__file__).resolve().parents[1])
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from ts_gguf.formats import FLOAT_SOURCE_TYPES, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, bf16_to_f32  # noqa: E402
from ts_gguf.gguf_io import GgufInput, type_name  # noqa: E402
from ts_gguf.pack import find_tool_binary, main as pack_main  # noqa: E402
from ts_gguf.planes import PlaneFileHeader, RotationSpec, SafetensorsReader, write_plane_file  # noqa: E402

from . import __version__  # noqa: E402
from .recipe_twinplane import (  # noqa: E402
    DEFAULT_POLISH,
    DEFAULT_ROT,
    POLISH_MODES,
    ROT_MODES,
    _signed_hadamard_signs,
    apply_one_plane_share,
    compute_rung1b_sensitivity_and_refit,
    convert_and_bussgang_layer,
)

ARCHS_DIR = Path(__file__).resolve().parent / "archs"


# ---------------------------------------------------------------------------
# Architecture Config Loader (spec §4.3)
# ---------------------------------------------------------------------------

@dataclass
class ArchConfig:
    arch: str
    ffn_act: str                  # must be "swiglu" for twinplane recipe
    gate_up_layout: str           # "fused", "separate", or "fused_or_separate"
    gate_up_tensor: str | None
    gate_tensor: str | None
    up_tensor: str | None
    down_tensor: str
    routing_weights_node: str
    routing_weights_fallbacks: list[str]
    expert_count_key: str
    expert_used_count_key: str
    split_gear_supported: bool
    default_layout: str
    default_one_plane_share: float

    @classmethod
    def load(cls, arch: str | None, explicit_json: str | None = None) -> ArchConfig:
        if explicit_json:
            p = Path(explicit_json)
            if not p.is_file():
                raise SystemExit(f"REFUSE: arch config file not found: {p}")
        else:
            if not arch:
                raise SystemExit("REFUSE: source GGUF is missing general.architecture")
            p = ARCHS_DIR / f"{arch}.json"
            if not p.is_file():
                avail = sorted(f.stem for f in ARCHS_DIR.glob("*.json"))
                raise SystemExit(
                    f"REFUSE: unsupported architecture {arch!r} (no {p.name}; supported: {avail})"
                )
        data = json.loads(p.read_text(encoding="utf-8"))
        ffn_act = str(data.get("ffn_act", "")).lower()
        if ffn_act != "swiglu":
            raise SystemExit(
                f"REFUSE: twinplane recipe requires SwiGLU MoE experts (ffn_act='swiglu'), "
                f"got ffn_act={ffn_act!r} in {p.name}"
            )
        et = data["expert_tensors"]
        gate_up_layout = str(et["gate_up_layout"])
        if gate_up_layout not in ("fused", "separate", "fused_or_separate"):
            raise SystemExit(
                f"REFUSE: unsupported/gate-less expert gate_up_layout={gate_up_layout!r} in {p.name}; "
                f"SwiGLU requires gate+up projections"
            )
        if gate_up_layout == "fused" and not et.get("gate_up"):
            raise SystemExit(f"REFUSE: gate-less arch config {p.name} missing expert_tensors.gate_up")
        if gate_up_layout == "separate" and (not et.get("gate") or not et.get("up")):
            raise SystemExit(f"REFUSE: gate-less arch config {p.name} missing expert_tensors.gate/up")
        primary_w = str(data["routing_weights_node"])
        fallbacks = [str(x) for x in data.get("routing_weights_fallbacks", [primary_w])]
        if primary_w not in fallbacks:
            fallbacks = [primary_w] + fallbacks
        return cls(
            arch=str(data["arch"]),
            ffn_act=ffn_act,
            gate_up_layout=gate_up_layout,
            gate_up_tensor=et.get("gate_up"),
            gate_tensor=et.get("gate"),
            up_tensor=et.get("up"),
            down_tensor=str(et["down"]),
            routing_weights_node=primary_w,
            routing_weights_fallbacks=fallbacks,
            expert_count_key=str(data["expert_count_key"]),
            expert_used_count_key=str(data["expert_used_count_key"]),
            split_gear_supported=bool(data["split_gear_supported"]),
            default_layout=str(data.get("default_layout", "split-gear" if data["split_gear_supported"] else "uniform")),
            default_one_plane_share=float(data.get("default_one_plane_share", 0.20)),
        )


# ---------------------------------------------------------------------------
# Helpers: Layer Discovery, GGUF Float Loading, Capture Loading
# ---------------------------------------------------------------------------

def parse_layer_spec(spec: str) -> set[int]:
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-", 1)
            a, b = int(a_s), int(b_s)
            if b < a:
                raise SystemExit(f"REFUSE: invalid --layers range {part!r}")
            out.update(range(a, b + 1))
        else:
            out.add(int(part))
    return out


def discover_moe_layers(gguf: GgufInput, cfg: ArchConfig) -> dict[int, dict[str, Any]]:
    """Return {layer_idx: {'fused': bool, 'gate_up': name|None, 'gate': name|None, 'up': name|None, 'down': name}}."""
    tmap = gguf.tensor_map
    layers: dict[int, dict[str, Any]] = {}
    down_suf = "." + cfg.down_tensor
    for name in sorted(tmap.keys()):
        if not name.startswith("blk.") or not name.endswith(down_suf):
            continue
        mid = name[len("blk."):-len(down_suf)]
        if not mid.isdigit():
            continue
        li = int(mid)
        gu_name = f"blk.{li}.{cfg.gate_up_tensor}" if cfg.gate_up_tensor else None
        g_name = f"blk.{li}.{cfg.gate_tensor}" if cfg.gate_tensor else None
        u_name = f"blk.{li}.{cfg.up_tensor}" if cfg.up_tensor else None

        has_fused = gu_name is not None and gu_name in tmap
        has_sep = g_name is not None and u_name is not None and g_name in tmap and u_name in tmap

        if cfg.gate_up_layout == "fused":
            if not has_fused:
                raise SystemExit(f"REFUSE: layer {li} missing fused SwiGLU gate+up expert tensor {gu_name} (gate-less MoE not supported)")
            gu_t = tmap[gu_name]
            dn_t = tmap[name]
            if len(gu_t.shape_c) != 3 or len(dn_t.shape_c) != 3 or gu_t.shape_c[1] != 2 * dn_t.shape_c[2]:
                raise SystemExit(
                    f"REFUSE: layer {li} fused tensor {gu_name} shape {gu_t.shape_c} does not match "
                    f"2 * I from {name} shape {dn_t.shape_c} (gate-less or non-SwiGLU layout)"
                )
            layers[li] = {"fused": True, "gate_up": gu_name, "gate": None, "up": None, "down": name}
        elif cfg.gate_up_layout == "separate":
            if not has_sep:
                raise SystemExit(f"REFUSE: layer {li} missing separate SwiGLU gate/up expert tensors {g_name}/{u_name} (gate-less MoE not supported)")
            layers[li] = {"fused": False, "gate_up": None, "gate": g_name, "up": u_name, "down": name}
        else:  # fused_or_separate
            if has_fused:
                gu_t = tmap[gu_name]
                dn_t = tmap[name]
                if len(gu_t.shape_c) != 3 or len(dn_t.shape_c) != 3 or gu_t.shape_c[1] != 2 * dn_t.shape_c[2]:
                    raise SystemExit(
                        f"REFUSE: layer {li} fused tensor {gu_name} shape {gu_t.shape_c} does not match "
                        f"2 * I from {name} shape {dn_t.shape_c} (gate-less or non-SwiGLU layout)"
                    )
                layers[li] = {"fused": True, "gate_up": gu_name, "gate": None, "up": None, "down": name}
            elif has_sep:
                layers[li] = {"fused": False, "gate_up": None, "gate": g_name, "up": u_name, "down": name}
            else:
                raise SystemExit(
                    f"REFUSE: layer {li} has {name} but neither SwiGLU {gu_name} nor ({g_name}, {u_name}) "
                    f"(gate-less MoE not supported)"
                )

    if not layers:
        raise SystemExit(
            f"REFUSE: no MoE expert layers matching *.*.{cfg.down_tensor} found in {gguf.path}"
        )
    return layers


def detect_nextn_moe_layers(gguf: GgufInput, arch: str, all_layers: dict[int, dict[str, Any]]) -> list[int]:
    """Identify nextn/MTP MoE blocks (`il >= block_count` or carrying `blk.<il>.nextn.*` tensors)."""
    block_count = gguf.kv_value(f"{arch}.block_count")
    n_main = int(block_count) if block_count is not None else None
    nextn: list[int] = []
    for li in sorted(all_layers.keys()):
        is_beyond_main = n_main is not None and li >= n_main
        has_nextn_tensor = any(nm.startswith(f"blk.{li}.nextn.") for nm in gguf.tensor_map)
        if is_beyond_main or has_nextn_tensor:
            nextn.append(li)
    return nextn


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _find_layer_capture_path(capture_dir: Path, li: int) -> Path | None:
    for p in (
        capture_dir / f"L{li:02d}.safetensors",
        capture_dir / f"L{li}.safetensors",
        capture_dir / f"L{li:02d}.pt",
        capture_dir / f"L{li}.pt",
    ):
        if p.is_file():
            return p
    return None


def _final_layer_to_torch(final_layer: dict[str, Any]) -> dict[str, Any]:
    """Convert numpy arrays in `final_layer` into pure torch tensors/primitives for weights_only=True caching."""
    return {
        "packed_p1": {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in final_layer["packed_p1"].items()},
        "scales_p1": {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in final_layer["scales_p1"].items()},
        "packed_p2": {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in final_layer["packed_p2"].items()},
        "scales_p2": {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in final_layer["scales_p2"].items()},
        "planes": torch.from_numpy(np.ascontiguousarray(final_layer["planes"])),
        "selected_1p": [int(x) for x in final_layer["selected_1p"]],
    }


def _final_layer_from_torch(obj: dict[str, Any]) -> dict[str, Any]:
    return {
        "packed_p1": {k: v.numpy() for k, v in obj["packed_p1"].items()},
        "scales_p1": {k: v.numpy() for k, v in obj["scales_p1"].items()},
        "packed_p2": {k: v.numpy() for k, v in obj["packed_p2"].items()},
        "scales_p2": {k: v.numpy() for k, v in obj["scales_p2"].items()},
        "planes": obj["planes"].numpy(),
        "selected_1p": [int(x) for x in obj["selected_1p"]],
    }


def load_gguf_float_tensor(gguf: GgufInput, name: str, dev: torch.device) -> torch.Tensor:
    t = gguf.tensor_map[name]
    if t.ggml_type not in FLOAT_SOURCE_TYPES:
        raise SystemExit(
            f"REFUSE: source expert tensor {name} has non-float type {type_name(t.ggml_type)}; "
            f"tritspeed-convert requires float (F32/F16/BF16) source experts"
        )
    raw = gguf.tensor_u8_view(name)
    if t.ggml_type == GGML_TYPE_F32:
        arr = np.array(raw.view("<f4").reshape(t.shape_c), copy=True)
        return torch.from_numpy(arr).to(device=dev, dtype=torch.bfloat16)
    if t.ggml_type == GGML_TYPE_F16:
        arr = np.array(raw.view("<f2").reshape(t.shape_c), copy=True)
        return torch.from_numpy(arr).to(device=dev, dtype=torch.bfloat16)
    if t.ggml_type == GGML_TYPE_BF16:
        arr_u16 = np.array(raw.view("<u2").reshape(t.shape_c), copy=True)
        return torch.from_numpy(arr_u16).view(torch.bfloat16).to(device=dev)
    # Fallback
    arr = bf16_to_f32(raw, t.shape_c)
    return torch.from_numpy(arr).to(device=dev, dtype=torch.bfloat16)


def load_layer_capture(
    capture_dir: Path, li: int, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load (X_bf16 [N, D], topk_idx [N, K], topk_w [N, K]) from L<li:02d>.safetensors or L<li:02d>.pt."""
    st_candidates = [capture_dir / f"L{li:02d}.safetensors", capture_dir / f"L{li}.safetensors"]
    for p in st_candidates:
        if p.is_file():
            with SafetensorsReader(p) as r:
                x_key = "X_cal" if "X_cal" in r else "X"
                w_key = "topk_weights" if "topk_weights" in r else "topk_w"
                x_dt, _ = r.get_tensor_info(x_key)
                x_raw = np.array(r.get_tensor(x_key), copy=True)
                if x_dt == "BF16":
                    X = torch.from_numpy(x_raw).view(torch.bfloat16).to(device=dev)
                elif x_dt in ("F16", "F32"):
                    X = torch.from_numpy(x_raw).to(device=dev, dtype=torch.bfloat16)
                else:
                    raise SystemExit(f"REFUSE: unsupported capture X dtype {x_dt} in {p}")
                idx_raw = np.array(r.get_tensor("topk_idx"), copy=True)
                w_raw = np.array(r.get_tensor(w_key), copy=True)
                topk_idx = torch.from_numpy(idx_raw).to(device=dev, dtype=torch.long)
                topk_w = torch.from_numpy(w_raw).to(device=dev, dtype=torch.float32)
            return X, topk_idx, topk_w

    pt_candidates = [capture_dir / f"L{li:02d}.pt", capture_dir / f"L{li}.pt"]
    for p in pt_candidates:
        if p.is_file():
            cap = torch.load(p, map_location="cpu", weights_only=True)
            x_key = "X_cal" if "X_cal" in cap else "X"
            w_key = "topk_weights" if "topk_weights" in cap else "topk_w"
            X = cap[x_key].to(device=dev, dtype=torch.bfloat16)
            topk_idx = cap["topk_idx"].to(device=dev, dtype=torch.long)
            topk_w = cap[w_key].to(device=dev, dtype=torch.float32)
            return X, topk_idx, topk_w

    raise SystemExit(
        f"REFUSE: capture file for layer {li} not found in {capture_dir} "
        f"(looked for L{li:02d}.safetensors and L{li:02d}.pt)"
    )


def run_capture(
    capture_bin: Path,
    model_path: Path,
    out_dir: Path,
    cfg: ArchConfig,
    layers: Sequence[int],
    *,
    cal_text: str | None,
    cal_tokens: str | None,
    n_tokens: int,
    seq_len: int,
    n_batch: int,
    ngl: int,
    threads: int,
) -> dict[str, Any]:
    gate_suffixes: list[str] = []
    if cfg.gate_up_tensor:
        gate_suffixes.append(cfg.gate_up_tensor)
    if cfg.gate_tensor:
        gate_suffixes.append(cfg.gate_tensor)

    cmd = [
        str(capture_bin),
        "-m", str(model_path),
        "-o", str(out_dir),
        "--weights-node", ",".join(cfg.routing_weights_fallbacks),
        "--gate-tensor", ",".join(gate_suffixes),
        "--n-tokens", str(n_tokens),
        "--seq-len", str(seq_len),
        "--n-batch", str(n_batch),
        "-ngl", str(ngl),
        "-t", str(threads),
        "--layers", ",".join(str(li) for li in layers),
    ]
    if cal_text:
        cmd.extend(["-f", str(cal_text)])
    else:
        cmd.extend(["--tokens-file", str(cal_tokens)])

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=None, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"REFUSE: llama-ts-capture exited with code {proc.returncode}")
    last_line = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()][-1]
    return json.loads(last_line)


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tritspeed-convert",
        description="Convert a float MoE GGUF into a twinplane plane file and TritSpeed v2 GGUF (spec §4).",
    )
    p.add_argument("--in", dest="in_path", required=True, help="Float source GGUF path (F32/F16/BF16 experts)")
    p.add_argument("--out", dest="out_path", help="Output TritSpeed v2 GGUF path (required unless --planes-only)")
    p.add_argument("--planes-out", help="Output *.tsplanes.safetensors path (optional; kept when provided)")
    p.add_argument("--planes-only", action="store_true", help="Write the §3.4 plane file and skip tritspeed-pack")

    cal = p.add_argument_group("calibration (supply one)")
    cal.add_argument("--cal-text", help="Public calibration text file (tool never ships calibration text)")
    cal.add_argument("--cal-tokens", help="Raw little-endian int32 token ID file for exact token replay")
    cal.add_argument("--capture-dir", help="Pre-captured directory with L<nn>.safetensors or L<nn>.pt files")

    rec = p.add_argument_group("twinplane recipe (§4.1)")
    rec.add_argument("--arch", help="Override architecture name (default: GGUF general.architecture)")
    rec.add_argument("--arch-config", help="Path to custom per-architecture JSON file (§4.3)")
    rec.add_argument(
        "--one-plane-share",
        type=float,
        default=None,
        help="Per-layer share of experts kept on 1 plane (default: from arch JSON, 0.20)",
    )
    rec.add_argument(
        "--polish",
        choices=POLISH_MODES,
        default=DEFAULT_POLISH,
        help=f"Group-scale polish mode (default: {DEFAULT_POLISH}, the measured champion)",
    )
    rec.add_argument(
        "--rot",
        choices=ROT_MODES,
        default=DEFAULT_ROT,
        help=f"Rotation basis (default: {DEFAULT_ROT} = unsigned H128/sqrt(128))",
    )
    rec.add_argument("--shrink-n0", type=float, default=64.0, help="Empirical-Bayes Hessian shrinkage prior (default: 64)")
    rec.add_argument("--damp", type=float, default=0.01, help="GPTQ Cholesky damping factor (default: 0.01)")
    rec.add_argument("--bussgang-prior", type=float, default=32.0, help="Bussgang EB prior tokens (default: 32)")
    rec.add_argument("--chunk-experts", type=int, default=64, help="Experts per batched GPTQ chunk (default: 64)")
    rec.add_argument("--layers", help="Optional MoE layer filter, e.g. '0-3,5' (default: all MoE layers)")
    rec.add_argument(
        "--skip-nextn",
        action="store_true",
        help="Skip nextn/MTP MoE blocks (leave them unconverted as source); default refuses when nextn MoE blocks are present without pre-captured activations",
    )

    cap = p.add_argument_group("capture options (llama-ts-capture)")
    cap.add_argument("--n-tokens", type=int, default=32768, help="Calibration tokens to capture (default: 32768)")
    cap.add_argument("--seq-len", type=int, default=1024, help="Sequence length per chunk (default: 1024)")
    cap.add_argument("--n-batch", type=int, default=512, help="Batch size for llama-ts-capture (default: 512)")
    cap.add_argument("--capture-ngl", type=int, default=999, help="GPU layers for llama-ts-capture (default: 999)")
    cap.add_argument("--capture-threads", type=int, default=4, help="CPU threads for llama-ts-capture (default: 4)")
    cap.add_argument("--capture-bin", help="Explicit path to llama-ts-capture binary")

    run = p.add_argument_group("runtime & packing")
    run.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="Compute device (default: auto)")
    run.add_argument("--work-dir", help="Persistent work directory for capture & per-layer resume checkpoints")
    run.add_argument(
        "--layout",
        choices=("auto", "split-gear", "uniform"),
        default="auto",
        help="Layout passed to tritspeed-pack (default: auto from arch JSON)",
    )
    run.add_argument("--check-bin", help="Explicit path to ts-gguf-check binary")
    run.add_argument("--eval-bin", help="Explicit path to ts-pack-eval binary")
    run.add_argument("--no-check-run", action="store_true", help="Skip Check 3 load-and-run in tritspeed-pack")
    run.add_argument("--reference-out", help="Pass --reference-out to tritspeed-pack for Check 3 KL comparison")
    run.add_argument("--report", help="Pass --report JSON path to tritspeed-pack")
    run.add_argument("--version", action="version", version=f"tritspeed-convert {__version__}")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    t_start = time.time()
    args = build_arg_parser().parse_args(argv)

    if not args.planes_only and not args.out_path:
        raise SystemExit("REFUSE: --out is required unless --planes-only is set")
    if args.planes_only and not args.planes_out:
        raise SystemExit("REFUSE: --planes-out is required when --planes-only is set")

    cal_sources = sum(bool(x) for x in (args.cal_text, args.cal_tokens, args.capture_dir))
    if cal_sources != 1:
        raise SystemExit("REFUSE: specify exactly one of --cal-text, --cal-tokens, or --capture-dir")

    in_path = Path(args.in_path)
    if not in_path.is_file():
        raise SystemExit(f"REFUSE: input GGUF not found: {in_path}")

    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise SystemExit("REFUSE: --device cuda requested, but CUDA is not available")

    tmp_work_obj: tempfile.TemporaryDirectory[str] | None = None
    if args.work_dir:
        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        tmp_work_obj = tempfile.TemporaryDirectory(prefix="tritspeed-convert-")
        work_dir = Path(tmp_work_obj.name)

    try:
        with GgufInput(in_path) as gguf:
            arch_gguf = str(gguf.kv_value("general.architecture") or "")
            cfg = ArchConfig.load(args.arch or arch_gguf, explicit_json=args.arch_config)
            one_plane_share = cfg.default_one_plane_share if args.one_plane_share is None else float(args.one_plane_share)
            if not (0.0 <= one_plane_share <= 1.0):
                raise SystemExit(f"REFUSE: --one-plane-share must be in [0, 1], got {one_plane_share}")

            layout = cfg.default_layout if args.layout == "auto" else args.layout
            if layout == "split-gear" and not cfg.split_gear_supported:
                raise SystemExit(f"REFUSE: architecture {cfg.arch!r} does not support --layout split-gear (use uniform)")

            all_layers = discover_moe_layers(gguf, cfg)
            nextn_moe_layers = detect_nextn_moe_layers(gguf, arch_gguf or cfg.arch, all_layers)
            skipped_nextn_layers: list[int] = []
            if args.layers:
                want = parse_layer_spec(args.layers)
                missing = sorted(want - set(all_layers.keys()))
                if missing:
                    raise SystemExit(f"REFUSE: requested --layers not found as MoE layers: {missing}")
                todo_layers = sorted(want)
            else:
                todo_layers = sorted(all_layers.keys())

            todo_nextn = [li for li in todo_layers if li in nextn_moe_layers]
            if todo_nextn:
                if args.skip_nextn:
                    skipped_nextn_layers = todo_nextn
                    todo_layers = [li for li in todo_layers if li not in nextn_moe_layers]
                    if not todo_layers:
                        raise SystemExit("REFUSE: no non-nextn MoE layers remain after --skip-nextn")
                    print(
                        f"[tritspeed-convert] skipping nextn/MTP MoE block(s) {skipped_nextn_layers} (--skip-nextn)",
                        file=sys.stderr,
                    )
                elif args.capture_dir:
                    cap_dir_check = Path(args.capture_dir)
                    missing_nextn_caps = [li for li in todo_nextn if _find_layer_capture_path(cap_dir_check, li) is None]
                    if missing_nextn_caps:
                        raise SystemExit(
                            f"REFUSE: source GGUF contains nextn/MTP MoE block(s) {missing_nextn_caps} with no "
                            f"capture file in --capture-dir; pass --skip-nextn to leave nextn/MTP blocks unconverted "
                            f"or supply L<nn>.safetensors/.pt captures for them"
                        )
                else:
                    raise SystemExit(
                        f"REFUSE: source GGUF contains nextn/MTP MoE block(s) {todo_nextn} which are not "
                        f"executed during trunk llama-ts-capture; pass --skip-nextn to leave nextn/MTP blocks "
                        f"unconverted (kept as source) or supply pre-captured --capture-dir files for them"
                    )

            # Step 1: Capture activations/routing (or reuse --capture-dir)
            if args.capture_dir:
                capture_dir = Path(args.capture_dir)
                if not capture_dir.is_dir():
                    raise SystemExit(f"REFUSE: --capture-dir not found: {capture_dir}")
                capture_info: dict[str, Any] = {"source": "capture-dir", "path": str(capture_dir)}
            else:
                capture_bin = find_tool_binary(args.capture_bin, "llama-ts-capture")
                if capture_bin is None:
                    raise SystemExit(
                        "REFUSE: llama-ts-capture binary not found. Build it with tools/build-tools.sh "
                        "or pass --capture-bin PATH."
                    )
                capture_dir = work_dir / "capture"
                capture_dir.mkdir(parents=True, exist_ok=True)
                print(
                    f"[tritspeed-convert] capturing {args.n_tokens} tokens via {capture_bin.name} "
                    f"(arch={cfg.arch}, layers={len(todo_layers)}, weights_node={cfg.routing_weights_node})...",
                    file=sys.stderr,
                )
                capture_info = run_capture(
                    capture_bin,
                    in_path,
                    capture_dir,
                    cfg,
                    todo_layers,
                    cal_text=args.cal_text,
                    cal_tokens=args.cal_tokens,
                    n_tokens=args.n_tokens,
                    seq_len=args.seq_len,
                    n_batch=args.n_batch,
                    ngl=args.capture_ngl,
                    threads=args.capture_threads,
                )

            # Step 2: Convert each MoE layer via arch-free twinplane recipe
            plane_weights: dict[str, dict[str, np.ndarray]] = {}
            per_layer_stats: dict[str, Any] = {}
            d_in_seen: int | None = None
            d_mid_seen: int | None = None
            n_cal_tokens_seen: int | None = None

            source_gguf_sha256 = _sha256_file(in_path) if args.work_dir else ""
            cache_dir = work_dir / "layers"
            cache_dir.mkdir(parents=True, exist_ok=True)

            for idx_i, li in enumerate(todo_layers):
                linfo = all_layers[li]
                cache_file: Path | None = None
                cap_sha256 = ""
                if args.work_dir:
                    cap_path = _find_layer_capture_path(capture_dir, li)
                    if cap_path is None:
                        raise SystemExit(
                            f"REFUSE: capture file for layer {li} not found in {capture_dir} "
                            f"(looked for L{li:02d}.safetensors and L{li:02d}.pt)"
                        )
                    cap_sha256 = _sha256_file(cap_path)
                    cache_meta_key = json.dumps(
                        {
                            "src_sha256": source_gguf_sha256,
                            "cap_sha256": cap_sha256,
                            "layer": li,
                            "polish": args.polish,
                            "rot": args.rot,
                            "one_plane_share": round(one_plane_share, 8),
                            "shrink_n0": float(args.shrink_n0),
                            "damp": float(args.damp),
                            "bussgang_prior": float(args.bussgang_prior),
                        },
                        sort_keys=True,
                    )
                    cache_hash = hashlib.sha256(cache_meta_key.encode("utf-8")).hexdigest()[:16]
                    cache_file = cache_dir / f"L{li:02d}_{cache_hash}.pt"

                cache_hit = False
                if cache_file is not None and cache_file.is_file():
                    cached = torch.load(cache_file, map_location="cpu", weights_only=True)
                    if (
                        cached.get("src_sha256") == source_gguf_sha256
                        and cached.get("cap_sha256") == cap_sha256
                    ):
                        final_layer = _final_layer_from_torch(cached["final"])
                        per_layer_stats[str(li)] = cached["stats"]
                        d_in_seen = int(cached["d_in"])
                        d_mid_seen = int(cached["d_mid"])
                        n_cal_tokens_seen = int(cached["n_tokens"])
                        cache_hit = True
                        print(
                            f"[tritspeed-convert] [{idx_i + 1}/{len(todo_layers)}] L{li:02d}: resumed from cache ({cache_file.name})",
                            file=sys.stderr,
                        )
                if not cache_hit:
                    X, topk_idx, topk_w = load_layer_capture(capture_dir, li, dev)
                    if linfo["fused"]:
                        W_gu = load_gguf_float_tensor(gguf, linfo["gate_up"], dev)
                        W_gate, W_up = W_gu.chunk(2, dim=1)
                        W_gate = W_gate.contiguous()
                        W_up = W_up.contiguous()
                        del W_gu
                    else:
                        W_gate = load_gguf_float_tensor(gguf, linfo["gate"], dev)
                        W_up = load_gguf_float_tensor(gguf, linfo["up"], dev)
                    W_down = load_gguf_float_tensor(gguf, linfo["down"], dev)

                    E, I, D = W_gate.shape
                    if D % 128 != 0 or I % 128 != 0:
                        raise SystemExit(
                            f"REFUSE: layer {li} expert dims D={D}, I={I} must be divisible by 128"
                        )
                    d_in_seen = D
                    d_mid_seen = I
                    n_cal_tokens_seen = int(X.shape[0])

                    ld_r1 = convert_and_bussgang_layer(
                        W_gate,
                        W_up,
                        W_down,
                        X,
                        topk_idx,
                        topk_w,
                        layer_idx=li,
                        shrink_n0=args.shrink_n0,
                        bussgang_prior=args.bussgang_prior,
                        chunk_experts=args.chunk_experts,
                        polish=args.polish,
                        rot=args.rot,
                        damp=args.damp,
                    )
                    r1b = None
                    if one_plane_share > 0.0:
                        r1b = compute_rung1b_sensitivity_and_refit(
                            ld_r1,
                            W_gate,
                            W_up,
                            W_down,
                            X,
                            topk_idx,
                            topk_w,
                            layer_idx=li,
                            shrink_n0=args.shrink_n0,
                            bussgang_prior=args.bussgang_prior,
                            chunk_experts=args.chunk_experts,
                        )
                    final_layer = apply_one_plane_share(ld_r1, r1b, one_plane_share)
                    layer_stat = {
                        "rung1": ld_r1["stats"],
                        "rung1b": r1b["stats"] if r1b is not None else None,
                        "n_1p": len(final_layer["selected_1p"]),
                        "n_total": E,
                    }
                    per_layer_stats[str(li)] = layer_stat

                    if cache_file is not None:
                        tmp_cache = cache_file.with_suffix(".pt.partial")
                        torch.save(
                            {
                                "src_sha256": source_gguf_sha256,
                                "cap_sha256": cap_sha256,
                                "final": _final_layer_to_torch(final_layer),
                                "stats": layer_stat,
                                "d_in": int(D),
                                "d_mid": int(I),
                                "n_tokens": int(n_cal_tokens_seen),
                            },
                            tmp_cache,
                        )
                        os.replace(tmp_cache, cache_file)
                    print(
                        f"[tritspeed-convert] [{idx_i + 1}/{len(todo_layers)}] L{li:02d}: "
                        f"2p_rmse={ld_r1['stats']['post_buss_rel_rmse']:.4f} "
                        f"g_mean={ld_r1['stats']['g_mean']:.4f} "
                        f"1p={len(final_layer['selected_1p'])}/{E} "
                        f"({ld_r1['stats']['seconds'] + (r1b['stats']['seconds'] if r1b else 0.0):.1f}s)",
                        file=sys.stderr,
                    )
                    del W_gate, W_up, W_down, X, topk_idx, topk_w, ld_r1, r1b
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()

                planes_arr = final_layer["planes"]
                if linfo["fused"]:
                    plane_weights[linfo["gate_up"]] = {
                        "p1": np.concatenate([final_layer["packed_p1"]["gate"], final_layer["packed_p1"]["up"]], axis=1),
                        "s1": np.concatenate([final_layer["scales_p1"]["gate"], final_layer["scales_p1"]["up"]], axis=1),
                        "p2": np.concatenate([final_layer["packed_p2"]["gate"], final_layer["packed_p2"]["up"]], axis=1),
                        "s2": np.concatenate([final_layer["scales_p2"]["gate"], final_layer["scales_p2"]["up"]], axis=1),
                        "planes": planes_arr,
                    }
                else:
                    for proj_key, t_name in (("gate", linfo["gate"]), ("up", linfo["up"])):
                        plane_weights[t_name] = {
                            "p1": final_layer["packed_p1"][proj_key],
                            "s1": final_layer["scales_p1"][proj_key],
                            "p2": final_layer["packed_p2"][proj_key],
                            "s2": final_layer["scales_p2"][proj_key],
                            "planes": planes_arr,
                        }
                plane_weights[linfo["down"]] = {
                    "p1": final_layer["packed_p1"]["down"],
                    "s1": final_layer["scales_p1"]["down"],
                    "p2": final_layer["packed_p2"]["down"],
                    "s2": final_layer["scales_p2"]["down"],
                    "planes": planes_arr,
                }

            # Step 3: Write §3.4 plane file
            extra_tensors: dict[str, np.ndarray] = {}
            if args.rot == "h128":
                rot_spec = RotationSpec(mode="hadamard", block_in=128, block_mid=128, signs="identity")
            else:
                assert d_in_seen is not None and d_mid_seen is not None
                b_mid = min(256, d_mid_seen)
                extra_tensors["rot.signs.in"] = _signed_hadamard_signs(d_in_seen, 404)
                extra_tensors["rot.signs.mid"] = _signed_hadamard_signs(b_mid, 505)
                rot_spec = RotationSpec(
                    mode="hadamard",
                    block_in=d_in_seen,
                    block_mid=b_mid,
                    signs={"in": "rot.signs.in", "mid": "rot.signs.mid"},
                )

            header = PlaneFileHeader(
                source_model_id=str(gguf.kv_value("general.name") or in_path.stem),
                source_revision=str(gguf.kv_value("general.basename") or ""),
                rotation=rot_spec,
                recipe={
                    "name": "twinplane",
                    "tool": "tritspeed-convert",
                    "version": __version__,
                    "arch": cfg.arch,
                    "polish": args.polish,
                    "rot": args.rot,
                    "one_plane_share": one_plane_share,
                    "shrink_n0": args.shrink_n0,
                    "damp": args.damp,
                    "bussgang_prior": args.bussgang_prior,
                    "n_cal_tokens": n_cal_tokens_seen,
                    "layers": todo_layers,
                    "skipped_nextn_layers": skipped_nextn_layers,
                    "capture": capture_info,
                },
            )

        planes_path = Path(args.planes_out) if args.planes_out else (work_dir / f"{in_path.stem}.tsplanes.safetensors")
        planes_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[tritspeed-convert] writing plane file -> {planes_path}", file=sys.stderr)
        write_plane_file(planes_path, header, plane_weights, extra_tensors=extra_tensors or None)
        del plane_weights

        if args.planes_only:
            print(
                f"[tritspeed-convert] DONE (--planes-only) in {time.time() - t_start:.1f}s -> {planes_path}",
                file=sys.stderr,
            )
            return 0

        # Step 4: Pack plane file + source body via tritspeed-pack
        pack_argv = [
            "--in", str(in_path),
            "--planes", str(planes_path),
            "--layout", layout,
            "--out", str(args.out_path),
        ]
        if args.check_bin:
            pack_argv.extend(["--check-bin", args.check_bin])
        if args.eval_bin:
            pack_argv.extend(["--eval-bin", args.eval_bin])
        if args.no_check_run:
            pack_argv.append("--no-check-run")
        if args.reference_out:
            pack_argv.extend(["--reference-out", args.reference_out])
        if args.report:
            pack_argv.extend(["--report-json", args.report])

        print(f"[tritspeed-convert] invoking tritspeed-pack --layout {layout} -> {args.out_path}", file=sys.stderr)
        rc = pack_main(pack_argv)
        if rc != 0:
            return rc
        print(
            f"[tritspeed-convert] DONE in {time.time() - t_start:.1f}s -> {args.out_path}",
            file=sys.stderr,
        )
        return 0
    finally:
        if tmp_work_obj is not None:
            tmp_work_obj.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())

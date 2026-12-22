"""Structured JSON + short text report formatting for tritspeed-pack (spec §3.5, MIT)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class TensorReportEntry:
    name: str
    shape: list[int]
    type_in: str
    type_out: str
    status: str                  # "packed", "relabelled", "kept_as_source", "added", "replaced"
    n_elems: int
    bytes_out: int
    bpw: float
    reason: str = ""
    max_rel_err: float = 0.0
    readback_sha256: str = ""
    readback_ok: bool | None = None
    source_fidelity_ok: bool | None = None
    source_max_rel_err: float = 0.0


@dataclass
class BackendRunResult:
    backend: str
    loaded: bool
    has_nan: bool
    n_prompts: int
    n_tokens_per_prompt: int
    top1_agreement: float | None = None
    kl_mean: float | None = None
    kl_max: float | None = None
    kl_step0_max: float | None = None
    error: str = ""


@dataclass
class PackReport:
    tool: str
    version: str
    git_sha: str
    input_kind: str
    arch: str
    layout: str
    alignment: int
    sources: list[dict[str, str]]
    output_path: str
    output_sha256: str
    rotation: dict[str, Any]
    type_registry: dict[str, Any]
    tensors: list[TensorReportEntry] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    checks: dict[str, Any] = field(default_factory=dict)

    def finalize_summary(self) -> None:
        packed = [t for t in self.tensors if t.status in ("packed", "relabelled")]
        kept = [t for t in self.tensors if t.status == "kept_as_source"]
        added = [t for t in self.tensors if t.status == "added"]
        total_elems = sum(t.n_elems for t in self.tensors)
        total_bytes = sum(t.bytes_out for t in self.tensors)
        packed_elems = sum(t.n_elems for t in packed)
        packed_bytes = sum(t.bytes_out for t in packed)
        by_reason: dict[str, int] = {}
        for t in kept:
            key = t.reason or "kept"
            by_reason[key] = by_reason.get(key, 0) + 1
        self.summary = {
            "n_tensors_out": len(self.tensors),
            "n_packed": len(packed),
            "n_kept_as_source": len(kept),
            "n_added": len(added),
            "total_elems": total_elems,
            "total_bytes": total_bytes,
            "overall_bpw": (8.0 * total_bytes / total_elems) if total_elems else 0.0,
            "packed_elems": packed_elems,
            "packed_bytes": packed_bytes,
            "packed_bpw": (8.0 * packed_bytes / packed_elems) if packed_elems else 0.0,
            "kept_reasons": by_reason,
            "max_scale_rel_err": max((t.max_rel_err for t in self.tensors), default=0.0),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2) + "\n"

    def to_text(self) -> str:
        s = self.summary
        lines = [
            f"tritspeed-pack {self.version} (git {self.git_sha})",
            f"  input_kind : {self.input_kind}",
            f"  arch       : {self.arch}",
            f"  layout     : {self.layout} (alignment={self.alignment})",
            f"  rotation   : {json.dumps(self.rotation, separators=(',', ':'))}",
            f"  output     : {self.output_path}",
            f"  sha256     : {self.output_sha256}",
            f"  tensors    : {s.get('n_tensors_out', 0)} total "
            f"({s.get('n_packed', 0)} packed, {s.get('n_kept_as_source', 0)} kept, {s.get('n_added', 0)} added)",
            f"  packed bpw : {s.get('packed_bpw', 0.0):.4f} "
            f"(overall {s.get('overall_bpw', 0.0):.4f}, max_scale_rel_err={s.get('max_scale_rel_err', 0.0):.3e})",
        ]
        reqs = s.get("requires") or []
        if reqs:
            lines.append(f"  requires   : {', '.join(reqs)} (engine-pending; requires matching llama.cpp runtime)")
        kept_reasons = s.get("kept_reasons") or {}
        if kept_reasons:
            lines.append("  kept-as-source:")
            for t in self.tensors:
                if t.status == "kept_as_source":
                    lines.append(f"    - {t.name} ({t.type_in} -> {t.type_out}): {t.reason}")
        if self.checks:
            lines.append("  checks:")
            c1 = self.checks.get("readback")
            if c1 is not None:
                lines.append(f"    1. bit-identical read-back : {'PASS' if c1.get('ok') else 'FAIL'} ({c1.get('n_checked', 0)} tensors)")
            c2 = self.checks.get("source_fidelity")
            if c2 is not None:
                lines.append(
                    f"    2. source fidelity         : {'PASS' if c2.get('ok') else 'FAIL'} "
                    f"(max_rel_err={c2.get('max_rel_err', 0.0):.3e}, bit_exact={c2.get('bit_exact', False)})"
                )
            c3 = self.checks.get("load_and_run")
            if c3 is not None:
                for b in c3.get("backends", []):
                    status = "PASS" if (b.get("loaded") and not b.get("has_nan")) else "FAIL"
                    extra = ""
                    if b.get("top1_agreement") is not None:
                        extra = f", top1={b['top1_agreement']:.4f}, KL_mean={b['kl_mean']:.6f}, KL_max={b['kl_max']:.6f}"
                    if b.get("error"):
                        extra += f", err={b['error']}"
                    lines.append(f"    3. load & run [{b['backend']:6s}]     : {status}{extra}")
        return "\n".join(lines) + "\n"

    def write(self, json_path: Path | None = None, txt_path: Path | None = None) -> None:
        if json_path is not None:
            json_path.write_text(self.to_json(), encoding="utf-8")
        if txt_path is not None:
            txt_path.write_text(self.to_text(), encoding="utf-8")

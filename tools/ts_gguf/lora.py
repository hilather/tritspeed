"""Body LoRA export (`tritspeed-pack lora`) and `--merge-lora` delta builder (spec §5.5, MIT).

Reuses pinned llama.cpp's own `conversion/` model classes and `modify_tensors` (zero hand-coded
head permutations) and enforces the §5.5 required per-weight float64 parity check (< 1e-6) plus
end-to-end `base + --lora` vs merged-float-reference verification via `ts-pack-eval`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Callable, Iterable, Sequence, SupportsIndex, cast

import numpy as np

from .formats import (
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    bf16_to_f32,
    f32_to_bf16_u8,
)
from .gguf_io import (
    GGUFValueType,
    GgufInput,
    GgufKV,
    OutputTensorSpec,
    type_name,
    write_gguf_via_gguf_py,
)
from .planes import SafetensorsReader


def _ensure_llama_conversion() -> tuple[Any, Any]:
    """Locate pinned llama.cpp's `conversion` package (next to gguf-py) and import torch + conversion."""
    try:
        import torch
    except ImportError as exc:
        raise SystemExit(f"REFUSE: `tritspeed-pack lora` requires PyTorch: {exc}")

    here = Path(__file__).resolve()
    repo_root = here.parents[2]
    candidates = [
        os.environ.get("TRITSPEED_LLAMA_SRC", ""),
        str(Path(os.environ["TRITSPEED_GGUF_PY"]).parent) if os.environ.get("TRITSPEED_GGUF_PY") else "",
        str(repo_root / "llama.cpp-tritspeed"),
    ]
    for cand in candidates:
        if cand and (Path(cand) / "conversion" / "__init__.py").is_file():
            if cand not in sys.path:
                sys.path.insert(0, cand)
            gguf_py = str(Path(cand) / "gguf-py")
            if gguf_py not in sys.path:
                sys.path.insert(0, gguf_py)
            break
    try:
        import conversion  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            f"REFUSE: pinned llama.cpp `conversion/` package not found (set TRITSPEED_LLAMA_SRC): {exc}"
        )
    return torch, conversion


# ---------------------------------------------------------------------------
# LoraTorchTensor (MIT, adapted from stock llama.cpp convert_lora_to_gguf.py)
# Runs unmodified converter `modify_tensors` (splits, slices, permutes, V-head reorders)
# directly on (A, B) factor pairs without hand-coding per-arch permutations.
# ---------------------------------------------------------------------------

def _make_lora_tensor_class(torch: Any) -> type:
    class LoraTorchTensor:
        def __init__(self, A: Any, B: Any):
            assert len(A.shape) == len(B.shape)
            assert A.shape[-2] == B.shape[-1]
            if A.dtype != B.dtype:
                A = A.to(torch.float64)
                B = B.to(torch.float64)
            self._lora_A = A
            self._lora_B = B
            self._rank = int(B.shape[-1])

        def get_lora_A_B(self) -> tuple[Any, Any]:
            return (self._lora_A, self._lora_B)

        @property
        def dtype(self) -> Any:
            return self._lora_A.dtype

        @property
        def shape(self) -> tuple[int, ...]:
            return (*self._lora_B.shape[:-1], self._lora_A.shape[-1])

        @property
        def ndim(self) -> int:
            return len(self.shape)

        def size(self, dim: int | None = None) -> Any:
            return self.shape if dim is None else self.shape[dim]

        def dim(self) -> int:
            return len(self.shape)

        def contiguous(self) -> LoraTorchTensor:
            return LoraTorchTensor(self._lora_A.contiguous(), self._lora_B.contiguous())

        def __getitem__(self, indices: Any) -> LoraTorchTensor:
            shape = self.shape
            if isinstance(indices, SupportsIndex):
                if len(shape) > 2:
                    return LoraTorchTensor(self._lora_A[indices], self._lora_B[indices])
                raise NotImplementedError
            if isinstance(indices, slice):
                if len(shape) > 2:
                    return LoraTorchTensor(self._lora_A[indices], self._lora_B[indices])
                return LoraTorchTensor(self._lora_A, self._lora_B[indices])
            if isinstance(indices, tuple):
                assert len(indices) > 0
                if indices[-1] is Ellipsis:
                    return self[indices[:-1]]
                expanded = tuple(
                    u
                    for v in (
                        ((slice(None, None) for _ in range(len(indices) - 1)) if i is Ellipsis else (i,))
                        for i in indices
                    )
                    for u in v
                )
                if len(expanded) < len(shape):
                    expanded = (*expanded, *(slice(None, None) for _ in range(len(expanded), len(shape))))
                indices_A = (
                    *(
                        (j.__index__() % self._lora_A.shape[i] if isinstance(j, SupportsIndex) else slice(None, None))
                        for i, j in enumerate(expanded[:-2])
                    ),
                    slice(None, None),
                    expanded[-1],
                )
                indices_B = expanded[:-1]
                return LoraTorchTensor(self._lora_A[indices_A], self._lora_B[indices_B])
            raise NotImplementedError

        def reshape(self, *shape: Any) -> LoraTorchTensor:
            new_shape = shape[0] if isinstance(shape[0], tuple) else shape
            orig_shape = self.shape
            if len(new_shape) < 2:
                raise NotImplementedError
            if any(d == -1 for d in new_shape):
                n_elems = math.prod(orig_shape)
                n_new = math.prod(d if d != -1 else 1 for d in new_shape)
                assert n_elems % n_new == 0
                new_shape = tuple(d if d != -1 else n_elems // n_new for d in new_shape)
            if new_shape[-1] != orig_shape[-1]:
                raise NotImplementedError
            shape_A = (*(1 for _ in new_shape[:-2]), self._rank, orig_shape[-1])
            shape_B = (*new_shape[:-1], self._rank)
            return LoraTorchTensor(self._lora_A.reshape(shape_A), self._lora_B.reshape(shape_B))

        def view(self, *size: Any) -> LoraTorchTensor:
            return self.reshape(*size)

        def permute(self, *dims: int) -> LoraTorchTensor:
            shape = self.shape
            dims_n = tuple(d - len(shape) if d >= 0 else d for d in dims)
            if dims_n[-1] == -1:
                assert all(d == 1 for d in self._lora_A.shape[:-2])
                return LoraTorchTensor(self._lora_A, self._lora_B.permute(*dims_n))
            if len(shape) == 2 and dims_n[-1] == -2 and dims_n[-2] == -1:
                return LoraTorchTensor(self._lora_B.permute(*dims_n), self._lora_A.permute(*dims_n))
            raise NotImplementedError

        def transpose(self, dim0: int, dim1: int) -> LoraTorchTensor:
            dims = list(range(len(self.shape)))
            dims[dim0], dims[dim1] = dims[dim1], dims[dim0]
            return self.permute(*dims)

        def split(self, split_size: int | Sequence[int], dim: int = 0) -> tuple[LoraTorchTensor, ...]:
            ndim = len(self.shape)
            if dim < 0:
                dim += ndim
            if dim == ndim - 1:
                return tuple(LoraTorchTensor(a, self._lora_B) for a in self._lora_A.split(split_size, dim=-1))
            if dim == ndim - 2:
                return tuple(LoraTorchTensor(self._lora_A, b) for b in self._lora_B.split(split_size, dim=-2))
            b_chunks = self._lora_B.split(split_size, dim=dim)
            if self._lora_A.shape[dim] == 1:
                return tuple(LoraTorchTensor(self._lora_A, b) for b in b_chunks)
            a_chunks = self._lora_A.split(split_size, dim=dim)
            return tuple(LoraTorchTensor(a, b) for a, b in zip(a_chunks, b_chunks))

        def to(self, *args: Any, **kwargs: Any) -> LoraTorchTensor:
            return LoraTorchTensor(self._lora_A.to(*args, **kwargs), self._lora_B.to(*args, **kwargs))

        def __mul__(self, other: Any) -> LoraTorchTensor:
            return LoraTorchTensor(self._lora_A, self._lora_B * other)

        def __rmul__(self, other: Any) -> LoraTorchTensor:
            return self * other

        @classmethod
        def __torch_function__(cls, func: Callable[..., Any], types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
            del types
            kwargs = kwargs or {}
            if func is torch.permute:
                return type(args[0]).permute(*args, **kwargs)
            if func is torch.reshape:
                return type(args[0]).reshape(*args, **kwargs)
            if func is torch.stack:
                dim = kwargs.get("dim", 0)
                assert dim == 0
                return LoraTorchTensor(
                    torch.stack([a._lora_A for a in args[0]], dim),
                    torch.stack([b._lora_B for b in args[0]], dim),
                )
            if func is torch.cat:
                dim = kwargs.get("dim", 0)
                assert dim == 0
                if len(args[0][0].shape) > 2:
                    return LoraTorchTensor(
                        torch.cat([a._lora_A for a in args[0]], dim),
                        torch.cat([b._lora_B for b in args[0]], dim),
                    )
                if all(torch.equal(args[0][0]._lora_A, t._lora_A) for t in args[0][1:]):
                    return LoraTorchTensor(args[0][0]._lora_A, torch.cat([b._lora_B for b in args[0]], dim))
                raise NotImplementedError
            if func is torch.split:
                tensor, split_size = args[0], args[1]
                dim = args[2] if len(args) > 2 else kwargs.get("dim", 0)
                return tensor.split(split_size, dim=dim)
            raise NotImplementedError

    return LoraTorchTensor


# ---------------------------------------------------------------------------
# PEFT Adapter Loader & Base HF Hparams Synthesis from GGUF
# ---------------------------------------------------------------------------

def _get_base_tensor_name(lora_tensor_name: str) -> str:
    base_name = lora_tensor_name
    for prefix in ("base_model.model.",):
        if base_name.startswith(prefix):
            base_name = base_name[len(prefix):]
    for suf in (".lora_A.default.weight", ".lora_B.default.weight", ".lora_A.weight", ".lora_B.weight"):
        if base_name.endswith(suf):
            return base_name[:-len(suf)] + ".weight"
    for suf in (".lora_embedding_A.default", ".lora_embedding_B.default", ".lora_embedding_A", ".lora_embedding_B"):
        if base_name.endswith(suf):
            return base_name[:-len(suf)] + ".weight"
    return base_name


def _load_peft_adapter(peft_dir: Path, torch: Any) -> tuple[dict[str, Any], dict[str, tuple[Any, Any]]]:
    """Load adapter_config.json and (lora_A, lora_B) pairs in float64."""
    cfg_path = peft_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise SystemExit(f"REFUSE: PEFT adapter_config.json not found in {peft_dir}")
    lparams = json.loads(cfg_path.read_text(encoding="utf-8"))

    raw_tensors: dict[str, Any] = {}
    st_path = peft_dir / "adapter_model.safetensors"
    bin_path = peft_dir / "adapter_model.bin"
    if st_path.is_file():
        with SafetensorsReader(st_path) as r:
            for k in r.keys():
                dt, _ = r.get_tensor_info(k)
                arr = np.array(r.get_tensor(k), copy=True)
                if dt == "BF16":
                    raw_tensors[k] = torch.from_numpy(arr).view(torch.bfloat16).to(torch.float64)
                else:
                    raw_tensors[k] = torch.from_numpy(arr).to(torch.float64)
    elif bin_path.is_file():
        loaded = torch.load(bin_path, map_location="cpu", weights_only=True)
        for k, v in loaded.items():
            raw_tensors[k] = v.to(torch.float64)
    else:
        raise SystemExit(f"REFUSE: neither adapter_model.safetensors nor adapter_model.bin found in {peft_dir}")

    pairs: dict[str, list[Any]] = {}  # base_name -> [A, B]
    for name, tensor in raw_tensors.items():
        if ".base_layer." in name:
            continue
        is_a = ".lora_A." in name or ".lora_embedding_A" in name
        is_b = ".lora_B." in name or ".lora_embedding_B" in name
        if not is_a and not is_b:
            raise SystemExit(f"REFUSE: unexpected non-LoRA tensor {name!r} in PEFT adapter")
        bname = _get_base_tensor_name(name)
        slot = pairs.setdefault(bname, [None, None])
        slot[0 if is_a else 1] = tensor

    complete: dict[str, tuple[Any, Any]] = {}
    for bname, (a, b) in sorted(pairs.items()):
        if a is None or b is None:
            raise SystemExit(f"REFUSE: incomplete LoRA pair for {bname!r} (missing A or B)")
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise SystemExit(f"REFUSE: non-finite values in LoRA factors for {bname!r}")
        complete[bname] = (a, b)
    if not complete:
        raise SystemExit(f"REFUSE: PEFT adapter in {peft_dir} contains zero LoRA A/B pairs")
    return lparams, complete


def _synthesize_hparams_from_gguf(base_gguf: GgufInput) -> dict[str, Any]:
    """Synthesize minimal HF-compatible hparams dict from base GGUF KVs when --base-hf is omitted."""
    arch = str(base_gguf.kv_value("general.architecture") or "")
    if not arch:
        raise SystemExit("REFUSE: base GGUF missing general.architecture")

    def kv(suf: str, default: Any = None) -> Any:
        return base_gguf.kv_value(f"{arch}.{suf}", default)

    n_layer = int(kv("block_count", 0))
    n_embd = int(kv("embedding_length", 0))
    n_ff = int(kv("feed_forward_length", 0))
    n_head = int(kv("attention.head_count", 1))
    n_head_kv = int(kv("attention.head_count_kv", n_head))
    head_dim = int(kv("attention.key_length", n_embd // max(1, n_head)))
    n_vocab = len(base_gguf.kv_value("tokenizer.ggml.tokens") or []) or int(
        base_gguf.tensor_map["token_embd.weight"].shape_c[0]
    )

    arch_to_hf: dict[str, str] = {
        "llama": "LlamaForCausalLM",
        "bitnet": "BitNetForCausalLM",
        "qwen3": "Qwen3ForCausalLM",
        "qwen3moe": "Qwen3MoeForCausalLM",
        "qwen35": "Qwen3_5ForCausalLM",
        "qwen35moe": "Qwen3_5MoeForCausalLM",
        "qwen4exp": "Qwen4ExpForCausalLM",
    }
    if arch not in arch_to_hf:
        raise SystemExit(
            f"REFUSE: cannot auto-synthesize HF config for arch={arch!r}; pass --base-hf <hf-config-dir>"
        )

    hp: dict[str, Any] = {
        "architectures": [arch_to_hf[arch]],
        "hidden_size": n_embd,
        "intermediate_size": n_ff,
        "num_hidden_layers": n_layer,
        "num_attention_heads": n_head,
        "num_key_value_heads": n_head_kv,
        "head_dim": head_dim,
        "vocab_size": n_vocab,
        "rms_norm_eps": float(kv("attention.layer_norm_rms_epsilon", 1e-5)),
        "tie_word_embeddings": "output.weight" not in base_gguf.tensor_map,
    }
    if kv("expert_count") is not None:
        hp["num_experts"] = int(kv("expert_count"))
        hp["num_experts_per_tok"] = int(kv("expert_used_count", 1))
        hp["moe_intermediate_size"] = int(kv("expert_feed_forward_length", n_ff))
        if kv("expert_shared_feed_forward_length") is not None:
            hp["shared_expert_intermediate_size"] = int(kv("expert_shared_feed_forward_length"))
    if arch in ("qwen4exp", "qwen35moe", "qwen35"):
        rec = kv("attention.recurrent_layers")
        if rec is not None:
            hp["layer_types"] = ["linear_attention" if bool(x) else "full_attention" for x in rec]
        if kv("ssm.group_count") is not None:
            hp["linear_num_key_heads"] = int(kv("ssm.group_count"))
            hp["linear_num_value_heads"] = int(kv("ssm.time_step_rank"))
            hp["linear_key_head_dim"] = int(kv("ssm.state_size"))
            hp["linear_value_head_dim"] = int(kv("ssm.state_size"))
            hp["linear_conv_kernel_dim"] = int(kv("ssm.conv_kernel", 4))
        if arch == "qwen4exp":
            hp["hc_count"] = int(kv("hyper_connection.count", 2))
            hp["hc_lowrank"] = int(kv("hyper_connection.low_rank", 16))
            hp["indexer_n_heads"] = int(kv("attention.indexer.head_count", 2))
            hp["indexer_head_dim"] = int(kv("attention.indexer.key_length", 32))
            hp["indexer_budget"] = int(kv("attention.indexer.top_k", 8))
            hp["indexer_compress_ratio"] = 1
    return hp


def _instantiate_converter(conversion: Any, hparams: dict[str, Any], hf_dir: Path | None) -> Any:
    """Instantiate pinned llama.cpp's ModelBase subclass solely for name mapping & modify_tensors."""
    import gguf as gguf_mod

    model_arch = conversion.get_model_architecture(hparams, conversion.ModelType.TEXT)
    model_class = conversion.get_model_class(model_arch)

    has_mtp = int(hparams.get("mtp_num_hidden_layers", 0) or 0) > 0

    class _DryConverter(model_class):  # type: ignore[misc]
        model_arch = model_class.model_arch
        no_mtp = not has_mtp

        def set_vocab(self) -> None:
            pass

        def set_gguf_parameters(self) -> None:
            pass

        def get_tensors(self) -> Iterable[tuple[str, Any]]:
            return ()

    with tempfile.TemporaryDirectory(prefix="ts-lora-conv-") as td:
        fake_dir = hf_dir if hf_dir is not None else Path(td)
        fake_out = Path(td) / "dry.gguf"
        inst = _DryConverter(
            fake_dir,
            gguf_mod.LlamaFileType.ALL_F32,
            fake_out,
            use_temp_file=False,
            dry_run=True,
            hparams=hparams,
        )
    return inst


def _extract_bid(name: str) -> int | None:
    parts = name.split(".")
    for i, p in enumerate(parts[:-1]):
        if p == "layers" and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return None


def _run_modify_on_peft(
    torch: Any,
    conversion: Any,
    hparams: dict[str, Any],
    hf_dir: Path | None,
    pairs: dict[str, tuple[Any, Any]],
    lora_alpha: float,
) -> tuple[dict[str, tuple[Any, Any, float]], dict[str, Any]]:
    """Run converter's own `modify_tensors` on BOTH:
      1. LoraTorchTensor(A, B) -> {gguf_name: (lora_a, lora_b, scale)}
      2. Dense ΔW = scale * (B @ A) -> {gguf_name: delta_w_expected_f64}

    Using two independent converter instances ensures any stateful merges/splits behave identically
    for factors and dense weights.
    """
    LoraTorchTensor = _make_lora_tensor_class(torch)
    conv_lora = _instantiate_converter(conversion, hparams, hf_dir)
    conv_dense = _instantiate_converter(conversion, hparams, hf_dir)

    # Clear hadamard manifest so modify_tensors always outputs llama.cpp's canonical `cur` basis
    # (even when base GGUF has prism.hadamard.gdn_v_grouped=true, LoRA reads `cur` in tiled V order!).
    conv_lora.hadamard_folded_names = lambda: set()
    conv_dense.hadamard_folded_names = lambda: set()
    # Disable _SHARED_INPUT_MERGES on conv_dense to match conv_lora (which skips shared-input merges
    # via `hasattr(data, "get_lora_A_B")` in conversion/qwen.py).
    if hasattr(conv_dense, "_SHARED_INPUT_MERGES"):
        conv_dense._SHARED_INPUT_MERGES = ()
    if hasattr(conv_lora, "_SHARED_INPUT_MERGES"):
        conv_lora._SHARED_INPUT_MERGES = ()

    lora_out: dict[str, tuple[Any, Any, float]] = {}
    dense_out: dict[str, Any] = {}

    for base_name, (a_f64, b_f64) in pairs.items():
        r = int(a_f64.shape[-2])
        scale = float(lora_alpha) / float(r)
        bid = _extract_bid(base_name)

        # Normalize filter_tensors if converter rewrites names (e.g. MTP prefix)
        f_lora = conv_lora.filter_tensors((base_name, lambda: None))
        if f_lora is None:
            continue
        mapped_base = f_lora[0]
        bid_mapped = _extract_bid(mapped_base)
        if bid_mapped is None:
            bid_mapped = bid

        # 1. Factors through modify_tensors
        lt = LoraTorchTensor(a_f64, b_f64)
        for dest_name, dest_data in conv_lora.modify_tensors(cast(Any, lt), mapped_base, bid_mapped):
            if not hasattr(dest_data, "get_lora_A_B"):
                raise SystemExit(f"REFUSE: converter produced non-LoRA tensor for {dest_name!r}")
            la, lb = dest_data.get_lora_A_B()
            if "token_embd.weight" in dest_name:
                la = la.T.contiguous()
            lora_out[dest_name] = (la.contiguous(), lb.contiguous(), scale)

        # 2. Dense delta ΔW = scale * (B @ A) through modify_tensors as if it were the base weight
        dw = (b_f64 @ a_f64) * scale
        for dest_name, dest_dw in conv_dense.modify_tensors(dw, mapped_base, bid_mapped):
            dense_out[dest_name] = dest_dw.to(torch.float64).contiguous()

    return lora_out, dense_out


def compute_peft_gguf_deltas(
    peft_dir: str | os.PathLike[str],
    base_gguf: GgufInput,
    base_hf_dir: str | os.PathLike[str] | None = None,
) -> dict[str, np.ndarray]:
    """Compute per-GGUF-tensor dense float64 deltas `ΔW` for `--merge-lora` (§5.5)."""
    torch, conversion = _ensure_llama_conversion()
    peft_p = Path(peft_dir)
    hf_p = Path(base_hf_dir) if base_hf_dir else None
    lparams, pairs = _load_peft_adapter(peft_p, torch)
    alpha = float(lparams.get("lora_alpha", lparams.get("r", 1)))
    hparams = (
        conversion.ModelBase.load_hparams(hf_p, False)
        if hf_p is not None
        else _synthesize_hparams_from_gguf(base_gguf)
    )
    _, dense_out = _run_modify_on_peft(torch, conversion, hparams, hf_p, pairs, alpha)
    return {k: v.cpu().numpy() for k, v in dense_out.items()}


# ---------------------------------------------------------------------------
# `tritspeed-pack lora` Main Entry Point (§5.5)
# ---------------------------------------------------------------------------

@dataclass
class LoraExportReport:
    adapter_path: str
    base_path: str
    arch: str
    outtype: str
    lora_alpha: float
    n_weights: int
    max_weight_rel_l2_f64: float
    per_weight_parity: dict[str, float]
    end_to_end: dict[str, Any] | None = None


def export_lora_adapter(
    peft_dir: str | os.PathLike[str],
    base_gguf_path: str | os.PathLike[str],
    out_path: str | os.PathLike[str],
    *,
    base_hf_dir: str | os.PathLike[str] | None = None,
    outtype: str = "f32",
    reference_float: str | os.PathLike[str] | None = None,
    eval_bin: str | os.PathLike[str] | None = None,
    run_check3: bool = True,
    check3_tokens: int = 16,
    threads: int = 4,
    overwrite: bool = False,
    report_json: str | os.PathLike[str] | None = None,
    log: Callable[[str], None] = print,
) -> LoraExportReport:
    from .pack import CHECK3_PROMPTS, _compute_kl_and_top1, find_tool_binary

    torch, conversion = _ensure_llama_conversion()
    peft_p = Path(peft_dir)
    base_p = Path(base_gguf_path)
    out_p = Path(out_path)
    hf_p = Path(base_hf_dir) if base_hf_dir else None

    if out_p.exists() and not overwrite:
        raise SystemExit(f"REFUSE: adapter output {out_p} already exists (pass --overwrite)")
    if outtype not in ("f32", "f16", "bf16"):
        raise SystemExit(f"REFUSE: unsupported --outtype {outtype!r} (want f32, f16, or bf16)")

    lparams, pairs = _load_peft_adapter(peft_p, torch)
    lora_alpha = float(lparams["lora_alpha"])

    with GgufInput(base_p) as base_gguf:
        arch = str(base_gguf.kv_value("general.architecture") or "")
        if not arch:
            raise SystemExit("REFUSE: base GGUF missing general.architecture")
        hparams = (
            conversion.ModelBase.load_hparams(hf_p, False)
            if hf_p is not None
            else _synthesize_hparams_from_gguf(base_gguf)
        )
        lora_out, dense_expected = _run_modify_on_peft(torch, conversion, hparams, hf_p, pairs, lora_alpha)
        if not lora_out:
            raise SystemExit("REFUSE: no LoRA tensors remained after converter modify_tensors")
        if set(lora_out.keys()) != set(dense_expected.keys()):
            raise SystemExit(
                f"REFUSE: converter key mismatch between LoRA factors and dense delta: "
                f"{sorted(set(lora_out.keys()) ^ set(dense_expected.keys()))}"
            )

        # Verify every adapted tensor exists in base GGUF with exact matching logical shape.
        # For pruned routers (`blk.N.ffn_gate_inp.weight`), automatically slice `lora_b` rows by `ffn_exp_keep`
        # (or `tritspeed.expert_keep.N` KV) so zero-runtime-gather router LoRAs match pre-sliced routers.
        import re as _re
        _router_re = _re.compile(r"^blk\.(\d+)\.ffn_gate_inp\.weight$")
        for gname in sorted(dense_expected.keys()):
            dw_exp = dense_expected[gname]
            if gname not in base_gguf.tensor_map:
                raise SystemExit(f"REFUSE: LoRA target {gname!r} not found in base GGUF {base_p}")
            base_sh = base_gguf.tensor_map[gname].shape_c
            if tuple(dw_exp.shape) != base_sh:
                rm = _router_re.match(gname)
                sliced_router = False
                if rm is not None and len(base_sh) == 2 and dw_exp.shape[1] == base_sh[1]:
                    li_r = int(rm.group(1))
                    keep_arr: np.ndarray | None = None
                    kp_name = f"blk.{li_r}.ffn_exp_keep"
                    if kp_name in base_gguf.tensor_map:
                        keep_arr = np.array(
                            base_gguf.tensor_u8_view(kp_name).view("<i4"), dtype=np.int64, copy=True
                        )
                    else:
                        kv_kp = base_gguf.kv_value(f"tritspeed.expert_keep.{li_r}")
                        if kv_kp is not None:
                            keep_arr = np.array(kv_kp, dtype=np.int64)
                    if keep_arr is not None and keep_arr.size == base_sh[0] and int(np.max(keep_arr)) < dw_exp.shape[0]:
                        k_t = torch.from_numpy(keep_arr)
                        la_r, lb_r, sc_r = lora_out[gname]
                        lora_out[gname] = (la_r, lb_r[k_t].contiguous(), sc_r)
                        dense_expected[gname] = dw_exp[k_t].contiguous()
                        sliced_router = True
                if not sliced_router:
                    raise SystemExit(
                        f"REFUSE: LoRA target {gname!r} delta shape {tuple(dw_exp.shape)} != base shape {base_sh}"
                    )

        # Pre-cast float64 algebraic parity check (verifies modify_tensors reorder on A/B == reorder on dense ΔW!)
        for gname in sorted(lora_out.keys()):
            la, lb, scale = lora_out[gname]
            dw_exp = dense_expected[gname].cpu().numpy()
            la_np = la.cpu().numpy()
            lb_np = lb.cpu().numpy()
            if "token_embd.weight" in gname:
                dw_ab = (lb_np @ la_np.T) * scale
            else:
                dw_ab = (lb_np @ la_np) * scale
            denom = max(float(np.linalg.norm(dw_exp)), 1e-12)
            rel = float(np.linalg.norm(dw_ab - dw_exp)) / denom
            if rel >= 1e-6:
                raise SystemExit(
                    f"REFUSE: pre-write LoRA parity failure on {gname!r}: rel_l2={rel:.3e} >= 1e-6 "
                    f"(head reorder or split mismatch)"
                )

    # Emit stock llama.cpp LoRA adapter GGUF atomically via <out>.partial
    partial_p = Path(str(out_p) + ".partial")
    specs: list[OutputTensorSpec] = []
    for gname in sorted(lora_out.keys()):
        la, lb, _scale = lora_out[gname]
        for suf, ten in ((".lora_a", la), (".lora_b", lb)):
            arr_f32 = ten.cpu().numpy().astype(np.float32)
            if outtype == "f32":
                a = np.ascontiguousarray(arr_f32, dtype="<f4")
                tid = GGML_TYPE_F32
                raw_b = a.tobytes()
            elif outtype == "f16":
                a = np.ascontiguousarray(arr_f32, dtype="<f2")
                tid = GGML_TYPE_F16
                raw_b = a.tobytes()
            else:
                raw_b = f32_to_bf16_u8(arr_f32).tobytes()
                tid = GGML_TYPE_BF16
            specs.append(
                OutputTensorSpec(
                    name=gname + suf,
                    shape_c=arr_f32.shape,
                    ggml_type=tid,
                    nbytes=len(raw_b),
                    data_fn=lambda b=raw_b: np.frombuffer(b, dtype=np.uint8),
                )
            )

    kvs = [
        GgufKV("general.type", "adapter", int(GGUFValueType.STRING)),
        GgufKV("adapter.type", "lora", int(GGUFValueType.STRING)),
        GgufKV("adapter.lora.alpha", float(lora_alpha), int(GGUFValueType.FLOAT32)),
    ]

    try:
        write_gguf_via_gguf_py(partial_p, arch=arch, kvs=kvs, tensors=specs, alignment=32, atomic=False)

        # Required §5.5 read-back parity check from the written adapter GGUF
        per_weight_rel: dict[str, float] = {}
        tol_readback = 1e-6 if outtype == "f32" else 5e-3
        with GgufInput(partial_p) as ad_in:
            for gname in sorted(dense_expected.keys()):
                _, _, scale = lora_out[gname]
                ta = ad_in.tensor_map[gname + ".lora_a"]
                tb = ad_in.tensor_map[gname + ".lora_b"]

                def _read_f64(ent: Any) -> np.ndarray:
                    rw = ad_in.tensor_u8_view(ent.name)
                    if ent.ggml_type == GGML_TYPE_F32:
                        return rw.view("<f4").reshape(ent.shape_c).astype(np.float64)
                    if ent.ggml_type == GGML_TYPE_F16:
                        return rw.view("<f2").reshape(ent.shape_c).astype(np.float64)
                    if ent.ggml_type == GGML_TYPE_BF16:
                        return bf16_to_f32(rw, ent.shape_c).astype(np.float64)
                    raise SystemExit(f"REFUSE: unsupported readback dtype {type_name(ent.ggml_type)}")

                la_rb = _read_f64(ta)
                lb_rb = _read_f64(tb)
                dw_rb = (lb_rb @ la_rb.T) * scale if "token_embd.weight" in gname else (lb_rb @ la_rb) * scale
                dw_exp = dense_expected[gname].cpu().numpy()
                denom = max(float(np.linalg.norm(dw_exp)), 1e-12)
                rel = float(np.linalg.norm(dw_rb - dw_exp)) / denom
                per_weight_rel[gname] = rel
                if rel >= tol_readback:
                    raise SystemExit(
                        f"CHECK LORA PARITY FAILED on {gname!r}: read-back rel_l2={rel:.3e} >= {tol_readback:.1e}"
                    )

        # End-to-end LoRA check via ts-pack-eval: base + --lora vs merged float reference (§5.5)
        e2e_res: dict[str, Any] | None = None
        if run_check3:
            eval_tool = find_tool_binary(str(eval_bin) if eval_bin else None, "ts-pack-eval")
            if eval_tool is None:
                raise SystemExit(
                    "REFUSE: ts-pack-eval binary not found for LoRA end-to-end check "
                    "(pass --eval-bin or --no-check-run)"
                )
            with tempfile.TemporaryDirectory(prefix="ts-lora-e2e-") as td:
                td_p = Path(td)
                prompt_file = td_p / "prompts.nul"
                prompt_file.write_bytes(("\0".join(CHECK3_PROMPTS) + "\0").encode("utf-8"))

                lora_logits_bin = td_p / "lora_logits.bin"
                p_lora = subprocess.run(
                    [
                        str(eval_tool), "run", "-m", str(base_p), "--lora", str(partial_p),
                        "-f", str(prompt_file), "-n", str(check3_tokens), "-ngl", "0",
                        "-t", str(threads), "-o", str(lora_logits_bin),
                    ],
                    capture_output=True, text=True, check=False,
                )
                if p_lora.returncode != 0:
                    raise SystemExit(
                        f"CHECK LORA E2E FAILED: ts-pack-eval failed on base + --lora (rc={p_lora.returncode}):\n{p_lora.stderr}"
                    )
                meta_l = json.loads(p_lora.stdout)
                if meta_l.get("has_nan"):
                    raise SystemExit("CHECK LORA E2E FAILED: NaN/Inf logits with LoRA adapter!")
                n_vocab = int(meta_l["n_vocab"])
                lora_logits = np.fromfile(lora_logits_bin, dtype="<f4").reshape(len(CHECK3_PROMPTS) * check3_tokens, n_vocab)

                # Build merged float reference if --reference-float was given, OR if base_p itself has float adapted tensors
                ref_source_p: Path | None = Path(reference_float) if reference_float else None
                if ref_source_p is None:
                    with GgufInput(base_p) as bg:
                        all_float = all(
                            bg.tensor_map[gn].ggml_type in (GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16)
                            for gn in dense_expected
                        )
                        is_rotated = bg.kv_value("prism.hadamard.version") is not None
                        if all_float and not is_rotated:
                            ref_source_p = base_p

                top1 = kl_mean = kl_max = kl_step0_max = None
                if ref_source_p is not None:
                    merged_p = td_p / "merged_ref.gguf"
                    with GgufInput(ref_source_p) as rf:
                        m_specs: list[OutputTensorSpec] = []
                        for te in rf.tensors:
                            if te.name in dense_expected:
                                rw = rf.tensor_u8_view(te.name)
                                if te.ggml_type == GGML_TYPE_F32:
                                    w64 = rw.view("<f4").reshape(te.shape_c).astype(np.float64)
                                elif te.ggml_type == GGML_TYPE_F16:
                                    w64 = rw.view("<f2").reshape(te.shape_c).astype(np.float64)
                                elif te.ggml_type == GGML_TYPE_BF16:
                                    w64 = bf16_to_f32(rw, te.shape_c).astype(np.float64)
                                else:
                                    raise SystemExit(
                                        f"REFUSE: --reference-float tensor {te.name!r} is not float ({type_name(te.ggml_type)})"
                                    )
                                merged_f32 = np.ascontiguousarray((w64 + dense_expected[te.name].cpu().numpy()).astype("<f4"))
                                raw_m = merged_f32.tobytes()
                                m_specs.append(
                                    OutputTensorSpec(
                                        name=te.name, shape_c=te.shape_c, ggml_type=GGML_TYPE_F32,
                                        nbytes=len(raw_m), data_fn=lambda b=raw_m: np.frombuffer(b, dtype=np.uint8),
                                    )
                                )
                            else:
                                m_specs.append(
                                    OutputTensorSpec(
                                        name=te.name, shape_c=te.shape_c, ggml_type=te.ggml_type,
                                        nbytes=te.nbytes, data_fn=lambda nm=te.name: rf.tensor_u8_view(nm),
                                    )
                                )
                        write_gguf_via_gguf_py(merged_p, arch=arch, kvs=rf.kvs, tensors=m_specs, alignment=32)

                    ref_logits_bin = td_p / "ref_logits.bin"
                    p_ref = subprocess.run(
                        [
                            str(eval_tool), "run", "-m", str(merged_p),
                            "-f", str(prompt_file), "-n", str(check3_tokens), "-ngl", "0",
                            "-t", str(threads), "-o", str(ref_logits_bin),
                        ],
                        capture_output=True, text=True, check=False,
                    )
                    if p_ref.returncode != 0:
                        raise SystemExit(
                            f"CHECK LORA E2E FAILED: ts-pack-eval failed on merged float ref:\n{p_ref.stderr}"
                        )
                    ref_logits = np.fromfile(ref_logits_bin, dtype="<f4").reshape(len(CHECK3_PROMPTS) * check3_tokens, n_vocab)
                    top1, kl_mean, kl_max = _compute_kl_and_top1(ref_logits, lora_logits)
                    _, _, kl_step0_max = _compute_kl_and_top1(ref_logits[0::check3_tokens], lora_logits[0::check3_tokens])

                e2e_res = {
                    "ok": True,
                    "has_nan": False,
                    "reference": str(ref_source_p) if ref_source_p else None,
                    "top1_agreement": top1,
                    "kl_mean": kl_mean,
                    "kl_max": kl_max,
                    "kl_step0_max": kl_step0_max,
                }

        os.replace(partial_p, out_p)
    except BaseException:
        if partial_p.exists():
            try:
                partial_p.unlink()
            except OSError:
                pass
        raise

    max_rel = max(per_weight_rel.values(), default=0.0)
    rep = LoraExportReport(
        adapter_path=str(out_p),
        base_path=str(base_p),
        arch=arch,
        outtype=outtype,
        lora_alpha=lora_alpha,
        n_weights=len(per_weight_rel),
        max_weight_rel_l2_f64=max_rel,
        per_weight_parity=per_weight_rel,
        end_to_end=e2e_res,
    )
    if report_json:
        Path(report_json).write_text(json.dumps(vars(rep), indent=2) + "\n", encoding="utf-8")
    summary_e2e = ""
    if e2e_res and e2e_res.get("top1_agreement") is not None:
        summary_e2e = (
            f", e2e top1={e2e_res['top1_agreement']:.4f}, "
            f"KL_mean={e2e_res['kl_mean']:.2e}, KL_max={e2e_res['kl_max']:.2e}"
        )
    log(
        f"tritspeed-pack lora: {out_p} ({len(per_weight_rel)} weights, {outtype}, "
        f"max_rel_l2={max_rel:.2e}{summary_e2e})"
    )
    return rep


def main_lora(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="tritspeed-pack lora",
        description="Export a PEFT body LoRA adapter to a llama.cpp adapter GGUF with per-weight and end-to-end parity checks (spec §5.5).",
    )
    ap.add_argument("--lora", required=True, help="PEFT adapter directory (adapter_config.json + adapter_model.safetensors/.bin)")
    ap.add_argument("--base", required=True, help="Packed (or float) base GGUF path")
    ap.add_argument("--base-hf", default="", help="Optional HF model config dir (config.json); auto-synthesized from --base GGUF if omitted")
    ap.add_argument("--out", required=True, help="Output llama.cpp LoRA adapter GGUF path")
    ap.add_argument("--outtype", choices=("f32", "f16", "bf16"), default="f32", help="Adapter weight dtype (default: f32)")
    ap.add_argument("--reference-float", default="", help="Optional unrotated float base GGUF for merged-float Check 3 parity")
    ap.add_argument("--eval-bin", default="", help="Path to ts-pack-eval binary")
    ap.add_argument("--no-check-run", action="store_true", help="Skip end-to-end ts-pack-eval run (per-weight parity always runs)")
    ap.add_argument("--check-tokens", type=int, default=16, help="Greedy tokens per prompt in end-to-end check (default: 16)")
    ap.add_argument("-t", "--threads", type=int, default=4, help="CPU threads for end-to-end check (default: 4)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing adapter output")
    ap.add_argument("--report-json", default="", help="Optional path for JSON parity report")
    ns = ap.parse_args(argv)
    export_lora_adapter(
        peft_dir=ns.lora,
        base_gguf_path=ns.base,
        out_path=ns.out,
        base_hf_dir=ns.base_hf or None,
        outtype=ns.outtype,
        reference_float=ns.reference_float or None,
        eval_bin=ns.eval_bin or None,
        run_check3=not ns.no_check_run,
        check3_tokens=ns.check_tokens,
        threads=ns.threads,
        overwrite=ns.overwrite,
        report_json=ns.report_json or None,
    )
    return 0

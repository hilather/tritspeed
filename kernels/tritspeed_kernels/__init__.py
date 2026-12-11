"""tritspeed_kernels: High-performance multi-plane ternary kernels (Sections A-E)."""
from .common import (
    BLOCK_PTQ1_0_BYTES,
    BLOCK_PTQ2_0_BYTES,
    BLOCK_TP2_0_BYTES,
    GGML_TYPE_PTQ1_0,
    GGML_TYPE_PTQ2_0,
    GGML_TYPE_TP2_0,
    Packing,
    R128_SIGNS_I8,
    R128_SIGNS_SHA256,
    Rotation,
    SSD_ALIGN,
    crc32c,
    rotate_h128,
)
from .decode import (
    decode_expert_block,
    decode_planes,
    decode_ptq1_0,
    pack_2bit,
    pack_ptq1_0,
    unpack_2bit,
)
from .matmul import TernaryLinear, rotate_activation, ternary_matmul
from .moe import (
    ExpertWeights,
    GroupedTokens,
    SharedExpertWeights,
    fp32_router,
    gathered_moe_forward,
    group_tokens_by_expert,
    shared_expert_forward,
)
from .ssd_store import ExpertBlock, ExpertStoreReader, ExpertStoreWriter, PinnedLRUCache
from .word_table import DenseWordTable, PackedV5WordTable, load_tsv5, pack_tsv5, save_tsv5

__all__ = [
    "GGML_TYPE_TP2_0",
    "GGML_TYPE_PTQ1_0",
    "GGML_TYPE_PTQ2_0",
    "BLOCK_TP2_0_BYTES",
    "BLOCK_PTQ1_0_BYTES",
    "BLOCK_PTQ2_0_BYTES",
    "Packing",
    "Rotation",
    "R128_SIGNS_I8",
    "R128_SIGNS_SHA256",
    "SSD_ALIGN",
    "crc32c",
    "rotate_h128",
    # Section A
    "pack_2bit",
    "unpack_2bit",
    "pack_ptq1_0",
    "decode_ptq1_0",
    "decode_planes",
    "decode_expert_block",
    # Section B
    "rotate_activation",
    "ternary_matmul",
    "TernaryLinear",
    # Section C
    "fp32_router",
    "group_tokens_by_expert",
    "GroupedTokens",
    "ExpertWeights",
    "SharedExpertWeights",
    "shared_expert_forward",
    "gathered_moe_forward",
    # Section D
    "DenseWordTable",
    "PackedV5WordTable",
    "pack_tsv5",
    "save_tsv5",
    "load_tsv5",
    # Section E
    "ExpertBlock",
    "ExpertStoreWriter",
    "ExpertStoreReader",
    "PinnedLRUCache",
]

#!/usr/bin/env bash
# verify-gpu-shaders.sh — Live Vulkan GLSL shader compilation (glslc + glslangValidator),
# SPIR-V struct stride validation, vulkan-shaders-gen smoke build, and CUDA/Metal static audits.
set -euo pipefail

TREE="${1:-}"
if [ -z "$TREE" ]; then
    echo "Usage: $0 <applied-llama.cpp-dir>" >&2
    exit 2
fi

VK_DIR="$TREE/ggml/src/ggml-vulkan"
SHADER_DIR="$VK_DIR/vulkan-shaders"
CUDA_DIR="$TREE/ggml/src/ggml-cuda"
METAL_DIR="$TREE/ggml/src/ggml-metal"

if [ ! -d "$SHADER_DIR" ]; then
    echo "ERROR: Vulkan shader dir not found: $SHADER_DIR" >&2
    exit 1
fi

TMPDIR_VERIFY="$(mktemp -d /tmp/ts-shader-verify.XXXXXX)"
trap 'rm -rf "$TMPDIR_VERIFY"' EXIT

GLSLC="$(command -v glslc || true)"
GLSLANG="$(command -v glslangValidator || true)"
if [ -z "$GLSLC" ]; then
    echo "ERROR: glslc not found in PATH" >&2
    exit 1
fi

PASS_COUNT=0
compile_variant() {
    local label="$1"
    local file="$2"
    shift 2
    local out_spv="$TMPDIR_VERIFY/${label}.spv"
    local out_spv2="$TMPDIR_VERIFY/${label}.glslang.spv"

    "$GLSLC" --target-env=vulkan1.2 -Werror -I"$SHADER_DIR" "$@" "$SHADER_DIR/$file" -o "$out_spv"
    if [ -n "$GLSLANG" ] && [ "$file" != "get_rows_quant.comp" ]; then
        "$GLSLANG" --target-env vulkan1.2 -V -S comp -I"$SHADER_DIR" "$@" "$SHADER_DIR/$file" -o "$out_spv2" >/dev/null
    fi
    PASS_COUNT=$((PASS_COUNT + 1))
}

echo "=== [1/4] Compiling Vulkan GLSL shader variants (glslc -Werror + glslangValidator) ==="

# 1) Dequant shaders
compile_variant "dequant_ts_lm9"    "dequant_ts_lm9.comp"    -DDATA_A_TS_LM9=1    -DD_TYPE=float16_t
compile_variant "dequant_ts_lm16"   "dequant_ts_lm16.comp"   -DDATA_A_TS_LM16=1   -DD_TYPE=float16_t
compile_variant "dequant_ts_ptq1_0" "dequant_ts_ptq1_0.comp" -DDATA_A_TS_PTQ1_0=1 -DD_TYPE=float16_t
compile_variant "dequant_ts_ptq2_0" "dequant_ts_ptq2_0.comp" -DDATA_A_TS_PTQ2_0=1 -DD_TYPE=float16_t
compile_variant "dequant_ts_tq2_0"  "dequant_ts_tq2_0.comp"  -DDATA_A_TS_TQ2_0=1  -DD_TYPE=float16_t

# 2) MUL_MAT_VEC & MUL_MAT_VEC_ID (TQ1_0, TS_LM9, TS_LM16, TS_PTQ1_0, TS_PTQ2_0, TS_TQ2_0, F32/F16 x default/subgroup/subgroup_no_shmem)
for t in tq1_0 ts_lm9 ts_lm16 ts_ptq1_0 ts_ptq2_0 ts_tq2_0; do
    TUP="$(echo "$t" | tr '[:lower:]' '[:upper:]')"
    sh="mul_mat_vec_${t}.comp"
    for red in "" "USE_SUBGROUP_ADD" "USE_SUBGROUP_ADD_NO_SHMEM"; do
        red_flag=()
        red_tag="base"
        if [ -n "$red" ]; then
            red_flag=("-D${red}=1")
            red_tag="$red"
        fi
        compile_variant "mmv_${t}_f32_${red_tag}" "$sh" \
            -DDATA_A_${TUP}=1 -DB_TYPE=float -DB_TYPEV2=vec2 -DB_TYPEV4=vec4 \
            -DD_TYPE=float -DFLOAT_TYPE=float -DFLOAT_TYPEV2=vec2 "${red_flag[@]}"
        compile_variant "mmv_${t}_f16_${red_tag}" "$sh" \
            -DDATA_A_${TUP}=1 -DB_TYPE=float16_t -DB_TYPEV2=f16vec2 -DB_TYPEV4=f16vec4 \
            -DD_TYPE=float -DFLOAT_TYPE=float -DFLOAT_TYPEV2=vec2 "${red_flag[@]}"
        compile_variant "mmv_id_${t}_f32_${red_tag}" "$sh" \
            -DMUL_MAT_ID=1 -DDATA_A_${TUP}=1 -DB_TYPE=float -DB_TYPEV2=vec2 -DB_TYPEV4=vec4 \
            -DD_TYPE=float -DFLOAT_TYPE=float -DFLOAT_TYPEV2=vec2 "${red_flag[@]}"
    done
done

# 3) GET_ROWS (TS_PTQ1_0, TS_PTQ2_0, TS_LM9, TS_LM16, TS_TQ2_0 x F16/F32)
for t in ts_ptq1_0 ts_ptq2_0; do
    TUP="$(echo "$t" | tr '[:lower:]' '[:upper:]')"
    compile_variant "get_rows_${t}_f16" "get_rows_${t}.comp" \
        -DDATA_A_${TUP}=1 -DB_TYPE=int -DD_TYPE=float16_t -DFLOAT_TYPE=float -DFLOAT_TYPEV2=vec2 -DTEMP_TYPE=float
    compile_variant "get_rows_${t}_f32" "get_rows_${t}.comp" \
        -DDATA_A_${TUP}=1 -DB_TYPE=int -DD_TYPE=float -DFLOAT_TYPE=float -DFLOAT_TYPEV2=vec2 -DTEMP_TYPE=float
done
for t in ts_lm9 ts_lm16 ts_tq2_0; do
    TUP="$(echo "$t" | tr '[:lower:]' '[:upper:]')"
    compile_variant "get_rows_${t}_f16" "get_rows_quant.comp" \
        -DDATA_A_${TUP}=1 -DB_TYPE=int -DD_TYPE=float16_t -DFLOAT_TYPE=float -DFLOAT_TYPEV2=vec2 -DTEMP_TYPE=float
    compile_variant "get_rows_${t}_f32" "get_rows_quant.comp" \
        -DDATA_A_${TUP}=1 -DB_TYPE=int -DD_TYPE=float -DFLOAT_TYPE=float -DFLOAT_TYPEV2=vec2 -DTEMP_TYPE=float
done

# 4) FWHT (R64/128/256/512/2048 subgroup + no-subgroup fallback)
compile_variant "ts_hadamard_subgroup" "ts_hadamard.comp"
compile_variant "ts_hadamard_shmem"    "ts_hadamard.comp" -DTS_FWHT_NO_SUBGROUP=1

# 5) Phase 2 Vulkan Parity Shaders: PLE Eigen128, 3-Gear MoE (SwiGLU+FWHT, Gate/Up, Down+Reduce), SVD LM-Head
compile_variant "ts_ple_eigen128"            "ts_ple_eigen128.comp"
compile_variant "ts_moe_3gear_swiglu_subg"   "ts_moe_3gear_swiglu_r256.comp"
compile_variant "ts_moe_3gear_swiglu_shmem"  "ts_moe_3gear_swiglu_r256.comp" -DTS_MOE_SWIGLU_NO_SUBGROUP=1
compile_variant "ts_moe_3gear_gate_up"       "ts_moe_3gear_gate_up.comp"
compile_variant "ts_moe_3gear_down_reduce"   "ts_moe_3gear_down_reduce.comp"
compile_variant "ts_svd_lmhead"              "ts_svd_lmhead.comp"

echo "[PASS] Compiled $PASS_COUNT Vulkan shader variants with 0 errors and 0 warnings."

echo "=== [2/4] Verifying SPIR-V block ArrayStride & push constant packing ==="
check_spirv_grep() {
    local desc="$1"
    local pattern="$2"
    local file="$3"
    shift 3
    local spvasm="$TMPDIR_VERIFY/check.spvasm"
    "$GLSLC" -S --target-env=vulkan1.2 -I"$SHADER_DIR" "$@" "$SHADER_DIR/$file" -o "$spvasm"
    if ! grep -qE "$pattern" "$spvasm"; then
        echo "ERROR: SPIR-V invariant failed ($desc): expected /$pattern/ in $file" >&2
        exit 1
    fi
}
check_spirv_grep "block_ts_lm9 == 106B"   "OpDecorate %_runtimearr_block_ts_lm9 ArrayStride 106"   "dequant_ts_lm9.comp"  -DDATA_A_TS_LM9=1  -DD_TYPE=float16_t
check_spirv_grep "block_ts_lm16 == 130B"  "OpDecorate %_runtimearr_block_ts_lm16 ArrayStride 130"  "dequant_ts_lm16.comp" -DDATA_A_TS_LM16=1 -DD_TYPE=float16_t
check_spirv_grep "block_ts_ptq1_0 == 28B" "OpDecorate %_runtimearr_block_ts_ptq1_0 ArrayStride 28" "dequant_ts_ptq1_0.comp" -DDATA_A_TS_PTQ1_0=1 -DD_TYPE=float16_t
check_spirv_grep "block_ts_ptq2_0 == 56B" "OpDecorate %_runtimearr_block_ts_ptq2_0 ArrayStride 56" "dequant_ts_ptq2_0.comp" -DDATA_A_TS_PTQ2_0=1 -DD_TYPE=float16_t
check_spirv_grep "block_ts_tq2_0 == 108B" "OpDecorate %_runtimearr_block_ts_tq2_0 ArrayStride 108" "dequant_ts_tq2_0.comp" -DDATA_A_TS_TQ2_0=1 -DD_TYPE=float16_t
check_spirv_grep "cb[16] ArrayStride 4"   "OpDecorate %_arr_float_uint_16 ArrayStride 4"           "mul_mat_vec_ts_lm9.comp" -DDATA_A_TS_LM9=1 -DB_TYPE=float -DB_TYPEV2=vec2 -DB_TYPEV4=vec4 -DD_TYPE=float -DFLOAT_TYPE=float -DFLOAT_TYPEV2=vec2
echo "[PASS] All SPIR-V struct ArrayStrides (106/130/28/56/108) & push-constant packing (stride 4) verified."

echo "=== [3/4] Smoke-testing vulkan-shaders-gen + C++ compilation of generated shaders ==="
mkdir -p "$TMPDIR_VERIFY/vkgen/spv"
CXX="${CXX:-g++}"
"$CXX" -std=c++17 -O2 -pthread "$SHADER_DIR/vulkan-shaders-gen.cpp" -o "$TMPDIR_VERIFY/vkgen/vulkan-shaders-gen"
"$TMPDIR_VERIFY/vkgen/vulkan-shaders-gen" \
    --output-dir "$TMPDIR_VERIFY/vkgen/spv" \
    --target-hpp "$TMPDIR_VERIFY/vkgen/ggml-vulkan-shaders.hpp"
for s in dequant_ts_lm9.comp dequant_ts_lm16.comp dequant_ts_ptq1_0.comp dequant_ts_ptq2_0.comp dequant_ts_tq2_0.comp \
         mul_mat_vec_tq1_0.comp mul_mat_vec_ts_lm9.comp mul_mat_vec_ts_lm16.comp \
         mul_mat_vec_ts_ptq1_0.comp mul_mat_vec_ts_ptq2_0.comp mul_mat_vec_ts_tq2_0.comp \
         get_rows_ts_ptq1_0.comp get_rows_ts_ptq2_0.comp get_rows_quant.comp ts_hadamard.comp \
         ts_ple_eigen128.comp ts_moe_3gear_swiglu_r256.comp ts_moe_3gear_gate_up.comp \
         ts_moe_3gear_down_reduce.comp ts_svd_lmhead.comp \
         mul_mm.comp mul_mm_cm2.comp; do
    "$TMPDIR_VERIFY/vkgen/vulkan-shaders-gen" \
        --glslc "$GLSLC" \
        --source "$SHADER_DIR/$s" \
        --output-dir "$TMPDIR_VERIFY/vkgen/spv" \
        --target-hpp "$TMPDIR_VERIFY/vkgen/ggml-vulkan-shaders.hpp" \
        --target-cpp "$TMPDIR_VERIFY/vkgen/${s}.cpp"
    "$CXX" -std=c++17 -c -I"$TMPDIR_VERIFY/vkgen" "$TMPDIR_VERIFY/vkgen/${s}.cpp" -o "$TMPDIR_VERIFY/vkgen/${s}.o"
done
echo "[PASS] vulkan-shaders-gen generated & compiled all 22 shader translation units cleanly."

echo "=== [4/4] Auditing CUDA, Metal, and Vulkan static safety invariants ==="
# CUDA: must NEVER emit sm_100-only tcgen05 PTX instructions (comments mentioning tcgen05 are fine, PTX ops are not)
if grep -nE 'tcgen05\.' "$CUDA_DIR/ts-cuda.cu" "$CUDA_DIR/ts-cuda.cuh"; then
    echo "ERROR: Forbidden sm_100-only tcgen05 PTX instruction found in CUDA kernels!" >&2
    exit 1
fi
if grep -n "cudaAccessPropertyStreaming" "$CUDA_DIR/ts-cuda.cu"; then
    echo "ERROR: Forbidden sticky cudaAccessPropertyStreaming missProp in CUDA L2 pin!" >&2
    exit 1
fi
grep -q "defined(BLACKWELL_MMA_AVAILABLE) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)" "$CUDA_DIR/ts-cuda.cu"
grep -q "ampere_mma_available(cc)" "$CUDA_DIR/ts-cuda.cu"
grep -q "alignas(16) ts_bf16_mma_smem_a" "$CUDA_DIR/ts-cuda.cu"
grep -q "ggml_cuda_ts_l2_pin_scope" "$CUDA_DIR/ts-cuda.cu"
grep -q "cudaAccessPropertyNormal" "$CUDA_DIR/ts-cuda.cu"
grep -q "__ldcs" "$CUDA_DIR/ts-cuda.cu"
grep -q "CUDART_VERSION >= 11000" "$CUDA_DIR/ts-cuda.cu"
grep -q "GGML_TYPE_TS_LM9" "$CUDA_DIR/ggml-cuda.cu"
grep -q "GGML_TYPE_TS_LM16" "$CUDA_DIR/ggml-cuda.cu"
grep -q "ts_dequant_ptq2_0_block_warp" "$CUDA_DIR/ts-cuda.cu"
grep -q "k_ts_mul_mat_batch_f32" "$CUDA_DIR/ts-cuda.cu"
grep -q "k_ts_moe_tq2_down_mma_nb_oz3" "$CUDA_DIR/ts-cuda.cu"
grep -q "k_ts_swiglu_r128_signed_f32" "$CUDA_DIR/ts-cuda.cu"
grep -q "k_ts_moe_ptq_gate_up" "$CUDA_DIR/ts-cuda.cu"
grep -q "k_ts_moe_ptq_down_slots" "$CUDA_DIR/ts-cuda.cu"
grep -q "ts_dequant_8rows_ptq_plane_i8" "$CUDA_DIR/ts-cuda.cu"
grep -q "ggml_cuda_ts_prewarm" "$CUDA_DIR/ts-cuda.cu"
! grep -q "GGML_OP_CONV_1D" "$CUDA_DIR/ggml-cuda.cu"
grep -q "h2d_streams" "$CUDA_DIR/common.cuh"
grep -q "add_alloc_dep" "$CUDA_DIR/ggml-cuda.cu"
grep -q "split_events" "$CUDA_DIR/ggml-cuda.cu"

# Metal: tritspeed.metal registered in CMake + GGML_METAL_LIBS, MTLResidencySet guarded, M1/M2 half fallback + alignment asserts
test -f "$METAL_DIR/kernels/tritspeed.metal"
grep -q "kernels/tritspeed.metal" "$METAL_DIR/CMakeLists.txt"
grep -q "tritspeed" "$METAL_DIR/ggml-metal-device.m"
grep -q "@available(macOS 15.0, iOS 18.0" "$METAL_DIR/ggml-metal-device.m"
grep -q "simdgroup_bfloat8x8" "$METAL_DIR/kernels/tritspeed.metal"
grep -q "simdgroup_half8x8" "$METAL_DIR/kernels/tritspeed.metal"
grep -q "static_assert(sizeof(ggml_metal_kargs_ts_get_rows)" "$METAL_DIR/ggml-metal-ops.cpp"
grep -q "args.r2" "$METAL_DIR/kernels/tritspeed.metal"
grep -q "GGML_TYPE_TS_TP2_0" "$METAL_DIR/ggml-metal-device.m"
grep -q "GGML_TYPE_TS_V5_PLE" "$METAL_DIR/ggml-metal-device.m"
grep -q "kernel_ts_mul_mv_ptq1_0_f32" "$METAL_DIR/kernels/tritspeed.metal"
grep -q "kernel_ts_mul_mv_ptq2_0_f32" "$METAL_DIR/kernels/tritspeed.metal"
grep -q "kernel_ts_mul_mv_batch_lm9_f32" "$METAL_DIR/kernels/tritspeed.metal"
grep -q "kernel_ts_fwht_r512_f32" "$METAL_DIR/kernels/tritspeed.metal"
grep -q "ts_metal_dequant_ptq2_0_to_dev" "$METAL_DIR/kernels/tritspeed.metal"

# Vulkan: Wave64 lane-32 masking, uniform block loop (no inactive-lane subgroupShuffle), barrier-safe R256, custom-CB guard
grep -q "gl_SubgroupInvocationID & ~31u" "$SHADER_DIR/mul_mat_vec_ts_lm9.comp"
grep -q "gl_SubgroupInvocationID & ~31u" "$SHADER_DIR/mul_mat_vec_ts_lm16.comp"
grep -q "i_limit" "$SHADER_DIR/mul_mat_vec_ts_lm9.comp"
grep -q "i_limit" "$SHADER_DIR/mul_mat_vec_ts_lm16.comp"
grep -q "expert_skip" "$SHADER_DIR/mul_mat_vec_ts_lm9.comp"
grep -q "expert_skip" "$SHADER_DIR/mul_mat_vec_ts_lm16.comp"
grep -q "expert_skip" "$SHADER_DIR/mul_mat_vec_tq1_0.comp"
grep -q "expert_skip" "$SHADER_DIR/mul_mat_vec_ts_ptq1_0.comp"
grep -q "expert_skip" "$SHADER_DIR/mul_mat_vec_ts_ptq2_0.comp"
grep -q "expert_skip" "$SHADER_DIR/mul_mat_vec_ts_tq2_0.comp"
grep -q "run_r256(base_row + w32);" "$SHADER_DIR/ts_hadamard.comp"
grep -q "run_r64(" "$SHADER_DIR/ts_hadamard.comp"
grep -q "run_r128(" "$SHADER_DIR/ts_hadamard.comp"
grep -q "run_r512(" "$SHADER_DIR/ts_hadamard.comp"
grep -q "fused_ts_signed_fwht" "$VK_DIR/ggml-vulkan.cpp"
grep -q "fused_ts_post_signed_fwht" "$VK_DIR/ggml-vulkan.cpp"
grep -q "ggml_vk_ts_ple_eigen128" "$VK_DIR/ggml-vulkan.cpp"
grep -q "ggml_vk_ts_moe_3gear" "$VK_DIR/ggml-vulkan.cpp"
grep -q "ggml_vk_ts_svd_lmhead" "$VK_DIR/ggml-vulkan.cpp"
grep -q "ggml_vk_ts_codebook_is_default" "$VK_DIR/ggml-vulkan.cpp"

echo "[PASS] All CUDA, Metal, and Vulkan static invariants verified."
echo "=== GPU SHADER VERIFICATION COMPLETE (100% PASS) ==="

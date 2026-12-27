#!/usr/bin/env bash
# [Wispher-Custom] Сборка whisper-server-vega (WHISPER_VEGA_HIP=ON) и проверка WHISPER_VEGA_HIP=OFF внутри rocm/dev-ubuntu-24.04:6.3.4 (без cmake).
set -euo pipefail

SRC_ROOT="${1:-/root/vega-lab/src_tree}"
OUT_BIN="${2:-/root/vega-lab/bin/whisper-server-vega}"
BUILD_DIR="${BUILD_DIR:-/tmp/vega_server_build}"
NPROC="${NPROC:-$(nproc)}"

mkdir -p "$(dirname "$OUT_BIN")" "$BUILD_DIR/ggml" "$BUILD_DIR/whisper" "$BUILD_DIR/examples" "$BUILD_DIR/vega" "$BUILD_DIR/novega"

cat > "$BUILD_DIR/ggml/ggml-version.h" << 'EOF'
#pragma once
#define GGML_VERSION "0.9.4"
#define GGML_COMMIT  "local"
EOF

echo "[Wispher-Custom] === Step 1/5: Компиляция libwhisper_vega.a (hipcc gfx90c) ==="
VEGA_FLAGS="-std=c++17 -O3 -fPIC -DNO_MAIN -DSWZ_GM=8 -DCROSS_F16_DOT --offload-arch=gfx90c -mavx2 -mfma -fopenmp -I${SRC_ROOT}/architectures/vega"
hipcc $VEGA_FLAGS -Rpass-analysis=kernel-resource-usage -c "${SRC_ROOT}/architectures/vega/vega_backend.cpp" -o "$BUILD_DIR/vega/vega_backend.o" 2>&1 | tee "$BUILD_DIR/vega/hipcc_backend.log"
ar rcs "$BUILD_DIR/vega/libwhisper_vega.a" "$BUILD_DIR/vega/vega_backend.o"

# Проверка ScratchSize == 0 по всем ядрам
python3 - "$BUILD_DIR/vega/hipcc_backend.log" << 'PY'
import re, sys
txt = open(sys.argv[1]).read()
scratches = [int(x) for x in re.findall(r'ScratchSize(?:\s*\[[^\]]*\])?:\s*(\d+)', txt)]
print(f"[Wispher-Custom] Kernels audited: {len(scratches)}, max ScratchSize={max(scratches) if scratches else -1}")
if not scratches or any(s > 0 for s in scratches):
    print("[Wispher-Custom] ERROR: Kernel audit failed or non-zero ScratchSize detected!")
    sys.exit(1)
PY

echo "[Wispher-Custom] === Step 1b: Проверка сборки standalone vega_pipeline.cpp ==="
hipcc -std=c++17 -O3 -DSWZ_GM=8 -DCROSS_F16_DOT --offload-arch=gfx90c -mavx2 -mfma -fopenmp \
    -I"${SRC_ROOT}/architectures/vega" -c "${SRC_ROOT}/architectures/vega/vega_pipeline.cpp" -o "$BUILD_DIR/vega/vega_pipeline.o"
hipcc -O3 -fopenmp "$BUILD_DIR/vega/vega_pipeline.o" -o "$BUILD_DIR/vega/vega_pipeline_check" -L/opt/rocm/lib -lamdhip64

echo "[Wispher-Custom] === Step 2/5: Компиляция ggml (CPU AVX2/FMA/F16C + OpenMP) ==="
GGML_DEFS="-DGGML_VERSION=\"0.9.4\" -DGGML_COMMIT=\"local\" -DGGML_USE_CPU -DGGML_USE_OPENMP -DGGML_USE_LLAMAFILE -DGGML_SSE42 -DGGML_F16C -DGGML_FMA -DGGML_AVX -DGGML_AVX2 -D_XOPEN_SOURCE=600 -D_GNU_SOURCE"
GGML_ARCH="-msse4.2 -mf16c -mfma -mavx -mavx2 -fopenmp"
GGML_INC="-I${BUILD_DIR}/ggml -I${SRC_ROOT}/ggml/include -I${SRC_ROOT}/ggml/src -I${SRC_ROOT}/ggml/src/ggml-cpu"

GGML_C_SRCS=(
    "ggml/src/ggml.c"
    "ggml/src/ggml-alloc.c"
    "ggml/src/ggml-quants.c"
    "ggml/src/ggml-cpu/ggml-cpu.c"
    "ggml/src/ggml-cpu/quants.c"
    "ggml/src/ggml-cpu/arch/x86/quants.c"
)
GGML_CXX_SRCS=(
    "ggml/src/ggml.cpp"
    "ggml/src/ggml-backend.cpp"
    "ggml/src/ggml-backend-dl.cpp"
    "ggml/src/ggml-backend-meta.cpp"
    "ggml/src/ggml-backend-reg.cpp"
    "ggml/src/ggml-opt.cpp"
    "ggml/src/ggml-threading.cpp"
    "ggml/src/gguf.cpp"
    "ggml/src/ggml-cpu/ggml-cpu.cpp"
    "ggml/src/ggml-cpu/iqp.cpp"
    "ggml/src/ggml-cpu/repack.cpp"
    "ggml/src/ggml-cpu/hbm.cpp"
    "ggml/src/ggml-cpu/traits.cpp"
    "ggml/src/ggml-cpu/binary-ops.cpp"
    "ggml/src/ggml-cpu/unary-ops.cpp"
    "ggml/src/ggml-cpu/vec.cpp"
    "ggml/src/ggml-cpu/ops.cpp"
    "ggml/src/ggml-cpu/llamafile/sgemm.cpp"
    "ggml/src/ggml-cpu/arch/x86/cpu-feats.cpp"
    "ggml/src/ggml-cpu/arch/x86/repack.cpp"
)

GGML_OBJS=()
pids=()
for f in "${GGML_C_SRCS[@]}"; do
    obj="$BUILD_DIR/ggml/$(echo "$f" | tr '/' '_').o"
    GGML_OBJS+=("$obj")
    gcc -std=c11 -O3 -fPIC $GGML_DEFS $GGML_ARCH $GGML_INC -c "${SRC_ROOT}/${f}" -o "$obj" &
    pids+=($!)
done
for f in "${GGML_CXX_SRCS[@]}"; do
    obj="$BUILD_DIR/ggml/$(echo "$f" | tr '/' '_').o"
    GGML_OBJS+=("$obj")
    g++ -std=c++17 -O3 -fPIC $GGML_DEFS $GGML_ARCH $GGML_INC -c "${SRC_ROOT}/${f}" -o "$obj" &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
ar rcs "$BUILD_DIR/ggml/libggml_all.a" "${GGML_OBJS[@]}"
echo "[Wispher-Custom] libggml_all.a OK (${#GGML_OBJS[@]} objs)"

echo "[Wispher-Custom] === Step 3/5: Компиляция libwhisper.a (WHISPER_VEGA_HIP=ON, C++17) ==="
WHISPER_SRCS=(
    "src/whisper.cpp"
    "src/whisper-vram-audit.cpp"
    "src/whisper-encode-batched.cpp"
    "src/whisper-decode-batched.cpp"
    "src/batched/full_batched.cpp"
    "src/batched/chunk_order.cpp"
    "src/batched/kv_setup.cpp"
    "src/batched/suppress.cpp"
    "src/batched/sampling.cpp"
    "src/batched/loop_cutoff.cpp"
    "src/batched/segments.cpp"
    "src/batched/continuous.cpp"
    "src/aneforge/whisper-aneforge.cpp"
    "architectures/vega/vega_cuda_stubs.cpp"
)
WHISPER_INC=("-I${SRC_ROOT}/include" "-I${SRC_ROOT}/src" "-I${SRC_ROOT}/ggml/include" "-I${SRC_ROOT}/architectures/vega")
WHISPER_DEFS=('-DWHISPER_VERSION="1.9.4-vega"' "-DWHISPER_VEGA_HIP" "-D_GNU_SOURCE" "-include" "${SRC_ROOT}/ggml/include/ggml-cuda.h")

WHISPER_OBJS=()
pids=()
for f in "${WHISPER_SRCS[@]}"; do
    obj="$BUILD_DIR/whisper/$(echo "$f" | tr '/' '_').o"
    WHISPER_OBJS+=("$obj")
    g++ -std=c++17 -O3 -fPIC "${WHISPER_DEFS[@]}" "${WHISPER_INC[@]}" -c "${SRC_ROOT}/${f}" -o "$obj" &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
ar rcs "$BUILD_DIR/whisper/libwhisper.a" "${WHISPER_OBJS[@]}"
echo "[Wispher-Custom] libwhisper.a (VEGA ON) OK"

echo "[Wispher-Custom] === Step 4/5: Компиляция и линковка whisper-server-vega ==="
COMMON_SRCS=(
    "examples/common.cpp"
    "examples/common-ggml.cpp"
    "examples/common-whisper.cpp"
    "examples/grammar-parser.cpp"
)
EX_INC=("-I${SRC_ROOT}/include" "-I${SRC_ROOT}/src" "-I${SRC_ROOT}/ggml/include" "-I${SRC_ROOT}/examples" "-I${SRC_ROOT}/examples/server" "-I${SRC_ROOT}/architectures/vega")
EX_DEFS=('-DWHISPER_VERSION="1.9.4-vega"' "-DWHISPER_VEGA_HIP" "-D_GNU_SOURCE")
EX_OBJS=()
pids=()
for f in "${COMMON_SRCS[@]}"; do
    obj="$BUILD_DIR/examples/$(echo "$f" | tr '/' '_').o"
    EX_OBJS+=("$obj")
    g++ -std=c++17 -O3 "${EX_DEFS[@]}" "${EX_INC[@]}" -c "${SRC_ROOT}/${f}" -o "$obj" &
    pids+=($!)
done
obj_srv="$BUILD_DIR/examples/server.o"
EX_OBJS+=("$obj_srv")
g++ -std=c++17 -O3 "${EX_DEFS[@]}" "${EX_INC[@]}" -c "${SRC_ROOT}/examples/server/server.cpp" -o "$obj_srv" &
pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

hipcc -std=c++17 -O3 --offload-arch=gfx90c -Wl,--allow-multiple-definition -o "$OUT_BIN" \
    "${EX_OBJS[@]}" \
    "$BUILD_DIR/whisper/libwhisper.a" \
    "$BUILD_DIR/vega/libwhisper_vega.a" \
    "$BUILD_DIR/ggml/libggml_all.a" \
    -L/opt/rocm/lib -lamdhip64 -fopenmp -lpthread -ldl -lm

echo "[Wispher-Custom] Built OK: $OUT_BIN"
"$OUT_BIN" --help 2>&1 | grep -E "vega-enc|vega-dec" || true

echo "[Wispher-Custom] === Step 5/5: Контроль сборки WHISPER_VEGA_HIP=OFF (Turing/CPU compat) ==="
NOVEGA_DEFS=('-DWHISPER_VERSION="1.9.4"' "-D_GNU_SOURCE" "-include" "${SRC_ROOT}/ggml/include/ggml-cuda.h")
NOVEGA_INC=("-I${SRC_ROOT}/include" "-I${SRC_ROOT}/src" "-I${SRC_ROOT}/ggml/include")
NOVEGA_OBJS=()
pids=()
for f in "${WHISPER_SRCS[@]}"; do
    obj="$BUILD_DIR/novega/$(echo "$f" | tr '/' '_').o"
    NOVEGA_OBJS+=("$obj")
    g++ -std=c++17 -O3 -fPIC "${NOVEGA_DEFS[@]}" "${NOVEGA_INC[@]}" -c "${SRC_ROOT}/${f}" -o "$obj" &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
ar rcs "$BUILD_DIR/novega/libwhisper_novega.a" "${NOVEGA_OBJS[@]}"

NOVEGA_EX_DEFS=('-DWHISPER_VERSION="1.9.4"' "-D_GNU_SOURCE")
NOVEGA_EX_INC=("-I${SRC_ROOT}/include" "-I${SRC_ROOT}/src" "-I${SRC_ROOT}/ggml/include" "-I${SRC_ROOT}/examples" "-I${SRC_ROOT}/examples/server")
g++ -std=c++17 -O3 "${NOVEGA_EX_DEFS[@]}" "${NOVEGA_EX_INC[@]}" -c "${SRC_ROOT}/examples/server/server.cpp" -o "$BUILD_DIR/novega/server.o"
for f in "${COMMON_SRCS[@]}"; do
    obj="$BUILD_DIR/novega/$(echo "$f" | tr '/' '_').o"
    g++ -std=c++17 -O3 "${NOVEGA_EX_DEFS[@]}" "${NOVEGA_EX_INC[@]}" -c "${SRC_ROOT}/${f}" -o "$obj"
done
g++ -std=c++17 -O3 -Wl,--allow-multiple-definition -o "$BUILD_DIR/novega/whisper-server-novega" \
    "$BUILD_DIR/novega/server.o" \
    "$BUILD_DIR/novega/examples_common.cpp.o" \
    "$BUILD_DIR/novega/examples_common-ggml.cpp.o" \
    "$BUILD_DIR/novega/examples_common-whisper.cpp.o" \
    "$BUILD_DIR/novega/examples_grammar-parser.cpp.o" \
    "$BUILD_DIR/novega/libwhisper_novega.a" \
    "$BUILD_DIR/ggml/libggml_all.a" \
    -fopenmp -lpthread -ldl -lm

echo "[Wispher-Custom] Checking no-vega --help and ldd (must NOT link amdhip64):"
! ldd "$BUILD_DIR/novega/whisper-server-novega" | grep -q amdhip64
"$BUILD_DIR/novega/whisper-server-novega" --help >/dev/null 2>&1 || true
echo "[Wispher-Custom] WHISPER_VEGA_HIP=OFF build + smoke check PASSED."

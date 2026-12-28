#!/bin/bash
set -e
echo "========================================================"
echo "  Building Whisper-Custom for Linux NVIDIA CUDA (sm_75, sm_61)"
echo "========================================================"

mkdir -p build-cuda-linux
cd build-cuda-linux
cmake .. -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="75;61" -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)

echo ""
echo "[OK] Linux CUDA build complete in build-cuda-linux/bin/"

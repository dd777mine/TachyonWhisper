#!/bin/bash
set -e
echo "========================================================"
echo "  Building Whisper-Custom for AMD RDNA 1 (RX 5700 XT, gfx1010)"
echo "========================================================"

# Apply RDNA 1 optimization patch if not applied
if [ -f "architectures/rdna1/whisper-rdna1-full.patch" ]; then
    echo "Checking patch status..."
    git apply --check architectures/rdna1/whisper-rdna1-full.patch 2>/dev/null && git apply architectures/rdna1/whisper-rdna1-full.patch || echo "Patch already applied or clean."
fi

mkdir -p build-rdna1
cd build-rdna1
cmake .. -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1010 -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)

echo ""
echo "[OK] RDNA 1 build complete in build-rdna1/bin/"

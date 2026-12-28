#!/bin/bash
set -e
echo "========================================================"
echo "  Building Whisper-Custom for AMD Polaris (RX 580, gfx803)"
echo "========================================================"

# Apply Polaris optimization patch if not applied
if [ -f "architectures/polaris/polaris-whisper-full.patch" ]; then
    echo "Checking patch status..."
    git apply --check architectures/polaris/polaris-whisper-full.patch 2>/dev/null && git apply architectures/polaris/polaris-whisper-full.patch || echo "Patch already applied or clean."
fi

mkdir -p build-polaris
cd build-polaris
cmake .. -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx803 -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)

echo ""
echo "[OK] Polaris build complete in build-polaris/bin/"

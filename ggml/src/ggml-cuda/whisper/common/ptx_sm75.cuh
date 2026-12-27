#pragma once
// [Wispher-Custom] Общие PTX-примитивы Turing (sm_75) для CUDA-модулей Whisper:
// адрес SMEM, ldmatrix, mma (FP16->FP32 и INT8->INT32), неплотная загрузка через L1-no-allocate.
// Единственное место определения — не копировать в ядра.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

__device__ __forceinline__ uint32_t wenc_sptr(const void * p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void wenc_ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void wenc_ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// m16n8k16 FP16 -> FP32 через два m16n8k8 (нативная форма Turing)
__device__ __forceinline__ void wenc_mma(float (&d)[4],
                                         const uint32_t (&a)[4],
                                         const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[2]), "r"(a[3]), "r"(b[1]));
}

// Глобальная загрузка 32 бит без засорения L1 (ld.global.nc)
__device__ __forceinline__ unsigned wenc_ldsm4(const void * p) {
    unsigned r;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

// INT8 m8n8k16: единственная аппаратная форма INT8 MMA на Turing (m16n8k16 требует sm_80+)
__device__ __forceinline__ void wenc_mma_s8(
        int & d0, int & d1, unsigned a0, unsigned b0, int c0, int c1)
{
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1}, {%2}, {%3}, {%4,%5};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(b0), "r"(c0), "r"(c1));
}

// INT8 m8n8k16 со смешанными знаками: A = u8 (вероятности P), B = s8 (V)
__device__ __forceinline__ void wenc_mma_u8s8(
        int & d0, int & d1, unsigned a0, unsigned b0, int c0, int c1)
{
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 "
        "{%0,%1}, {%2}, {%3}, {%4,%5};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(b0), "r"(c0), "r"(c1));
}

// 2^x аппаратно (быстрый путь softmax)
__device__ __forceinline__ float wenc_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

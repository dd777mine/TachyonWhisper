// RDNA1-only fast path for Q5_0 x Q8_0 MMQ using packed int16 lanes and v_pk_mad_i16.
// Experimental: exact integer accumulation, 2 MACs per VALU instruction.
// Q5 weights are unpacked from the original ggml layout inside the kernel (no repack pass).
// Enabled only for plain mul_mat (no MoE ids), K % 32 == 0, M % 128 == 0, N >= 64.
#pragma once

#include <unordered_map>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <mutex>

// NOTE: kernels are only assembled for gfx1010 builds (v_pk_mad_i16 in inline asm).
// Host launcher checks the runtime CC and is a no-op on other devices.

struct ggml_cuda_q5_lane_rec {
    uint32_t lane[16]; // 16 int16 lanes = 32 values
    float    d;        // scale of the 32 values
    uint32_t pad[3];   // keep 80B alignment
};
static_assert(sizeof(ggml_cuda_q5_lane_rec) == 80, "bad rec size");

// Quantize activations: one warp per (column, chunk of 32). Mirrors ggml quantize_mmq_q8_1 (d = amax/127, roundf).
// Fills pad columns (nc >= ncols) with zeros so no cudaMemsetAsync is needed.
static __global__ void ggml_cuda_q8_lane_pack_kernel(
        const float * __restrict__ y, ggml_cuda_q5_lane_rec * __restrict__ out, int ncols, int ncols_pad, int nchunks, int64_t stride) {
    const int lane = threadIdx.x;         // 0..31 = value index
    const int wid  = threadIdx.y;         // warp id in block
    const int gid  = blockIdx.x * blockDim.y + wid; // global (column, chunk) id
    const int total = ncols_pad * nchunks;
    if (gid >= total) {
        return;
    }
    const int nc = gid / nchunks;
    const int c  = gid % nchunks;

    if (nc >= ncols) {
        if (lane < 16) {
            out[gid].lane[lane] = 0;
        }
        if (lane == 0) {
            out[gid].d = 0.0f;
        }
        return;
    }

    const float xi = y[(int64_t) nc * stride + c * 32 + lane];

    float amax = fabsf(xi);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, off, 32));
    }
    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    int q = amax == 0.0f ? 0 : (int) roundf(xi * d_inv);
    q = max(-128, min(127, q));
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;

    // only lanes 0..15 store the packed words; q0 is from lane, q1 is from lane + 16
    const int q1 = __shfl_sync(0xFFFFFFFF, q, lane + 16, 32);
    if (lane < 16) {
        out[gid].lane[lane] = ((uint32_t)(uint16_t)(int16_t) q1 << 16) | ((uint32_t)(uint16_t)(int16_t) q);
    }
    if (lane == 0) {
        out[gid].d = d;
    }
}

// GEMM: double-buffered, I=128 rows x J=64 cols per block, 256 threads (32,8).
// Weights (A) are read directly from the ggml Q5_0 layout and unpacked into LDS as int16 lanes.
__global__ void __launch_bounds__(256, 2) ggml_cuda_mul_mat_q5_lane_kernel(
        const char * __restrict__ Ax, int64_t strideA,
        const ggml_cuda_q5_lane_rec * __restrict__ B,
        float * __restrict__ C, int M, int N, int ldc, int nchunks) {
    constexpr int I = 128, J = 64, NTX = 32, NTY = 8;
    constexpr int NT = NTX * NTY;
    constexpr int IR = I / NTX;                  // 4
    constexpr int JT = J / NTY;                  // 8
    constexpr int AW = I * 17;                   // 17-word stride per row: no LDS bank conflicts
    constexpr int BW = J * 16;
    extern __shared__ uint32_t sm[];
    uint32_t * xs0 = sm;
    uint32_t * ys0 = sm + 2 * AW;
    float * xd0 = (float *)(sm + 2 * AW + 2 * BW);
    float * yd0 = xd0 + 2 * I;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int m0 = blockIdx.x * I;
    const int n0 = blockIdx.y * J;
    const int lin = tx + ty * NTX;
    const uint32_t * lanesB = (const uint32_t *) B;

    constexpr int BU4 = J * 4;

    float acc[IR][JT];
#pragma unroll
    for (int r = 0; r < IR; ++r)
#pragma unroll
        for (int jj = 0; jj < JT; ++jj) acc[r][jj] = 0.f;

    // A prefetch: first 128 threads handle one q5 block each (22 bytes -> 5 words + half scale).
    auto prefetch_a = [&](int c, uint32_t (&ra)[5], float & da) {
        if (lin < I) {
            const char * p = Ax + ((size_t)(m0 + lin) * strideA + c) * sizeof(block_q5_0);
            const uint8_t * pb = (const uint8_t *) p;
            ra[0] = (uint32_t) pb[2] | ((uint32_t) pb[3] << 8) | ((uint32_t) pb[4] << 16) | ((uint32_t) pb[5] << 24);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int o = 6 + 4 * i;
                ra[1 + i] = (uint32_t) pb[o] | ((uint32_t) pb[o + 1] << 8) | ((uint32_t) pb[o + 2] << 16) | ((uint32_t) pb[o + 3] << 24);
            }
            da = (float) (*(const ggml_half *) p);
        }
    };
    auto prefetch_b = [&](int c, uint4 & rb, float & db) {
        const int e = lin;
        if (e < BU4) {
            const int col = e >> 2, seg = e & 3;
            rb = ((const uint4 *)(lanesB + ((size_t)(n0 + col) * nchunks + c) * 20))[seg];
            if (seg == 0) db = ((const float *)(lanesB + ((size_t)(n0 + col) * nchunks + c) * 20))[16];
        }
    };
    auto store_a = [&](int buf, const uint32_t (&ra)[5], float da) {
        if (lin < I) {
            uint32_t * ar = xs0 + buf * AW + lin * 17;
            const uint32_t qh = ra[0];
#pragma unroll
            for (int w = 0; w < 16; ++w) {
                const uint32_t qsb = (ra[1 + (w >> 2)] >> (8 * (w & 3))) & 0xFF;
                const int lo = (int)((qsb & 0x0F) | (((qh >> w)        & 1) << 4)) - 16;
                const int hi = (int)((qsb >>   4) | (((qh >> (w + 16)) & 1) << 4)) - 16;
                ar[w] = ((uint32_t)(uint16_t)(int16_t) hi << 16) | (uint32_t)(uint16_t)(int16_t) lo;
            }
            xd0[buf * I + lin] = da;
        }
    };
    auto store_b = [&](int buf, const uint4 & rb, float db) {
        const int e = lin;
        if (e < BU4) {
            const int col = e >> 2, seg = e & 3;
            ((uint4 *)(ys0 + buf * BW + col * 16))[seg] = rb;
            if (seg == 0) yd0[buf * J + col] = db;
        }
    };

    uint32_t ra[5], ra2[5];
    float da = 0.f, da2 = 0.f;
    uint4 rb, rb2;
    float db = 0.f, db2 = 0.f;
    prefetch_a(0, ra, da);
    prefetch_b(0, rb, db);
    store_a(0, ra, da);
    store_b(0, rb, db);
    __syncthreads();

    for (int c = 0; c < nchunks; ++c) {
        const int cur = c & 1;
        const int nxt = cur ^ 1;

        if (c + 1 < nchunks) {
            prefetch_a(c + 1, ra2, da2);
            prefetch_b(c + 1, rb2, db2);
        }

        const uint32_t * xs = xs0 + cur * AW;
        const uint32_t * ys = ys0 + cur * BW;
        const float * xd = xd0 + cur * I;
        const float * yd = yd0 + cur * J;

        uint32_t P[IR][JT];
        uint32_t Q[IR][JT];
#pragma unroll
        for (int r = 0; r < IR; ++r)
#pragma unroll
            for (int jj = 0; jj < JT; ++jj) { P[r][jj] = 0; Q[r][jj] = 0; }

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t a[IR][4];
#pragma unroll
            for (int r = 0; r < IR; ++r) {
                const uint32_t * ap = xs + (tx + r * NTX) * 17 + g * 4;
                a[r][0] = ap[0]; a[r][1] = ap[1]; a[r][2] = ap[2]; a[r][3] = ap[3];
            }
#pragma unroll
            for (int jj = 0; jj < JT; ++jj) {
                const int j = ty + jj * NTY;
                const uint4 b = *(const uint4 *)(ys + j * 16 + g * 4);
#pragma unroll
                for (int r = 0; r < IR; ++r) {
                    uint32_t * pd = (g < 2) ? &P[r][jj] : &Q[r][jj];
#if defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__)
                    asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(*pd) : "v"(a[r][0]), "v"(b.x));
                    asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(*pd) : "v"(a[r][1]), "v"(b.y));
                    asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(*pd) : "v"(a[r][2]), "v"(b.z));
                    asm("v_pk_mad_i16 %0, %1, %2, %0" : "+v"(*pd) : "v"(a[r][3]), "v"(b.w));
#else
                    (void)pd;
#endif
                }
            }
        }

#pragma unroll
        for (int r = 0; r < IR; ++r) {
            const float xda = xd[tx + r * NTX];
#pragma unroll
            for (int jj = 0; jj < JT; ++jj) {
                const float ydb = yd[ty + jj * NTY];
                const int p = (int)(int16_t)(P[r][jj] & 0xFFFF) + (int)(int16_t)(P[r][jj] >> 16);
                const int q = (int)(int16_t)(Q[r][jj] & 0xFFFF) + (int)(int16_t)(Q[r][jj] >> 16);
                acc[r][jj] += xda * ydb * (float)(p + q);
            }
        }

        if (c + 1 < nchunks) {
            store_a(nxt, ra2, da2);
            store_b(nxt, rb2, db2);
        }
        __syncthreads();
    }

    // ggml layout: element (i = ne0, j = ne1) is at C[i + j*ldc]
#pragma unroll
    for (int r = 0; r < IR; ++r)
#pragma unroll
        for (int jj = 0; jj < JT; ++jj) {
            const int m = m0 + tx + r * NTX;
            const int n = n0 + ty + jj * NTY;
            if (n < N) {
                C[(size_t) n * ldc + m] = acc[r][jj];
            }
        }
}

// Check if the lane path is applicable.
static bool ggml_cuda_mul_mat_q5_lane_check(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    static const bool lane_off = getenv("GGML_Q5_LANE_OFF") != nullptr;
    if (lane_off) {
        return false;
    }
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    if (!GGML_CUDA_CC_IS_RDNA1(cc)) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q5_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    const int64_t M = src0->ne[1], K = src0->ne[0], N = src1->ne[1];
    if (K % 32 != 0 || M % 128 != 0 || N < 64) {
        return false;
    }
    static const char * req_str = getenv("GGML_Q5_LANE_REQ");
    if (req_str) {
        if (strcmp(req_str, "mlp") == 0) {
            if (!((M == 5120 && K == 1280) || (M == 1280 && K == 5120))) {
                return false;
            }
        } else if (strcmp(req_str, "all") != 0) {
            const int reqM = atoi(req_str);
            const char * c = strchr(req_str, ':');
            const int reqK = c ? atoi(c + 1) : -1;
            if (reqM >= 0 && (int) M != reqM) return false;
            if (reqK >= 0 && (int) K != reqK) return false;
        }
    }
    return true;
#else
    GGML_UNUSED_VARS(src0, src1, dst);
    return false;
#endif
}

// Host side. Returns true if the lane path handled the multiplication.
static bool ggml_cuda_mul_mat_q5_lane(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    if (!ggml_cuda_mul_mat_q5_lane_check(src0, src1, dst)) {
        return false;
    }
    static const bool lane_dbg = getenv("GGML_Q5_LANE_DEBUG") != nullptr;
    const int64_t M = src0->ne[1], K = src0->ne[0], N = src1->ne[1];
    const int nchunks = (int)(K / 32);
    const int N_pad   = (int)((N + 63) / 64 * 64);
    if (lane_dbg) {
        fprintf(stderr, "Q5LANE: name=%s M=%lld N=%lld K=%lld nchunks=%d N_pad=%d nb1=%lld stride=%lld s11=%lld ldc=%lld\n",
                src0->name,
                (long long) M, (long long) N, (long long) K, nchunks, N_pad,
                (long long) src0->nb[1], (long long)(src0->nb[1] / (int64_t) sizeof(block_q5_0)),
                (long long)(src1->nb[1] / (int64_t) sizeof(float)), (long long)(dst->nb[1] / (int64_t) sizeof(float)));
    }

    cudaStream_t stream = ctx.stream();

    // --- pack B (persistent scratch buffer, zero overhead, no per-call alloc/free/memset) ---
    static void * s_lane_b_scratch = nullptr;
    static size_t s_lane_b_scratch_cap = 0;
    static std::mutex s_lane_b_mutex;

    const size_t b_bytes = (size_t) N_pad * nchunks * sizeof(ggml_cuda_q5_lane_rec);
    if (b_bytes > s_lane_b_scratch_cap) {
        std::lock_guard<std::mutex> lock(s_lane_b_mutex);
        if (b_bytes > s_lane_b_scratch_cap) {
            if (s_lane_b_scratch) {
                CUDA_CHECK(hipFree(s_lane_b_scratch));
            }
            const size_t alloc_cap = (b_bytes + (32 * 1024 * 1024 - 1)) & ~(32 * 1024 * 1024 - 1);
            CUDA_CHECK(hipMalloc(&s_lane_b_scratch, alloc_cap));
            s_lane_b_scratch_cap = alloc_cap;
        }
    }
    ggml_cuda_q5_lane_rec * pb = (ggml_cuda_q5_lane_rec *) s_lane_b_scratch;
    {
        const int64_t s11 = src1->nb[1] / (int64_t) sizeof(float);
        const int total_chunks = (int)(N_pad * nchunks);
        dim3 grid((unsigned)((total_chunks + 7) / 8));
        ggml_cuda_q8_lane_pack_kernel<<<grid, dim3(32, 8), 0, stream>>>((const float *) src1->data, pb, (int) N, N_pad, nchunks, s11);
        CUDA_CHECK(cudaGetLastError());
    }

    // --- GEMM ---
    const int ldc = (int)(dst->nb[1] / (int64_t) sizeof(float));
    const size_t smem = (2 * 128 * 17 + 2 * 64 * 16 + 2 * 128 + 2 * 64) * 4;
    dim3 grid((unsigned)(M / 128), (unsigned)(N_pad / 64));
    const int64_t stridea = src0->nb[1] / (int64_t) sizeof(block_q5_0);
    if (lane_dbg) {
        fprintf(stderr, "Q5LANE: gemm grid=(%u,%u) smem=%zu ldc=%d\n", grid.x, grid.y, smem, ldc);
    }
    ggml_cuda_mul_mat_q5_lane_kernel<<<grid, dim3(32, 8), smem, stream>>>(
        (const char *) src0->data, stridea, pb, (float *) dst->data, (int) M, (int) N, ldc, nchunks);
    CUDA_CHECK(cudaGetLastError());

    static const bool lane_verify = getenv("GGML_Q5_LANE_VERIFY") != nullptr;
    static int verify_calls = 0;
    if (lane_verify) {
        const int vc = verify_calls++;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<char>  hA((size_t) stridea * sizeof(block_q5_0) * M);
        std::vector<float> hX((size_t) N * K);
        std::vector<float> hC((size_t) M * N);
        CUDA_CHECK(cudaMemcpy(hA.data(), src0->data, hA.size(), cudaMemcpyDeviceToHost));
        const int64_t s11f = src1->nb[1] / (int64_t) sizeof(float);
        for (int n = 0; n < (int) N; ++n) {
            CUDA_CHECK(cudaMemcpy(hX.data() + (size_t) n * K, (const char *) src1->data + (size_t) n * s11f * 4, K * 4, cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaMemcpy(hC.data(), dst->data, hC.size() * 4, cudaMemcpyDeviceToHost));
        auto h2f = [](uint16_t h) {
            const uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1F, man = h & 0x3FF;
            uint32_t f;
            if (exp == 0) { if (man == 0) { f = sign << 31; } else { int e = -1; uint32_t m = man; do { e++; m <<= 1; } while (!(m & 0x400)); f = (sign << 31) | ((uint32_t)(127 - 15 - e) << 23) | ((m & 0x3FF) << 13); } }
            else if (exp == 31) { f = (sign << 31) | 0x7F800000 | (man << 13); }
            else { f = (sign << 31) | ((exp - 15 + 127) << 23) | (man << 13); }
            float r; memcpy(&r, &f, 4); return r;
        };
        double maxerr = 0;
        const int ms[] = {0, 7, 64, 127};
        const int ns[] = {0, 7, 700, 1400, 1499};
        for (int mi = 0; mi < 4; ++mi) {
            for (int ni = 0; ni < 5; ++ni) {
                const int m = ms[mi];
                const int n = ns[ni];
                double acc = 0;
                for (int c = 0; c < nchunks; ++c) {
                    const uint8_t * p = (const uint8_t *) (hA.data() + ((size_t) m * stridea + c) * sizeof(block_q5_0));
                    const uint32_t qh = (uint32_t) p[2] | ((uint32_t) p[3] << 8) | ((uint32_t) p[4] << 16) | ((uint32_t) p[5] << 24);
                    int v[32];
                    for (int w = 0; w < 16; ++w) {
                        const int ql = p[6 + w];
                        v[w +  0] = (int)((ql & 0x0F) | (((qh >> w)        & 1) << 4)) - 16;
                        v[w + 16] = (int)((ql >>   4) | (((qh >> (w + 16)) & 1) << 4)) - 16;
                    }
                    uint16_t dh; memcpy(&dh, p, 2);
                    const float da = h2f(dh);
                    const float * col = hX.data() + (size_t) n * K + c * 32;
                    float amax = 0;
                    for (int k = 0; k < 32; ++k) amax = fmaxf(amax, fabsf(col[k]));
                    const float d = amax / 127.0f;
                    int dot = 0;
                    for (int k = 0; k < 32; ++k) {
                        const int q = amax == 0.0f ? 0 : (int) roundf(col[k] / d);
                        dot += v[k] * q;
                    }
                    acc += (double) da * d * dot;
                }
                const double got = hC[(size_t) n * ldc + m];
                maxerr = fmax(maxerr, fabs(got - acc));
            }
        }
        if (maxerr > 1e-3) {
            fprintf(stderr, "Q5LANE BAD call=%d M=%lld N=%lld K=%lld ldc=%d s11=%.0f stridea=%lld ptr=%p maxerr=%.6g\n",
                    vc, (long long) M, (long long) N, (long long) K, ldc, (double) s11f, (long long) stridea, src0->data, maxerr);
        }
    }

    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    return false;
#endif
}

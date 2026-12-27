#pragma once
// [Wispher-Custom] whisper/decoder/dec_attn_reduce.cuh — редукция частичных результатов Split-K
// Включается ТОЛЬКО из whisper-dec-attn.cu (единая единица трансляции: код ядер не менялся).

// Stage 2: Reduce partials to final float output
__global__ void wdec_flash_reduce_kernel_f32(
    const float * __restrict__ partial_O, // [D=64, SPLIT_K, H, B]
    const float * __restrict__ partial_m, // [SPLIT_K, H, B]
    const float * __restrict__ partial_l, // [SPLIT_K, H, B]
    float       * __restrict__ Out,       // [D=64, H, B]
    const uint8_t * __restrict__ slot_finished,
    int64_t stride_out_h, int64_t stride_out_b)
{
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;

    if (slot_finished && slot_finished[b]) {
        return;
    }

    const int base_idx = (b * gridDim.x + h) * WDEC_SPLIT_K;

    float global_m = -1e30f;
    #pragma unroll
    for (int s = 0; s < WDEC_SPLIT_K; ++s) {
        global_m = max(global_m, partial_m[base_idx + s]);
    }

    float total_l = 0.0f;
    float total_o = 0.0f;

    #pragma unroll
    for (int s = 0; s < WDEC_SPLIT_K; ++s) {
        float pl = partial_l[base_idx + s];
        if (pl > 0.0f) {
            float alpha = expf(partial_m[base_idx + s] - global_m);
            total_l += pl * alpha;
            total_o += partial_O[(base_idx + s) * WDEC_D + d] * alpha;
        }
    }

    float final_val = (total_l > 0.0f) ? (total_o / total_l) : 0.0f;
    float * out_ptr = Out + b * stride_out_b + h * stride_out_h;
    out_ptr[d] = final_val;
}
